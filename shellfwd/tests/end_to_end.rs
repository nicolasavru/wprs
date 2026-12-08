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

//! Two-bus end-to-end D-Bus integration tests for `shellfwdd` and `shellfwd`
//! spawning two private ephemeral `dbus-daemon --session` processes.

use std::collections::HashMap;
use std::collections::VecDeque;
use std::fs;
use std::io::BufRead;
use std::io::BufReader;
use std::os::fd::AsFd;
use std::os::unix::net::UnixListener;
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::path::PathBuf;
use std::process;
use std::process::Child;
use std::process::Command;
use std::process::Stdio;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;
use std::thread;
use std::thread::JoinHandle;
use std::time::Duration;
use std::time::Instant;

use nix::sys::eventfd::EfdFlags;
use nix::sys::eventfd::EventFd;
use shellfwd::client::ClientConfig;
use shellfwd::client::run_client;
use shellfwd::dbus::NOTIFICATIONS_BUS_NAME;
use shellfwd::dbus::NOTIFICATIONS_INTERFACE;
use shellfwd::dbus::NOTIFICATIONS_OBJECT_PATH;
use shellfwd::dbus::ZbusLocalNotifications;
use shellfwd::dbus::ZbusRemoteNotifications;
use shellfwd::dbus::hints_from_dbus;
use shellfwd::notifications::CLOSE_REASON_CLOSED;
use shellfwd::notifications::CLOSE_REASON_DISMISSED;
use shellfwd::notifications::CLOSE_REASON_UNDEFINED;
use shellfwd::protocol::CAP_NOTIFICATIONS;
use shellfwd::protocol::CAP_THEME;
use shellfwd::protocol::CAP_TRAY;
use shellfwd::protocol::Frame;
use shellfwd::protocol::NotificationHints;
use shellfwd::protocol::TrayMenuItem;
use shellfwd::protocol::read_frame;
use shellfwd::protocol::read_header;
use shellfwd::protocol::write_frame;
use shellfwd::protocol::write_header;
use shellfwd::server::ServerConfig;
use shellfwd::server::run_server;
use shellfwd::theme::APPEARANCE_NAMESPACE;
use shellfwd::theme::COLOR_SCHEME_KEY;
use shellfwd::theme::CONTRAST_KEY;
use shellfwd::theme::PORTAL_BUS_NAME;
use shellfwd::theme::PORTAL_OBJECT_PATH;
use shellfwd::theme::SETTINGS_INTERFACE;
use shellfwd::theme::SETTINGS_VERSION;
use shellfwd::theme_dbus::PORTAL_ERROR_NOT_FOUND;
use shellfwd::theme_dbus::SettingsError;
use shellfwd::theme_dbus::ZbusLocalTheme;
use shellfwd::theme_dbus::ZbusRemoteTheme;
use shellfwd::theme_dbus::double_boxed_u32;
use shellfwd::theme_dbus::parse_portal_u32;
use shellfwd::tray_dbus::DbusIconPixmap;
use shellfwd::tray_dbus::DbusMenuLayoutNode;
use shellfwd::tray_dbus::DbusToolTip;
use shellfwd::tray_dbus::MENU_INTERFACE;
use shellfwd::tray_dbus::SNI_INTERFACE;
use shellfwd::tray_dbus::WATCHER_BUS_NAME;
use shellfwd::tray_dbus::WATCHER_INTERFACE;
use shellfwd::tray_dbus::WATCHER_OBJECT_PATH;
use shellfwd::tray_dbus::ZbusLocalTray;
use shellfwd::tray_dbus::ZbusRemoteTray;
use shellfwd::tray_dbus::parse_dbus_menu_layout;
use shellfwd::tray_dbus::tray_menu_item_properties;
use shellfwd::tray_dbus::tray_menu_item_to_dbus_tuple;
use zbus::MatchRule;
use zbus::blocking::Connection;
use zbus::blocking::MessageIterator;
use zbus::blocking::connection::Builder;
use zbus::fdo;
use zbus::interface;
use zbus::message::Header;
use zbus::message::Type as MessageType;
use zbus::object_server::SignalEmitter;
use zbus::zvariant::OwnedObjectPath;
use zbus::zvariant::OwnedValue;
use zbus::zvariant::Structure;
use zbus::zvariant::Value;

const TEST_TIMEOUT: Duration = Duration::from_secs(10);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("{prefix}_{}_{id}", process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp test dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

struct PrivateDbusDaemon {
    child: Child,
    address: String,
}

impl PrivateDbusDaemon {
    fn start(temp_dir: &Path, label: &str) -> Self {
        let bus_sock = temp_dir.join(format!("{label}-bus.sock"));
        let addr_arg = format!("unix:path={}", bus_sock.display());
        let mut child = Command::new("dbus-daemon")
            .args([
                "--session",
                "--nofork",
                "--nopidfile",
                "--address",
                &addr_arg,
                "--print-address=1",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn private dbus-daemon (install dbus-daemon)");
        let stdout = child.stdout.take().expect("dbus-daemon stdout piped");
        let mut reader = BufReader::new(stdout);
        let mut address = String::new();
        reader
            .read_line(&mut address)
            .expect("read dbus-daemon address");
        let address = address.trim().to_string();
        assert!(
            !address.is_empty(),
            "dbus-daemon ({label}) exited without printing a bus address",
        );
        Self { child, address }
    }
}

impl Drop for PrivateDbusDaemon {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[derive(Debug, Clone, Eq, PartialEq)]
struct RecordedLocalNotification {
    local_id: u32,
    replaces_id: u32,
    app_name: String,
    app_icon: String,
    summary: String,
    body: String,
    actions: Vec<String>,
    hints: NotificationHints,
    expire_timeout: i32,
}

struct MockLocalDaemonState {
    next_id: u32,
    capabilities: Vec<String>,
    notifications: Vec<RecordedLocalNotification>,
    closed_calls: Vec<u32>,
}

struct MockLocalDaemonIface {
    state: Arc<Mutex<MockLocalDaemonState>>,
}

#[interface(name = "org.freedesktop.Notifications")]
impl MockLocalDaemonIface {
    fn get_capabilities(&self) -> Vec<String> {
        self.state.lock().unwrap().capabilities.clone()
    }

    fn get_server_information(&self) -> (&'static str, &'static str, &'static str, &'static str) {
        ("mock-local-notify", "test", "0.1", "1.2")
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
        let mut guard = self.state.lock().unwrap();
        let local_id = if replaces_id != 0 {
            replaces_id
        } else {
            let id = guard.next_id;
            guard.next_id += 1;
            id
        };
        guard.notifications.push(RecordedLocalNotification {
            local_id,
            replaces_id,
            app_name: app_name.to_string(),
            app_icon: app_icon.to_string(),
            summary: summary.to_string(),
            body: body.to_string(),
            actions,
            hints: parsed_hints,
            expire_timeout,
        });
        local_id
    }

    async fn close_notification(
        &self,
        #[zbus(signal_emitter)] emitter: SignalEmitter<'_>,
        id: u32,
    ) {
        self.state.lock().unwrap().closed_calls.push(id);
        let _ = Self::notification_closed(&emitter, id, CLOSE_REASON_CLOSED).await;
    }

    #[zbus(signal)]
    async fn notification_closed(
        emitter: &SignalEmitter<'_>,
        id: u32,
        reason: u32,
    ) -> zbus::Result<()>;

    #[zbus(signal)]
    async fn action_invoked(
        emitter: &SignalEmitter<'_>,
        id: u32,
        action_key: &str,
    ) -> zbus::Result<()>;
}

struct MockLocalDaemon {
    conn: Option<Connection>,
    state: Arc<Mutex<MockLocalDaemonState>>,
}

impl MockLocalDaemon {
    fn start(bus_addr: &str, capabilities: Vec<String>) -> Self {
        let state = Arc::new(Mutex::new(MockLocalDaemonState {
            next_id: 100,
            capabilities,
            notifications: Vec::new(),
            closed_calls: Vec::new(),
        }));
        let conn = Builder::address(bus_addr)
            .expect("valid local bus address")
            .serve_at(
                NOTIFICATIONS_OBJECT_PATH,
                MockLocalDaemonIface {
                    state: Arc::clone(&state),
                },
            )
            .expect("serve mock local notifications")
            .name(NOTIFICATIONS_BUS_NAME)
            .expect("claim org.freedesktop.Notifications on local bus")
            .build()
            .expect("connect mock local notifications daemon");
        Self {
            conn: Some(conn),
            state,
        }
    }

    fn emit_action_invoked(&self, local_id: u32, action_key: &str) {
        let conn = self.conn.as_ref().unwrap();
        let emitter = SignalEmitter::new(conn.inner(), NOTIFICATIONS_OBJECT_PATH).unwrap();
        zbus::block_on(MockLocalDaemonIface::action_invoked(
            &emitter, local_id, action_key,
        ))
        .unwrap();
    }

    fn emit_notification_closed(&self, local_id: u32, reason: u32) {
        let conn = self.conn.as_ref().unwrap();
        let emitter = SignalEmitter::new(conn.inner(), NOTIFICATIONS_OBJECT_PATH).unwrap();
        zbus::block_on(MockLocalDaemonIface::notification_closed(
            &emitter, local_id, reason,
        ))
        .unwrap();
    }
}

impl Drop for MockLocalDaemon {
    fn drop(&mut self) {
        if let Some(conn) = self.conn.take() {
            let _ = conn.close();
        }
    }
}

#[derive(Debug, Clone, Eq, PartialEq)]
enum RemoteSignal {
    ActionInvoked(u32, String),
    NotificationClosed(u32, u32),
}

struct RemoteSignalCollector {
    conn: Option<Connection>,
    received: Arc<Mutex<VecDeque<RemoteSignal>>>,
    thread: Option<JoinHandle<()>>,
}

impl RemoteSignalCollector {
    fn start(remote_bus_addr: &str) -> Self {
        let conn = Builder::address(remote_bus_addr)
            .expect("valid remote bus addr")
            .build()
            .expect("connect remote signal collector");
        let rule = MatchRule::builder()
            .msg_type(MessageType::Signal)
            .interface(NOTIFICATIONS_INTERFACE)
            .unwrap()
            .path(NOTIFICATIONS_OBJECT_PATH)
            .unwrap()
            .build();
        let iter = MessageIterator::for_match_rule(rule, &conn, Some(64)).unwrap();
        let received = Arc::new(Mutex::new(VecDeque::new()));
        let rec_clone = Arc::clone(&received);
        let thread = thread::spawn(move || {
            for msg_res in iter {
                let Ok(msg) = msg_res else { break };
                let header = msg.header();
                let Some(member) = header.member() else {
                    continue;
                };
                match member.as_str() {
                    "ActionInvoked" => {
                        if let Ok((id, key)) = msg.body().deserialize::<(u32, String)>() {
                            rec_clone
                                .lock()
                                .unwrap()
                                .push_back(RemoteSignal::ActionInvoked(id, key));
                        }
                    },
                    "NotificationClosed" => {
                        if let Ok((id, reason)) = msg.body().deserialize::<(u32, u32)>() {
                            rec_clone
                                .lock()
                                .unwrap()
                                .push_back(RemoteSignal::NotificationClosed(id, reason));
                        }
                    },
                    _ => {},
                }
            }
        });
        Self {
            conn: Some(conn),
            received,
            thread: Some(thread),
        }
    }

    fn wait_for_signal(&self, timeout: Duration) -> RemoteSignal {
        let deadline = Instant::now() + timeout;
        loop {
            if let Some(sig) = self.received.lock().unwrap().pop_front() {
                return sig;
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting for remote D-Bus signal"
            );
            thread::sleep(Duration::from_millis(5));
        }
    }
}

impl Drop for RemoteSignalCollector {
    fn drop(&mut self) {
        if let Some(conn) = self.conn.take() {
            let _ = conn.close();
        }
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

struct RunningServer {
    shutdown: Arc<EventFd>,
    handle: Option<JoinHandle<()>>,
}

impl RunningServer {
    fn start(sock_path: &Path, remote_bus_addr: &str) -> Self {
        Self::start_with_options(sock_path, remote_bus_addr, true, true)
    }

    fn start_with_options(
        sock_path: &Path,
        remote_bus_addr: &str,
        enable_tray: bool,
        enable_theme: bool,
    ) -> Self {
        let listener = UnixListener::bind(sock_path).expect("bind shellfwdd test socket");
        let mut bus = ZbusRemoteNotifications::connect(Some(remote_bus_addr))
            .expect("connect ZbusRemoteNotifications");
        let mut tray = if enable_tray {
            ZbusRemoteTray::try_connect(Some(remote_bus_addr))
        } else {
            None
        };
        let mut theme = if enable_theme {
            ZbusRemoteTheme::try_connect(Some(remote_bus_addr))
        } else {
            None
        };
        let mut config = ServerConfig::default();
        if tray.is_some() {
            config.supported_capabilities |= CAP_TRAY;
        }
        if theme.is_some() {
            config.supported_capabilities |= CAP_THEME;
        }
        let shutdown = Arc::new(
            EventFd::from_value_and_flags(0, EfdFlags::EFD_NONBLOCK | EfdFlags::EFD_CLOEXEC)
                .unwrap(),
        );
        let server_shutdown = Arc::clone(&shutdown);
        let handle = thread::spawn(move || {
            run_server(
                listener,
                config,
                &mut bus,
                &mut tray,
                &mut theme,
                server_shutdown.as_fd(),
            )
            .expect("shellfwdd run_server exited with error");
        });
        Self {
            shutdown,
            handle: Some(handle),
        }
    }

    fn stop(&mut self) {
        let _ = self.shutdown.write(1);
        if let Some(handle) = self.handle.take() {
            handle.join().expect("join shellfwdd thread");
        }
    }
}

impl Drop for RunningServer {
    fn drop(&mut self) {
        self.stop();
    }
}

struct RunningClient {
    shutdown: Arc<EventFd>,
    handle: Option<JoinHandle<()>>,
}

impl RunningClient {
    fn start(sock_path: &Path, local_bus_addr: &str, config: ClientConfig) -> Self {
        let mut bus = ZbusLocalNotifications::connect(Some(local_bus_addr))
            .expect("connect ZbusLocalNotifications");
        let mut tray = if config.tray {
            Some(ZbusLocalTray::connect(Some(local_bus_addr)).expect("connect ZbusLocalTray"))
        } else {
            None
        };
        let mut theme = if config.theme {
            Some(ZbusLocalTheme::connect(Some(local_bus_addr)).expect("connect ZbusLocalTheme"))
        } else {
            None
        };
        let shutdown = Arc::new(
            EventFd::from_value_and_flags(0, EfdFlags::EFD_NONBLOCK | EfdFlags::EFD_CLOEXEC)
                .unwrap(),
        );
        let client_shutdown = Arc::clone(&shutdown);
        let sock = sock_path.to_path_buf();
        let handle = thread::spawn(move || {
            run_client(
                &sock,
                config,
                &mut bus,
                &mut tray,
                &mut theme,
                client_shutdown.as_fd(),
            )
            .expect("shellfwd run_client exited with error");
        });
        Self {
            shutdown,
            handle: Some(handle),
        }
    }

    fn stop(&mut self) {
        let _ = self.shutdown.write(1);
        if let Some(handle) = self.handle.take() {
            handle.join().expect("join shellfwd thread");
        }
    }
}

impl Drop for RunningClient {
    fn drop(&mut self) {
        self.stop();
    }
}

fn call_remote_get_capabilities(conn: &Connection) -> Vec<String> {
    conn.call_method(
        Some(NOTIFICATIONS_BUS_NAME),
        NOTIFICATIONS_OBJECT_PATH,
        Some(NOTIFICATIONS_INTERFACE),
        "GetCapabilities",
        &(),
    )
    .unwrap()
    .body()
    .deserialize()
    .unwrap()
}

fn call_remote_get_server_info(conn: &Connection) -> (String, String, String, String) {
    conn.call_method(
        Some(NOTIFICATIONS_BUS_NAME),
        NOTIFICATIONS_OBJECT_PATH,
        Some(NOTIFICATIONS_INTERFACE),
        "GetServerInformation",
        &(),
    )
    .unwrap()
    .body()
    .deserialize()
    .unwrap()
}

fn call_remote_notify(
    conn: &Connection,
    app_name: &str,
    replaces_id: u32,
    app_icon: &str,
    summary: &str,
    body: &str,
    actions: &[&str],
    hints: HashMap<&str, Value<'_>>,
    expire_timeout: i32,
) -> u32 {
    conn.call_method(
        Some(NOTIFICATIONS_BUS_NAME),
        NOTIFICATIONS_OBJECT_PATH,
        Some(NOTIFICATIONS_INTERFACE),
        "Notify",
        &(
            app_name,
            replaces_id,
            app_icon,
            summary,
            body,
            actions,
            hints,
            expire_timeout,
        ),
    )
    .unwrap()
    .body()
    .deserialize()
    .unwrap()
}

fn call_remote_close(conn: &Connection, id: u32) {
    conn.call_method(
        Some(NOTIFICATIONS_BUS_NAME),
        NOTIFICATIONS_OBJECT_PATH,
        Some(NOTIFICATIONS_INTERFACE),
        "CloseNotification",
        &(id,),
    )
    .unwrap();
}

fn wait_for_local_count(
    daemon: &MockLocalDaemon,
    expected: usize,
) -> Vec<RecordedLocalNotification> {
    let deadline = Instant::now() + TEST_TIMEOUT;
    loop {
        let snapshot = daemon.state.lock().unwrap().notifications.clone();
        if snapshot.len() >= expected {
            return snapshot;
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for {expected} local notifications (have {})",
            snapshot.len(),
        );
        thread::sleep(Duration::from_millis(5));
    }
}

// ---------------------------------------------------------------------------
// System-Tray E2E Mock Remote Tray App & Mock Local StatusNotifierWatcher
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Eq, PartialEq)]
enum RecordedRemoteTrayAction {
    Activate(i32, i32),
    SecondaryActivate(i32, i32),
    ContextMenu(i32, i32),
    Scroll(i32, String),
    MenuEvent(i32, String, u32),
    AboutToShow(i32),
}

struct MockRemoteTrayState {
    id: String,
    title: String,
    status: String,
    icon_name: String,
    icon_pixmap: Vec<DbusIconPixmap>,
    tooltip_title: String,
    tooltip_desc: String,
    menu_revision: u32,
    menu_root: TrayMenuItem,
    actions: Vec<RecordedRemoteTrayAction>,
}

struct MockRemoteSniIface {
    state: Arc<Mutex<MockRemoteTrayState>>,
    menu_path: String,
}

#[interface(name = "org.kde.StatusNotifierItem")]
impl MockRemoteSniIface {
    #[zbus(property)]
    fn category(&self) -> &'static str {
        "Communications"
    }

    #[zbus(property)]
    fn id(&self) -> String {
        self.state.lock().unwrap().id.clone()
    }

    #[zbus(property)]
    fn title(&self) -> String {
        self.state.lock().unwrap().title.clone()
    }

    #[zbus(property)]
    fn status(&self) -> String {
        self.state.lock().unwrap().status.clone()
    }

    #[zbus(property)]
    fn window_id(&self) -> i32 {
        0
    }

    #[zbus(property)]
    fn icon_name(&self) -> String {
        self.state.lock().unwrap().icon_name.clone()
    }

    #[zbus(property)]
    fn icon_pixmap(&self) -> Vec<DbusIconPixmap> {
        self.state.lock().unwrap().icon_pixmap.clone()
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
        let g = self.state.lock().unwrap();
        (
            "/remote/secret/tooltip-icon.png".to_string(),
            Vec::new(),
            g.tooltip_title.clone(),
            g.tooltip_desc.clone(),
        )
    }

    #[zbus(property)]
    fn item_is_menu(&self) -> bool {
        false
    }

    #[zbus(property)]
    fn menu(&self) -> OwnedObjectPath {
        OwnedObjectPath::try_from(self.menu_path.clone()).unwrap()
    }

    fn activate(&self, x: i32, y: i32) {
        self.state
            .lock()
            .unwrap()
            .actions
            .push(RecordedRemoteTrayAction::Activate(x, y));
    }

    fn secondary_activate(&self, x: i32, y: i32) {
        self.state
            .lock()
            .unwrap()
            .actions
            .push(RecordedRemoteTrayAction::SecondaryActivate(x, y));
    }

    fn context_menu(&self, x: i32, y: i32) {
        self.state
            .lock()
            .unwrap()
            .actions
            .push(RecordedRemoteTrayAction::ContextMenu(x, y));
    }

    fn scroll(&self, delta: i32, orientation: &str) {
        self.state
            .lock()
            .unwrap()
            .actions
            .push(RecordedRemoteTrayAction::Scroll(
                delta,
                orientation.to_string(),
            ));
    }

    #[zbus(signal)]
    async fn new_title(emitter: &SignalEmitter<'_>) -> zbus::Result<()>;

    #[zbus(signal)]
    async fn new_icon(emitter: &SignalEmitter<'_>) -> zbus::Result<()>;

    #[zbus(signal, name = "NewToolTip")]
    async fn new_tool_tip(emitter: &SignalEmitter<'_>) -> zbus::Result<()>;

    #[zbus(signal)]
    async fn new_status(emitter: &SignalEmitter<'_>, status: &str) -> zbus::Result<()>;
}

struct MockRemoteMenuIface {
    state: Arc<Mutex<MockRemoteTrayState>>,
}

#[interface(name = "com.canonical.dbusmenu")]
impl MockRemoteMenuIface {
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

    fn get_layout(
        &self,
        parent_id: i32,
        recursion_depth: i32,
        property_names: Vec<String>,
    ) -> fdo::Result<(u32, DbusMenuLayoutNode)> {
        let g = self.state.lock().unwrap();
        let subtree = g
            .menu_root
            .find_subtree(parent_id, recursion_depth)
            .ok_or_else(|| fdo::Error::InvalidArgs(format!("unknown parent {parent_id}")))?;
        Ok((
            g.menu_revision,
            tray_menu_item_to_dbus_tuple(&subtree, &property_names),
        ))
    }

    fn get_group_properties(
        &self,
        ids: Vec<i32>,
        property_names: Vec<String>,
    ) -> Vec<(i32, HashMap<String, OwnedValue>)> {
        let g = self.state.lock().unwrap();
        ids.into_iter()
            .filter_map(|id| {
                g.menu_root
                    .find_node(id)
                    .map(|n| (id, tray_menu_item_properties(n, &property_names)))
            })
            .collect()
    }

    fn event(&self, id: i32, event_id: &str, data: Value<'_>, timestamp: u32) {
        let _ = data;
        self.state
            .lock()
            .unwrap()
            .actions
            .push(RecordedRemoteTrayAction::MenuEvent(
                id,
                event_id.to_string(),
                timestamp,
            ));
    }

    fn about_to_show(&self, id: i32) -> bool {
        let mut g = self.state.lock().unwrap();
        g.actions.push(RecordedRemoteTrayAction::AboutToShow(id));
        g.menu_revision += 1;
        let rev = g.menu_revision;
        g.menu_root.children.push(TrayMenuItem {
            id: 99,
            label: format!("Dynamic rev {rev}"),
            ..TrayMenuItem::default()
        });
        true
    }

    #[zbus(signal)]
    async fn layout_updated(
        emitter: &SignalEmitter<'_>,
        revision: u32,
        parent: i32,
    ) -> zbus::Result<()>;
}

struct MockRemoteTrayApp {
    conn: Option<Connection>,
    state: Arc<Mutex<MockRemoteTrayState>>,
    item_path: String,
    menu_path: String,
}

impl MockRemoteTrayApp {
    fn start(remote_bus_addr: &str, item_path: &str, menu_path: &str) -> Self {
        let png_stub = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
        let state = Arc::new(Mutex::new(MockRemoteTrayState {
            id: "remote-chat".to_string(),
            title: "RemoteChat".to_string(),
            status: "Active".to_string(),
            icon_name: "/usr/share/icons/remote-secret.png".to_string(),
            icon_pixmap: vec![(2, 2, [0xFF, 0x11, 0x22, 0x33].repeat(4))],
            tooltip_title: "RemoteChat".to_string(),
            tooltip_desc: "Online (0 unread)".to_string(),
            menu_revision: 1,
            menu_root: TrayMenuItem {
                id: 0,
                children_display: "submenu".to_string(),
                children: vec![
                    TrayMenuItem {
                        id: 10,
                        label: "Open Chat".to_string(),
                        icon_name: "/remote/menu-icon.png".to_string(),
                        icon_data: Some(png_stub),
                        ..TrayMenuItem::default()
                    },
                    TrayMenuItem {
                        id: 11,
                        label: "Quit".to_string(),
                        ..TrayMenuItem::default()
                    },
                ],
                ..TrayMenuItem::default()
            },
            actions: Vec::new(),
        }));
        let conn = Builder::address(remote_bus_addr)
            .unwrap()
            .serve_at(
                item_path,
                MockRemoteSniIface {
                    state: Arc::clone(&state),
                    menu_path: menu_path.to_string(),
                },
            )
            .unwrap()
            .serve_at(
                menu_path,
                MockRemoteMenuIface {
                    state: Arc::clone(&state),
                },
            )
            .unwrap()
            .build()
            .unwrap();
        conn.call_method(
            Some(WATCHER_BUS_NAME),
            WATCHER_OBJECT_PATH,
            Some(WATCHER_INTERFACE),
            "RegisterStatusNotifierItem",
            &(item_path,),
        )
        .expect("register mock remote tray app with shellfwdd watcher");
        Self {
            conn: Some(conn),
            state,
            item_path: item_path.to_string(),
            menu_path: menu_path.to_string(),
        }
    }

    fn emit_new_title(&self) {
        let emitter =
            SignalEmitter::new(self.conn.as_ref().unwrap().inner(), self.item_path.as_str())
                .unwrap();
        zbus::block_on(MockRemoteSniIface::new_title(&emitter)).unwrap();
    }

    fn emit_new_icon(&self) {
        let emitter =
            SignalEmitter::new(self.conn.as_ref().unwrap().inner(), self.item_path.as_str())
                .unwrap();
        zbus::block_on(MockRemoteSniIface::new_icon(&emitter)).unwrap();
    }

    fn emit_layout_updated(&self, revision: u32) {
        let emitter =
            SignalEmitter::new(self.conn.as_ref().unwrap().inner(), self.menu_path.as_str())
                .unwrap();
        zbus::block_on(MockRemoteMenuIface::layout_updated(&emitter, revision, 0)).unwrap();
    }

    fn stop(&mut self) {
        if let Some(conn) = self.conn.take() {
            let _ = conn.close();
        }
    }
}

impl Drop for MockRemoteTrayApp {
    fn drop(&mut self) {
        self.stop();
    }
}

struct MockLocalWatcherState {
    items: Vec<(String, String)>,
}

struct MockLocalWatcherIface {
    state: Arc<Mutex<MockLocalWatcherState>>,
}

#[interface(name = "org.kde.StatusNotifierWatcher")]
impl MockLocalWatcherIface {
    fn register_status_notifier_item(
        &self,
        #[zbus(header)] header: Header<'_>,
        service: &str,
    ) -> fdo::Result<()> {
        let sender = header.sender().map_or("", |s| s.as_str()).to_string();
        let entry = if service.starts_with('/') {
            (sender, service.to_string())
        } else {
            (service.to_string(), "/StatusNotifierItem".to_string())
        };
        let mut g = self.state.lock().unwrap();
        if !g.items.contains(&entry) {
            g.items.push(entry);
        }
        Ok(())
    }

    #[zbus(property)]
    fn registered_status_notifier_items(&self) -> Vec<String> {
        self.state
            .lock()
            .unwrap()
            .items
            .iter()
            .map(|(bus, path)| format!("{bus}{path}"))
            .collect()
    }

    #[zbus(property)]
    fn is_status_notifier_host_registered(&self) -> bool {
        true
    }

    #[zbus(property)]
    fn protocol_version(&self) -> i32 {
        0
    }
}

struct MockLocalWatcher {
    conn: Option<Connection>,
    monitor_conn: Option<Connection>,
    state: Arc<Mutex<MockLocalWatcherState>>,
    monitor_thread: Option<JoinHandle<()>>,
}

impl MockLocalWatcher {
    fn start(local_bus_addr: &str) -> Self {
        let state = Arc::new(Mutex::new(MockLocalWatcherState { items: Vec::new() }));
        let monitor_conn = Builder::address(local_bus_addr).unwrap().build().unwrap();
        let rule = MatchRule::builder()
            .msg_type(MessageType::Signal)
            .sender("org.freedesktop.DBus")
            .unwrap()
            .interface("org.freedesktop.DBus")
            .unwrap()
            .member("NameOwnerChanged")
            .unwrap()
            .build();
        let iter = MessageIterator::for_match_rule(rule, &monitor_conn, Some(32)).unwrap();
        let state_clone = Arc::clone(&state);
        let monitor_thread = thread::spawn(move || {
            for msg_res in iter {
                let Ok(msg) = msg_res else { break };
                let Ok((name, _old, new_owner)) =
                    msg.body().deserialize::<(String, String, String)>()
                else {
                    continue;
                };
                if new_owner.is_empty() {
                    state_clone
                        .lock()
                        .unwrap()
                        .items
                        .retain(|(bus, _)| bus != &name);
                }
            }
        });
        let conn = Builder::address(local_bus_addr)
            .unwrap()
            .serve_at(
                WATCHER_OBJECT_PATH,
                MockLocalWatcherIface {
                    state: Arc::clone(&state),
                },
            )
            .unwrap()
            .name(WATCHER_BUS_NAME)
            .unwrap()
            .build()
            .unwrap();
        Self {
            conn: Some(conn),
            monitor_conn: Some(monitor_conn),
            state,
            monitor_thread: Some(monitor_thread),
        }
    }

    fn wait_for_items(&self, expected: usize) -> Vec<(String, String)> {
        let deadline = Instant::now() + TEST_TIMEOUT;
        loop {
            let items = self.state.lock().unwrap().items.clone();
            if items.len() == expected {
                return items;
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting for {expected} local tray items (have {:?})",
                items,
            );
            thread::sleep(Duration::from_millis(10));
        }
    }

    fn stop(&mut self) {
        if let Some(conn) = self.conn.take() {
            let _ = conn.close();
        }
        if let Some(mconn) = self.monitor_conn.take() {
            let _ = mconn.close();
        }
        if let Some(handle) = self.monitor_thread.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for MockLocalWatcher {
    fn drop(&mut self) {
        self.stop();
    }
}

fn read_dbus_prop<T>(conn: &Connection, dest: &str, path: &str, iface: &str, prop: &str) -> T
where
    T: TryFrom<OwnedValue>,
    T::Error: std::fmt::Debug,
{
    let reply = conn
        .call_method(
            Some(dest),
            path,
            Some("org.freedesktop.DBus.Properties"),
            "Get",
            &(iface, prop),
        )
        .unwrap();
    let val: OwnedValue = reply.body().deserialize().unwrap();
    T::try_from(val).unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_bus_full_notification_lifecycle_images_replace_signals_and_close() {
        let tmp = TempDir::new("shellfwd_e2e_full");
        let remote_bus = PrivateDbusDaemon::start(tmp.path(), "remote");
        let local_bus = PrivateDbusDaemon::start(tmp.path(), "local");
        let sock_path = tmp.path().join("shellfwd.sock");

        let expected_caps = vec![
            "body".to_string(),
            "body-markup".to_string(),
            "actions".to_string(),
            "icon-static".to_string(),
            "persistence".to_string(),
        ];
        let local_daemon = MockLocalDaemon::start(&local_bus.address, expected_caps.clone());
        let _server = RunningServer::start(&sock_path, &remote_bus.address);
        let _client = RunningClient::start(
            &sock_path,
            &local_bus.address,
            ClientConfig {
                prefix: Some("[remote] ".to_string()),
                reconnect: true,
                ..ClientConfig::default()
            },
        );

        let remote_app = Builder::address(remote_bus.address.as_str())
            .unwrap()
            .build()
            .unwrap();
        let signals = RemoteSignalCollector::start(&remote_bus.address);

        // 1. GetServerInformation.
        assert_eq!(
            call_remote_get_server_info(&remote_app),
            (
                "shellfwdd".to_string(),
                "wprs".to_string(),
                env!("CARGO_PKG_VERSION").to_string(),
                "1.2".to_string(),
            ),
        );

        // 2. GetCapabilities updates once client sends CapabilitiesUpdate.
        let deadline = Instant::now() + TEST_TIMEOUT;
        loop {
            if call_remote_get_capabilities(&remote_app) == expected_caps {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting for CapabilitiesUpdate"
            );
            thread::sleep(Duration::from_millis(10));
        }

        // 3. Notify with RGBA image-data, urgency, safe app_icon, and actions.
        let rgba_pixels: Vec<u8> = (0u8..64u8).collect();
        let image_val = Value::Structure(Structure::from((
            4i32,
            4i32,
            16i32,
            true,
            8i32,
            4i32,
            rgba_pixels.clone(),
        )));
        let mut hints = HashMap::new();
        hints.insert("urgency", Value::U8(2));
        hints.insert("category", Value::from("im.received"));
        hints.insert("resident", Value::Bool(true));
        hints.insert("image-data", image_val);
        hints.insert("image-path", Value::from("file:///home/remote/secret.png"));

        let remote_id_1 = call_remote_notify(
            &remote_app,
            "ChatApp",
            0,
            "mail-unread",
            "New message",
            "Hello from remote host!",
            &["reply", "Reply", "dismiss", "Dismiss"],
            hints,
            5000,
        );
        assert_eq!(remote_id_1, 1);

        let recorded = wait_for_local_count(&local_daemon, 1);
        let first = &recorded[0];
        assert_eq!(first.local_id, 100);
        assert_eq!(first.replaces_id, 0);
        assert_eq!(first.app_name, "ChatApp");
        assert_eq!(first.app_icon, "mail-unread");
        assert_eq!(first.summary, "[remote] New message");
        assert_eq!(first.body, "Hello from remote host!");
        assert_eq!(first.actions, vec!["reply", "Reply", "dismiss", "Dismiss"]);
        assert_eq!(first.expire_timeout, 5000);
        assert_eq!(first.hints.urgency, Some(2));
        assert_eq!(first.hints.category.as_deref(), Some("im.received"));
        assert_eq!(first.hints.resident, Some(true));
        // Remote file:// image-path must have been stripped.
        assert_eq!(first.hints.image_path, None);
        let img = first
            .hints
            .image_data
            .as_ref()
            .expect("RGBA image preserved");
        assert_eq!(img.width, 4);
        assert_eq!(img.height, 4);
        assert_eq!(img.rowstride, 16);
        assert!(img.has_alpha);
        assert_eq!(img.bits_per_sample, 8);
        assert_eq!(img.channels, 4);
        assert_eq!(img.data, rgba_pixels);

        // 4. Replace notification by remote_id -> local daemon sees replaces_id == 100.
        let replaced_id = call_remote_notify(
            &remote_app,
            "ChatApp",
            remote_id_1,
            "/usr/share/icons/should-strip.png",
            "Edited message",
            "Updated body",
            &["reply", "Reply"],
            HashMap::new(),
            0,
        );
        assert_eq!(replaced_id, remote_id_1);
        let recorded = wait_for_local_count(&local_daemon, 2);
        assert_eq!(recorded[1].local_id, 100);
        assert_eq!(recorded[1].replaces_id, 100);
        assert_eq!(recorded[1].app_icon, "");
        assert_eq!(recorded[1].summary, "[remote] Edited message");

        // 5. Oversized image-data is dropped cleanly without failing Notify.
        let mut oversized_hints = HashMap::new();
        oversized_hints.insert(
            "image-data",
            Value::Structure(Structure::from((
                1024i32,
                1024i32,
                4096i32,
                true,
                8i32,
                4i32,
                vec![0xFFu8; 64],
            ))),
        );
        let remote_id_2 = call_remote_notify(
            &remote_app,
            "BigIconApp",
            0,
            "dialog-warning",
            "Still delivered",
            "Without bad image",
            &[],
            oversized_hints,
            -1,
        );
        assert_eq!(remote_id_2, 2);
        let recorded = wait_for_local_count(&local_daemon, 3);
        assert_eq!(recorded[2].local_id, 101);
        assert_eq!(recorded[2].summary, "[remote] Still delivered");
        assert_eq!(recorded[2].hints.image_data, None);

        // 6. Native local notification signal (unmapped id 999) is NOT forwarded,
        //    while mapped local_id 100 relays ActionInvoked + NotificationClosed to remote_id 1.
        local_daemon.emit_action_invoked(999, "unrelated");
        local_daemon.emit_action_invoked(100, "reply");
        assert_eq!(
            signals.wait_for_signal(TEST_TIMEOUT),
            RemoteSignal::ActionInvoked(remote_id_1, "reply".to_string()),
        );

        local_daemon.emit_notification_closed(100, CLOSE_REASON_DISMISSED);
        assert_eq!(
            signals.wait_for_signal(TEST_TIMEOUT),
            RemoteSignal::NotificationClosed(remote_id_1, CLOSE_REASON_DISMISSED),
        );

        // 7. CloseNotification on remote_id_2 forwards to local_id 101 and relays
        //    NotificationClosed(remote_id_2, 3) back to remote app.
        call_remote_close(&remote_app, remote_id_2);
        assert_eq!(
            signals.wait_for_signal(TEST_TIMEOUT),
            RemoteSignal::NotificationClosed(remote_id_2, CLOSE_REASON_CLOSED),
        );
        assert_eq!(local_daemon.state.lock().unwrap().closed_calls, vec![101]);
    }

    #[test]
    fn detached_notify_returns_immediately_and_emits_closed_reason_4() {
        let tmp = TempDir::new("shellfwd_e2e_detached");
        let remote_bus = PrivateDbusDaemon::start(tmp.path(), "remote");
        let sock_path = tmp.path().join("shellfwd.sock");

        // Start ONLY shellfwdd (no shellfwd client attached).
        let _server = RunningServer::start(&sock_path, &remote_bus.address);
        let remote_app = Builder::address(remote_bus.address.as_str())
            .unwrap()
            .build()
            .unwrap();
        let signals = RemoteSignalCollector::start(&remote_bus.address);

        let start = Instant::now();
        let remote_id = call_remote_notify(
            &remote_app,
            "DetachedApp",
            0,
            "dialog-information",
            "While detached",
            "Must not stall 25s",
            &[],
            HashMap::new(),
            -1,
        );
        let elapsed = start.elapsed();
        assert_ne!(remote_id, 0);
        assert!(
            elapsed < Duration::from_secs(2),
            "Detached Notify stalled for {elapsed:?}",
        );
        assert_eq!(
            signals.wait_for_signal(TEST_TIMEOUT),
            RemoteSignal::NotificationClosed(remote_id, CLOSE_REASON_UNDEFINED),
        );
    }

    #[test]
    fn client_displacement_and_automatic_reconnect_deliver_notifications() {
        let tmp = TempDir::new("shellfwd_e2e_disp_reconn");
        let remote_bus = PrivateDbusDaemon::start(tmp.path(), "remote");
        let local_bus = PrivateDbusDaemon::start(tmp.path(), "local");
        let sock_path = tmp.path().join("shellfwd.sock");

        let local_daemon = MockLocalDaemon::start(
            &local_bus.address,
            vec!["body".to_string(), "actions".to_string()],
        );
        let mut server = RunningServer::start(&sock_path, &remote_bus.address);
        let remote_app = Builder::address(remote_bus.address.as_str())
            .unwrap()
            .build()
            .unwrap();

        // First client with reconnect disabled so displacement leaves it exited cleanly.
        let mut client1 = RunningClient::start(
            &sock_path,
            &local_bus.address,
            ClientConfig {
                prefix: Some("[c1] ".to_string()),
                reconnect: false,
                ..ClientConfig::default()
            },
        );

        // Wait for client1 handshake by polling until Notify is delivered locally.
        let deadline = Instant::now() + TEST_TIMEOUT;
        loop {
            let _ = call_remote_notify(
                &remote_app,
                "App",
                0,
                "",
                "from-c1",
                "",
                &[],
                HashMap::new(),
                -1,
            );
            thread::sleep(Duration::from_millis(30));
            if local_daemon
                .state
                .lock()
                .unwrap()
                .notifications
                .iter()
                .any(|n| n.summary == "[c1] from-c1")
            {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting for client1 delivery"
            );
        }

        // Second client connects with auto-reconnect and displaces client1 cleanly.
        let _client2 = RunningClient::start(
            &sock_path,
            &local_bus.address,
            ClientConfig {
                prefix: Some("[c2] ".to_string()),
                reconnect: true,
                reconnect_initial_backoff: Duration::from_millis(50),
                reconnect_max_backoff: Duration::from_millis(200),
                ..ClientConfig::default()
            },
        );
        // Client 1 exits promptly once displaced (reconnect=false).
        client1.handle.take().unwrap().join().unwrap();

        let deadline = Instant::now() + TEST_TIMEOUT;
        loop {
            let _ = call_remote_notify(
                &remote_app,
                "App",
                0,
                "",
                "from-c2",
                "",
                &[],
                HashMap::new(),
                -1,
            );
            thread::sleep(Duration::from_millis(30));
            if local_daemon
                .state
                .lock()
                .unwrap()
                .notifications
                .iter()
                .any(|n| n.summary == "[c2] from-c2")
            {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting for client2 displacement"
            );
        }

        // Restart shellfwdd on the same socket path and verify client2 auto-reconnects.
        server.stop();
        let _ = fs::remove_file(&sock_path);
        let _restarted_server = RunningServer::start(&sock_path, &remote_bus.address);

        let deadline = Instant::now() + TEST_TIMEOUT;
        loop {
            let _ = call_remote_notify(
                &remote_app,
                "App",
                0,
                "",
                "after-reconnect",
                "",
                &[],
                HashMap::new(),
                -1,
            );
            thread::sleep(Duration::from_millis(50));
            if local_daemon
                .state
                .lock()
                .unwrap()
                .notifications
                .iter()
                .any(|n| n.summary == "[c2] after-reconnect")
            {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting for client2 delivery after server restart",
            );
        }
    }

    #[test]
    fn two_bus_tray_proxying_actions_live_updates_vanish_reconnect_and_watcher_restart() {
        let tmp = TempDir::new("shellfwd_e2e_tray");
        let remote_bus = PrivateDbusDaemon::start(tmp.path(), "remote");
        let local_bus = PrivateDbusDaemon::start(tmp.path(), "local");
        let sock_path = tmp.path().join("shellfwd.sock");

        let _local_notif = MockLocalDaemon::start(&local_bus.address, vec!["body".to_string()]);
        let mut local_watcher = MockLocalWatcher::start(&local_bus.address);
        let _server = RunningServer::start(&sock_path, &remote_bus.address);

        // 1. Register a remote tray app BEFORE any client attaches; verify
        //    shellfwdd watcher lists it and caches snapshot for attach replay.
        let mut remote_app = MockRemoteTrayApp::start(
            &remote_bus.address,
            "/org/ayatana/NotificationItem/remote_chat",
            "/MenuBar",
        );

        let remote_probe = Builder::address(remote_bus.address.as_str())
            .unwrap()
            .build()
            .unwrap();
        let deadline = Instant::now() + TEST_TIMEOUT;
        loop {
            let items: Vec<String> = read_dbus_prop(
                &remote_probe,
                WATCHER_BUS_NAME,
                WATCHER_OBJECT_PATH,
                WATCHER_INTERFACE,
                "RegisteredStatusNotifierItems",
            );
            if items.len() == 1 {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting for remote watcher registration",
            );
            thread::sleep(Duration::from_millis(10));
        }

        // Before any CAP_TRAY client connects, IsStatusNotifierHostRegistered is false.
        let host_before: bool = read_dbus_prop(
            &remote_probe,
            WATCHER_BUS_NAME,
            WATCHER_OBJECT_PATH,
            WATCHER_INTERFACE,
            "IsStatusNotifierHostRegistered",
        );
        assert!(!host_before);

        // 2. Attach shellfwd with --tray and --prefix -> local watcher receives
        //    replayed item with prefixed title/tooltip, preserved ARGB32
        //    IconPixmap, stripped unsafe IconName, and full DBusMenu layout.
        let mut client = RunningClient::start(
            &sock_path,
            &local_bus.address,
            ClientConfig {
                prefix: Some("[remote] ".to_string()),
                tray: true,
                reconnect: false,
                ..ClientConfig::default()
            },
        );

        let local_items = local_watcher.wait_for_items(1);
        let (local_dest, local_item_path) = local_items[0].clone();
        assert!(local_item_path.starts_with("/org/wprs/shellfwd/Item/"));

        let host_connected: bool = read_dbus_prop(
            &remote_probe,
            WATCHER_BUS_NAME,
            WATCHER_OBJECT_PATH,
            WATCHER_INTERFACE,
            "IsStatusNotifierHostRegistered",
        );
        assert!(host_connected);

        let local_panel = Builder::address(local_bus.address.as_str())
            .unwrap()
            .build()
            .unwrap();

        let title: String = read_dbus_prop(
            &local_panel,
            &local_dest,
            &local_item_path,
            SNI_INTERFACE,
            "Title",
        );
        assert_eq!(title, "[remote] RemoteChat");

        let icon_name: String = read_dbus_prop(
            &local_panel,
            &local_dest,
            &local_item_path,
            SNI_INTERFACE,
            "IconName",
        );
        assert_eq!(
            icon_name, "",
            "unsafe remote filesystem IconName must be stripped"
        );

        let pixmaps: Vec<DbusIconPixmap> = read_dbus_prop(
            &local_panel,
            &local_dest,
            &local_item_path,
            SNI_INTERFACE,
            "IconPixmap",
        );
        assert_eq!(pixmaps.len(), 1);
        assert_eq!(pixmaps[0].0, 2);
        assert_eq!(pixmaps[0].1, 2);
        assert_eq!(pixmaps[0].2, [0xFF, 0x11, 0x22, 0x33].repeat(4));

        let tooltip: DbusToolTip = read_dbus_prop(
            &local_panel,
            &local_dest,
            &local_item_path,
            SNI_INTERFACE,
            "ToolTip",
        );
        assert_eq!(tooltip.0, "", "unsafe remote tooltip icon path stripped");
        assert_eq!(tooltip.2, "[remote] RemoteChat");
        assert_eq!(tooltip.3, "Online (0 unread)");

        let menu_path: OwnedObjectPath = read_dbus_prop(
            &local_panel,
            &local_dest,
            &local_item_path,
            SNI_INTERFACE,
            "Menu",
        );
        assert!(menu_path.as_str().starts_with("/org/wprs/shellfwd/Menu/"));

        // Poll GetLayout until the initial TrayMenuUpdate (revision 1) is applied.
        let deadline = Instant::now() + TEST_TIMEOUT;
        loop {
            let reply = local_panel
                .call_method(
                    Some(local_dest.as_str()),
                    menu_path.as_str(),
                    Some(MENU_INTERFACE),
                    "GetLayout",
                    &(0i32, -1i32, Vec::<String>::new()),
                )
                .unwrap();
            let (rev, root_node): (u32, DbusMenuLayoutNode) = reply.body().deserialize().unwrap();
            if rev == 1 {
                let parsed = parse_dbus_menu_layout(1, rev, &root_node);
                assert_eq!(parsed.root.children.len(), 2);
                assert_eq!(parsed.root.children[0].label, "Open Chat");
                assert_eq!(parsed.root.children[0].icon_name, "");
                assert_eq!(
                    parsed.root.children[0].icon_data.as_deref(),
                    Some(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A][..]),
                );
                assert_eq!(parsed.root.children[1].label, "Quit");
                break;
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting for initial DBusMenu layout",
            );
            thread::sleep(Duration::from_millis(10));
        }

        // Verify GetProperty and GetGroupProperties on the proxied local DBusMenu.
        let prop_label: String = local_panel
            .call_method(
                Some(local_dest.as_str()),
                menu_path.as_str(),
                Some(MENU_INTERFACE),
                "GetProperty",
                &(10i32, "label"),
            )
            .unwrap()
            .body()
            .deserialize::<OwnedValue>()
            .unwrap()
            .try_into()
            .unwrap();
        assert_eq!(prop_label, "Open Chat");

        let group_props: Vec<(i32, HashMap<String, OwnedValue>)> = local_panel
            .call_method(
                Some(local_dest.as_str()),
                menu_path.as_str(),
                Some(MENU_INTERFACE),
                "GetGroupProperties",
                &(vec![10i32, 11i32], vec!["label".to_string()]),
            )
            .unwrap()
            .body()
            .deserialize()
            .unwrap();
        assert_eq!(group_props.len(), 2);

        // 3. Bidirectional actions: Activate, SecondaryActivate, ContextMenu,
        //    Scroll, DBusMenu Event("clicked"), and AboutToShow arrive on remote
        //    mock app (and AboutToShow refreshes the local DBusMenu layout!).
        local_panel
            .call_method(
                Some(local_dest.as_str()),
                local_item_path.as_str(),
                Some(SNI_INTERFACE),
                "Activate",
                &(100i32, 200i32),
            )
            .unwrap();
        local_panel
            .call_method(
                Some(local_dest.as_str()),
                local_item_path.as_str(),
                Some(SNI_INTERFACE),
                "SecondaryActivate",
                &(110i32, 210i32),
            )
            .unwrap();
        local_panel
            .call_method(
                Some(local_dest.as_str()),
                local_item_path.as_str(),
                Some(SNI_INTERFACE),
                "ContextMenu",
                &(120i32, 220i32),
            )
            .unwrap();
        local_panel
            .call_method(
                Some(local_dest.as_str()),
                local_item_path.as_str(),
                Some(SNI_INTERFACE),
                "Scroll",
                &(-120i32, "vertical"),
            )
            .unwrap();
        local_panel
            .call_method(
                Some(local_dest.as_str()),
                menu_path.as_str(),
                Some(MENU_INTERFACE),
                "Event",
                &(10i32, "clicked", Value::from(""), 77u32),
            )
            .unwrap();
        local_panel
            .call_method(
                Some(local_dest.as_str()),
                menu_path.as_str(),
                Some(MENU_INTERFACE),
                "AboutToShow",
                &(0i32,),
            )
            .unwrap();

        let deadline = Instant::now() + TEST_TIMEOUT;
        loop {
            let actions = remote_app.state.lock().unwrap().actions.clone();
            if actions.contains(&RecordedRemoteTrayAction::Activate(100, 200))
                && actions.contains(&RecordedRemoteTrayAction::SecondaryActivate(110, 210))
                && actions.contains(&RecordedRemoteTrayAction::ContextMenu(120, 220))
                && actions.contains(&RecordedRemoteTrayAction::Scroll(
                    -120,
                    "vertical".to_string(),
                ))
                && actions.contains(&RecordedRemoteTrayAction::MenuEvent(
                    10,
                    "clicked".to_string(),
                    77,
                ))
                && actions.contains(&RecordedRemoteTrayAction::AboutToShow(0))
            {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting for remote tray actions (got {actions:?})",
            );
            thread::sleep(Duration::from_millis(10));
        }

        // Verify AboutToShow refresh pushed revision 2 to the local menu.
        let deadline = Instant::now() + TEST_TIMEOUT;
        loop {
            let reply = local_panel
                .call_method(
                    Some(local_dest.as_str()),
                    menu_path.as_str(),
                    Some(MENU_INTERFACE),
                    "GetLayout",
                    &(0i32, -1i32, Vec::<String>::new()),
                )
                .unwrap();
            let (rev, root_node): (u32, DbusMenuLayoutNode) = reply.body().deserialize().unwrap();
            if rev >= 2 {
                let parsed = parse_dbus_menu_layout(1, rev, &root_node);
                assert!(parsed.root.find_node(99).is_some());
                break;
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting for AboutToShow refreshed layout",
            );
            thread::sleep(Duration::from_millis(10));
        }

        // 4. Live remote NewTitle + NewIcon + LayoutUpdated propagate locally.
        {
            let mut g = remote_app.state.lock().unwrap();
            g.title = "RemoteChat (3)".to_string();
            g.icon_pixmap = vec![(2, 2, [0xFF, 0xAA, 0xBB, 0xCC].repeat(4))];
            g.menu_revision += 1;
            g.menu_root.children[0].label = "Open 3 Unread".to_string();
        }
        remote_app.emit_new_title();
        remote_app.emit_new_icon();
        let expected_rev = remote_app.state.lock().unwrap().menu_revision;
        remote_app.emit_layout_updated(expected_rev);

        let deadline = Instant::now() + TEST_TIMEOUT;
        loop {
            let title: String = read_dbus_prop(
                &local_panel,
                &local_dest,
                &local_item_path,
                SNI_INTERFACE,
                "Title",
            );
            let pixmaps: Vec<DbusIconPixmap> = read_dbus_prop(
                &local_panel,
                &local_dest,
                &local_item_path,
                SNI_INTERFACE,
                "IconPixmap",
            );
            let reply = local_panel
                .call_method(
                    Some(local_dest.as_str()),
                    menu_path.as_str(),
                    Some(MENU_INTERFACE),
                    "GetLayout",
                    &(0i32, -1i32, Vec::<String>::new()),
                )
                .unwrap();
            let (rev, root_node): (u32, DbusMenuLayoutNode) = reply.body().deserialize().unwrap();
            let parsed = parse_dbus_menu_layout(1, rev, &root_node);
            if title == "[remote] RemoteChat (3)"
                && pixmaps[0].2 == [0xFF, 0xAA, 0xBB, 0xCC].repeat(4)
                && parsed.root.children[0].label == "Open 3 Unread"
            {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting for live tray title/icon/menu updates",
            );
            thread::sleep(Duration::from_millis(10));
        }

        // 5. Local StatusNotifierWatcher restart triggers automatic re-registration.
        local_watcher.stop();
        let restarted_watcher = MockLocalWatcher::start(&local_bus.address);
        let reregistered = restarted_watcher.wait_for_items(1);
        assert_eq!(reregistered[0].1, local_item_path);

        // 6. Client disconnect cleanly unexports/removes local proxied items,
        //    clears remote IsStatusNotifierHostRegistered, and reconnect replays
        //    the live remote item without restarting it.
        client.stop();
        let _ = restarted_watcher.wait_for_items(0);
        let deadline = Instant::now() + TEST_TIMEOUT;
        loop {
            let host_after: bool = read_dbus_prop(
                &remote_probe,
                WATCHER_BUS_NAME,
                WATCHER_OBJECT_PATH,
                WATCHER_INTERFACE,
                "IsStatusNotifierHostRegistered",
            );
            if !host_after {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting for IsStatusNotifierHostRegistered to become false",
            );
            thread::sleep(Duration::from_millis(10));
        }

        let _reconnected_client = RunningClient::start(
            &sock_path,
            &local_bus.address,
            ClientConfig {
                prefix: Some("[reconn] ".to_string()),
                tray: true,
                reconnect: false,
                ..ClientConfig::default()
            },
        );
        let replayed = restarted_watcher.wait_for_items(1);
        let replayed_title: String = read_dbus_prop(
            &local_panel,
            &replayed[0].0,
            &replayed[0].1,
            SNI_INTERFACE,
            "Title",
        );
        assert_eq!(replayed_title, "[reconn] RemoteChat (3)");

        // 7. Remote app exit (NameOwnerChanged) removes the local proxied item.
        remote_app.stop();
        let _ = restarted_watcher.wait_for_items(0);
    }

    #[test]
    fn tray_disabled_by_default_keeps_local_watcher_empty_while_notifications_work() {
        let tmp = TempDir::new("shellfwd_e2e_tray_off");
        let remote_bus = PrivateDbusDaemon::start(tmp.path(), "remote");
        let local_bus = PrivateDbusDaemon::start(tmp.path(), "local");
        let sock_path = tmp.path().join("shellfwd.sock");

        let local_daemon = MockLocalDaemon::start(&local_bus.address, vec!["body".to_string()]);
        let local_watcher = MockLocalWatcher::start(&local_bus.address);
        let _server = RunningServer::start(&sock_path, &remote_bus.address);
        let _remote_tray =
            MockRemoteTrayApp::start(&remote_bus.address, "/StatusNotifierItem", "/MenuBar");

        // Default ClientConfig has tray == false.
        let _client = RunningClient::start(&sock_path, &local_bus.address, ClientConfig::default());

        let remote_app = Builder::address(remote_bus.address.as_str())
            .unwrap()
            .build()
            .unwrap();
        let deadline = Instant::now() + TEST_TIMEOUT;
        loop {
            let _ = call_remote_notify(
                &remote_app,
                "App",
                0,
                "",
                "notif-only",
                "works without tray",
                &[],
                HashMap::new(),
                -1,
            );
            thread::sleep(Duration::from_millis(30));
            if local_daemon
                .state
                .lock()
                .unwrap()
                .notifications
                .iter()
                .any(|n| n.summary == "notif-only")
            {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting for notification while tray disabled",
            );
        }

        // Local StatusNotifierWatcher must have zero proxied items.
        assert!(local_watcher.state.lock().unwrap().items.is_empty());
    }

    #[test]
    fn shellfwdd_continues_notifications_when_another_watcher_owns_bus_name() {
        let tmp = TempDir::new("shellfwd_e2e_watcher_conflict");
        let remote_bus = PrivateDbusDaemon::start(tmp.path(), "remote");
        let local_bus = PrivateDbusDaemon::start(tmp.path(), "local");
        let sock_path = tmp.path().join("shellfwd.sock");

        // Pre-claim org.kde.StatusNotifierWatcher on the remote bus.
        let _existing_remote_watcher = MockLocalWatcher::start(&remote_bus.address);
        let local_daemon = MockLocalDaemon::start(&local_bus.address, vec!["body".to_string()]);
        let _server = RunningServer::start(&sock_path, &remote_bus.address);
        let _client = RunningClient::start(
            &sock_path,
            &local_bus.address,
            ClientConfig {
                tray: true,
                ..ClientConfig::default()
            },
        );

        let remote_app = Builder::address(remote_bus.address.as_str())
            .unwrap()
            .build()
            .unwrap();
        let deadline = Instant::now() + TEST_TIMEOUT;
        loop {
            let _ = call_remote_notify(
                &remote_app,
                "App",
                0,
                "",
                "still-works",
                "watcher conflict survived",
                &[],
                HashMap::new(),
                -1,
            );
            thread::sleep(Duration::from_millis(30));
            if local_daemon
                .state
                .lock()
                .unwrap()
                .notifications
                .iter()
                .any(|n| n.summary == "still-works")
            {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting for notification after watcher conflict",
            );
        }
    }

    struct MockPortalState {
        color_scheme: u32,
        contrast: u32,
    }

    struct MockPortalV2Iface {
        state: Arc<Mutex<MockPortalState>>,
    }

    #[interface(name = "org.freedesktop.portal.Settings")]
    impl MockPortalV2Iface {
        #[zbus(property, name = "version")]
        fn version(&self) -> u32 {
            SETTINGS_VERSION
        }

        fn read_one(&self, namespace: &str, key: &str) -> Result<OwnedValue, SettingsError> {
            let guard = self.state.lock().unwrap();
            if namespace == APPEARANCE_NAMESPACE {
                match key {
                    COLOR_SCHEME_KEY => return Ok(OwnedValue::from(guard.color_scheme)),
                    CONTRAST_KEY => return Ok(OwnedValue::from(guard.contrast)),
                    _ => {},
                }
            }
            Err(SettingsError::NotFound(format!(
                "Mock portal missing {namespace}/{key}.",
            )))
        }

        fn read(&self, namespace: &str, key: &str) -> Result<OwnedValue, SettingsError> {
            let guard = self.state.lock().unwrap();
            if namespace == APPEARANCE_NAMESPACE {
                match key {
                    COLOR_SCHEME_KEY => return Ok(double_boxed_u32(guard.color_scheme)),
                    CONTRAST_KEY => return Ok(double_boxed_u32(guard.contrast)),
                    _ => {},
                }
            }
            Err(SettingsError::NotFound(format!(
                "Mock portal missing {namespace}/{key}.",
            )))
        }

        #[zbus(signal)]
        async fn setting_changed(
            emitter: &SignalEmitter<'_>,
            namespace: &str,
            key: &str,
            value: Value<'_>,
        ) -> zbus::Result<()>;
    }

    struct MockLocalPortal {
        conn: Option<Connection>,
        state: Arc<Mutex<MockPortalState>>,
    }

    impl MockLocalPortal {
        fn start(bus_addr: &str, color_scheme: u32, contrast: u32) -> Self {
            let state = Arc::new(Mutex::new(MockPortalState {
                color_scheme,
                contrast,
            }));
            let conn = Builder::address(bus_addr)
                .expect("valid bus addr")
                .serve_at(
                    PORTAL_OBJECT_PATH,
                    MockPortalV2Iface {
                        state: Arc::clone(&state),
                    },
                )
                .expect("serve mock portal")
                .name(PORTAL_BUS_NAME)
                .expect("claim org.freedesktop.portal.Desktop")
                .build()
                .expect("connect mock portal");
            Self {
                conn: Some(conn),
                state,
            }
        }

        fn emit_setting_changed(&self, namespace: &str, key: &str, value: Value<'_>) {
            let conn = self.conn.as_ref().unwrap();
            let emitter = SignalEmitter::new(conn.inner(), PORTAL_OBJECT_PATH).unwrap();
            zbus::block_on(MockPortalV2Iface::setting_changed(
                &emitter, namespace, key, value,
            ))
            .unwrap();
        }

        fn stop(&mut self) {
            if let Some(conn) = self.conn.take() {
                let _ = conn.close();
            }
        }
    }

    impl Drop for MockLocalPortal {
        fn drop(&mut self) {
            self.stop();
        }
    }

    struct MockPortalV1Iface {
        state: Arc<Mutex<MockPortalState>>,
    }

    #[interface(name = "org.freedesktop.portal.Settings")]
    impl MockPortalV1Iface {
        #[zbus(property, name = "version")]
        fn version(&self) -> u32 {
            1
        }

        fn read(&self, namespace: &str, key: &str) -> Result<OwnedValue, SettingsError> {
            let guard = self.state.lock().unwrap();
            if namespace == APPEARANCE_NAMESPACE {
                match key {
                    COLOR_SCHEME_KEY => return Ok(double_boxed_u32(guard.color_scheme)),
                    CONTRAST_KEY => return Ok(double_boxed_u32(guard.contrast)),
                    _ => {},
                }
            }
            Err(SettingsError::NotFound(format!(
                "Mock v1 portal missing {namespace}/{key}.",
            )))
        }
    }

    struct MockLocalPortalV1 {
        conn: Option<Connection>,
    }

    impl MockLocalPortalV1 {
        fn start(bus_addr: &str, color_scheme: u32, contrast: u32) -> Self {
            let state = Arc::new(Mutex::new(MockPortalState {
                color_scheme,
                contrast,
            }));
            let conn = Builder::address(bus_addr)
                .expect("valid bus addr")
                .serve_at(PORTAL_OBJECT_PATH, MockPortalV1Iface { state })
                .expect("serve mock v1 portal")
                .name(PORTAL_BUS_NAME)
                .expect("claim org.freedesktop.portal.Desktop")
                .build()
                .expect("connect mock v1 portal");
            Self { conn: Some(conn) }
        }
    }

    impl Drop for MockLocalPortalV1 {
        fn drop(&mut self) {
            if let Some(conn) = self.conn.take() {
                let _ = conn.close();
            }
        }
    }

    struct RemoteThemeSignalCollector {
        conn: Option<Connection>,
        received: Arc<Mutex<VecDeque<(String, String, u32)>>>,
        thread: Option<JoinHandle<()>>,
    }

    impl RemoteThemeSignalCollector {
        fn start(remote_bus_addr: &str) -> Self {
            let conn = Builder::address(remote_bus_addr)
                .expect("valid remote bus addr")
                .build()
                .expect("connect remote theme signal collector");
            let rule = MatchRule::builder()
                .msg_type(MessageType::Signal)
                .interface(SETTINGS_INTERFACE)
                .unwrap()
                .member("SettingChanged")
                .unwrap()
                .path(PORTAL_OBJECT_PATH)
                .unwrap()
                .build();
            let iter = MessageIterator::for_match_rule(rule, &conn, Some(64)).unwrap();
            let received = Arc::new(Mutex::new(VecDeque::new()));
            let rec_clone = Arc::clone(&received);
            let thread = thread::spawn(move || {
                for msg_res in iter {
                    let Ok(msg) = msg_res else { break };
                    if let Ok((ns, key, val)) =
                        msg.body().deserialize::<(String, String, OwnedValue)>()
                    {
                        assert_eq!(
                            val.value_signature().to_string(),
                            "u",
                            "SettingChanged must emit a single-boxed u32 variant",
                        );
                        if let Some(n) = parse_portal_u32(&val) {
                            rec_clone.lock().unwrap().push_back((ns, key, n));
                        }
                    }
                }
            });
            Self {
                conn: Some(conn),
                received,
                thread: Some(thread),
            }
        }

        fn wait_for_signal(&self, timeout: Duration) -> (String, String, u32) {
            let deadline = Instant::now() + timeout;
            loop {
                if let Some(sig) = self.received.lock().unwrap().pop_front() {
                    return sig;
                }
                assert!(
                    Instant::now() < deadline,
                    "timed out waiting for remote SettingChanged signal",
                );
                thread::sleep(Duration::from_millis(5));
            }
        }
    }

    impl Drop for RemoteThemeSignalCollector {
        fn drop(&mut self) {
            if let Some(conn) = self.conn.take() {
                let _ = conn.close();
            }
            if let Some(handle) = self.thread.take() {
                let _ = handle.join();
            }
        }
    }

    fn call_remote_read_one(conn: &Connection, namespace: &str, key: &str) -> OwnedValue {
        conn.call_method(
            Some(PORTAL_BUS_NAME),
            PORTAL_OBJECT_PATH,
            Some(SETTINGS_INTERFACE),
            "ReadOne",
            &(namespace, key),
        )
        .expect("call ReadOne")
        .body()
        .deserialize()
        .expect("decode ReadOne reply")
    }

    fn call_remote_read(conn: &Connection, namespace: &str, key: &str) -> OwnedValue {
        conn.call_method(
            Some(PORTAL_BUS_NAME),
            PORTAL_OBJECT_PATH,
            Some(SETTINGS_INTERFACE),
            "Read",
            &(namespace, key),
        )
        .expect("call Read")
        .body()
        .deserialize()
        .expect("decode Read reply")
    }

    fn call_remote_read_all(
        conn: &Connection,
        namespaces: &[&str],
    ) -> HashMap<String, HashMap<String, OwnedValue>> {
        conn.call_method(
            Some(PORTAL_BUS_NAME),
            PORTAL_OBJECT_PATH,
            Some(SETTINGS_INTERFACE),
            "ReadAll",
            &(namespaces,),
        )
        .expect("call ReadAll")
        .body()
        .deserialize()
        .expect("decode ReadAll reply")
    }

    #[test]
    fn two_bus_theme_sync_queries_live_switch_dedup_disconnect_and_portal_restart() {
        let tmp = TempDir::new("shellfwd_e2e_theme");
        let remote_bus = PrivateDbusDaemon::start(tmp.path(), "remote");
        let local_bus = PrivateDbusDaemon::start(tmp.path(), "local");
        let sock_path = tmp.path().join("shellfwd.sock");

        let _local_notif = MockLocalDaemon::start(&local_bus.address, vec!["body".to_string()]);
        let mut local_portal = MockLocalPortal::start(&local_bus.address, 1, 1);
        let _server = RunningServer::start(&sock_path, &remote_bus.address);
        let signals = RemoteThemeSignalCollector::start(&remote_bus.address);
        let mut client = RunningClient::start(
            &sock_path,
            &local_bus.address,
            ClientConfig {
                reconnect: false,
                ..ClientConfig::default()
            },
        );

        let remote_app = Builder::address(remote_bus.address.as_str())
            .unwrap()
            .build()
            .unwrap();

        // Verify lowercase `version` property == 2 per freedesktop portal spec.
        let version: u32 = read_dbus_prop(
            &remote_app,
            PORTAL_BUS_NAME,
            PORTAL_OBJECT_PATH,
            SETTINGS_INTERFACE,
            "version",
        );
        assert_eq!(version, SETTINGS_VERSION);

        // 1. Initial sync propagates PreferDark (1) + High (1) via SettingChanged.
        let mut initial_signals = vec![
            signals.wait_for_signal(TEST_TIMEOUT),
            signals.wait_for_signal(TEST_TIMEOUT),
        ];
        initial_signals.sort();
        assert_eq!(
            initial_signals,
            vec![
                (
                    APPEARANCE_NAMESPACE.to_string(),
                    COLOR_SCHEME_KEY.to_string(),
                    1,
                ),
                (
                    APPEARANCE_NAMESPACE.to_string(),
                    CONTRAST_KEY.to_string(),
                    1,
                ),
            ],
        );

        // ReadOne returns single-boxed u32 variants.
        let cs_one = call_remote_read_one(&remote_app, APPEARANCE_NAMESPACE, COLOR_SCHEME_KEY);
        assert_eq!(cs_one.value_signature().to_string(), "u");
        assert_eq!(u32::try_from(&cs_one).unwrap(), 1);
        let ct_one = call_remote_read_one(&remote_app, APPEARANCE_NAMESPACE, CONTRAST_KEY);
        assert_eq!(ct_one.value_signature().to_string(), "u");
        assert_eq!(u32::try_from(&ct_one).unwrap(), 1);

        // Read returns DOUBLE-boxed v(v(u)) variants per Settings v1 quirk!
        let cs_read = call_remote_read(&remote_app, APPEARANCE_NAMESPACE, COLOR_SCHEME_KEY);
        assert_eq!(
            cs_read.value_signature().to_string(),
            "v",
            "Read must return a double-boxed variant (outer v wrapping inner v)",
        );
        assert!(matches!(
            &*cs_read,
            Value::Value(inner) if matches!(inner.as_ref(), Value::U32(1))
        ));
        let ct_read = call_remote_read(&remote_app, APPEARANCE_NAMESPACE, CONTRAST_KEY);
        assert_eq!(ct_read.value_signature().to_string(), "v");
        assert!(matches!(
            &*ct_read,
            Value::Value(inner) if matches!(inner.as_ref(), Value::U32(1))
        ));

        // ReadAll handles empty, exact, glob, and non-matching namespace filters.
        for filter in [&[][..], &[APPEARANCE_NAMESPACE], &["org.freedesktop.*"]] {
            let map = call_remote_read_all(&remote_app, filter);
            let app = map
                .get(APPEARANCE_NAMESPACE)
                .unwrap_or_else(|| panic!("expected appearance for filter {filter:?}"));
            assert_eq!(
                u32::try_from(app.get(COLOR_SCHEME_KEY).unwrap()).unwrap(),
                1
            );
            assert_eq!(u32::try_from(app.get(CONTRAST_KEY).unwrap()).unwrap(), 1);
        }
        assert!(call_remote_read_all(&remote_app, &["org.other"]).is_empty());

        // Unknown keys / namespaces return org.freedesktop.portal.Error.NotFound.
        for method in ["ReadOne", "Read"] {
            let err = remote_app
                .call_method(
                    Some(PORTAL_BUS_NAME),
                    PORTAL_OBJECT_PATH,
                    Some(SETTINGS_INTERFACE),
                    method,
                    &(APPEARANCE_NAMESPACE, "nonexistent-key"),
                )
                .unwrap_err();
            match err {
                zbus::Error::MethodError(name, _, _) => {
                    assert_eq!(name.as_str(), PORTAL_ERROR_NOT_FOUND);
                },
                other => panic!("expected MethodError({PORTAL_ERROR_NOT_FOUND}), got {other:?}"),
            }
        }

        // 2. Live local theme switch (PreferDark/High -> PreferLight/Normal).
        {
            let mut g = local_portal.state.lock().unwrap();
            g.color_scheme = 2;
            g.contrast = 0;
        }
        local_portal.emit_setting_changed(APPEARANCE_NAMESPACE, COLOR_SCHEME_KEY, Value::U32(2));
        local_portal.emit_setting_changed(APPEARANCE_NAMESPACE, CONTRAST_KEY, Value::U32(0));

        let mut switch_signals = vec![
            signals.wait_for_signal(TEST_TIMEOUT),
            signals.wait_for_signal(TEST_TIMEOUT),
        ];
        switch_signals.sort();
        assert_eq!(
            switch_signals,
            vec![
                (
                    APPEARANCE_NAMESPACE.to_string(),
                    COLOR_SCHEME_KEY.to_string(),
                    2,
                ),
                (
                    APPEARANCE_NAMESPACE.to_string(),
                    CONTRAST_KEY.to_string(),
                    0,
                ),
            ],
        );
        assert_eq!(
            u32::try_from(&call_remote_read_one(
                &remote_app,
                APPEARANCE_NAMESPACE,
                COLOR_SCHEME_KEY,
            ))
            .unwrap(),
            2,
        );
        assert_eq!(
            u32::try_from(&call_remote_read_one(
                &remote_app,
                APPEARANCE_NAMESPACE,
                CONTRAST_KEY,
            ))
            .unwrap(),
            0,
        );
        assert_eq!(
            parse_portal_u32(&call_remote_read(
                &remote_app,
                APPEARANCE_NAMESPACE,
                COLOR_SCHEME_KEY,
            )),
            Some(2),
        );
        let all_after = call_remote_read_all(&remote_app, &[APPEARANCE_NAMESPACE]);
        assert_eq!(
            u32::try_from(
                all_after
                    .get(APPEARANCE_NAMESPACE)
                    .unwrap()
                    .get(COLOR_SCHEME_KEY)
                    .unwrap(),
            )
            .unwrap(),
            2,
        );

        // 3. Unchanged repeat does NOT emit a duplicate SettingChanged signal:
        //    send duplicate color-scheme=2, an unrelated namespace signal, and
        //    then a distinct contrast=1 fence; the VERY NEXT signal must be contrast=1.
        local_portal.emit_setting_changed(APPEARANCE_NAMESPACE, COLOR_SCHEME_KEY, Value::U32(2));
        local_portal.emit_setting_changed(
            "org.gnome.desktop.interface",
            "font-name",
            Value::from("Cantarell 11"),
        );
        local_portal.state.lock().unwrap().contrast = 1;
        local_portal.emit_setting_changed(APPEARANCE_NAMESPACE, CONTRAST_KEY, Value::U32(1));
        assert_eq!(
            signals.wait_for_signal(TEST_TIMEOUT),
            (
                APPEARANCE_NAMESPACE.to_string(),
                CONTRAST_KEY.to_string(),
                1,
            ),
        );

        // 4. Last synced theme (2, 1) is preserved across client disconnect.
        client.stop();
        assert_eq!(
            u32::try_from(&call_remote_read_one(
                &remote_app,
                APPEARANCE_NAMESPACE,
                COLOR_SCHEME_KEY,
            ))
            .unwrap(),
            2,
        );
        assert_eq!(
            u32::try_from(&call_remote_read_one(
                &remote_app,
                APPEARANCE_NAMESPACE,
                CONTRAST_KEY,
            ))
            .unwrap(),
            1,
        );

        // 5. Reconnect client and restart local portal with new values ->
        //    NameOwnerChanged triggers automatic re-query & sync.
        let _reconnected = RunningClient::start(
            &sock_path,
            &local_bus.address,
            ClientConfig {
                reconnect: false,
                ..ClientConfig::default()
            },
        );
        // Wait until the reconnected client is active (using a notification round-trip).
        let deadline = Instant::now() + TEST_TIMEOUT;
        while call_remote_get_capabilities(&remote_app) != vec!["body".to_string()] {
            assert!(
                Instant::now() < deadline,
                "reconnected client handshake timed out"
            );
            thread::sleep(Duration::from_millis(10));
        }

        local_portal.stop();
        let _restarted_portal = MockLocalPortal::start(&local_bus.address, 1, 0);
        let mut restart_signals = vec![
            signals.wait_for_signal(TEST_TIMEOUT),
            signals.wait_for_signal(TEST_TIMEOUT),
        ];
        restart_signals.sort();
        assert_eq!(
            restart_signals,
            vec![
                (
                    APPEARANCE_NAMESPACE.to_string(),
                    COLOR_SCHEME_KEY.to_string(),
                    1,
                ),
                (
                    APPEARANCE_NAMESPACE.to_string(),
                    CONTRAST_KEY.to_string(),
                    0,
                ),
            ],
        );
    }

    #[test]
    fn two_bus_theme_missing_local_portal_and_v1_read_fallback_work_gracefully() {
        let tmp = TempDir::new("shellfwd_e2e_theme_v1");
        let remote_bus = PrivateDbusDaemon::start(tmp.path(), "remote");
        let local_bus = PrivateDbusDaemon::start(tmp.path(), "local");
        let sock_path = tmp.path().join("shellfwd.sock");

        let local_daemon = MockLocalDaemon::start(&local_bus.address, vec!["body".to_string()]);
        let _server = RunningServer::start(&sock_path, &remote_bus.address);
        // Start client with NO local portal running yet.
        let _client = RunningClient::start(&sock_path, &local_bus.address, ClientConfig::default());

        let remote_app = Builder::address(remote_bus.address.as_str())
            .unwrap()
            .build()
            .unwrap();

        // Notifications work fine despite missing local portal.
        let deadline = Instant::now() + TEST_TIMEOUT;
        loop {
            let _ = call_remote_notify(
                &remote_app,
                "App",
                0,
                "",
                "no-portal-ok",
                "still works",
                &[],
                HashMap::new(),
                -1,
            );
            thread::sleep(Duration::from_millis(30));
            if local_daemon
                .state
                .lock()
                .unwrap()
                .notifications
                .iter()
                .any(|n| n.summary == "no-portal-ok")
            {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting for notification with missing local portal",
            );
        }

        // Now start a v1-only local portal (no ReadOne, only double-boxed Read).
        // NameOwnerChanged triggers fallback query and updates remote portal to (1, 1).
        let _v1_portal = MockLocalPortalV1::start(&local_bus.address, 1, 1);
        let deadline = Instant::now() + TEST_TIMEOUT;
        loop {
            let cs = u32::try_from(&call_remote_read_one(
                &remote_app,
                APPEARANCE_NAMESPACE,
                COLOR_SCHEME_KEY,
            ))
            .unwrap();
            let ct = u32::try_from(&call_remote_read_one(
                &remote_app,
                APPEARANCE_NAMESPACE,
                CONTRAST_KEY,
            ))
            .unwrap();
            if cs == 1 && ct == 1 {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting for late v1 portal Read fallback sync (got cs={cs}, ct={ct})",
            );
            thread::sleep(Duration::from_millis(10));
        }
    }

    #[test]
    fn theme_disabled_flag_leaves_cap_theme_unnegotiated() {
        let tmp = TempDir::new("shellfwd_e2e_theme_off");
        let remote_bus = PrivateDbusDaemon::start(tmp.path(), "remote");
        let local_bus = PrivateDbusDaemon::start(tmp.path(), "local");
        let sock_path = tmp.path().join("shellfwd.sock");

        let local_daemon = MockLocalDaemon::start(&local_bus.address, vec!["body".to_string()]);
        let _local_portal = MockLocalPortal::start(&local_bus.address, 1, 1);
        let _server = RunningServer::start(&sock_path, &remote_bus.address);

        // Verify capability negotiation directly on the wire when client omits CAP_THEME.
        {
            let mut raw = UnixStream::connect(&sock_path).unwrap();
            raw.set_read_timeout(Some(TEST_TIMEOUT)).unwrap();
            write_header(&mut raw).unwrap();
            write_frame(
                &mut raw,
                &Frame::ClientHello {
                    capabilities: CAP_NOTIFICATIONS,
                },
            )
            .unwrap();
            read_header(&mut raw).unwrap();
            let Frame::ServerHello { capabilities } = read_frame(&mut raw).unwrap() else {
                panic!("expected ServerHello");
            };
            assert_eq!(capabilities & CAP_THEME, 0);
        }

        // Start shellfwd with theme=false and verify notifications work while
        // remote appearance stays at default (0, 0).
        let _client = RunningClient::start(
            &sock_path,
            &local_bus.address,
            ClientConfig {
                theme: false,
                ..ClientConfig::default()
            },
        );
        let remote_app = Builder::address(remote_bus.address.as_str())
            .unwrap()
            .build()
            .unwrap();
        let deadline = Instant::now() + TEST_TIMEOUT;
        loop {
            let _ = call_remote_notify(
                &remote_app,
                "App",
                0,
                "",
                "theme-off-ok",
                "works without theme",
                &[],
                HashMap::new(),
                -1,
            );
            thread::sleep(Duration::from_millis(30));
            if local_daemon
                .state
                .lock()
                .unwrap()
                .notifications
                .iter()
                .any(|n| n.summary == "theme-off-ok")
            {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting for notification while theme disabled",
            );
        }

        assert_eq!(
            u32::try_from(&call_remote_read_one(
                &remote_app,
                APPEARANCE_NAMESPACE,
                COLOR_SCHEME_KEY,
            ))
            .unwrap(),
            0,
        );
        assert_eq!(
            u32::try_from(&call_remote_read_one(
                &remote_app,
                APPEARANCE_NAMESPACE,
                CONTRAST_KEY,
            ))
            .unwrap(),
            0,
        );
    }

    #[test]
    fn shellfwdd_degrades_cleanly_when_existing_portal_owns_bus_name() {
        let tmp = TempDir::new("shellfwd_e2e_portal_conflict");
        let remote_bus = PrivateDbusDaemon::start(tmp.path(), "remote");
        let local_bus = PrivateDbusDaemon::start(tmp.path(), "local");
        let sock_path = tmp.path().join("shellfwd.sock");

        // Pre-claim org.freedesktop.portal.Desktop on the remote bus (simulating
        // an existing remote xdg-desktop-portal with PreferLight=2, Normal=0).
        let _existing_remote_portal = MockLocalPortal::start(&remote_bus.address, 2, 0);
        let local_daemon = MockLocalDaemon::start(&local_bus.address, vec!["body".to_string()]);
        let _local_portal = MockLocalPortal::start(&local_bus.address, 1, 1);
        let local_watcher = MockLocalWatcher::start(&local_bus.address);
        let _server = RunningServer::start(&sock_path, &remote_bus.address);

        // Verify shellfwdd does NOT advertise CAP_THEME when portal name is taken.
        {
            let mut raw = UnixStream::connect(&sock_path).unwrap();
            raw.set_read_timeout(Some(TEST_TIMEOUT)).unwrap();
            write_header(&mut raw).unwrap();
            write_frame(
                &mut raw,
                &Frame::ClientHello {
                    capabilities: CAP_NOTIFICATIONS | CAP_TRAY | CAP_THEME,
                },
            )
            .unwrap();
            read_header(&mut raw).unwrap();
            let Frame::ServerHello { capabilities } = read_frame(&mut raw).unwrap() else {
                panic!("expected ServerHello");
            };
            assert_eq!(capabilities & CAP_NOTIFICATIONS, CAP_NOTIFICATIONS);
            assert_eq!(capabilities & CAP_TRAY, CAP_TRAY);
            assert_eq!(capabilities & CAP_THEME, 0);
        }

        // Both notifications AND tray proxying continue working cleanly!
        let _remote_tray =
            MockRemoteTrayApp::start(&remote_bus.address, "/StatusNotifierItem", "/MenuBar");
        let _client = RunningClient::start(
            &sock_path,
            &local_bus.address,
            ClientConfig {
                tray: true,
                theme: true,
                ..ClientConfig::default()
            },
        );

        let _ = local_watcher.wait_for_items(1);

        let remote_app = Builder::address(remote_bus.address.as_str())
            .unwrap()
            .build()
            .unwrap();
        let deadline = Instant::now() + TEST_TIMEOUT;
        loop {
            let _ = call_remote_notify(
                &remote_app,
                "App",
                0,
                "",
                "portal-conflict-ok",
                "notifications and tray survived",
                &[],
                HashMap::new(),
                -1,
            );
            thread::sleep(Duration::from_millis(30));
            if local_daemon
                .state
                .lock()
                .unwrap()
                .notifications
                .iter()
                .any(|n| n.summary == "portal-conflict-ok")
            {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting for notification after portal conflict",
            );
        }

        // Existing remote portal remains the untouched owner serving (2, 0).
        assert_eq!(
            u32::try_from(&call_remote_read_one(
                &remote_app,
                APPEARANCE_NAMESPACE,
                COLOR_SCHEME_KEY,
            ))
            .unwrap(),
            2,
        );
    }
}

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
use shellfwd::dbus::LOGIND_OBJECT_PATH;
use shellfwd::dbus::NOTIFICATIONS_BUS_NAME;
use shellfwd::dbus::NOTIFICATIONS_INTERFACE;
use shellfwd::dbus::NOTIFICATIONS_OBJECT_PATH;
use shellfwd::dbus::SleepResumeMonitor;
use shellfwd::dbus::ZbusLocalNotifications;
use shellfwd::dbus::ZbusRemoteNotifications;
use shellfwd::dbus::ZbusSleepMonitor;
use shellfwd::dbus::hints_from_dbus;
use shellfwd::fontconfig::FontconfigOverlayWriter;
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
use shellfwd::theme::ACCENT_COLOR_KEY;
use shellfwd::theme::APPEARANCE_NAMESPACE;
use shellfwd::theme::BUTTON_LAYOUT_KEY;
use shellfwd::theme::COLOR_SCHEME_KEY;
use shellfwd::theme::CONTRAST_KEY;
use shellfwd::theme::CURSOR_SIZE_KEY;
use shellfwd::theme::CURSOR_THEME_KEY;
use shellfwd::theme::ENABLE_ANIMATIONS_KEY;
use shellfwd::theme::FONT_ANTIALIASING_KEY;
use shellfwd::theme::FONT_HINTING_KEY;
use shellfwd::theme::FONT_NAME_KEY;
use shellfwd::theme::FONT_RGBA_ORDER_KEY;
use shellfwd::theme::GNOME_INTERFACE_NAMESPACE;
use shellfwd::theme::GNOME_WM_NAMESPACE;
use shellfwd::theme::LCDFILTER_KEY;
use shellfwd::theme::OVERLAY_SCROLLING_KEY;
use shellfwd::theme::PORTAL_BUS_NAME;
use shellfwd::theme::PORTAL_OBJECT_PATH;
use shellfwd::theme::REDUCED_MOTION_KEY;
use shellfwd::theme::SETTINGS_INTERFACE;
use shellfwd::theme::SETTINGS_VERSION;
use shellfwd::theme::TEXT_SCALING_FACTOR_KEY;
use shellfwd::theme::UNSET_ACCENT_COLOR;
use shellfwd::theme_dbus::CompositeRemoteTheme;
use shellfwd::theme_dbus::PORTAL_ERROR_NOT_FOUND;
use shellfwd::theme_dbus::SettingsError;
use shellfwd::theme_dbus::ZbusLocalTheme;
use shellfwd::theme_dbus::ZbusRemoteTheme;
use shellfwd::theme_dbus::double_boxed_u32;
use shellfwd::theme_dbus::parse_portal_rgb;
use shellfwd::theme_dbus::parse_portal_str;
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
        Self::start_with_servicedir(temp_dir, label, None)
    }

    fn start_with_servicedir(temp_dir: &Path, label: &str, servicedir: Option<&Path>) -> Self {
        let bus_sock = temp_dir.join(format!("{label}-bus.sock"));
        let addr_arg = format!("unix:path={}", bus_sock.display());
        let config_path = temp_dir.join(format!("{label}-bus.conf"));
        let servicedir_xml = match servicedir {
            Some(dir) => format!("  <servicedir>{}</servicedir>\n", dir.display()),
            None => String::new(),
        };
        let config_xml = format!(
            "<!DOCTYPE busconfig PUBLIC \"-//freedesktop//DTD D-Bus Bus Configuration 1.0//EN\"\n \
             \"http://www.freedesktop.org/standards/dbus/1.0/busconfig.dtd\">\n\
             <busconfig>\n\
               <type>session</type>\n\
               <listen>{addr_arg}</listen>\n\
             {servicedir_xml}\
               <policy context=\"default\">\n\
                 <allow send_destination=\"*\" eavesdrop=\"true\"/>\n\
                 <allow eavesdrop=\"true\"/>\n\
                 <allow own=\"*\"/>\n\
               </policy>\n\
             </busconfig>\n",
        );
        fs::write(&config_path, config_xml).expect("write private dbus-daemon config");
        let mut child = Command::new("dbus-daemon")
            .args([
                "--config-file",
                config_path.to_str().expect("valid utf8 config path"),
                "--nofork",
                "--nopidfile",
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

    fn emit_activation_token(&self, local_id: u32, token: &str) {
        let conn = self.conn.as_ref().unwrap();
        let emitter = SignalEmitter::new(conn.inner(), NOTIFICATIONS_OBJECT_PATH).unwrap();
        zbus::block_on(MockLocalDaemonIface::activation_token(
            &emitter, local_id, token,
        ))
        .unwrap();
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
    ActivationToken(u32, String),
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
                    "ActivationToken" => {
                        if let Ok((id, token)) = msg.body().deserialize::<(u32, String)>() {
                            rec_clone
                                .lock()
                                .unwrap()
                                .push_back(RemoteSignal::ActivationToken(id, token));
                        }
                    },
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
        Self::start_with_options(sock_path, remote_bus_addr, true, true, None)
    }

    fn start_with_options(
        sock_path: &Path,
        remote_bus_addr: &str,
        enable_tray: bool,
        enable_theme: bool,
        fontconfig_overlay: Option<PathBuf>,
    ) -> Self {
        let listener = UnixListener::bind(sock_path).expect("bind shellfwdd test socket");
        let mut bus = ZbusRemoteNotifications::connect(Some(remote_bus_addr))
            .expect("connect ZbusRemoteNotifications");
        let mut tray = if enable_tray {
            ZbusRemoteTray::try_connect(Some(remote_bus_addr))
        } else {
            None
        };
        let portal_theme = if enable_theme {
            ZbusRemoteTheme::try_connect(Some(remote_bus_addr))
        } else {
            None
        };
        let fc_writer = fontconfig_overlay
            .map(|p| FontconfigOverlayWriter::new(p).expect("create FontconfigOverlayWriter"));
        let mut theme = CompositeRemoteTheme::new(portal_theme, fc_writer);
        let mut config = ServerConfig::default();
        if tray.is_some() {
            config.supported_capabilities |= CAP_TRAY;
        }
        if theme.is_active() {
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
    ProvideXdgActivationToken(String),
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
    icon_theme_path: String,
    icon_name: String,
    icon_pixmap: Vec<DbusIconPixmap>,
    tooltip_title: String,
    tooltip_desc: String,
    menu_revision: u32,
    menu_root: TrayMenuItem,
    actions: Vec<RecordedRemoteTrayAction>,
    seen_destinations: Vec<String>,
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
    fn icon_theme_path(&self) -> String {
        self.state.lock().unwrap().icon_theme_path.clone()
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

    fn provide_xdg_activation_token(&self, #[zbus(header)] header: Header<'_>, token: &str) {
        let mut g = self.state.lock().unwrap();
        if let Some(dest) = header.destination() {
            g.seen_destinations.push(dest.as_str().to_string());
        }
        g.actions
            .push(RecordedRemoteTrayAction::ProvideXdgActivationToken(
                token.to_string(),
            ));
    }

    fn activate(&self, #[zbus(header)] header: Header<'_>, x: i32, y: i32) {
        let mut g = self.state.lock().unwrap();
        if let Some(dest) = header.destination() {
            g.seen_destinations.push(dest.as_str().to_string());
        }
        g.actions.push(RecordedRemoteTrayAction::Activate(x, y));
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

    #[zbus(signal)]
    async fn new_icon_theme_path(
        emitter: &SignalEmitter<'_>,
        icon_theme_path: &str,
    ) -> zbus::Result<()>;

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
        #[zbus(header)] header: Header<'_>,
        parent_id: i32,
        recursion_depth: i32,
        property_names: Vec<String>,
    ) -> fdo::Result<(u32, DbusMenuLayoutNode)> {
        let mut g = self.state.lock().unwrap();
        if let Some(dest) = header.destination() {
            g.seen_destinations.push(dest.as_str().to_string());
        }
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

    fn about_to_show(&self, #[zbus(header)] header: Header<'_>, id: i32) -> bool {
        let mut g = self.state.lock().unwrap();
        if let Some(dest) = header.destination() {
            g.seen_destinations.push(dest.as_str().to_string());
        }
        g.actions.push(RecordedRemoteTrayAction::AboutToShow(id));
        g.menu_revision += 1;
        let rev = g.menu_revision;
        g.menu_root.children.push(TrayMenuItem {
            id: 90 + (rev as i32),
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
        Self::start_custom(
            remote_bus_addr,
            None,
            item_path,
            menu_path,
            String::new(),
            "/usr/share/icons/remote-secret.png".to_string(),
            vec![(2, 2, [0xFF, 0x11, 0x22, 0x33].repeat(4))],
        )
    }

    fn start_custom(
        remote_bus_addr: &str,
        well_known_name: Option<&str>,
        item_path: &str,
        menu_path: &str,
        icon_theme_path: String,
        icon_name: String,
        icon_pixmap: Vec<DbusIconPixmap>,
    ) -> Self {
        let png_stub = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
        let state = Arc::new(Mutex::new(MockRemoteTrayState {
            id: "remote-chat".to_string(),
            title: "RemoteChat".to_string(),
            status: "Active".to_string(),
            icon_theme_path,
            icon_name,
            icon_pixmap,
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
            seen_destinations: Vec::new(),
        }));
        let mut builder = Builder::address(remote_bus_addr)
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
            .unwrap();
        if let Some(name) = well_known_name {
            builder = builder.name(name).unwrap();
        }
        let conn = builder.build().unwrap();
        let service_arg = match well_known_name {
            Some(name) if item_path == "/StatusNotifierItem" => name.to_string(),
            Some(name) => format!("{name}{item_path}"),
            None => item_path.to_string(),
        };
        conn.call_method(
            Some(WATCHER_BUS_NAME),
            WATCHER_OBJECT_PATH,
            Some(WATCHER_INTERFACE),
            "RegisterStatusNotifierItem",
            &(service_arg.as_str(),),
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

    fn emit_new_icon_theme_path(&self, icon_theme_path: &str) {
        let emitter =
            SignalEmitter::new(self.conn.as_ref().unwrap().inner(), self.item_path.as_str())
                .unwrap();
        zbus::block_on(MockRemoteSniIface::new_icon_theme_path(
            &emitter,
            icon_theme_path,
        ))
        .unwrap();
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

fn write_solid_rgba_png(path: &Path, width: u32, height: u32, rgba: [u8; 4]) {
    let mut bytes = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut bytes, width, height);
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(png::BitDepth::Eight);
        let mut writer = enc.write_header().unwrap();
        writer
            .write_image_data(&rgba.repeat((width * height) as usize))
            .unwrap();
    }
    fs::write(path, bytes).unwrap();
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

        let local_advertised_caps = vec![
            "body".to_string(),
            "body-markup".to_string(),
            "body-hyperlinks".to_string(),
            "body-images".to_string(),
            "actions".to_string(),
            "icon-static".to_string(),
            "persistence".to_string(),
        ];
        // Dangerous markup/hyperlink/image capabilities must be stripped.
        let expected_caps = vec![
            "body".to_string(),
            "actions".to_string(),
            "icon-static".to_string(),
            "persistence".to_string(),
        ];
        let local_daemon = MockLocalDaemon::start(&local_bus.address, local_advertised_caps);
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
        hints.insert("desktop-entry", Value::from("../../etc/evil"));
        hints.insert("sound-name", Value::from("/tmp/evil.ogg"));
        hints.insert("image-data", image_val);
        hints.insert("image-path", Value::from("file:///home/remote/secret.png"));

        let remote_id_1 = call_remote_notify(
            &remote_app,
            "ChatApp",
            0,
            "mail-unread",
            "New message",
            "Hello <a href=\"file:///etc/passwd\">click</a> & <img src=\"/etc/hosts\"/>!",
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
        assert_eq!(
            first.body,
            "Hello &lt;a href=\"file:///etc/passwd\"&gt;click&lt;/a&gt; &amp; &lt;img src=\"/etc/hosts\"/&gt;!",
        );
        assert_eq!(first.actions, vec!["reply", "Reply", "dismiss", "Dismiss"]);
        assert_eq!(first.expire_timeout, 5000);
        assert_eq!(first.hints.urgency, Some(2));
        assert_eq!(first.hints.category.as_deref(), Some("im.received"));
        assert_eq!(first.hints.resident, Some(true));
        // Unsafe desktop-entry, sound-name, and file:// image-path must be stripped.
        assert_eq!(first.hints.desktop_entry, None);
        assert_eq!(first.hints.sound_name, None);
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
        //    while mapped local_id 100 relays ActivationToken strictly before
        //    ActionInvoked, followed by NotificationClosed to remote_id 1.
        local_daemon.emit_activation_token(999, "unrelated-tok");
        local_daemon.emit_action_invoked(999, "unrelated");
        local_daemon.emit_activation_token(100, "host-notif-tok-42");
        local_daemon.emit_action_invoked(100, "reply");
        assert_eq!(
            signals.wait_for_signal(TEST_TIMEOUT),
            RemoteSignal::ActivationToken(remote_id_1, "host-notif-tok-42".to_string()),
        );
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
    fn zbus_sleep_monitor_receives_prepare_for_sleep_resume_signal() {
        struct MockLogindManager;

        #[interface(name = "org.freedesktop.login1.Manager")]
        impl MockLogindManager {
            #[zbus(signal)]
            async fn prepare_for_sleep(
                emitter: &SignalEmitter<'_>,
                start: bool,
            ) -> zbus::Result<()>;
        }

        let tmp = TempDir::new("shellfwd_e2e_sleep");
        let sys_bus = PrivateDbusDaemon::start(tmp.path(), "sys");

        let logind_conn = Builder::address(sys_bus.address.as_str())
            .unwrap()
            .serve_at(LOGIND_OBJECT_PATH, MockLogindManager)
            .unwrap()
            .build()
            .unwrap();
        let mut monitor = ZbusSleepMonitor::connect_address(&sys_bus.address).unwrap();
        let emitter = SignalEmitter::new(logind_conn.inner(), LOGIND_OBJECT_PATH).unwrap();

        // PrepareForSleep(true) (entering sleep) must NOT trigger resume.
        zbus::block_on(MockLogindManager::prepare_for_sleep(&emitter, true)).unwrap();
        thread::sleep(Duration::from_millis(50));
        assert!(!monitor.take_resumed());

        // PrepareForSleep(false) (waking from sleep) triggers resume wakeup.
        zbus::block_on(MockLogindManager::prepare_for_sleep(&emitter, false)).unwrap();
        let deadline = Instant::now() + TEST_TIMEOUT;
        while !monitor.take_resumed() {
            assert!(
                Instant::now() < deadline,
                "timed out waiting for PrepareForSleep(false) resume signal",
            );
            thread::sleep(Duration::from_millis(10));
        }

        let _ = logind_conn.close();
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

        // 3. Bidirectional actions: ProvideXdgActivationToken strictly ahead of
        //    Activate, SecondaryActivate, ContextMenu, Scroll, DBusMenu Event,
        //    and synchronous AboutToShow returning `true` with updated layout!
        local_panel
            .call_method(
                Some(local_dest.as_str()),
                local_item_path.as_str(),
                Some(SNI_INTERFACE),
                "ProvideXdgActivationToken",
                &("host-tray-tok-1",),
            )
            .unwrap();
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
        let need_update: bool = local_panel
            .call_method(
                Some(local_dest.as_str()),
                menu_path.as_str(),
                Some(MENU_INTERFACE),
                "AboutToShow",
                &(0i32,),
            )
            .unwrap()
            .body()
            .deserialize()
            .unwrap();
        assert!(
            need_update,
            "AboutToShow must wait briefly and return true when remote menu updated",
        );

        let actions = remote_app.state.lock().unwrap().actions.clone();
        let tok_pos = actions
            .iter()
            .position(|a| {
                a == &RecordedRemoteTrayAction::ProvideXdgActivationToken(
                    "host-tray-tok-1".to_string(),
                )
            })
            .expect("ProvideXdgActivationToken arrived");
        let act_pos = actions
            .iter()
            .position(|a| a == &RecordedRemoteTrayAction::Activate(100, 200))
            .expect("Activate arrived");
        assert!(
            tok_pos < act_pos,
            "ProvideXdgActivationToken must arrive before Activate (actions: {actions:?})",
        );
        assert!(actions.contains(&RecordedRemoteTrayAction::SecondaryActivate(110, 210)));
        assert!(actions.contains(&RecordedRemoteTrayAction::ContextMenu(120, 220)));
        assert!(actions.contains(&RecordedRemoteTrayAction::Scroll(
            -120,
            "vertical".to_string(),
        )));
        assert!(actions.contains(&RecordedRemoteTrayAction::MenuEvent(
            10,
            "clicked".to_string(),
            77,
        )));
        assert!(actions.contains(&RecordedRemoteTrayAction::AboutToShow(0)));

        // Because AboutToShow waited for the update, GetLayout IMMEDIATELY sees rev 2.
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
        assert!(rev >= 2);
        let parsed = parse_dbus_menu_layout(1, rev, &root_node);
        assert!(parsed.root.find_node(92).is_some());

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
    fn two_bus_electron_sni_well_known_name_icon_theme_path_and_about_to_show_group() {
        let tmp = TempDir::new("shellfwd_e2e_electron_sni");
        let remote_bus = PrivateDbusDaemon::start(tmp.path(), "remote");
        let local_bus = PrivateDbusDaemon::start(tmp.path(), "local");
        let sock_path = tmp.path().join("shellfwd.sock");
        let theme_dir_v1 = tmp.path().join("icons_v1");
        let theme_dir_v2 = tmp.path().join("icons_v2");
        fs::create_dir_all(&theme_dir_v1).unwrap();
        fs::create_dir_all(&theme_dir_v2).unwrap();
        write_solid_rgba_png(
            &theme_dir_v1.join("badge.png"),
            2,
            2,
            [0x10, 0x20, 0x30, 0xFF],
        );
        write_solid_rgba_png(
            &theme_dir_v2.join("badge.png"),
            2,
            2,
            [0xAA, 0xBB, 0xCC, 0xEE],
        );

        let _local_notif = MockLocalDaemon::start(&local_bus.address, vec!["body".to_string()]);
        let local_watcher = MockLocalWatcher::start(&local_bus.address);
        let _server = RunningServer::start(&sock_path, &remote_bus.address);

        let well_known_name = "org.freedesktop.StatusNotifierItem-4330-1";
        let remote_app = MockRemoteTrayApp::start_custom(
            &remote_bus.address,
            Some(well_known_name),
            "/StatusNotifierItem",
            "/MenuBar",
            theme_dir_v1.to_str().unwrap().to_string(),
            "badge".to_string(),
            Vec::new(),
        );

        let _client = RunningClient::start(
            &sock_path,
            &local_bus.address,
            ClientConfig {
                tray: true,
                reconnect: false,
                ..ClientConfig::default()
            },
        );

        let local_items = local_watcher.wait_for_items(1);
        let (local_dest, local_item_path) = local_items[0].clone();
        let local_panel = Builder::address(local_bus.address.as_str())
            .unwrap()
            .build()
            .unwrap();

        // 1. Remote IconThemePath PNG was resolved into ARGB32 IconPixmap on
        //    the remote host without exposing the remote path locally.
        let pixmaps: Vec<DbusIconPixmap> = read_dbus_prop(
            &local_panel,
            &local_dest,
            &local_item_path,
            SNI_INTERFACE,
            "IconPixmap",
        );
        assert_eq!(pixmaps.len(), 1);
        assert_eq!(pixmaps[0].2, [0xFF, 0x10, 0x20, 0x30].repeat(4));

        // 2. Updating IconThemePath and emitting NewIconThemePath refreshes the
        //    local ARGB32 IconPixmap live.
        let v2_str = theme_dir_v2.to_str().unwrap().to_string();
        remote_app.state.lock().unwrap().icon_theme_path = v2_str.clone();
        remote_app.emit_new_icon_theme_path(&v2_str);
        let deadline = Instant::now() + TEST_TIMEOUT;
        loop {
            let updated: Vec<DbusIconPixmap> = read_dbus_prop(
                &local_panel,
                &local_dest,
                &local_item_path,
                SNI_INTERFACE,
                "IconPixmap",
            );
            if updated.len() == 1 && updated[0].2 == [0xEE, 0xAA, 0xBB, 0xCC].repeat(4) {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting for NewIconThemePath live icon refresh",
            );
            thread::sleep(Duration::from_millis(10));
        }

        // 3. AboutToShowGroup forwards all non-missing IDs and returns updated IDs.
        let menu_path: OwnedObjectPath = read_dbus_prop(
            &local_panel,
            &local_dest,
            &local_item_path,
            SNI_INTERFACE,
            "Menu",
        );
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
            let (rev, _): (u32, DbusMenuLayoutNode) = reply.body().deserialize().unwrap();
            if rev >= 1 {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting for menu rev 1"
            );
            thread::sleep(Duration::from_millis(10));
        }
        let (updated_ids, missing_ids): (Vec<i32>, Vec<i32>) = local_panel
            .call_method(
                Some(local_dest.as_str()),
                menu_path.as_str(),
                Some(MENU_INTERFACE),
                "AboutToShowGroup",
                &(vec![0i32, 10i32, 999i32],),
            )
            .unwrap()
            .body()
            .deserialize()
            .unwrap();
        assert_eq!(updated_ids, vec![0, 10]);
        assert_eq!(missing_ids, vec![999]);

        // 4. ProvideXdgActivationToken + Activate + GetLayout + AboutToShow ALL
        //    used the registered well-known bus name (Electron 43.3+ C8!).
        local_panel
            .call_method(
                Some(local_dest.as_str()),
                local_item_path.as_str(),
                Some(SNI_INTERFACE),
                "ProvideXdgActivationToken",
                &("electron-tok-9",),
            )
            .unwrap();
        local_panel
            .call_method(
                Some(local_dest.as_str()),
                local_item_path.as_str(),
                Some(SNI_INTERFACE),
                "Activate",
                &(5i32, 6i32),
            )
            .unwrap();
        let deadline = Instant::now() + TEST_TIMEOUT;
        loop {
            let actions = remote_app.state.lock().unwrap().actions.clone();
            if actions.contains(&RecordedRemoteTrayAction::Activate(5, 6)) {
                break;
            }
            assert!(Instant::now() < deadline, "timed out waiting for Activate");
            thread::sleep(Duration::from_millis(10));
        }
        let dests = remote_app.state.lock().unwrap().seen_destinations.clone();
        assert!(!dests.is_empty());
        assert!(
            dests.iter().all(|d| d == well_known_name),
            "All remote calls must target well-known name {well_known_name:?}, got {dests:?}",
        );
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

    #[derive(Clone, Default)]
    struct MockPortalState {
        color_scheme: u32,
        contrast: u32,
        accent_color: Option<[f64; 3]>,
        reduced_motion: u32,
        font_name: Option<String>,
        text_scaling_factor: Option<f64>,
        cursor_theme: Option<String>,
        cursor_size: Option<i32>,
        enable_animations: Option<bool>,
        overlay_scrolling: Option<bool>,
        font_hinting: Option<String>,
        font_antialiasing: Option<String>,
        font_rgba_order: Option<String>,
        lcdfilter: Option<String>,
        button_layout: Option<String>,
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

        fn read_all(
            &self,
            namespaces: Vec<String>,
        ) -> HashMap<String, HashMap<String, OwnedValue>> {
            let _ = namespaces;
            let g = self.state.lock().unwrap();
            let mut out = HashMap::new();
            let mut app = HashMap::new();
            app.insert(
                COLOR_SCHEME_KEY.to_string(),
                OwnedValue::from(g.color_scheme),
            );
            app.insert(CONTRAST_KEY.to_string(), OwnedValue::from(g.contrast));
            app.insert(
                REDUCED_MOTION_KEY.to_string(),
                OwnedValue::from(g.reduced_motion),
            );
            if let Some([r, gr, b]) = g.accent_color {
                app.insert(
                    ACCENT_COLOR_KEY.to_string(),
                    OwnedValue::try_from(Value::from((r, gr, b))).unwrap(),
                );
            }
            out.insert(APPEARANCE_NAMESPACE.to_string(), app);

            let mut iface = HashMap::new();
            // Include an un-allowlisted GNOME key to prove shellfwd drops it.
            iface.insert(
                "clock-format".to_string(),
                OwnedValue::try_from(Value::from("24h")).unwrap(),
            );
            if let Some(s) = &g.font_name {
                iface.insert(
                    FONT_NAME_KEY.to_string(),
                    OwnedValue::try_from(Value::from(s.clone())).unwrap(),
                );
            }
            if let Some(v) = g.text_scaling_factor {
                iface.insert(TEXT_SCALING_FACTOR_KEY.to_string(), OwnedValue::from(v));
            }
            if let Some(s) = &g.cursor_theme {
                iface.insert(
                    CURSOR_THEME_KEY.to_string(),
                    OwnedValue::try_from(Value::from(s.clone())).unwrap(),
                );
            }
            if let Some(v) = g.cursor_size {
                iface.insert(CURSOR_SIZE_KEY.to_string(), OwnedValue::from(v));
            }
            if let Some(v) = g.enable_animations {
                iface.insert(ENABLE_ANIMATIONS_KEY.to_string(), OwnedValue::from(v));
            }
            if let Some(v) = g.overlay_scrolling {
                iface.insert(OVERLAY_SCROLLING_KEY.to_string(), OwnedValue::from(v));
            }
            if let Some(s) = &g.font_hinting {
                iface.insert(
                    FONT_HINTING_KEY.to_string(),
                    OwnedValue::try_from(Value::from(s.clone())).unwrap(),
                );
            }
            if let Some(s) = &g.font_antialiasing {
                iface.insert(
                    FONT_ANTIALIASING_KEY.to_string(),
                    OwnedValue::try_from(Value::from(s.clone())).unwrap(),
                );
            }
            if let Some(s) = &g.font_rgba_order {
                iface.insert(
                    FONT_RGBA_ORDER_KEY.to_string(),
                    OwnedValue::try_from(Value::from(s.clone())).unwrap(),
                );
            }
            if let Some(s) = &g.lcdfilter {
                iface.insert(
                    LCDFILTER_KEY.to_string(),
                    OwnedValue::try_from(Value::from(s.clone())).unwrap(),
                );
            }
            out.insert(GNOME_INTERFACE_NAMESPACE.to_string(), iface);

            if let Some(layout) = &g.button_layout {
                let mut wm = HashMap::new();
                wm.insert(
                    BUTTON_LAYOUT_KEY.to_string(),
                    OwnedValue::try_from(Value::from(layout.clone())).unwrap(),
                );
                out.insert(GNOME_WM_NAMESPACE.to_string(), wm);
            }
            out
        }

        fn read_one(&self, namespace: &str, key: &str) -> Result<OwnedValue, SettingsError> {
            let all = self.read_all(Vec::new());
            all.get(namespace)
                .and_then(|m| m.get(key))
                .and_then(|v| v.try_clone().ok())
                .ok_or_else(|| SettingsError::NotFound(format!("Missing {namespace}/{key}.")))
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
            Self::start_with_state(
                bus_addr,
                MockPortalState {
                    color_scheme,
                    contrast,
                    ..MockPortalState::default()
                },
            )
        }

        fn start_with_state(bus_addr: &str, initial: MockPortalState) -> Self {
            let state = Arc::new(Mutex::new(initial));
            let iface = MockPortalV2Iface {
                state: Arc::clone(&state),
            };
            let conn = Builder::address(bus_addr)
                .expect("valid bus addr")
                .serve_at(PORTAL_OBJECT_PATH, iface)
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
                ..MockPortalState::default()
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
        received: Arc<Mutex<VecDeque<(String, String, String, OwnedValue)>>>,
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
            let iter = MessageIterator::for_match_rule(rule, &conn, Some(128)).unwrap();
            let received = Arc::new(Mutex::new(VecDeque::new()));
            let rec_clone = Arc::clone(&received);
            let thread = thread::spawn(move || {
                for msg_res in iter {
                    let Ok(msg) = msg_res else { break };
                    if let Ok((ns, key, val)) =
                        msg.body().deserialize::<(String, String, OwnedValue)>()
                    {
                        let sig = val.value_signature().to_string();
                        rec_clone.lock().unwrap().push_back((ns, key, sig, val));
                    }
                }
            });
            Self {
                conn: Some(conn),
                received,
                thread: Some(thread),
            }
        }

        fn wait_for_signal(&self, timeout: Duration) -> (String, String, String, OwnedValue) {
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
        let mut local_portal = MockLocalPortal::start_with_state(
            &local_bus.address,
            MockPortalState {
                color_scheme: 1,
                contrast: 1,
                accent_color: Some([0.2, 0.5, 0.9]),
                reduced_motion: 1,
                font_name: Some("Cantarell 11".to_string()),
                text_scaling_factor: Some(1.25),
                cursor_theme: Some("Adwaita".to_string()),
                cursor_size: Some(24),
                enable_animations: Some(false),
                overlay_scrolling: Some(true),
                font_hinting: Some("slight".to_string()),
                font_antialiasing: Some("rgba".to_string()),
                font_rgba_order: Some("rgb".to_string()),
                lcdfilter: Some("default".to_string()),
                button_layout: Some("appmenu:minimize,maximize,close".to_string()),
            },
        );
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

        // 1. Initial sync propagates all 15 allowlisted settings via SettingChanged
        //    (and NEVER propagates un-allowlisted `clock-format`).
        let mut initial_keys = Vec::new();
        for _ in 0..15 {
            let (ns, key, sig, val) = signals.wait_for_signal(TEST_TIMEOUT);
            if key == ACCENT_COLOR_KEY {
                assert_eq!(sig, "(ddd)");
                assert_eq!(parse_portal_rgb(&val), Some([0.2, 0.5, 0.9]));
            }
            initial_keys.push((ns, key, sig));
        }
        assert!(initial_keys.contains(&(
            APPEARANCE_NAMESPACE.to_string(),
            COLOR_SCHEME_KEY.to_string(),
            "u".to_string(),
        )));
        assert!(initial_keys.contains(&(
            APPEARANCE_NAMESPACE.to_string(),
            ACCENT_COLOR_KEY.to_string(),
            "(ddd)".to_string(),
        )));
        assert!(initial_keys.contains(&(
            GNOME_INTERFACE_NAMESPACE.to_string(),
            FONT_HINTING_KEY.to_string(),
            "s".to_string(),
        )));
        assert!(initial_keys.contains(&(
            GNOME_WM_NAMESPACE.to_string(),
            BUTTON_LAYOUT_KEY.to_string(),
            "s".to_string(),
        )));

        // ReadOne returns single-boxed variants with exact D-Bus signatures.
        let cs_one = call_remote_read_one(&remote_app, APPEARANCE_NAMESPACE, COLOR_SCHEME_KEY);
        assert_eq!(cs_one.value_signature().to_string(), "u");
        assert_eq!(u32::try_from(&cs_one).unwrap(), 1);

        let accent_one = call_remote_read_one(&remote_app, APPEARANCE_NAMESPACE, ACCENT_COLOR_KEY);
        assert_eq!(accent_one.value_signature().to_string(), "(ddd)");
        assert_eq!(parse_portal_rgb(&accent_one), Some([0.2, 0.5, 0.9]));

        let hint_one =
            call_remote_read_one(&remote_app, GNOME_INTERFACE_NAMESPACE, FONT_HINTING_KEY);
        assert_eq!(hint_one.value_signature().to_string(), "s");
        assert_eq!(parse_portal_str(&hint_one), Some("slight"));

        let layout_one = call_remote_read_one(&remote_app, GNOME_WM_NAMESPACE, BUTTON_LAYOUT_KEY);
        assert_eq!(
            parse_portal_str(&layout_one),
            Some("appmenu:minimize,maximize,close")
        );

        // Read returns DOUBLE-boxed v(v(...)) variants per Settings v1 quirk.
        let cs_read = call_remote_read(&remote_app, APPEARANCE_NAMESPACE, COLOR_SCHEME_KEY);
        assert_eq!(cs_read.value_signature().to_string(), "v");
        assert!(matches!(
            &*cs_read,
            Value::Value(inner) if matches!(inner.as_ref(), Value::U32(1))
        ));
        let accent_read = call_remote_read(&remote_app, APPEARANCE_NAMESPACE, ACCENT_COLOR_KEY);
        assert_eq!(accent_read.value_signature().to_string(), "v");
        assert_eq!(parse_portal_rgb(&accent_read), Some([0.2, 0.5, 0.9]));

        // ReadAll handles empty, exact, glob, and non-matching namespace filters
        // and omits un-allowlisted keys like `clock-format`.
        let all_map = call_remote_read_all(&remote_app, &[]);
        assert_eq!(all_map.len(), 3);
        assert!(!all_map[GNOME_INTERFACE_NAMESPACE].contains_key("clock-format"));
        assert_eq!(
            parse_portal_str(&all_map[GNOME_INTERFACE_NAMESPACE][FONT_NAME_KEY]),
            Some("Cantarell 11"),
        );
        assert_eq!(
            call_remote_read_all(&remote_app, &["org.gnome.desktop.*"]).len(),
            2,
        );
        assert!(call_remote_read_all(&remote_app, &["org.other"]).is_empty());

        // Unknown / un-allowlisted keys return org.freedesktop.portal.Error.NotFound.
        for method in ["ReadOne", "Read"] {
            let err = remote_app
                .call_method(
                    Some(PORTAL_BUS_NAME),
                    PORTAL_OBJECT_PATH,
                    Some(SETTINGS_INTERFACE),
                    method,
                    &(GNOME_INTERFACE_NAMESPACE, "clock-format"),
                )
                .unwrap_err();
            match err {
                zbus::Error::MethodError(name, _, _) => {
                    assert_eq!(name.as_str(), PORTAL_ERROR_NOT_FOUND);
                },
                other => panic!("expected MethodError({PORTAL_ERROR_NOT_FOUND}), got {other:?}"),
            }
        }

        // 2. Live local theme, accent-color clear, and font-hinting switch.
        {
            let mut g = local_portal.state.lock().unwrap();
            g.color_scheme = 2;
            g.accent_color = None;
            g.font_hinting = Some("full".to_string());
        }
        local_portal.emit_setting_changed(APPEARANCE_NAMESPACE, COLOR_SCHEME_KEY, Value::U32(2));
        local_portal.emit_setting_changed(
            APPEARANCE_NAMESPACE,
            ACCENT_COLOR_KEY,
            Value::from((-1.0f64, -1.0f64, -1.0f64)),
        );
        local_portal.emit_setting_changed(
            GNOME_INTERFACE_NAMESPACE,
            FONT_HINTING_KEY,
            Value::from("full"),
        );

        let mut switch_events = HashMap::new();
        for _ in 0..3 {
            let (ns, key, sig, val) = signals.wait_for_signal(TEST_TIMEOUT);
            switch_events.insert((ns, key), (sig, val));
        }
        assert_eq!(
            parse_portal_u32(
                &switch_events[&(
                    APPEARANCE_NAMESPACE.to_string(),
                    COLOR_SCHEME_KEY.to_string()
                )]
                    .1
            ),
            Some(2),
        );
        assert_eq!(
            parse_portal_rgb(
                &switch_events[&(
                    APPEARANCE_NAMESPACE.to_string(),
                    ACCENT_COLOR_KEY.to_string()
                )]
                    .1
            ),
            Some(UNSET_ACCENT_COLOR),
        );
        assert_eq!(
            parse_portal_str(
                &switch_events[&(
                    GNOME_INTERFACE_NAMESPACE.to_string(),
                    FONT_HINTING_KEY.to_string()
                )]
                    .1
            ),
            Some("full"),
        );

        // 3. Unchanged repeat and un-allowlisted noise do NOT emit SettingChanged:
        //    send duplicate color-scheme=2, un-allowlisted key, then contrast=0 fence.
        local_portal.emit_setting_changed(APPEARANCE_NAMESPACE, COLOR_SCHEME_KEY, Value::U32(2));
        local_portal.emit_setting_changed(
            GNOME_INTERFACE_NAMESPACE,
            "clock-format",
            Value::from("12h"),
        );
        local_portal.emit_setting_changed("org.other.ns", "ignored", Value::U32(9));
        local_portal.state.lock().unwrap().contrast = 0;
        local_portal.emit_setting_changed(APPEARANCE_NAMESPACE, CONTRAST_KEY, Value::U32(0));
        let (fence_ns, fence_key, fence_sig, fence_val) = signals.wait_for_signal(TEST_TIMEOUT);
        assert_eq!(fence_ns, APPEARANCE_NAMESPACE);
        assert_eq!(fence_key, CONTRAST_KEY);
        assert_eq!(fence_sig, "u");
        assert_eq!(parse_portal_u32(&fence_val), Some(0));

        // 4. Last synced state is preserved across client disconnect.
        client.stop();
        assert_eq!(
            parse_portal_u32(&call_remote_read_one(
                &remote_app,
                APPEARANCE_NAMESPACE,
                COLOR_SCHEME_KEY,
            )),
            Some(2),
        );
        assert_eq!(
            parse_portal_str(&call_remote_read_one(
                &remote_app,
                GNOME_INTERFACE_NAMESPACE,
                FONT_HINTING_KEY,
            )),
            Some("full"),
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
        let deadline = Instant::now() + TEST_TIMEOUT;
        while call_remote_get_capabilities(&remote_app) != vec!["body".to_string()] {
            assert!(
                Instant::now() < deadline,
                "reconnected client handshake timed out",
            );
            thread::sleep(Duration::from_millis(10));
        }

        local_portal.stop();
        let _restarted_portal = MockLocalPortal::start(&local_bus.address, 1, 1);
        let deadline = Instant::now() + TEST_TIMEOUT;
        loop {
            let cs = parse_portal_u32(&call_remote_read_one(
                &remote_app,
                APPEARANCE_NAMESPACE,
                COLOR_SCHEME_KEY,
            ));
            let ct = parse_portal_u32(&call_remote_read_one(
                &remote_app,
                APPEARANCE_NAMESPACE,
                CONTRAST_KEY,
            ));
            if cs == Some(1) && ct == Some(1) {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting for restarted portal sync (got cs={cs:?}, ct={ct:?})",
            );
            thread::sleep(Duration::from_millis(10));
        }
    }

    #[test]
    fn two_bus_theme_missing_local_portal_and_v1_read_fallback_work_gracefully() {
        let tmp = TempDir::new("shellfwd_e2e_theme_v1");
        let remote_bus = PrivateDbusDaemon::start(tmp.path(), "remote");
        let local_bus = PrivateDbusDaemon::start(tmp.path(), "local");
        let sock_path = tmp.path().join("shellfwd.sock");

        let local_daemon = MockLocalDaemon::start(&local_bus.address, vec!["body".to_string()]);
        let _server = RunningServer::start(&sock_path, &remote_bus.address);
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

        // Start a v1-only local portal (no ReadAll/ReadOne, only double-boxed Read).
        let _v1_portal = MockLocalPortalV1::start(&local_bus.address, 1, 1);
        let deadline = Instant::now() + TEST_TIMEOUT;
        loop {
            let cs = parse_portal_u32(&call_remote_read_one(
                &remote_app,
                APPEARANCE_NAMESPACE,
                COLOR_SCHEME_KEY,
            ));
            let ct = parse_portal_u32(&call_remote_read_one(
                &remote_app,
                APPEARANCE_NAMESPACE,
                CONTRAST_KEY,
            ));
            if cs == Some(1) && ct == Some(1) {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting for late v1 portal Read fallback sync (got cs={cs:?}, ct={ct:?})",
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
            parse_portal_u32(&call_remote_read_one(
                &remote_app,
                APPEARANCE_NAMESPACE,
                COLOR_SCHEME_KEY,
            )),
            Some(0),
        );
        assert_eq!(
            parse_portal_u32(&call_remote_read_one(
                &remote_app,
                APPEARANCE_NAMESPACE,
                CONTRAST_KEY,
            )),
            Some(0),
        );
    }

    #[test]
    fn shellfwdd_degrades_cleanly_when_existing_portal_owns_bus_name() {
        let tmp = TempDir::new("shellfwd_e2e_portal_conflict");
        let remote_bus = PrivateDbusDaemon::start(tmp.path(), "remote");
        let local_bus = PrivateDbusDaemon::start(tmp.path(), "local");
        let sock_path = tmp.path().join("shellfwd.sock");

        // Pre-claim org.freedesktop.portal.Desktop on the remote bus.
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

        // Existing remote portal remains untouched serving (2, 0).
        assert_eq!(
            parse_portal_u32(&call_remote_read_one(
                &remote_app,
                APPEARANCE_NAMESPACE,
                COLOR_SCHEME_KEY,
            )),
            Some(2),
        );
    }

    #[test]
    fn two_bus_activatable_portal_skips_bus_squatting_while_fontconfig_overlay_and_reconnect_work()
    {
        let tmp = TempDir::new("shellfwd_e2e_activatable_fc");
        let service_dir = tmp.path().join("dbus-services");
        fs::create_dir_all(&service_dir).unwrap();
        // Install a mock activatable portal service file on the remote bus so
        // ListActivatableNames() includes org.freedesktop.portal.Desktop.
        fs::write(
            service_dir.join("org.freedesktop.portal.Desktop.service"),
            "[D-BUS Service]\nName=org.freedesktop.portal.Desktop\nExec=/bin/false\n",
        )
        .unwrap();

        let remote_bus =
            PrivateDbusDaemon::start_with_servicedir(tmp.path(), "remote", Some(&service_dir));
        let local_bus_1 = PrivateDbusDaemon::start(tmp.path(), "local1");
        let local_bus_2 = PrivateDbusDaemon::start(tmp.path(), "local2");

        // Part A: without --fontconfig-overlay, shellfwdd skips claiming
        // org.freedesktop.portal.Desktop AND does not advertise CAP_THEME.
        {
            let sock_a = tmp.path().join("shellfwd-no-fc.sock");
            let _server_a = RunningServer::start(&sock_a, &remote_bus.address);
            let mut raw = UnixStream::connect(&sock_a).unwrap();
            raw.set_read_timeout(Some(TEST_TIMEOUT)).unwrap();
            write_header(&mut raw).unwrap();
            write_frame(
                &mut raw,
                &Frame::ClientHello {
                    capabilities: CAP_NOTIFICATIONS | CAP_THEME,
                },
            )
            .unwrap();
            read_header(&mut raw).unwrap();
            let Frame::ServerHello { capabilities } = read_frame(&mut raw).unwrap() else {
                panic!("expected ServerHello");
            };
            assert_eq!(capabilities & CAP_THEME, 0);

            let check_conn = Builder::address(remote_bus.address.as_str())
                .unwrap()
                .build()
                .unwrap();
            let has_owner: bool = check_conn
                .call_method(
                    Some("org.freedesktop.DBus"),
                    "/org/freedesktop/DBus",
                    Some("org.freedesktop.DBus"),
                    "NameHasOwner",
                    &(PORTAL_BUS_NAME,),
                )
                .unwrap()
                .body()
                .deserialize()
                .unwrap();
            assert!(
                !has_owner,
                "shellfwdd must not squat on activatable org.freedesktop.portal.Desktop",
            );
        }

        // Part B: with --fontconfig-overlay, shellfwdd STILL does not squat on
        // org.freedesktop.portal.Desktop, yet negotiates CAP_THEME and updates
        // the atomic FONTCONFIG_FILE overlay across live changes and
        // heterogeneous client reconnects.
        let session_dir = tmp.path().join("session-rt");
        let overlay_path = session_dir.join("fonts.conf");
        let sock_b = tmp.path().join("shellfwd-fc.sock");
        let _server_b = RunningServer::start_with_options(
            &sock_b,
            &remote_bus.address,
            false,
            true,
            Some(overlay_path.clone()),
        );

        // Initial passthrough overlay exists immediately on startup.
        let initial_xml = fs::read_to_string(&overlay_path).unwrap();
        assert!(!initial_xml.contains("<match"));

        // Confirm org.freedesktop.portal.Desktop is still unowned on remote bus.
        let check_conn = Builder::address(remote_bus.address.as_str())
            .unwrap()
            .build()
            .unwrap();
        let has_owner: bool = check_conn
            .call_method(
                Some("org.freedesktop.DBus"),
                "/org/freedesktop/DBus",
                Some("org.freedesktop.DBus"),
                "NameHasOwner",
                &(PORTAL_BUS_NAME,),
            )
            .unwrap()
            .body()
            .deserialize()
            .unwrap();
        assert!(!has_owner);

        // Client 1: Linux desktop with slight hinting + rgba + rgb.
        let _notif_1 = MockLocalDaemon::start(&local_bus_1.address, vec!["body".to_string()]);
        let portal_1 = MockLocalPortal::start_with_state(
            &local_bus_1.address,
            MockPortalState {
                color_scheme: 1,
                font_hinting: Some("slight".to_string()),
                font_antialiasing: Some("rgba".to_string()),
                font_rgba_order: Some("rgb".to_string()),
                ..MockPortalState::default()
            },
        );
        let mut client_1 = RunningClient::start(
            &sock_b,
            &local_bus_1.address,
            ClientConfig {
                reconnect: false,
                ..ClientConfig::default()
            },
        );

        let wait_overlay = |needle: &str| {
            let deadline = Instant::now() + TEST_TIMEOUT;
            loop {
                let xml = fs::read_to_string(&overlay_path).unwrap();
                if xml.contains(needle) {
                    return xml;
                }
                assert!(
                    Instant::now() < deadline,
                    "timed out waiting for {needle:?} in Fontconfig overlay:\n{xml}",
                );
                thread::sleep(Duration::from_millis(10));
            }
        };

        let xml_1 = wait_overlay("<const>hintslight</const>");
        assert!(xml_1.contains("<const>rgb</const>"));
        assert!(xml_1.contains("<const>lcddefault</const>"));

        // Live SettingChanged updates overlay atomically.
        {
            let mut g = portal_1.state.lock().unwrap();
            g.font_hinting = Some("full".to_string());
            g.font_rgba_order = Some("bgr".to_string());
            g.lcdfilter = Some("light".to_string());
        }
        portal_1.emit_setting_changed(
            GNOME_INTERFACE_NAMESPACE,
            FONT_HINTING_KEY,
            Value::from("full"),
        );
        portal_1.emit_setting_changed(
            GNOME_INTERFACE_NAMESPACE,
            FONT_RGBA_ORDER_KEY,
            Value::from("bgr"),
        );
        portal_1.emit_setting_changed(
            GNOME_INTERFACE_NAMESPACE,
            LCDFILTER_KEY,
            Value::from("light"),
        );
        let xml_live = wait_overlay("<const>lcdlight</const>");
        assert!(xml_live.contains("<const>hintfull</const>"));
        assert!(xml_live.contains("<const>bgr</const>"));

        // Disconnect Client 1, then attach heterogeneous Client 2 (HiDPI
        // grayscale + no hinting -> rgba=none, lcdnone).
        client_1.stop();
        let _notif_2 = MockLocalDaemon::start(&local_bus_2.address, vec!["body".to_string()]);
        let _portal_2 = MockLocalPortal::start_with_state(
            &local_bus_2.address,
            MockPortalState {
                color_scheme: 2,
                font_hinting: Some("none".to_string()),
                font_antialiasing: Some("grayscale".to_string()),
                ..MockPortalState::default()
            },
        );
        let _client_2 = RunningClient::start(
            &sock_b,
            &local_bus_2.address,
            ClientConfig {
                reconnect: false,
                ..ClientConfig::default()
            },
        );
        let xml_2 = wait_overlay("<const>hintnone</const>");
        assert!(xml_2.contains("<edit name=\"hinting\" mode=\"assign\"><bool>false</bool></edit>"));
        assert!(xml_2.contains("<edit name=\"rgba\" mode=\"assign\"><const>none</const></edit>"));
        assert!(xml_2.contains("<const>lcdnone</const>"));
    }
}

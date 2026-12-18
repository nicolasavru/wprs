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
use shellfwd::notifications::CLOSE_REASON_CLOSED;
use shellfwd::notifications::CLOSE_REASON_DISMISSED;
use shellfwd::notifications::CLOSE_REASON_UNDEFINED;
use shellfwd::protocol::NotificationHints;
use shellfwd::server::ServerConfig;
use shellfwd::server::run_server;
use zbus::MatchRule;
use zbus::blocking::Connection;
use zbus::blocking::MessageIterator;
use zbus::blocking::connection::Builder;
use zbus::interface;
use zbus::message::Type as MessageType;
use zbus::object_server::SignalEmitter;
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
        let listener = UnixListener::bind(sock_path).expect("bind shellfwdd test socket");
        let mut bus = ZbusRemoteNotifications::connect(Some(remote_bus_addr))
            .expect("connect ZbusRemoteNotifications");
        let shutdown = Arc::new(
            EventFd::from_value_and_flags(0, EfdFlags::EFD_NONBLOCK | EfdFlags::EFD_CLOEXEC)
                .unwrap(),
        );
        let server_shutdown = Arc::clone(&shutdown);
        let handle = thread::spawn(move || {
            run_server(
                listener,
                ServerConfig::default(),
                &mut bus,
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
        let shutdown = Arc::new(
            EventFd::from_value_and_flags(0, EfdFlags::EFD_NONBLOCK | EfdFlags::EFD_CLOEXEC)
                .unwrap(),
        );
        let client_shutdown = Arc::clone(&shutdown);
        let sock = sock_path.to_path_buf();
        let handle = thread::spawn(move || {
            run_client(&sock, config, &mut bus, client_shutdown.as_fd())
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
}

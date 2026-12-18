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

use std::collections::VecDeque;
use std::env;
use std::fs;
use std::path::PathBuf;
use std::process;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;
use std::thread;
use std::time::Instant;

use nix::sys::eventfd::EfdFlags;
use nix::sys::eventfd::EventFd;

use super::*;
use crate::protocol::AppearanceSettings;
use crate::protocol::FontHinting;
use crate::protocol::NotificationHints;
use crate::protocol::NotifyRequest;
use crate::protocol::TrayActionKind;
use crate::protocol::TrayItemSnapshot;
use crate::protocol::TrayMenuEvent;
use crate::protocol::TrayMenuItem;
use crate::protocol::TrayMenuSnapshot;
use crate::protocol::read_frame;
use crate::protocol::read_header;
use crate::protocol::write_frame;
use crate::protocol::write_header;
use crate::theme_dbus::NoopRemoteThemeBus;
use crate::tray_dbus::NoopRemoteTrayBus;

static TEST_SEQ: AtomicU64 = AtomicU64::new(1);

fn temp_socket_path(label: &str) -> (PathBuf, PathBuf) {
    let dir = env::temp_dir().join(format!(
        "shellfwd-server-test-{label}-{}-{}",
        process::id(),
        TEST_SEQ.fetch_add(1, Ordering::Relaxed),
    ));
    fs::create_dir_all(&dir).unwrap();
    let sock = dir.join("shellfwd.sock");
    (dir, sock)
}

#[derive(Default)]
struct MockRemoteState {
    connected: bool,
    capabilities: Vec<String>,
    pending: VecDeque<RemoteBusEvent>,
    activation_tokens: Vec<(u32, String)>,
    actions: Vec<(u32, String)>,
    closed: Vec<(u32, u32)>,
}

struct MockRemoteBus {
    wakeup: Arc<EventFd>,
    state: Arc<Mutex<MockRemoteState>>,
}

impl MockRemoteBus {
    fn new() -> (Self, Arc<EventFd>, Arc<Mutex<MockRemoteState>>) {
        let wakeup = Arc::new(
            EventFd::from_value_and_flags(0, EfdFlags::EFD_NONBLOCK | EfdFlags::EFD_CLOEXEC)
                .unwrap(),
        );
        let state = Arc::new(Mutex::new(MockRemoteState::default()));
        (
            Self {
                wakeup: Arc::clone(&wakeup),
                state: Arc::clone(&state),
            },
            wakeup,
            state,
        )
    }
}

impl RemoteNotificationBus for MockRemoteBus {
    fn wakeup_fd(&self) -> BorrowedFd<'_> {
        self.wakeup.as_fd()
    }

    fn drain_events(&mut self) -> Vec<RemoteBusEvent> {
        while self.wakeup.read().is_ok() {}
        self.state.lock().unwrap().pending.drain(..).collect()
    }

    fn set_client_connected(&mut self, connected: bool) {
        self.state.lock().unwrap().connected = connected;
    }

    fn set_capabilities(&mut self, capabilities: Vec<String>) {
        self.state.lock().unwrap().capabilities = capabilities;
    }

    fn emit_activation_token(&mut self, remote_id: u32, token: &str) -> Result<()> {
        self.state
            .lock()
            .unwrap()
            .activation_tokens
            .push((remote_id, token.to_string()));
        Ok(())
    }

    fn emit_action_invoked(&mut self, remote_id: u32, action_key: &str) -> Result<()> {
        self.state
            .lock()
            .unwrap()
            .actions
            .push((remote_id, action_key.to_string()));
        Ok(())
    }

    fn emit_notification_closed(&mut self, remote_id: u32, reason: u32) -> Result<()> {
        self.state.lock().unwrap().closed.push((remote_id, reason));
        Ok(())
    }
}

fn sample_notify(id: u32, summary: &str) -> NotifyRequest {
    NotifyRequest {
        remote_id: id,
        replaces_remote_id: 0,
        app_name: "TestApp".to_string(),
        app_icon: "dialog-information".to_string(),
        summary: summary.to_string(),
        body: "Body".to_string(),
        actions: vec!["default".to_string(), "Open".to_string()],
        hints: NotificationHints::default(),
        expire_timeout: -1,
    }
}

fn sample_tray_snapshot(item_id: u32) -> TrayItemSnapshot {
    TrayItemSnapshot {
        item_id,
        id: "test-tray".to_string(),
        category: "ApplicationStatus".to_string(),
        title: "Test Tray".to_string(),
        status: "Active".to_string(),
        icon_name: "dialog-information".to_string(),
        icon_pixmap: Vec::new(),
        attention_icon_name: String::new(),
        attention_icon_pixmap: Vec::new(),
        overlay_icon_name: String::new(),
        overlay_icon_pixmap: Vec::new(),
        tool_tip: None,
        item_is_menu: false,
        has_menu: true,
    }
}

#[derive(Default)]
struct PureMockNotifBus {
    activation_tokens: Vec<(u32, String)>,
    actions: Vec<(u32, String)>,
}

impl RemoteNotificationBus for PureMockNotifBus {
    fn wakeup_fd(&self) -> BorrowedFd<'_> {
        unreachable!("wakeup_fd unused in pure-Rust state transition tests")
    }

    fn drain_events(&mut self) -> Vec<RemoteBusEvent> {
        Vec::new()
    }

    fn set_client_connected(&mut self, _connected: bool) {}

    fn set_capabilities(&mut self, _capabilities: Vec<String>) {}

    fn emit_activation_token(&mut self, remote_id: u32, token: &str) -> Result<()> {
        self.activation_tokens.push((remote_id, token.to_string()));
        Ok(())
    }

    fn emit_action_invoked(&mut self, remote_id: u32, action_key: &str) -> Result<()> {
        self.actions.push((remote_id, action_key.to_string()));
        Ok(())
    }

    fn emit_notification_closed(&mut self, _remote_id: u32, _reason: u32) -> Result<()> {
        Ok(())
    }
}

#[derive(Default)]
struct PureMockRemoteTray {
    activation_tokens: Vec<(u32, String)>,
    actions: Vec<(u32, TrayActionKind)>,
    menu_events: Vec<TrayMenuEvent>,
    refreshes: Vec<(u32, i32)>,
}

impl RemoteTrayBus for PureMockRemoteTray {
    fn wakeup_fd(&self) -> Option<BorrowedFd<'_>> {
        None
    }

    fn drain_events(&mut self) -> Vec<RemoteTrayEvent> {
        Vec::new()
    }

    fn set_tray_client_connected(&mut self, _connected: bool) -> Vec<Frame> {
        Vec::new()
    }

    fn provide_activation_token(&mut self, item_id: u32, token: String) -> Result<()> {
        self.activation_tokens.push((item_id, token));
        Ok(())
    }

    fn invoke_item_action(&mut self, item_id: u32, action: TrayActionKind) -> Result<()> {
        self.actions.push((item_id, action));
        Ok(())
    }

    fn invoke_menu_event(&mut self, event: TrayMenuEvent) -> Result<()> {
        self.menu_events.push(event);
        Ok(())
    }

    fn request_menu_refresh(&mut self, item_id: u32, parent_id: i32) -> Result<()> {
        self.refreshes.push((item_id, parent_id));
        Ok(())
    }
}

#[derive(Default)]
struct PureMockRemoteTheme {
    applied: Vec<AppearanceSettings>,
}

impl RemoteThemeBus for PureMockRemoteTheme {
    fn apply_theme(&mut self, settings: AppearanceSettings) -> Result<()> {
        self.applied.push(settings);
        Ok(())
    }
}

#[test]
fn server_tray_frame_dispatch_and_capability_gating() {
    let mut bus = PureMockNotifBus::default();
    let mut tray = PureMockRemoteTray::default();
    let mut theme = PureMockRemoteTheme::default();
    let mut q = WriteQueue::default();

    // Notification activation token dispatches even without CAP_TRAY.
    assert!(dispatch_client_frame(
        Frame::NotificationActivationToken {
            remote_id: 9,
            token: "notif-tok".to_string(),
        },
        CAP_NOTIFICATIONS,
        &mut q,
        &mut bus,
        &mut tray,
        &mut theme,
    ));
    assert_eq!(bus.activation_tokens, vec![(9, "notif-tok".to_string())]);

    // Without CAP_TRAY negotiated, inbound tray frames are ignored cleanly and
    // outbound tray events are dropped without enqueuing.
    assert!(dispatch_client_frame(
        Frame::TrayProvideActivationToken {
            item_id: 1,
            token: "ignored-tok".to_string(),
        },
        CAP_NOTIFICATIONS,
        &mut q,
        &mut bus,
        &mut tray,
        &mut theme,
    ));
    assert!(dispatch_client_frame(
        Frame::TrayItemAction {
            item_id: 1,
            action: TrayActionKind::Activate { x: 1, y: 2 },
        },
        CAP_NOTIFICATIONS,
        &mut q,
        &mut bus,
        &mut tray,
        &mut theme,
    ));
    assert!(dispatch_client_frame(
        Frame::TrayMenuEvent(TrayMenuEvent {
            item_id: 1,
            menu_item_id: 2,
            event_id: "clicked".to_string(),
            timestamp: 10,
        }),
        CAP_NOTIFICATIONS,
        &mut q,
        &mut bus,
        &mut tray,
        &mut theme,
    ));
    assert!(dispatch_client_frame(
        Frame::TrayMenuRefreshRequest {
            item_id: 1,
            parent_id: 0,
        },
        CAP_NOTIFICATIONS,
        &mut q,
        &mut bus,
        &mut tray,
        &mut theme,
    ));
    assert!(tray.activation_tokens.is_empty());
    assert!(tray.actions.is_empty());
    assert!(tray.menu_events.is_empty());
    assert!(tray.refreshes.is_empty());

    assert!(enqueue_remote_tray_event(
        RemoteTrayEvent::ItemUpsert(sample_tray_snapshot(1)),
        CAP_NOTIFICATIONS,
        &mut q,
    ));
    assert!(q.is_empty());

    // With CAP_TRAY negotiated, inbound activation tokens, actions, events, and
    // refreshes dispatch to tray and outbound events enqueue frames.
    let caps = CAP_NOTIFICATIONS | CAP_TRAY;
    assert!(dispatch_client_frame(
        Frame::TrayProvideActivationToken {
            item_id: 1,
            token: "tray-tok-42".to_string(),
        },
        caps,
        &mut q,
        &mut bus,
        &mut tray,
        &mut theme,
    ));
    assert!(dispatch_client_frame(
        Frame::TrayItemAction {
            item_id: 1,
            action: TrayActionKind::Scroll {
                delta: -120,
                orientation: "vertical".to_string(),
            },
        },
        caps,
        &mut q,
        &mut bus,
        &mut tray,
        &mut theme,
    ));
    assert!(dispatch_client_frame(
        Frame::TrayMenuEvent(TrayMenuEvent {
            item_id: 1,
            menu_item_id: 5,
            event_id: "clicked".to_string(),
            timestamp: 42,
        }),
        caps,
        &mut q,
        &mut bus,
        &mut tray,
        &mut theme,
    ));
    assert!(dispatch_client_frame(
        Frame::TrayMenuRefreshRequest {
            item_id: 1,
            parent_id: 0,
        },
        caps,
        &mut q,
        &mut bus,
        &mut tray,
        &mut theme,
    ));
    assert_eq!(tray.activation_tokens, vec![(1, "tray-tok-42".to_string())]);
    assert_eq!(tray.actions.len(), 1);
    assert_eq!(tray.menu_events.len(), 1);
    assert_eq!(tray.refreshes, vec![(1, 0)]);

    assert!(enqueue_remote_tray_event(
        RemoteTrayEvent::ItemUpsert(sample_tray_snapshot(1)),
        caps,
        &mut q,
    ));
    assert!(enqueue_remote_tray_event(
        RemoteTrayEvent::MenuUpdate(TrayMenuSnapshot {
            item_id: 1,
            revision: 1,
            root: TrayMenuItem::default(),
        }),
        caps,
        &mut q,
    ));
    assert!(enqueue_remote_tray_event(
        RemoteTrayEvent::ItemRemoved { item_id: 1 },
        caps,
        &mut q,
    ));
    assert!(!q.is_empty());
}

#[test]
fn server_theme_frame_dispatch_and_capability_gating() {
    let mut bus = PureMockNotifBus::default();
    let mut tray = PureMockRemoteTray::default();
    let mut theme = PureMockRemoteTheme::default();
    let mut q = WriteQueue::default();

    let update = AppearanceSettings {
        color_scheme: 1,
        contrast: 1,
        accent_color: Some([0.2, 0.5, 0.9]),
        font_hinting: Some(FontHinting::Slight),
        ..AppearanceSettings::default()
    };

    // Without CAP_THEME negotiated, ThemeUpdate is ignored without disconnecting.
    assert!(dispatch_client_frame(
        Frame::ThemeUpdate(update.clone()),
        CAP_NOTIFICATIONS,
        &mut q,
        &mut bus,
        &mut tray,
        &mut theme,
    ));
    assert!(theme.applied.is_empty());

    // With CAP_THEME negotiated, ThemeUpdate dispatches to RemoteThemeBus.
    assert!(dispatch_client_frame(
        Frame::ThemeUpdate(update.clone()),
        CAP_NOTIFICATIONS | CAP_THEME,
        &mut q,
        &mut bus,
        &mut tray,
        &mut theme,
    ));
    assert_eq!(theme.applied, vec![update]);
}

#[cfg_attr(miri, ignore)]
#[test]
fn server_relays_frames_handles_detached_and_displaces_client() {
    let (dir, sock_path) = temp_socket_path("relay");
    let listener = UnixListener::bind(&sock_path).unwrap();
    let shutdown = Arc::new(
        EventFd::from_value_and_flags(0, EfdFlags::EFD_NONBLOCK | EfdFlags::EFD_CLOEXEC).unwrap(),
    );
    let (mut bus, bus_wakeup, bus_state) = MockRemoteBus::new();

    let server_shutdown = Arc::clone(&shutdown);
    let server = thread::spawn(move || {
        let mut tray = NoopRemoteTrayBus;
        let mut theme = NoopRemoteThemeBus;
        run_server(
            listener,
            ServerConfig::default(),
            &mut bus,
            &mut tray,
            &mut theme,
            server_shutdown.as_fd(),
        )
        .unwrap();
    });

    // Detached event emits NotificationClosed immediately without a client.
    bus_state
        .lock()
        .unwrap()
        .pending
        .push_back(RemoteBusEvent::DetachedClosed {
            remote_id: 77,
            reason: CLOSE_REASON_UNDEFINED,
        });
    bus_wakeup.write(1).unwrap();

    let deadline = Instant::now() + Duration::from_secs(3);
    while bus_state.lock().unwrap().closed.is_empty() {
        assert!(Instant::now() < deadline, "detached close timed out");
        thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(
        bus_state.lock().unwrap().closed,
        vec![(77, CLOSE_REASON_UNDEFINED)]
    );

    // Connect client 1.
    let mut c1 = UnixStream::connect(&sock_path).unwrap();
    c1.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    write_header(&mut c1).unwrap();
    write_frame(
        &mut c1,
        &Frame::ClientHello {
            capabilities: CAP_NOTIFICATIONS,
        },
    )
    .unwrap();
    read_header(&mut c1).unwrap();
    assert_eq!(
        read_frame(&mut c1).unwrap(),
        Frame::ServerHello {
            capabilities: CAP_NOTIFICATIONS,
        },
    );

    // Ping -> Pong and CapabilitiesUpdate.
    write_frame(&mut c1, &Frame::Ping).unwrap();
    assert_eq!(read_frame(&mut c1).unwrap(), Frame::Pong);
    write_frame(
        &mut c1,
        &Frame::CapabilitiesUpdate {
            capabilities: vec!["body".to_string(), "actions".to_string()],
        },
    )
    .unwrap();

    // Push Notify and receive on client 1.
    bus_state
        .lock()
        .unwrap()
        .pending
        .push_back(RemoteBusEvent::Notify(sample_notify(1, "Hello")));
    bus_wakeup.write(1).unwrap();
    assert_eq!(
        read_frame(&mut c1).unwrap(),
        Frame::Notify(sample_notify(1, "Hello")),
    );

    // Relay ActionInvoked back to bus.
    write_frame(
        &mut c1,
        &Frame::ActionInvoked {
            remote_id: 1,
            action_key: "default".to_string(),
        },
    )
    .unwrap();
    let deadline = Instant::now() + Duration::from_secs(3);
    while bus_state.lock().unwrap().actions.is_empty() {
        assert!(Instant::now() < deadline, "action relay timed out");
        thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(
        bus_state.lock().unwrap().actions,
        vec![(1, "default".to_string())],
    );
    assert_eq!(
        bus_state.lock().unwrap().capabilities,
        vec!["body".to_string(), "actions".to_string()],
    );

    // Connect client 2 -> cleanly displaces client 1 (c1 hits EOF).
    let mut c2 = UnixStream::connect(&sock_path).unwrap();
    c2.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    write_header(&mut c2).unwrap();
    write_frame(
        &mut c2,
        &Frame::ClientHello {
            capabilities: CAP_NOTIFICATIONS,
        },
    )
    .unwrap();
    read_header(&mut c2).unwrap();
    assert_eq!(
        read_frame(&mut c2).unwrap(),
        Frame::ServerHello {
            capabilities: CAP_NOTIFICATIONS,
        },
    );
    assert!(matches!(
        read_frame(&mut c1),
        Err(ProtocolError::UnexpectedEof)
    ));

    // Notifications now go to client 2.
    bus_state
        .lock()
        .unwrap()
        .pending
        .push_back(RemoteBusEvent::Notify(sample_notify(2, "Second")));
    bus_wakeup.write(1).unwrap();
    assert_eq!(
        read_frame(&mut c2).unwrap(),
        Frame::Notify(sample_notify(2, "Second")),
    );

    shutdown.write(1).unwrap();
    server.join().unwrap();
    fs::remove_dir_all(&dir).unwrap();
}

#[cfg_attr(miri, ignore)]
#[test]
fn silent_or_invalid_pre_handshake_client_does_not_displace_or_stall_active() {
    let (dir, sock_path) = temp_socket_path("pre_handshake");
    let listener = UnixListener::bind(&sock_path).unwrap();
    let shutdown = Arc::new(
        EventFd::from_value_and_flags(0, EfdFlags::EFD_NONBLOCK | EfdFlags::EFD_CLOEXEC).unwrap(),
    );
    let (mut bus, bus_wakeup, bus_state) = MockRemoteBus::new();

    let server_shutdown = Arc::clone(&shutdown);
    let cfg = ServerConfig {
        handshake_timeout: Duration::from_millis(300),
        ..ServerConfig::default()
    };
    let server = thread::spawn(move || {
        let mut tray = NoopRemoteTrayBus;
        let mut theme = NoopRemoteThemeBus;
        run_server(
            listener,
            cfg,
            &mut bus,
            &mut tray,
            &mut theme,
            server_shutdown.as_fd(),
        )
        .unwrap();
    });

    // Attach legitimate active client C1.
    let mut c1 = UnixStream::connect(&sock_path).unwrap();
    c1.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    write_header(&mut c1).unwrap();
    write_frame(
        &mut c1,
        &Frame::ClientHello {
            capabilities: CAP_NOTIFICATIONS,
        },
    )
    .unwrap();
    read_header(&mut c1).unwrap();
    assert_eq!(
        read_frame(&mut c1).unwrap(),
        Frame::ServerHello {
            capabilities: CAP_NOTIFICATIONS,
        },
    );

    // Connect a silent attacker that never writes any bytes, plus a bad-magic peer.
    let mut silent_attacker = UnixStream::connect(&sock_path).unwrap();
    silent_attacker
        .set_read_timeout(Some(Duration::from_secs(3)))
        .unwrap();
    let mut bad_magic = UnixStream::connect(&sock_path).unwrap();
    bad_magic
        .set_read_timeout(Some(Duration::from_secs(3)))
        .unwrap();
    bad_magic.write_all(b"NOTVALID!").unwrap();

    // Active client C1 must remain connected and responsive immediately (< 200ms),
    // without blocking on silent_attacker's handshake timeout.
    let start = Instant::now();
    write_frame(&mut c1, &Frame::Ping).unwrap();
    assert_eq!(read_frame(&mut c1).unwrap(), Frame::Pong);
    assert!(
        start.elapsed() < Duration::from_millis(200),
        "Active client stalled during pending handshake: {:?}",
        start.elapsed(),
    );

    bus_state
        .lock()
        .unwrap()
        .pending
        .push_back(RemoteBusEvent::Notify(sample_notify(42, "Uninterrupted")));
    bus_wakeup.write(1).unwrap();
    assert_eq!(
        read_frame(&mut c1).unwrap(),
        Frame::Notify(sample_notify(42, "Uninterrupted")),
    );

    // Bad-magic peer receives an Error frame and closes; silent peer times out cleanly.
    read_header(&mut bad_magic).unwrap();
    assert!(matches!(read_frame(&mut bad_magic), Ok(Frame::Error(_))));
    read_header(&mut silent_attacker).unwrap();
    assert!(matches!(
        read_frame(&mut silent_attacker),
        Ok(Frame::Error(_))
    ));

    // C1 is STILL active after silent_attacker timed out!
    write_frame(&mut c1, &Frame::Ping).unwrap();
    assert_eq!(read_frame(&mut c1).unwrap(), Frame::Pong);

    shutdown.write(1).unwrap();
    server.join().unwrap();
    fs::remove_dir_all(&dir).unwrap();
}

#[cfg_attr(miri, ignore)]
#[test]
fn bounded_read_drain_processes_ping_burst_and_bus_events() {
    let (dir, sock_path) = temp_socket_path("burst");
    let listener = UnixListener::bind(&sock_path).unwrap();
    let shutdown = Arc::new(
        EventFd::from_value_and_flags(0, EfdFlags::EFD_NONBLOCK | EfdFlags::EFD_CLOEXEC).unwrap(),
    );
    let (mut bus, bus_wakeup, bus_state) = MockRemoteBus::new();

    let server_shutdown = Arc::clone(&shutdown);
    let server = thread::spawn(move || {
        let mut tray = NoopRemoteTrayBus;
        let mut theme = NoopRemoteThemeBus;
        run_server(
            listener,
            ServerConfig::default(),
            &mut bus,
            &mut tray,
            &mut theme,
            server_shutdown.as_fd(),
        )
        .unwrap();
    });

    let mut c1 = UnixStream::connect(&sock_path).unwrap();
    c1.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    write_header(&mut c1).unwrap();
    write_frame(
        &mut c1,
        &Frame::ClientHello {
            capabilities: CAP_NOTIFICATIONS,
        },
    )
    .unwrap();
    read_header(&mut c1).unwrap();
    let _ = read_frame(&mut c1).unwrap();

    // Send 150 Ping frames (> MAX_FRAMES_PER_TICK) in one burst alongside a bus Notify.
    let mut burst = Vec::new();
    for _ in 0..150 {
        crate::protocol::encode_frame(&Frame::Ping, &mut burst).unwrap();
    }
    bus_state
        .lock()
        .unwrap()
        .pending
        .push_back(RemoteBusEvent::Notify(sample_notify(7, "Interleaved")));
    bus_wakeup.write(1).unwrap();
    c1.write_all(&burst).unwrap();

    let mut pongs = 0usize;
    let mut saw_notify = false;
    while pongs < 150 || !saw_notify {
        match read_frame(&mut c1).unwrap() {
            Frame::Pong => pongs += 1,
            Frame::Notify(req) if req.remote_id == 7 => saw_notify = true,
            other => panic!("unexpected frame: {other:?}"),
        }
    }
    assert_eq!(pongs, 150);
    assert!(saw_notify);

    shutdown.write(1).unwrap();
    server.join().unwrap();
    fs::remove_dir_all(&dir).unwrap();
}

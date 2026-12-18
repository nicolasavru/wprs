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
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;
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
use crate::theme_dbus::NoopLocalThemeBus;
use crate::tray_dbus::NoopLocalTrayBus;

#[test]
fn reconnect_backoff_doubles_and_caps() {
    let max = Duration::from_secs(5);
    let mut b = Duration::from_millis(200);
    b = next_reconnect_backoff(b, max);
    assert_eq!(b, Duration::from_millis(400));
    b = next_reconnect_backoff(b, max);
    assert_eq!(b, Duration::from_millis(800));
    b = next_reconnect_backoff(Duration::from_secs(4), max);
    assert_eq!(b, max);
}

#[test]
fn validate_client_config_checks_prefix_and_bounds() {
    validate_client_config(&ClientConfig::default()).unwrap();

    let bad_prefix = ClientConfig {
        prefix: Some("bad\nprefix".to_string()),
        ..ClientConfig::default()
    };
    assert!(validate_client_config(&bad_prefix).is_err());

    let zero_cap = ClientConfig {
        max_tracked_notifications: 0,
        ..ClientConfig::default()
    };
    assert!(validate_client_config(&zero_cap).is_err());
}

#[derive(Default)]
struct PureMockLocalNotifBus {
    pending_signals: Vec<LocalBusSignal>,
}

impl LocalNotificationBus for PureMockLocalNotifBus {
    fn wakeup_fd(&self) -> BorrowedFd<'_> {
        unreachable!("wakeup_fd unused in pure-Rust tests")
    }

    fn drain_signals(&mut self) -> Vec<LocalBusSignal> {
        std::mem::take(&mut self.pending_signals)
    }

    fn get_capabilities(&mut self) -> Result<Vec<String>> {
        Ok(Vec::new())
    }

    fn notify(
        &mut self,
        _req: &NotifyRequest,
        _replaces_local_id: u32,
        _summary: &str,
    ) -> Result<u32> {
        Ok(1)
    }

    fn close_notification(&mut self, _local_id: u32) -> Result<()> {
        Ok(())
    }
}

#[derive(Default)]
struct PureMockLocalTray {
    upserts: Vec<(TrayItemSnapshot, Option<String>)>,
    removed: Vec<u32>,
    menus: Vec<TrayMenuSnapshot>,
    pending_events: Vec<LocalTrayEvent>,
    cleared: usize,
}

impl LocalTrayBus for PureMockLocalTray {
    fn wakeup_fd(&self) -> Option<BorrowedFd<'_>> {
        None
    }

    fn drain_events(&mut self) -> Vec<LocalTrayEvent> {
        std::mem::take(&mut self.pending_events)
    }

    fn upsert_item(&mut self, snapshot: TrayItemSnapshot, prefix: Option<&str>) -> Result<()> {
        self.upserts.push((snapshot, prefix.map(str::to_string)));
        Ok(())
    }

    fn remove_item(&mut self, item_id: u32) {
        self.removed.push(item_id);
    }

    fn update_menu(&mut self, menu: TrayMenuSnapshot) -> Result<()> {
        self.menus.push(menu);
        Ok(())
    }

    fn clear_all(&mut self) {
        self.cleared += 1;
    }
}

#[derive(Default)]
struct PureMockLocalTheme {
    pending: Vec<AppearanceSettings>,
}

impl LocalThemeBus for PureMockLocalTheme {
    fn wakeup_fd(&self) -> Option<BorrowedFd<'_>> {
        None
    }

    fn query_current(&mut self) -> Result<Option<AppearanceSettings>> {
        Ok(None)
    }

    fn drain_updates(&mut self) -> Vec<AppearanceSettings> {
        std::mem::take(&mut self.pending)
    }
}

#[test]
fn client_theme_updates_respect_capability_negotiation() {
    let mut theme = PureMockLocalTheme::default();
    let mut write_queue = WriteQueue::default();

    let update = AppearanceSettings {
        color_scheme: 1,
        contrast: 1,
        accent_color: Some([0.3, 0.6, 0.9]),
        font_hinting: Some(FontHinting::Slight),
        ..AppearanceSettings::default()
    };

    // Without CAP_THEME, pending updates are drained and ignored.
    theme.pending.push(update.clone());
    assert!(handle_local_theme_updates(
        &mut theme,
        CAP_NOTIFICATIONS,
        &mut write_queue,
    ));
    assert!(write_queue.is_empty());

    // With CAP_THEME negotiated, updates enqueue Frame::ThemeUpdate in FIFO order.
    theme.pending.push(update.clone());
    assert!(handle_local_theme_updates(
        &mut theme,
        CAP_NOTIFICATIONS | CAP_THEME,
        &mut write_queue,
    ));
    let mut wire = Vec::new();
    write_queue.flush_to(&mut wire).unwrap();
    let mut cursor = std::io::Cursor::new(&wire);
    assert_eq!(read_frame(&mut cursor).unwrap(), Frame::ThemeUpdate(update),);
}

#[test]
fn client_tray_frame_and_event_transitions_respect_capability_negotiation() {
    let config = ClientConfig {
        prefix: Some("[remote] ".to_string()),
        tray: true,
        ..ClientConfig::default()
    };
    let mut notif = PureMockLocalNotifBus::default();
    let mut tray = PureMockLocalTray::default();
    let mut id_map = NotificationIdMap::default();
    let mut write_queue = WriteQueue::default();
    let mut keepalive = KeepaliveTracker::new(
        BootTime::from_duration(Duration::ZERO),
        Duration::from_secs(15),
        Duration::from_secs(10),
    );

    // Local notification ActivationToken + ActionInvoked preserve FIFO order.
    id_map.insert(7, 100);
    notif.pending_signals.push(LocalBusSignal::ActivationToken {
        local_id: 100,
        token: "notif-tok-1".to_string(),
    });
    notif.pending_signals.push(LocalBusSignal::ActionInvoked {
        local_id: 100,
        action_key: "default".to_string(),
    });
    assert!(handle_local_signals(
        &mut notif,
        &mut id_map,
        &mut write_queue
    ));
    let mut wire = Vec::new();
    write_queue.flush_to(&mut wire).unwrap();
    let mut cursor = std::io::Cursor::new(&wire);
    assert_eq!(
        read_frame(&mut cursor).unwrap(),
        Frame::NotificationActivationToken {
            remote_id: 7,
            token: "notif-tok-1".to_string(),
        },
    );
    assert_eq!(
        read_frame(&mut cursor).unwrap(),
        Frame::ActionInvoked {
            remote_id: 7,
            action_key: "default".to_string(),
        },
    );

    let sample_snap = TrayItemSnapshot {
        item_id: 3,
        id: "app".to_string(),
        category: "ApplicationStatus".to_string(),
        title: "App".to_string(),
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
    };
    let sample_menu = TrayMenuSnapshot {
        item_id: 3,
        revision: 2,
        root: TrayMenuItem::default(),
    };

    // Without CAP_TRAY negotiated, tray frames & events are ignored cleanly.
    assert!(handle_server_frame(
        Frame::TrayItemUpsert(sample_snap.clone()),
        &config,
        CAP_NOTIFICATIONS,
        &mut notif,
        &mut tray,
        &mut id_map,
        &mut write_queue,
        &mut keepalive,
    ));
    assert!(handle_server_frame(
        Frame::TrayMenuUpdate(sample_menu.clone()),
        &config,
        CAP_NOTIFICATIONS,
        &mut notif,
        &mut tray,
        &mut id_map,
        &mut write_queue,
        &mut keepalive,
    ));
    assert!(handle_server_frame(
        Frame::TrayItemRemoved { item_id: 3 },
        &config,
        CAP_NOTIFICATIONS,
        &mut notif,
        &mut tray,
        &mut id_map,
        &mut write_queue,
        &mut keepalive,
    ));
    assert!(tray.upserts.is_empty());
    assert!(tray.menus.is_empty());
    assert!(tray.removed.is_empty());

    tray.pending_events.push(LocalTrayEvent::ItemAction {
        item_id: 3,
        action: TrayActionKind::Activate { x: 1, y: 2 },
    });
    assert!(handle_local_tray_events(
        &mut tray,
        CAP_NOTIFICATIONS,
        &mut write_queue,
    ));
    assert!(write_queue.is_empty());

    // With CAP_TRAY negotiated, server frames update local tray with prefix and
    // local tray events enqueue wire frames in FIFO order (activation token first).
    let caps = CAP_NOTIFICATIONS | CAP_TRAY;
    assert!(handle_server_frame(
        Frame::TrayItemUpsert(sample_snap),
        &config,
        caps,
        &mut notif,
        &mut tray,
        &mut id_map,
        &mut write_queue,
        &mut keepalive,
    ));
    assert!(handle_server_frame(
        Frame::TrayMenuUpdate(sample_menu.clone()),
        &config,
        caps,
        &mut notif,
        &mut tray,
        &mut id_map,
        &mut write_queue,
        &mut keepalive,
    ));
    assert!(handle_server_frame(
        Frame::TrayItemRemoved { item_id: 3 },
        &config,
        caps,
        &mut notif,
        &mut tray,
        &mut id_map,
        &mut write_queue,
        &mut keepalive,
    ));
    assert_eq!(tray.upserts.len(), 1);
    assert_eq!(tray.upserts[0].1.as_deref(), Some("[remote] "));
    assert_eq!(tray.menus, vec![sample_menu]);
    assert_eq!(tray.removed, vec![3]);

    tray.pending_events
        .push(LocalTrayEvent::ProvideActivationToken {
            item_id: 3,
            token: "tray-tok-9".to_string(),
        });
    tray.pending_events.push(LocalTrayEvent::ItemAction {
        item_id: 3,
        action: TrayActionKind::Activate { x: 10, y: 20 },
    });
    tray.pending_events
        .push(LocalTrayEvent::MenuEvent(TrayMenuEvent {
            item_id: 3,
            menu_item_id: 4,
            event_id: "clicked".to_string(),
            timestamp: 77,
        }));
    tray.pending_events
        .push(LocalTrayEvent::MenuRefreshRequest {
            item_id: 3,
            parent_id: 0,
        });
    assert!(handle_local_tray_events(&mut tray, caps, &mut write_queue));
    let mut tray_wire = Vec::new();
    write_queue.flush_to(&mut tray_wire).unwrap();
    let mut tray_cursor = std::io::Cursor::new(&tray_wire);
    assert_eq!(
        read_frame(&mut tray_cursor).unwrap(),
        Frame::TrayProvideActivationToken {
            item_id: 3,
            token: "tray-tok-9".to_string(),
        },
    );
    assert_eq!(
        read_frame(&mut tray_cursor).unwrap(),
        Frame::TrayItemAction {
            item_id: 3,
            action: TrayActionKind::Activate { x: 10, y: 20 },
        },
    );
    assert!(matches!(
        read_frame(&mut tray_cursor).unwrap(),
        Frame::TrayMenuEvent(_)
    ));
    assert_eq!(
        read_frame(&mut tray_cursor).unwrap(),
        Frame::TrayMenuRefreshRequest {
            item_id: 3,
            parent_id: 0,
        },
    );
}

#[derive(Default)]
struct MockLocalState {
    next_local_id: u32,
    received: Vec<(u32, String, String)>,
    closed_requests: Vec<u32>,
    signals: VecDeque<LocalBusSignal>,
    fail_notify: bool,
}

struct MockLocalBus {
    wakeup: Arc<EventFd>,
    state: Arc<Mutex<MockLocalState>>,
}

impl MockLocalBus {
    fn new() -> (Self, Arc<EventFd>, Arc<Mutex<MockLocalState>>) {
        let wakeup = Arc::new(
            EventFd::from_value_and_flags(0, EfdFlags::EFD_NONBLOCK | EfdFlags::EFD_CLOEXEC)
                .unwrap(),
        );
        let state = Arc::new(Mutex::new(MockLocalState {
            next_local_id: 100,
            ..MockLocalState::default()
        }));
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

impl LocalNotificationBus for MockLocalBus {
    fn wakeup_fd(&self) -> BorrowedFd<'_> {
        self.wakeup.as_fd()
    }

    fn drain_signals(&mut self) -> Vec<LocalBusSignal> {
        while self.wakeup.read().is_ok() {}
        self.state.lock().unwrap().signals.drain(..).collect()
    }

    fn get_capabilities(&mut self) -> Result<Vec<String>> {
        Ok(vec!["body".to_string(), "actions".to_string()])
    }

    fn notify(
        &mut self,
        _req: &NotifyRequest,
        replaces_local_id: u32,
        summary: &str,
    ) -> Result<u32> {
        let mut guard = self.state.lock().unwrap();
        if guard.fail_notify {
            bail!("simulated local daemon failure");
        }
        let local_id = if replaces_local_id != 0 {
            replaces_local_id
        } else {
            let id = guard.next_local_id;
            guard.next_local_id += 1;
            id
        };
        guard.received.push((
            replaces_local_id,
            summary.to_string(),
            format!("id={local_id}"),
        ));
        Ok(local_id)
    }

    fn close_notification(&mut self, local_id: u32) -> Result<()> {
        let mut guard = self.state.lock().unwrap();
        guard.closed_requests.push(local_id);
        guard.signals.push_back(LocalBusSignal::NotificationClosed {
            local_id,
            reason: CLOSE_REASON_CLOSED,
        });
        let _ = self.wakeup.write(1);
        Ok(())
    }
}

#[cfg_attr(miri, ignore)]
#[test]
fn client_translates_ids_applies_prefix_and_relays_signals() {
    let (client_stream, mut peer) = UnixStream::pair().unwrap();
    peer.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    let shutdown = Arc::new(
        EventFd::from_value_and_flags(0, EfdFlags::EFD_NONBLOCK | EfdFlags::EFD_CLOEXEC).unwrap(),
    );
    let (mut bus, bus_wakeup, bus_state) = MockLocalBus::new();

    let cfg = ClientConfig {
        prefix: Some("[dev] ".to_string()),
        ..ClientConfig::default()
    };
    let client_shutdown = Arc::clone(&shutdown);
    let client_thread = thread::spawn(move || {
        let mut tray = NoopLocalTrayBus;
        let mut theme = NoopLocalThemeBus;
        run_client_on_stream(
            client_stream,
            &cfg,
            &mut bus,
            &mut tray,
            &mut theme,
            client_shutdown.as_fd(),
        )
        .unwrap()
    });

    // Server side of handshake.
    read_header(&mut peer).unwrap();
    assert_eq!(
        read_frame(&mut peer).unwrap(),
        Frame::ClientHello {
            capabilities: CAP_NOTIFICATIONS | CAP_THEME,
        },
    );
    write_header(&mut peer).unwrap();
    write_frame(
        &mut peer,
        &Frame::ServerHello {
            capabilities: CAP_NOTIFICATIONS,
        },
    )
    .unwrap();

    // Expect CapabilitiesUpdate from local bus.
    assert_eq!(
        read_frame(&mut peer).unwrap(),
        Frame::CapabilitiesUpdate {
            capabilities: vec!["body".to_string(), "actions".to_string()],
        },
    );

    // Send Notify (remote_id = 5) -> local_id = 100 with prefix.
    write_frame(
        &mut peer,
        &Frame::Notify(NotifyRequest {
            remote_id: 5,
            replaces_remote_id: 0,
            app_name: "App".to_string(),
            app_icon: String::new(),
            summary: "Build done".to_string(),
            body: "All green".to_string(),
            actions: vec!["open".to_string(), "Open".to_string()],
            hints: NotificationHints::default(),
            expire_timeout: -1,
        }),
    )
    .unwrap();

    // Send replacement Notify (remote_id = 5, replaces_remote_id = 5) -> replaces_local_id = 100.
    write_frame(
        &mut peer,
        &Frame::Notify(NotifyRequest {
            remote_id: 5,
            replaces_remote_id: 5,
            app_name: "App".to_string(),
            app_icon: String::new(),
            summary: "Build updated".to_string(),
            body: "Still green".to_string(),
            actions: vec![],
            hints: NotificationHints::default(),
            expire_timeout: -1,
        }),
    )
    .unwrap();

    let deadline = Instant::now() + Duration::from_secs(3);
    while bus_state.lock().unwrap().received.len() < 2 {
        assert!(Instant::now() < deadline, "local notify timed out");
        thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(
        bus_state.lock().unwrap().received,
        vec![
            (0, "[dev] Build done".to_string(), "id=100".to_string()),
            (100, "[dev] Build updated".to_string(), "id=100".to_string()),
        ],
    );

    // Native local signal (unknown id 999) is ignored; mapped id 100 relays to remote_id 5.
    {
        let mut guard = bus_state.lock().unwrap();
        guard.signals.push_back(LocalBusSignal::ActionInvoked {
            local_id: 999,
            action_key: "ignore".to_string(),
        });
        guard.signals.push_back(LocalBusSignal::ActionInvoked {
            local_id: 100,
            action_key: "open".to_string(),
        });
    }
    bus_wakeup.write(1).unwrap();
    assert_eq!(
        read_frame(&mut peer).unwrap(),
        Frame::ActionInvoked {
            remote_id: 5,
            action_key: "open".to_string(),
        },
    );

    // CloseNotification(5) closes local 100 and relays NotificationClosed(5, 3).
    write_frame(&mut peer, &Frame::CloseNotification { remote_id: 5 }).unwrap();
    assert_eq!(
        read_frame(&mut peer).unwrap(),
        Frame::NotificationClosed {
            remote_id: 5,
            reason: CLOSE_REASON_CLOSED,
        },
    );
    assert_eq!(bus_state.lock().unwrap().closed_requests, vec![100]);

    // Simulated local daemon failure emits NotificationClosed(remote_id, 4).
    bus_state.lock().unwrap().fail_notify = true;
    write_frame(
        &mut peer,
        &Frame::Notify(NotifyRequest {
            remote_id: 9,
            replaces_remote_id: 0,
            app_name: "App".to_string(),
            app_icon: String::new(),
            summary: "Will fail".to_string(),
            body: String::new(),
            actions: vec![],
            hints: NotificationHints::default(),
            expire_timeout: -1,
        }),
    )
    .unwrap();
    assert_eq!(
        read_frame(&mut peer).unwrap(),
        Frame::NotificationClosed {
            remote_id: 9,
            reason: CLOSE_REASON_UNDEFINED,
        },
    );

    shutdown.write(1).unwrap();
    assert_eq!(client_thread.join().unwrap(), SessionOutcome::Shutdown);
}

struct MockSleepMonitor {
    wakeup: Arc<EventFd>,
    resumed: Arc<AtomicBool>,
}

impl MockSleepMonitor {
    fn new() -> (Self, Arc<EventFd>, Arc<AtomicBool>) {
        let wakeup = Arc::new(
            EventFd::from_value_and_flags(0, EfdFlags::EFD_NONBLOCK | EfdFlags::EFD_CLOEXEC)
                .unwrap(),
        );
        let resumed = Arc::new(AtomicBool::new(false));
        (
            Self {
                wakeup: Arc::clone(&wakeup),
                resumed: Arc::clone(&resumed),
            },
            wakeup,
            resumed,
        )
    }
}

impl SleepResumeMonitor for MockSleepMonitor {
    fn wakeup_fd(&self) -> BorrowedFd<'_> {
        self.wakeup.as_fd()
    }

    fn take_resumed(&mut self) -> bool {
        while self.wakeup.read().is_ok() {}
        self.resumed.swap(false, Ordering::AcqRel)
    }
}

#[cfg_attr(miri, ignore)]
#[test]
fn client_sleep_resume_immediately_probes_with_ping() {
    let (client_stream, mut peer) = UnixStream::pair().unwrap();
    peer.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    let shutdown = Arc::new(
        EventFd::from_value_and_flags(0, EfdFlags::EFD_NONBLOCK | EfdFlags::EFD_CLOEXEC).unwrap(),
    );
    let (mut bus, _bus_wakeup, _bus_state) = MockLocalBus::new();
    let (mut monitor, resume_wakeup, resumed_flag) = MockSleepMonitor::new();

    let cfg = ClientConfig {
        keepalive_interval: Duration::from_secs(60),
        keepalive_timeout: Duration::from_secs(5),
        ..ClientConfig::default()
    };
    let client_shutdown = Arc::clone(&shutdown);
    let client_thread = thread::spawn(move || {
        let mut tray = NoopLocalTrayBus;
        let mut theme = NoopLocalThemeBus;
        run_client_on_stream_with_resume(
            client_stream,
            &cfg,
            &mut bus,
            &mut tray,
            &mut theme,
            client_shutdown.as_fd(),
            Some(&mut monitor),
        )
        .unwrap()
    });

    read_header(&mut peer).unwrap();
    let _ = read_frame(&mut peer).unwrap();
    write_header(&mut peer).unwrap();
    write_frame(
        &mut peer,
        &Frame::ServerHello {
            capabilities: CAP_NOTIFICATIONS,
        },
    )
    .unwrap();
    // Consume initial CapabilitiesUpdate.
    assert!(matches!(
        read_frame(&mut peer).unwrap(),
        Frame::CapabilitiesUpdate { .. }
    ));

    // Signal OS resume from sleep while keepalive_interval is 60s -> client
    // must immediately emit Frame::Ping to probe tunnel liveness.
    let start = Instant::now();
    resumed_flag.store(true, Ordering::Release);
    resume_wakeup.write(1).unwrap();
    assert_eq!(read_frame(&mut peer).unwrap(), Frame::Ping);
    assert!(
        start.elapsed() < Duration::from_secs(1),
        "Resume probe took too long: {:?}",
        start.elapsed(),
    );
    write_frame(&mut peer, &Frame::Pong).unwrap();

    shutdown.write(1).unwrap();
    assert_eq!(client_thread.join().unwrap(), SessionOutcome::Shutdown);
}

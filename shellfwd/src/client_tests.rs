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
use crate::protocol::NotificationHints;
use crate::protocol::NotifyRequest;
use crate::protocol::read_frame;
use crate::protocol::read_header;
use crate::protocol::write_frame;
use crate::protocol::write_header;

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
        run_client_on_stream(client_stream, &cfg, &mut bus, client_shutdown.as_fd()).unwrap()
    });

    // Server side of handshake.
    read_header(&mut peer).unwrap();
    assert_eq!(
        read_frame(&mut peer).unwrap(),
        Frame::ClientHello {
            capabilities: CAP_NOTIFICATIONS,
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
        run_client_on_stream_with_resume(
            client_stream,
            &cfg,
            &mut bus,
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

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

use std::os::fd::AsFd;
use std::os::fd::OwnedFd;
use std::os::unix::net::UnixListener;
use std::os::unix::net::UnixStream;
use std::process;
use std::sync::Arc;
use std::sync::Mutex;
use std::thread;
use std::time::Duration;
use std::time::Instant;

use nix::errno::Errno;
use nix::poll::PollFd;
use nix::poll::PollFlags;
use nix::poll::PollTimeout;
use nix::poll::poll;
use smithay::reexports::wayland_protocols::wp::security_context::v1::server::wp_security_context_manager_v1;
use smithay::reexports::wayland_protocols::wp::security_context::v1::server::wp_security_context_manager_v1::WpSecurityContextManagerV1;
use smithay::reexports::wayland_protocols::wp::security_context::v1::server::wp_security_context_v1;
use smithay::reexports::wayland_protocols::wp::security_context::v1::server::wp_security_context_v1::WpSecurityContextV1;
use smithay::reexports::wayland_server::Client;
use smithay::reexports::wayland_server::DataInit;
use smithay::reexports::wayland_server::Dispatch;
use smithay::reexports::wayland_server::Display;
use smithay::reexports::wayland_server::DisplayHandle;
use smithay::reexports::wayland_server::GlobalDispatch;
use smithay::reexports::wayland_server::New;
use smithay::reexports::wayland_server::backend::ClientData;
use smithay::reexports::wayland_server::backend::ClientId;
use smithay::reexports::wayland_server::backend::DisconnectReason;
use smithay_client_toolkit::reexports::client::Connection;

use super::*;

#[test]
fn test_validate_app_id() {
    assert!(validate_app_id("com.example.App").is_ok());
    assert!(validate_app_id("remote-vm_1").is_ok());
    let max_len = "a".repeat(MAX_SECCTX_APP_ID_LEN);
    assert!(validate_app_id(&max_len).is_ok());

    assert!(validate_app_id("").is_err());
    let too_long = "a".repeat(MAX_SECCTX_APP_ID_LEN + 1);
    assert!(validate_app_id(&too_long).is_err());
    for bad in ["bad\0id", "bad\nid", "bad\rid", "bad\x1fid", "bad\x7fid"] {
        assert!(validate_app_id(bad).is_err(), "expected error for {bad:?}");
    }
}

#[derive(Debug, Eq, PartialEq)]
enum MockEvent {
    CreateListener,
    SandboxEngine(String),
    AppId(String),
    InstanceId(String),
    Commit,
    ContextDestroyed,
    ManagerDestroyed,
    SetupDisconnected,
}

#[derive(Default)]
struct SharedLog {
    events: Vec<MockEvent>,
    committed: bool,
    flushed_after_commit: bool,
    disconnected: bool,
    disconnected_after_commit_flush: bool,
    listen_fd: Option<OwnedFd>,
    close_fd: Option<OwnedFd>,
}

struct MockCompositor {
    log: Arc<Mutex<SharedLog>>,
}

struct MockClientData {
    log: Arc<Mutex<SharedLog>>,
}

impl ClientData for MockClientData {
    fn initialized(&self, _client_id: ClientId) {}

    fn disconnected(&self, _client_id: ClientId, _reason: DisconnectReason) {
        let mut log = self.log.lock().unwrap();
        log.disconnected = true;
        log.disconnected_after_commit_flush = log.flushed_after_commit;
        log.events.push(MockEvent::SetupDisconnected);
    }
}

impl GlobalDispatch<WpSecurityContextManagerV1, ()> for MockCompositor {
    fn bind(
        _state: &mut Self,
        _handle: &DisplayHandle,
        _client: &Client,
        resource: New<WpSecurityContextManagerV1>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl Dispatch<WpSecurityContextManagerV1, ()> for MockCompositor {
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &WpSecurityContextManagerV1,
        request: wp_security_context_manager_v1::Request,
        _data: &(),
        _dhandle: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            wp_security_context_manager_v1::Request::CreateListener {
                id,
                listen_fd,
                close_fd,
            } => {
                data_init.init(id, ());
                let mut log = state.log.lock().unwrap();
                log.listen_fd = Some(listen_fd);
                log.close_fd = Some(close_fd);
                log.events.push(MockEvent::CreateListener);
            },
            wp_security_context_manager_v1::Request::Destroy => {
                state
                    .log
                    .lock()
                    .unwrap()
                    .events
                    .push(MockEvent::ManagerDestroyed);
            },
            _ => unreachable!("unexpected wp_security_context_manager_v1 request"),
        }
    }
}

impl Dispatch<WpSecurityContextV1, ()> for MockCompositor {
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &WpSecurityContextV1,
        request: wp_security_context_v1::Request,
        _data: &(),
        _dhandle: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        let mut log = state.log.lock().unwrap();
        match request {
            wp_security_context_v1::Request::SetSandboxEngine { name } => {
                log.events.push(MockEvent::SandboxEngine(name));
            },
            wp_security_context_v1::Request::SetAppId { app_id } => {
                log.events.push(MockEvent::AppId(app_id));
            },
            wp_security_context_v1::Request::SetInstanceId { instance_id } => {
                log.events.push(MockEvent::InstanceId(instance_id));
            },
            wp_security_context_v1::Request::Commit => {
                log.committed = true;
                log.events.push(MockEvent::Commit);
            },
            wp_security_context_v1::Request::Destroy => {
                log.events.push(MockEvent::ContextDestroyed);
            },
            _ => unreachable!("unexpected wp_security_context_v1 request"),
        }
    }
}

fn poll_flags(fd: std::os::fd::BorrowedFd<'_>, events: PollFlags, timeout_ms: u16) -> PollFlags {
    let mut fds = [PollFd::new(fd, events)];
    loop {
        match poll(&mut fds, PollTimeout::from(timeout_ms)) {
            Ok(_) => return fds[0].revents().unwrap_or(PollFlags::empty()),
            Err(Errno::EINTR) => continue,
            Err(err) => panic!("poll failed: {err}"),
        }
    }
}

fn spawn_mock_compositor(advertise_secctx: bool) -> (UnixStream, thread::JoinHandle<SharedLog>) {
    let (server_sock, client_sock) = UnixStream::pair().unwrap();
    let handle = thread::spawn(move || {
        let log = Arc::new(Mutex::new(SharedLog::default()));
        let mut display: Display<MockCompositor> = Display::new().unwrap();
        if advertise_secctx {
            display
                .handle()
                .create_global::<MockCompositor, WpSecurityContextManagerV1, _>(1, ());
        }
        display
            .handle()
            .insert_client(server_sock, Arc::new(MockClientData { log: log.clone() }))
            .unwrap();

        let mut compositor = MockCompositor { log: log.clone() };
        let poll_fd = display.backend().poll_fd().try_clone_to_owned().unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            let _ = poll_flags(poll_fd.as_fd(), PollFlags::POLLIN, 20);
            let _ = display.dispatch_clients(&mut compositor);
            let _ = display.flush_clients();
            let mut guard = log.lock().unwrap();
            if guard.committed {
                guard.flushed_after_commit = true;
            }
            if guard.disconnected {
                break;
            }
        }
        drop(display);
        drop(compositor);
        Arc::try_unwrap(log)
            .ok()
            .expect("mock compositor still holds log Arc")
            .into_inner()
            .unwrap()
    });
    (client_sock, handle)
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_connect_via_security_context_errors_when_global_missing() {
    let (client_sock, server) = spawn_mock_compositor(false);
    let setup_conn = Connection::from_socket(client_sock).unwrap();
    let err = match connect_via_security_context(setup_conn, "com.example.App") {
        Ok(_) => panic!("expected error when wp_security_context_manager_v1 is absent"),
        Err(err) => err,
    };
    assert!(
        err.to_string().contains("wp_security_context_manager_v1"),
        "unexpected error: {err:#}"
    );
    let log = server.join().unwrap();
    assert!(log.disconnected);
    assert!(log.listen_fd.is_none());
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_connect_via_security_context_roundtrip_and_close_fd_lifetime() {
    let (client_sock, server) = spawn_mock_compositor(true);
    let setup_conn = Connection::from_socket(client_sock).unwrap();
    let (sandboxed_conn, guard) =
        connect_via_security_context(setup_conn, "com.example.App").unwrap();
    let socket_dir = guard.socket_dir.clone();
    let socket_path = guard.socket_path.clone();
    assert!(socket_dir.is_dir());
    assert!(socket_path.exists());

    let log = server.join().unwrap();
    assert_eq!(
        log.events,
        vec![
            MockEvent::CreateListener,
            MockEvent::SandboxEngine("wprs".to_owned()),
            MockEvent::AppId("com.example.App".to_owned()),
            MockEvent::InstanceId(format!("wprsc-{}", process::id())),
            MockEvent::Commit,
            MockEvent::ContextDestroyed,
            MockEvent::ManagerDestroyed,
            MockEvent::SetupDisconnected,
        ]
    );
    assert!(
        log.disconnected_after_commit_flush,
        "setup connection must wait for wl_display.sync flush after commit before disconnecting"
    );

    let listen_fd = log.listen_fd.expect("compositor must receive listen_fd");
    let listener = UnixListener::from(listen_fd);
    let listen_revents = poll_flags(listener.as_fd(), PollFlags::POLLIN, 1000);
    assert!(
        listen_revents.contains(PollFlags::POLLIN),
        "expected sandboxed client connection queued on listen_fd, got {listen_revents:?}"
    );
    let (_accepted, _addr) = listener.accept().unwrap();

    let close_fd = log.close_fd.expect("compositor must receive close_fd");
    let open_revents = poll_flags(close_fd.as_fd(), PollFlags::POLLIN, 0);
    assert!(
        !open_revents.contains(PollFlags::POLLHUP),
        "close_fd must stay open while SecurityContextGuard is alive, got {open_revents:?}"
    );

    drop(guard);
    drop(sandboxed_conn);

    let closed_revents = poll_flags(close_fd.as_fd(), PollFlags::POLLIN, 1000);
    assert!(
        closed_revents.contains(PollFlags::POLLHUP),
        "close_fd must signal POLLHUP once SecurityContextGuard drops, got {closed_revents:?}"
    );
    assert!(!socket_dir.exists());
}

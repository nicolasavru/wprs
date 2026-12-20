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

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process;
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;
use std::time::Instant;

use super::*;
use crate::protocol::HID_REPORT_LEN;
use crate::protocol::HelloMetadata;
use crate::protocol::read_frame;
use crate::protocol::read_header;
use crate::protocol::write_frame;
use crate::protocol::write_header;

static TEST_SEQ: AtomicU64 = AtomicU64::new(1);

fn temp_socket_path(label: &str) -> (PathBuf, PathBuf) {
    let dir = env::temp_dir().join(format!(
        "fidofwd-server-test-{label}-{}-{}",
        process::id(),
        TEST_SEQ.fetch_add(1, Ordering::Relaxed),
    ));
    fs::create_dir_all(&dir).unwrap();
    let sock = dir.join("fidofwd.sock");
    (dir, sock)
}

#[derive(Debug)]
struct MockUhidState {
    specs: Mutex<Vec<UhidDeviceSpec>>,
    host_pipes: Mutex<Vec<UnixStream>>,
    destroyed_count: AtomicU64,
}

#[derive(Debug)]
struct MockUhidFactory {
    state: Arc<MockUhidState>,
}

impl MockUhidFactory {
    fn new() -> (Arc<Self>, Arc<MockUhidState>) {
        let state = Arc::new(MockUhidState {
            specs: Mutex::new(Vec::new()),
            host_pipes: Mutex::new(Vec::new()),
            destroyed_count: AtomicU64::new(0),
        });
        (
            Arc::new(Self {
                state: Arc::clone(&state),
            }),
            state,
        )
    }
}

struct MockUhidDevice {
    device_side: UnixStream,
    destroyed: Arc<AtomicBool>,
    destroyed_count: Arc<MockUhidState>,
}

impl UhidSessionDevice for MockUhidDevice {
    fn poll_fd(&self) -> BorrowedFd<'_> {
        self.device_side.as_fd()
    }

    fn try_read_event(&mut self) -> io::Result<Option<UhidPollEvent>> {
        let mut buf = [0u8; HID_REPORT_LEN];
        match self.device_side.read(&mut buf) {
            Ok(0) => Ok(Some(UhidPollEvent::Closed)),
            Ok(n) if n == HID_REPORT_LEN => Ok(Some(UhidPollEvent::OutputReport(buf))),
            Ok(_) => Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "short mock uhid read",
            )),
            Err(err) if err.kind() == io::ErrorKind::WouldBlock => Ok(None),
            Err(err) => Err(err),
        }
    }

    fn write_input_report(&mut self, report: &[u8; HID_REPORT_LEN]) -> io::Result<()> {
        self.device_side.write_all(report)
    }

    fn destroy(&mut self) -> io::Result<()> {
        if !self.destroyed.swap(true, Ordering::SeqCst) {
            self.destroyed_count
                .destroyed_count
                .fetch_add(1, Ordering::SeqCst);
        }
        Ok(())
    }
}

impl Drop for MockUhidDevice {
    fn drop(&mut self) {
        let _ = self.destroy();
    }
}

impl UhidDeviceFactory for MockUhidFactory {
    type Device = MockUhidDevice;

    fn create_device(&self, spec: &UhidDeviceSpec) -> Result<Self::Device> {
        let (device_side, host_side) = UnixStream::pair()?;
        device_side.set_nonblocking(true)?;
        self.state.specs.lock().unwrap().push(spec.clone());
        self.state.host_pipes.lock().unwrap().push(host_side);
        Ok(MockUhidDevice {
            device_side,
            destroyed: Arc::new(AtomicBool::new(false)),
            destroyed_count: Arc::clone(&self.state),
        })
    }
}

#[test]
fn session_registry_enforces_global_and_per_uid_caps_and_releases() {
    let reg = Arc::new(SessionRegistry::new(3, 2));

    let p1 = reg.try_acquire(1000).unwrap();
    let p2 = reg.try_acquire(1000).unwrap();
    assert_eq!(
        reg.try_acquire(1000).unwrap_err(),
        SessionLimitError::PerUidLimitReached { uid: 1000, max: 2 },
    );

    let p3 = reg.try_acquire(1001).unwrap();
    assert_eq!(
        reg.try_acquire(1002).unwrap_err(),
        SessionLimitError::GlobalLimitReached { max: 3 },
    );
    assert_eq!(reg.snapshot(1000), (3, 2));
    assert_eq!(reg.snapshot(1001), (3, 1));

    drop(p1);
    assert_eq!(reg.snapshot(1000), (2, 1));
    let p4 = reg.try_acquire(1000).unwrap();
    assert_eq!(reg.snapshot(1000), (3, 2));

    drop(p2);
    drop(p3);
    drop(p4);
    assert_eq!(reg.snapshot(1000), (0, 0));
}

#[cfg_attr(miri, ignore)]
#[test]
fn extract_peer_credentials_matches_current_process() {
    let (a, _b) = UnixStream::pair().unwrap();
    let creds = extract_peer_credentials(&a).unwrap();
    assert_eq!(creds.uid, nix::unistd::getuid().as_raw());
    assert_eq!(creds.gid, nix::unistd::getgid().as_raw());
    assert_eq!(creds.pid, process::id() as i32);
}

#[cfg_attr(miri, ignore)]
#[test]
fn server_forwards_bidirectional_reports_enforces_caps_and_cleans_up() {
    let (dir, sock_path) = temp_socket_path("bidi");
    let listener = UnixListener::bind(&sock_path).unwrap();
    let (factory, state) = MockUhidFactory::new();
    let shutdown = Arc::new(
        EventFd::from_value_and_flags(0, EfdFlags::EFD_NONBLOCK | EfdFlags::EFD_CLOEXEC).unwrap(),
    );
    let shutdown_server = Arc::clone(&shutdown);

    let server_handle = thread::spawn(move || {
        run_server(
            listener,
            ServerConfig {
                max_sessions: 4,
                max_sessions_per_uid: 1,
            },
            factory,
            shutdown_server.as_fd(),
        )
        .unwrap();
    });

    // Client 1: pipeline Hello + Ping in one write and verify DeviceReady + Pong.
    let mut client1 = UnixStream::connect(&sock_path).unwrap();
    client1
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    let mut initial = Vec::from(MAGIC_HEADER.as_slice());
    initial.extend_from_slice(
        &encode_frame_vec(&Frame::Hello(HelloMetadata::new(
            Some("Test Security Key"),
            Some((0x1050, 0x0407)),
        )))
        .unwrap(),
    );
    initial.extend_from_slice(&encode_frame_vec(&Frame::Ping).unwrap());
    client1.write_all(&initial).unwrap();

    read_header(&mut client1).unwrap();
    assert_eq!(read_frame(&mut client1).unwrap(), Frame::DeviceReady);
    assert_eq!(read_frame(&mut client1).unwrap(), Frame::Pong);

    // Client 2 from the same UID must hit per-UID cap (1) and get Frame::Error.
    let mut client2 = UnixStream::connect(&sock_path).unwrap();
    client2
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    read_header(&mut client2).unwrap();
    assert!(matches!(read_frame(&mut client2).unwrap(), Frame::Error(_)));
    drop(client2);

    // Verify peer credentials & metadata propagated to UhidDeviceFactory.
    {
        let specs = state.specs.lock().unwrap();
        assert_eq!(specs.len(), 1);
        assert_eq!(specs[0].product_name, "Test Security Key");
        assert_eq!(specs[0].vendor_id, 0x1050);
        assert_eq!(specs[0].product_id, 0x0407);
        assert_eq!(specs[0].peer_uid, nix::unistd::getuid().as_raw());
    }

    // Remote host writes HID OUT report -> client receives Frame::HidOut.
    let mut host_pipe = state.host_pipes.lock().unwrap().remove(0);
    host_pipe
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    let out_pkt = [0x42u8; HID_REPORT_LEN];
    host_pipe.write_all(&out_pkt).unwrap();
    assert_eq!(read_frame(&mut client1).unwrap(), Frame::HidOut(out_pkt));

    // Client writes Frame::HidIn -> remote host reads exact 64-byte report.
    let in_pkt = [0x99u8; HID_REPORT_LEN];
    write_frame(&mut client1, &Frame::HidIn(in_pkt)).unwrap();
    let mut got_in = [0u8; HID_REPORT_LEN];
    host_pipe.read_exact(&mut got_in).unwrap();
    assert_eq!(got_in, in_pkt);

    // Trigger shutdown while client1 is still connected -> server tears down
    // UHID device and exits cleanly.
    shutdown.write(1).unwrap();
    server_handle.join().unwrap();
    assert_eq!(state.destroyed_count.load(Ordering::SeqCst), 1);

    drop(client1);
    drop(host_pipe);
    fs::remove_dir_all(&dir).unwrap();
}

#[cfg_attr(miri, ignore)]
#[test]
fn server_releases_slot_immediately_after_client_disconnect() {
    let (dir, sock_path) = temp_socket_path("release");
    let listener = UnixListener::bind(&sock_path).unwrap();
    let (factory, state) = MockUhidFactory::new();
    let shutdown = Arc::new(
        EventFd::from_value_and_flags(0, EfdFlags::EFD_NONBLOCK | EfdFlags::EFD_CLOEXEC).unwrap(),
    );
    let shutdown_server = Arc::clone(&shutdown);

    let server_handle = thread::spawn(move || {
        run_server(
            listener,
            ServerConfig {
                max_sessions: 1,
                max_sessions_per_uid: 1,
            },
            factory,
            shutdown_server.as_fd(),
        )
        .unwrap();
    });

    // First session connects and then disconnects.
    {
        let mut c1 = UnixStream::connect(&sock_path).unwrap();
        c1.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        write_header(&mut c1).unwrap();
        write_frame(&mut c1, &Frame::Hello(HelloMetadata::default())).unwrap();
        read_header(&mut c1).unwrap();
        assert_eq!(read_frame(&mut c1).unwrap(), Frame::DeviceReady);
    }

    // Wait briefly for the first session thread to observe EOF and release its slot.
    let deadline = Instant::now() + Duration::from_secs(2);
    while state.destroyed_count.load(Ordering::SeqCst) < 1 && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(state.destroyed_count.load(Ordering::SeqCst), 1);

    // Second session must succeed cleanly now that slot is free.
    let mut c2 = UnixStream::connect(&sock_path).unwrap();
    c2.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    write_header(&mut c2).unwrap();
    write_frame(&mut c2, &Frame::Hello(HelloMetadata::default())).unwrap();
    read_header(&mut c2).unwrap();
    assert_eq!(read_frame(&mut c2).unwrap(), Frame::DeviceReady);

    shutdown.write(1).unwrap();
    server_handle.join().unwrap();
    assert_eq!(state.destroyed_count.load(Ordering::SeqCst), 2);
    fs::remove_dir_all(&dir).unwrap();
}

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

//! Full end-to-end integration tests running real `fidofwdd` (`run_server`)
//! and `fidofwd` (`run_client`) over Unix domain sockets with mock UHID and
//! mock physical HID backends.

use std::env;
use std::fs;
use std::io;
use std::io::Read;
use std::io::Write;
use std::os::fd::AsFd;
use std::os::fd::BorrowedFd;
use std::os::unix::net::UnixListener;
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::process;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;
use std::thread;
use std::time::Duration;
use std::time::Instant;

use anyhow::Result;
use anyhow::bail;
use ciborium::Value;
use fidofwd::client::ClientConfig;
use fidofwd::client::run_client;
use fidofwd::ctaphid::CTAPHID_CANCEL;
use fidofwd::ctaphid::CTAPHID_CBOR;
use fidofwd::ctaphid::CTAPHID_ERR_INVALID_CMD;
use fidofwd::ctaphid::CTAPHID_ERR_OTHER;
use fidofwd::ctaphid::CTAPHID_ERROR;
use fidofwd::ctaphid::CTAPHID_KEEPALIVE;
use fidofwd::ctaphid::CTAPHID_LOCK;
use fidofwd::ctaphid::CTAPHID_VENDOR_FIRST;
use fidofwd::ctaphid::CommandPolicy;
use fidofwd::ctaphid::KEEPALIVE_STATUS_UPNEEDED;
use fidofwd::ctaphid::build_cancel_packet;
use fidofwd::ctaphid::extract_cid;
use fidofwd::hid::FIDO_USAGE;
use fidofwd::hid::FIDO_USAGE_PAGE;
use fidofwd::hid::HidBackend;
use fidofwd::hid::HidDeviceHandle;
use fidofwd::hid::HidDeviceMetadata;
use fidofwd::prompt::PromptController;
use fidofwd::prompt::PromptRequest;
use fidofwd::protocol::HID_REPORT_LEN;
use fidofwd::server::ServerConfig;
use fidofwd::server::run_server;
use fidofwd::uhid::UhidDeviceFactory;
use fidofwd::uhid::UhidDeviceSpec;
use fidofwd::uhid::UhidPollEvent;
use fidofwd::uhid::UhidSessionDevice;
use nix::sys::eventfd::EfdFlags;
use nix::sys::eventfd::EventFd;

static TEST_SEQ: AtomicU64 = AtomicU64::new(1);

fn temp_socket(label: &str) -> (PathBuf, PathBuf) {
    let dir = env::temp_dir().join(format!(
        "fidofwd-e2e-{label}-{}-{}",
        process::id(),
        TEST_SEQ.fetch_add(1, Ordering::Relaxed),
    ));
    fs::create_dir_all(&dir).unwrap();
    let sock = dir.join("fidofwdd.sock");
    (dir, sock)
}

struct MockUhidState {
    host_pipe: Mutex<Option<UnixStream>>,
    created_spec: Mutex<Option<UhidDeviceSpec>>,
    destroyed: AtomicBool,
}

struct MockUhidFactory {
    state: Arc<MockUhidState>,
}

struct MockUhidDevice {
    device_side: UnixStream,
    state: Arc<MockUhidState>,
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
            Ok(_) => Err(io::Error::new(io::ErrorKind::UnexpectedEof, "short read")),
            Err(err) if err.kind() == io::ErrorKind::WouldBlock => Ok(None),
            Err(err) => Err(err),
        }
    }

    fn write_input_report(&mut self, report: &[u8; HID_REPORT_LEN]) -> io::Result<()> {
        self.device_side.write_all(report)
    }

    fn destroy(&mut self) -> io::Result<()> {
        self.state.destroyed.store(true, Ordering::SeqCst);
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
        *self.state.created_spec.lock().unwrap() = Some(spec.clone());
        *self.state.host_pipe.lock().unwrap() = Some(host_side);
        Ok(MockUhidDevice {
            device_side,
            state: Arc::clone(&self.state),
        })
    }
}

#[derive(Default)]
struct FakeKeyState {
    plugged: AtomicBool,
    received: Mutex<Vec<[u8; HID_REPORT_LEN]>>,
    outgoing: Mutex<Vec<[u8; HID_REPORT_LEN]>>,
}

struct FakeHidBackend {
    key: Arc<FakeKeyState>,
}

struct FakeHidDevice {
    key: Arc<FakeKeyState>,
    meta: HidDeviceMetadata,
}

impl HidDeviceHandle for FakeHidDevice {
    fn write_report(&mut self, report: &[u8; HID_REPORT_LEN]) -> io::Result<()> {
        if !self.key.plugged.load(Ordering::SeqCst) {
            return Err(io::Error::new(io::ErrorKind::BrokenPipe, "key unplugged"));
        }
        self.key.received.lock().unwrap().push(*report);
        Ok(())
    }

    fn read_report(&mut self, timeout: Duration) -> io::Result<Option<[u8; HID_REPORT_LEN]>> {
        if !self.key.plugged.load(Ordering::SeqCst) {
            return Err(io::Error::new(io::ErrorKind::BrokenPipe, "key unplugged"));
        }
        let mut q = self.key.outgoing.lock().unwrap();
        if !q.is_empty() {
            return Ok(Some(q.remove(0)));
        }
        drop(q);
        thread::sleep(timeout.min(Duration::from_millis(2)));
        Ok(None)
    }

    fn metadata(&self) -> &HidDeviceMetadata {
        &self.meta
    }
}

impl HidBackend for FakeHidBackend {
    type Device = FakeHidDevice;

    fn enumerate_fido_devices(
        &mut self,
        _device_path_filter: Option<&str>,
    ) -> Result<Vec<HidDeviceMetadata>> {
        if !self.key.plugged.load(Ordering::SeqCst) {
            return Ok(Vec::new());
        }
        Ok(vec![HidDeviceMetadata {
            path: "/dev/hidraw7".to_string(),
            vendor_id: 0x1050,
            product_id: 0x0407,
            usage_page: FIDO_USAGE_PAGE,
            usage: FIDO_USAGE,
            product_string: Some("YubiKey 5C NFC".to_string()),
            serial_number: Some("YK-555".to_string()),
            sysfs_uniq: None,
        }])
    }

    fn open_device(&mut self, metadata: &HidDeviceMetadata) -> Result<Self::Device> {
        if !self.key.plugged.load(Ordering::SeqCst) {
            bail!("not plugged in");
        }
        Ok(FakeHidDevice {
            key: Arc::clone(&self.key),
            meta: metadata.clone(),
        })
    }
}

#[derive(Default)]
struct RecordingPromptState {
    shown: Mutex<Vec<PromptRequest>>,
    open: AtomicBool,
    cancel_cb: Mutex<Option<Box<dyn FnOnce() + Send>>>,
}

struct RecordingPrompt {
    state: Arc<RecordingPromptState>,
}

impl PromptController for RecordingPrompt {
    fn show(&mut self, request: PromptRequest, on_cancel: Box<dyn FnOnce() + Send>) {
        self.state.shown.lock().unwrap().push(request);
        self.state.open.store(true, Ordering::SeqCst);
        *self.state.cancel_cb.lock().unwrap() = Some(on_cancel);
    }

    fn close(&mut self) {
        self.state.open.store(false, Ordering::SeqCst);
        *self.state.cancel_cb.lock().unwrap() = None;
    }
}

fn fragment_ctaphid(cid: u32, cmd: u8, payload: &[u8]) -> Vec<[u8; HID_REPORT_LEN]> {
    let mut packets = Vec::new();
    let mut init = [0u8; HID_REPORT_LEN];
    init[0..4].copy_from_slice(&cid.to_be_bytes());
    init[4] = cmd;
    init[5..7].copy_from_slice(&(payload.len() as u16).to_be_bytes());
    let first = payload.len().min(57);
    init[7..7 + first].copy_from_slice(&payload[..first]);
    packets.push(init);

    let mut offset = first;
    let mut seq = 0u8;
    while offset < payload.len() {
        let mut cont = [0u8; HID_REPORT_LEN];
        cont[0..4].copy_from_slice(&cid.to_be_bytes());
        cont[4] = seq;
        let chunk = (payload.len() - offset).min(59);
        cont[5..5 + chunk].copy_from_slice(&payload[offset..offset + chunk]);
        packets.push(cont);
        offset += chunk;
        seq += 1;
    }
    packets
}

fn wait_until<F: Fn() -> bool>(timeout: Duration, cond: F) {
    let deadline = Instant::now() + timeout;
    while !cond() {
        assert!(Instant::now() < deadline, "timed out waiting for condition");
        thread::sleep(Duration::from_millis(5));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn end_to_end_make_credential_keepalive_cancel_and_unplug() {
        let (dir, sock_path) = temp_socket("full");
        let listener = UnixListener::bind(&sock_path).unwrap();

        let uhid_state = Arc::new(MockUhidState {
            host_pipe: Mutex::new(None),
            created_spec: Mutex::new(None),
            destroyed: AtomicBool::new(false),
        });
        let factory = Arc::new(MockUhidFactory {
            state: Arc::clone(&uhid_state),
        });

        let server_shutdown = Arc::new(
            EventFd::from_value_and_flags(0, EfdFlags::EFD_NONBLOCK | EfdFlags::EFD_CLOEXEC)
                .unwrap(),
        );
        let server_shut_clone = Arc::clone(&server_shutdown);
        let server_thread = thread::spawn(move || {
            run_server(
                listener,
                ServerConfig::default(),
                factory,
                server_shut_clone.as_fd(),
            )
            .unwrap();
        });

        let key_state = Arc::new(FakeKeyState::default());
        key_state.plugged.store(true, Ordering::SeqCst);
        let prompt_state = Arc::new(RecordingPromptState::default());
        let client_shutdown = Arc::new(
            EventFd::from_value_and_flags(0, EfdFlags::EFD_NONBLOCK | EfdFlags::EFD_CLOEXEC)
                .unwrap(),
        );

        let client_sock = sock_path;
        let client_key = Arc::clone(&key_state);
        let client_prompt = Arc::clone(&prompt_state);
        let client_shut_clone = Arc::clone(&client_shutdown);
        let client_thread = thread::spawn(move || {
            run_client(
                &client_sock,
                ClientConfig {
                    command_policy: CommandPolicy {
                        allow_client_pin: true,
                        allow_admin_commands: false,
                    },
                    ..ClientConfig::default()
                },
                FakeHidBackend { key: client_key },
                RecordingPrompt {
                    state: client_prompt,
                },
                client_shut_clone.as_fd(),
            )
            .unwrap();
        });

        // Wait for virtual UHID device creation on server side.
        wait_until(Duration::from_secs(3), || {
            uhid_state.host_pipe.lock().unwrap().is_some()
        });
        let spec = uhid_state.created_spec.lock().unwrap().clone().unwrap();
        assert_eq!(spec.product_name, "YubiKey 5C NFC");
        assert_eq!(spec.vendor_id, 0x1050);
        assert_eq!(spec.product_id, 0x0407);

        let mut host = uhid_state.host_pipe.lock().unwrap().take().unwrap();
        host.set_read_timeout(Some(Duration::from_secs(5))).unwrap();

        // 1. Multi-packet MakeCredential opens prompt with rpId + user name and
        // auto-closes only on the final packet of a multi-packet response.
        let mut make_cred = vec![0x01u8];
        ciborium::into_writer(
            &Value::Map(vec![
                (Value::Integer(1.into()), Value::Bytes(vec![0xAA; 32])),
                (
                    Value::Integer(2.into()),
                    Value::Map(vec![(
                        Value::Text("id".to_string()),
                        Value::Text("passkeys.example.org".to_string()),
                    )]),
                ),
                (
                    Value::Integer(3.into()),
                    Value::Map(vec![
                        (Value::Text("id".to_string()), Value::Bytes(vec![1, 2, 3])),
                        (
                            Value::Text("name".to_string()),
                            Value::Text("bob@example.org".to_string()),
                        ),
                    ]),
                ),
            ]),
            &mut make_cred,
        )
        .unwrap();
        let req_pkts = fragment_ctaphid(0x0001_0001, CTAPHID_CBOR, &make_cred);
        assert!(req_pkts.len() >= 2);
        for pkt in &req_pkts {
            host.write_all(pkt).unwrap();
        }

        wait_until(Duration::from_secs(3), || {
            prompt_state.open.load(Ordering::SeqCst)
        });
        {
            let shown = prompt_state.shown.lock().unwrap();
            assert_eq!(shown.len(), 1);
            assert_eq!(shown[0].rp_id.as_deref(), Some("passkeys.example.org"));
            assert_eq!(
                shown[0].subtitle.as_deref(),
                Some("Register: bob@example.org"),
            );
        }

        let resp_pkts = fragment_ctaphid(0x0001_0001, CTAPHID_CBOR, &[0x00; 130]);
        assert_eq!(resp_pkts.len(), 3);
        key_state
            .outgoing
            .lock()
            .unwrap()
            .extend_from_slice(&resp_pkts);
        for expected in &resp_pkts {
            let mut got = [0u8; HID_REPORT_LEN];
            host.read_exact(&mut got).unwrap();
            assert_eq!(&got, expected);
        }
        wait_until(Duration::from_secs(3), || {
            !prompt_state.open.load(Ordering::SeqCst)
        });

        // 2a. Disallowed admin/vendor commands (Reset, LOCK, vendor 0xC0) are
        // rejected locally with CTAPHID_ERR_INVALID_CMD without touching the key.
        let writes_before_reject = key_state.received.lock().unwrap().len();
        for (cid, cmd, payload) in [
            (0x0002_0001, CTAPHID_CBOR, &[0x07u8][..]),
            (0x0002_0003, CTAPHID_LOCK, &[0x01u8][..]),
            (0x0002_0004, CTAPHID_VENDOR_FIRST, &[0x00u8][..]),
        ] {
            let blocked_pkt = fragment_ctaphid(cid, cmd, payload)[0];
            host.write_all(&blocked_pkt).unwrap();
            let mut err_pkt = [0u8; HID_REPORT_LEN];
            host.read_exact(&mut err_pkt).unwrap();
            assert_eq!(extract_cid(&err_pkt), cid);
            assert_eq!(err_pkt[4], CTAPHID_ERROR);
            assert_eq!(err_pkt[7], CTAPHID_ERR_INVALID_CMD);
        }
        assert_eq!(
            key_state.received.lock().unwrap().len(),
            writes_before_reject
        );

        // 2b. With `allow_client_pin: true`, ClientPIN stays silent until
        // KEEPALIVE(UPNEEDED), then user Cancel delivers CTAPHID_CANCEL.
        let pin_pkt = fragment_ctaphid(0x0002_0002, CTAPHID_CBOR, &[0x06])[0];
        host.write_all(&pin_pkt).unwrap();
        wait_until(Duration::from_secs(3), || {
            key_state
                .received
                .lock()
                .unwrap()
                .iter()
                .any(|p| extract_cid(p) == 0x0002_0002)
        });
        assert!(!prompt_state.open.load(Ordering::SeqCst));

        let keepalive =
            fragment_ctaphid(0x0002_0002, CTAPHID_KEEPALIVE, &[KEEPALIVE_STATUS_UPNEEDED])[0];
        key_state.outgoing.lock().unwrap().push(keepalive);
        let mut got_ka = [0u8; HID_REPORT_LEN];
        host.read_exact(&mut got_ka).unwrap();
        assert_eq!(got_ka, keepalive);
        wait_until(Duration::from_secs(3), || {
            prompt_state.open.load(Ordering::SeqCst)
        });

        let cancel_cb = prompt_state.cancel_cb.lock().unwrap().take().unwrap();
        cancel_cb();
        let expected_cancel = build_cancel_packet(0x0002_0002);
        wait_until(Duration::from_secs(3), || {
            key_state
                .received
                .lock()
                .unwrap()
                .iter()
                .any(|p| p[4] == CTAPHID_CANCEL && *p == expected_cancel)
        });
        wait_until(Duration::from_secs(3), || {
            !prompt_state.open.load(Ordering::SeqCst)
        });

        // 3. Unplug physical key -> next HidOut gets CTAPHID_ERROR(ERR_OTHER).
        key_state.plugged.store(false, Ordering::SeqCst);
        thread::sleep(Duration::from_millis(30));
        let orphan_pkt = fragment_ctaphid(0x0003_0003, CTAPHID_CBOR, &[0x04])[0];
        host.write_all(&orphan_pkt).unwrap();
        let mut err_pkt = [0u8; HID_REPORT_LEN];
        host.read_exact(&mut err_pkt).unwrap();
        assert_eq!(extract_cid(&err_pkt), 0x0003_0003);
        assert_eq!(err_pkt[4], CTAPHID_ERROR);
        assert_eq!(err_pkt[7], CTAPHID_ERR_OTHER);

        // 4. Clean shutdown tears down both client and server UHID device.
        client_shutdown.write(1).unwrap();
        client_thread.join().unwrap();
        wait_until(Duration::from_secs(3), || {
            uhid_state.destroyed.load(Ordering::SeqCst)
        });

        server_shutdown.write(1).unwrap();
        server_thread.join().unwrap();
        fs::remove_dir_all(&dir).unwrap();
    }
}

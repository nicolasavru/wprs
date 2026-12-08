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

use std::sync::Mutex;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;

use ciborium::Value;

use super::*;
use crate::ctaphid::CTAPHID_CBOR;
use crate::ctaphid::CTAPHID_ERROR;
use crate::hid::FIDO_USAGE;
use crate::hid::FIDO_USAGE_PAGE;
use crate::hid::HidDeviceMetadata;
use crate::protocol::read_frame;
use crate::protocol::read_header;
use crate::protocol::write_frame;
use crate::protocol::write_header;

#[derive(Debug, Default)]
struct MockHidControl {
    plugged_in: AtomicBool,
    fail_reads: AtomicBool,
    received_writes: Mutex<Vec<[u8; HID_REPORT_LEN]>>,
    queued_reads: Mutex<Vec<[u8; HID_REPORT_LEN]>>,
}

struct MockHidBackend {
    ctrl: Arc<MockHidControl>,
}

struct MockHidDevice {
    ctrl: Arc<MockHidControl>,
    meta: HidDeviceMetadata,
}

impl HidDeviceHandle for MockHidDevice {
    fn write_report(&mut self, report: &[u8; HID_REPORT_LEN]) -> io::Result<()> {
        if !self.ctrl.plugged_in.load(Ordering::SeqCst) {
            return Err(io::Error::new(io::ErrorKind::BrokenPipe, "unplugged"));
        }
        self.ctrl.received_writes.lock().unwrap().push(*report);
        Ok(())
    }

    fn read_report(&mut self, timeout: Duration) -> io::Result<Option<[u8; HID_REPORT_LEN]>> {
        if !self.ctrl.plugged_in.load(Ordering::SeqCst)
            || self.ctrl.fail_reads.load(Ordering::SeqCst)
        {
            return Err(io::Error::new(io::ErrorKind::BrokenPipe, "unplugged"));
        }
        let mut queue = self.ctrl.queued_reads.lock().unwrap();
        if !queue.is_empty() {
            return Ok(Some(queue.remove(0)));
        }
        drop(queue);
        thread::sleep(timeout.min(Duration::from_millis(2)));
        Ok(None)
    }

    fn metadata(&self) -> &HidDeviceMetadata {
        &self.meta
    }
}

impl HidBackend for MockHidBackend {
    type Device = MockHidDevice;

    fn enumerate_fido_devices(
        &mut self,
        _device_path_filter: Option<&str>,
    ) -> Result<Vec<HidDeviceMetadata>> {
        if !self.ctrl.plugged_in.load(Ordering::SeqCst) {
            return Ok(Vec::new());
        }
        Ok(vec![HidDeviceMetadata {
            path: "/dev/hidraw9".to_string(),
            vendor_id: 0x1050,
            product_id: 0x0407,
            usage_page: FIDO_USAGE_PAGE,
            usage: FIDO_USAGE,
            product_string: Some("Mock FIDO Key".to_string()),
            serial_number: Some("MOCK-1".to_string()),
            sysfs_uniq: None,
        }])
    }

    fn open_device(&mut self, metadata: &HidDeviceMetadata) -> Result<Self::Device> {
        if !self.ctrl.plugged_in.load(Ordering::SeqCst) {
            bail!("device not present");
        }
        Ok(MockHidDevice {
            ctrl: Arc::clone(&self.ctrl),
            meta: metadata.clone(),
        })
    }
}

struct MockPromptLog {
    shown: Mutex<Vec<PromptRequest>>,
    closes: Mutex<usize>,
    pending_cancel: Mutex<Option<Box<dyn FnOnce() + Send>>>,
}

impl MockPromptLog {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            shown: Mutex::new(Vec::new()),
            closes: Mutex::new(0),
            pending_cancel: Mutex::new(None),
        })
    }

    fn trigger_cancel(&self) {
        if let Some(cb) = self.pending_cancel.lock().unwrap().take() {
            cb();
        }
    }
}

struct MockPromptController {
    log: Arc<MockPromptLog>,
}

impl PromptController for MockPromptController {
    fn show(&mut self, request: PromptRequest, on_cancel: Box<dyn FnOnce() + Send>) {
        self.log.shown.lock().unwrap().push(request);
        *self.log.pending_cancel.lock().unwrap() = Some(on_cancel);
    }

    fn close(&mut self) {
        *self.log.closes.lock().unwrap() += 1;
        *self.log.pending_cancel.lock().unwrap() = None;
    }
}

fn build_get_assertion_packet(cid: u32, rp_id: &str, up: Option<bool>) -> [u8; HID_REPORT_LEN] {
    let mut entries = vec![(Value::Integer(1.into()), Value::Text(rp_id.to_string()))];
    if let Some(up_flag) = up {
        entries.push((
            Value::Integer(5.into()),
            Value::Map(vec![(Value::Text("up".to_string()), Value::Bool(up_flag))]),
        ));
    }
    let mut payload = vec![0x02u8]; // authenticatorGetAssertion
    ciborium::into_writer(&Value::Map(entries), &mut payload).unwrap();
    assert!(payload.len() <= 57);

    let mut pkt = [0u8; HID_REPORT_LEN];
    pkt[0..4].copy_from_slice(&cid.to_be_bytes());
    pkt[4] = CTAPHID_CBOR;
    pkt[5..7].copy_from_slice(&(payload.len() as u16).to_be_bytes());
    pkt[7..7 + payload.len()].copy_from_slice(&payload);
    pkt
}

#[cfg_attr(miri, ignore)]
#[test]
fn client_handles_hotplug_prompt_cancel_and_response_close() {
    let (mut server_stream, client_stream) = UnixStream::pair().unwrap();
    server_stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();

    let ctrl = Arc::new(MockHidControl::default());
    let prompt_log = MockPromptLog::new();
    let shutdown = Arc::new(
        EventFd::from_value_and_flags(0, EfdFlags::EFD_NONBLOCK | EfdFlags::EFD_CLOEXEC).unwrap(),
    );

    let client_ctrl = Arc::clone(&ctrl);
    let client_prompt = Arc::clone(&prompt_log);
    let client_shutdown = Arc::clone(&shutdown);
    let handle = thread::spawn(move || {
        run_client_on_stream(
            client_stream,
            ClientConfig::default(),
            MockHidBackend { ctrl: client_ctrl },
            MockPromptController { log: client_prompt },
            client_shutdown.as_fd(),
        )
        .unwrap();
    });

    // Server reads Hello and responds DeviceReady.
    read_header(&mut server_stream).unwrap();
    let Frame::Hello(hello) = read_frame(&mut server_stream).unwrap() else {
        panic!("expected Hello");
    };
    assert_eq!(hello.vid_pid, None); // no key plugged in yet
    write_header(&mut server_stream).unwrap();
    write_frame(&mut server_stream, &Frame::DeviceReady).unwrap();

    // 1. With no key plugged in, HidOut returns CTAPHID_ERROR(ERR_OTHER).
    let pkt1 = build_get_assertion_packet(0x1111_2222, "github.com", None);
    write_frame(&mut server_stream, &Frame::HidOut(pkt1)).unwrap();
    let Frame::HidIn(err_resp) = read_frame(&mut server_stream).unwrap() else {
        panic!("expected HidIn error response");
    };
    assert_eq!(extract_cid(&err_resp), 0x1111_2222);
    assert_eq!(err_resp[4], CTAPHID_ERROR);
    assert_eq!(err_resp[7], CTAPHID_ERR_OTHER);

    // 2. Plug in physical key and send silent pre-flight (`up = false`) -> NO prompt.
    ctrl.plugged_in.store(true, Ordering::SeqCst);
    let silent_pkt = build_get_assertion_packet(0x3333_4444, "silent.example", Some(false));
    let before_shows = prompt_log.shown.lock().unwrap().len();
    write_frame(&mut server_stream, &Frame::HidOut(silent_pkt)).unwrap();
    let deadline = Instant::now() + Duration::from_secs(2);
    while ctrl.received_writes.lock().unwrap().is_empty() && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(ctrl.received_writes.lock().unwrap().len(), 1);
    assert_eq!(prompt_log.shown.lock().unwrap().len(), before_shows);

    // 3. Send real GetAssertion -> prompt shows rpId; clicking Cancel sends CTAPHID_CANCEL.
    let real_pkt = build_get_assertion_packet(0x5555_6666, "login.example.com", None);
    write_frame(&mut server_stream, &Frame::HidOut(real_pkt)).unwrap();
    let deadline = Instant::now() + Duration::from_secs(2);
    while prompt_log.shown.lock().unwrap().len() == before_shows && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(5));
    }
    let last_shown = prompt_log.shown.lock().unwrap().last().unwrap().clone();
    assert_eq!(last_shown.cid, 0x5555_6666);
    assert_eq!(last_shown.rp_id.as_deref(), Some("login.example.com"));

    prompt_log.trigger_cancel();
    let deadline = Instant::now() + Duration::from_secs(2);
    while ctrl.received_writes.lock().unwrap().len() < 3 && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(5));
    }
    let writes = ctrl.received_writes.lock().unwrap().clone();
    assert_eq!(writes[2], build_cancel_packet(0x5555_6666));

    // 4. Another GetAssertion followed by key CBOR response auto-closes prompt.
    let closes_before = *prompt_log.closes.lock().unwrap();
    let pkt4 = build_get_assertion_packet(0x7777_8888, "ok.example.com", None);
    write_frame(&mut server_stream, &Frame::HidOut(pkt4)).unwrap();
    let deadline = Instant::now() + Duration::from_secs(2);
    while ctrl.received_writes.lock().unwrap().len() < 4 && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(5));
    }
    let mut ok_resp = [0u8; HID_REPORT_LEN];
    ok_resp[0..4].copy_from_slice(&0x7777_8888u32.to_be_bytes());
    ok_resp[4] = CTAPHID_CBOR;
    ok_resp[5..7].copy_from_slice(&1u16.to_be_bytes());
    ok_resp[7] = 0x00;
    ctrl.queued_reads.lock().unwrap().push(ok_resp);

    assert_eq!(
        read_frame(&mut server_stream).unwrap(),
        Frame::HidIn(ok_resp)
    );
    assert!(*prompt_log.closes.lock().unwrap() > closes_before);

    shutdown.write(1).unwrap();
    handle.join().unwrap();
}

#[cfg_attr(miri, ignore)]
#[test]
fn client_prompt_delay_suppresses_fast_responses_and_shows_slow_ones() {
    let (mut server_stream, client_stream) = UnixStream::pair().unwrap();
    server_stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();

    let ctrl = Arc::new(MockHidControl::default());
    ctrl.plugged_in.store(true, Ordering::SeqCst);
    let prompt_log = MockPromptLog::new();
    let shutdown = Arc::new(
        EventFd::from_value_and_flags(0, EfdFlags::EFD_NONBLOCK | EfdFlags::EFD_CLOEXEC).unwrap(),
    );

    let client_ctrl = Arc::clone(&ctrl);
    let client_prompt = Arc::clone(&prompt_log);
    let client_shutdown = Arc::clone(&shutdown);
    let handle = thread::spawn(move || {
        run_client_on_stream(
            client_stream,
            ClientConfig {
                enable_prompt: true,
                prompt_delay: Duration::from_millis(80),
                device_path_filter: None,
            },
            MockHidBackend { ctrl: client_ctrl },
            MockPromptController { log: client_prompt },
            client_shutdown.as_fd(),
        )
        .unwrap();
    });

    read_header(&mut server_stream).unwrap();
    assert!(matches!(
        read_frame(&mut server_stream).unwrap(),
        Frame::Hello(_)
    ));
    write_header(&mut server_stream).unwrap();
    write_frame(&mut server_stream, &Frame::DeviceReady).unwrap();

    // Fast response before 80ms delay -> prompt never opens.
    let mut fast_resp = [0u8; HID_REPORT_LEN];
    fast_resp[0..4].copy_from_slice(&0x00AA_0001u32.to_be_bytes());
    fast_resp[4] = CTAPHID_CBOR;
    fast_resp[5..7].copy_from_slice(&1u16.to_be_bytes());
    ctrl.queued_reads.lock().unwrap().push(fast_resp);

    let fast_pkt = build_get_assertion_packet(0x00AA_0001, "fast.example.com", None);
    write_frame(&mut server_stream, &Frame::HidOut(fast_pkt)).unwrap();
    assert_eq!(
        read_frame(&mut server_stream).unwrap(),
        Frame::HidIn(fast_resp),
    );
    assert!(prompt_log.shown.lock().unwrap().is_empty());

    // Slow request exceeding 80ms delay -> prompt opens with rpId.
    let slow_pkt = build_get_assertion_packet(0x00AA_0002, "slow.example.com", None);
    write_frame(&mut server_stream, &Frame::HidOut(slow_pkt)).unwrap();
    let deadline = Instant::now() + Duration::from_secs(2);
    while prompt_log.shown.lock().unwrap().is_empty() && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(10));
    }
    let shown = prompt_log.shown.lock().unwrap();
    assert_eq!(shown.len(), 1);
    assert_eq!(shown[0].rp_id.as_deref(), Some("slow.example.com"));
    drop(shown);

    shutdown.write(1).unwrap();
    handle.join().unwrap();
}

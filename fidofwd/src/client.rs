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

//! Local `fidofwd` forwarder connecting to a remote `fidofwdd` socket,
//! bridging local physical FIDO HID keys with hot-plug support, CTAPHID
//! inspection, and touch-prompt lifecycle management.

#![forbid(unsafe_code)]

use std::collections::VecDeque;
use std::io;
use std::io::Read;
use std::io::Write;
use std::os::fd::AsFd;
use std::os::fd::BorrowedFd;
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::sync::Arc;
use std::sync::mpsc;
use std::sync::mpsc::Receiver;
use std::sync::mpsc::Sender;
use std::thread;
use std::time::Duration;

#[cfg(not(loom))]
mod sync {
    pub(super) use std::sync::Arc;
    pub(super) use std::sync::Condvar;
    pub(super) use std::sync::Mutex;
}

#[cfg(loom)]
mod sync {
    pub(super) use loom::sync::Arc;
    pub(super) use loom::sync::Condvar;
    pub(super) use loom::sync::Mutex;
}

use anyhow::Context;
use anyhow::Result;
use anyhow::bail;
use nix::errno::Errno;
use nix::poll::PollFd;
use nix::poll::PollFlags;
use nix::poll::PollTimeout;
use nix::sys::eventfd::EfdFlags;
use nix::sys::eventfd::EventFd;
use tracing::debug;
use tracing::info;
use tracing::warn;

use crate::ctaphid::CTAPHID_CANCEL;
use crate::ctaphid::CTAPHID_ERR_CHANNEL_BUSY;
use crate::ctaphid::CTAPHID_ERR_OTHER;
use crate::ctaphid::CommandPolicy;
use crate::ctaphid::CtapHidTracker;
use crate::ctaphid::HostPacketAction;
use crate::ctaphid::TrackerEvent;
use crate::ctaphid::build_cancel_packet;
use crate::ctaphid::build_error_packet;
use crate::ctaphid::extract_cid;
use crate::hid::HidBackend;
use crate::hid::HidDeviceHandle;
use crate::prompt::PromptController;
use crate::prompt::PromptRequest;
use crate::protocol::Frame;
use crate::protocol::FrameDecoder;
use crate::protocol::HID_REPORT_LEN;
use crate::protocol::HelloMetadata;
use crate::protocol::MAGIC_HEADER;
use crate::protocol::MAX_DECODER_BUFFER_BYTES;
use crate::protocol::ProtocolError;
use crate::protocol::WriteQueue;
use crate::protocol::encode_frame_vec;
use crate::time::BootTime;
use crate::time::DEFAULT_KEEPALIVE_INTERVAL;
use crate::time::DEFAULT_KEEPALIVE_TIMEOUT;
use crate::time::KeepaliveAction;
use crate::time::KeepaliveState;

#[cfg(test)]
#[cfg(not(loom))]
#[path = "client_tests.rs"]
mod tests;

#[cfg(test)]
#[cfg(loom)]
#[path = "client_loom.rs"]
mod loom_tests;

const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);
const HID_READ_POLL_ACTIVE: Duration = Duration::from_millis(5);
const HID_READ_POLL_IDLE: Duration = Duration::from_millis(50);
const HID_ACTIVE_WINDOW: Duration = Duration::from_secs(2);
const READ_CHUNK_SIZE: usize = 1024;
const MAX_FRAMES_PER_TICK: usize = 32;
const MAX_HID_CMD_QUEUE: usize = 256;
const MAX_PRIORITY_CMD_QUEUE: usize = 32;
const MAX_WRITES_PER_READ_TURN: usize = 8;
const INITIAL_RECONNECT_BACKOFF: Duration = Duration::from_millis(200);
const MAX_RECONNECT_BACKOFF: Duration = Duration::from_secs(5);
const MIN_HEALTHY_SESSION_DURATION: Duration = Duration::from_secs(5);

/// Configuration for the local `fidofwd` forwarder session.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct ClientConfig {
    /// Whether to display the floating touch prompt on user-presence requests.
    pub enable_prompt: bool,
    /// Optional delay before displaying the touch prompt.
    pub prompt_delay: Duration,
    /// Optional explicit local HID device path filter (e.g. `"/dev/hidraw3"`).
    pub device_path_filter: Option<String>,
    /// CTAPHID/CTAP2 command allowlist enforced before forwarding to the key.
    pub command_policy: CommandPolicy,
    /// Interval between idle client-initiated [`Frame::Ping`] keepalive probes
    /// measured on [`BootTime`] (`Duration::ZERO` disables keepalives).
    pub keepalive_interval: Duration,
    /// Maximum wait for [`Frame::Pong`] (or any frame) after sending a ping.
    pub keepalive_timeout: Duration,
    /// Whether [`run_client`] automatically reconnects with bounded backoff
    /// after disconnects or keepalive timeouts.
    pub reconnect: bool,
}

impl Default for ClientConfig {
    fn default() -> Self {
        Self {
            enable_prompt: true,
            prompt_delay: Duration::ZERO,
            device_path_filter: None,
            command_policy: CommandPolicy::default(),
            keepalive_interval: DEFAULT_KEEPALIVE_INTERVAL,
            keepalive_timeout: DEFAULT_KEEPALIVE_TIMEOUT,
            reconnect: true,
        }
    }
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
enum HidEnqueueError {
    Full,
    Disconnected,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
enum HidWorkerCommand {
    WriteReport([u8; HID_REPORT_LEN]),
    Cancel(u32),
    Shutdown,
}

struct HidQueueState {
    writes: VecDeque<[u8; HID_REPORT_LEN]>,
    cancels: VecDeque<u32>,
    shutdown: bool,
    worker_exited: bool,
}

/// Bounded command queue between the `fidofwd` event loop and the HID worker
/// thread, pairing normal `WriteReport` slots with an independent priority
/// `CTAPHID_CANCEL` lane so user cancellations never block behind a full write
/// queue, atomically purge stale queued writes on the same CID, and never lose
/// wakeups while the worker is parked waiting for a device.
struct HidCommandQueue {
    max_writes: usize,
    max_cancels: usize,
    state: sync::Mutex<HidQueueState>,
    not_empty: sync::Condvar,
}

impl HidCommandQueue {
    fn new(max_writes: usize, max_cancels: usize) -> sync::Arc<Self> {
        assert!(max_writes > 0, "max_writes must be positive.");
        assert!(max_cancels > 0, "max_cancels must be positive.");
        sync::Arc::new(Self {
            max_writes,
            max_cancels,
            state: sync::Mutex::new(HidQueueState {
                writes: VecDeque::new(),
                cancels: VecDeque::new(),
                shutdown: false,
                worker_exited: false,
            }),
            not_empty: sync::Condvar::new(),
        })
    }

    fn try_enqueue_write(
        &self,
        pkt: [u8; HID_REPORT_LEN],
    ) -> std::result::Result<(), HidEnqueueError> {
        let mut state = self.state.lock().expect("HID command queue mutex poisoned");
        if state.worker_exited || state.shutdown {
            return Err(HidEnqueueError::Disconnected);
        }
        if state.writes.len() >= self.max_writes {
            return Err(HidEnqueueError::Full);
        }
        state.writes.push_back(pkt);
        drop(state);
        self.not_empty.notify_one();
        Ok(())
    }

    /// Enqueues a priority `CTAPHID_CANCEL` for `cid` without ever blocking on
    /// `max_writes`, purging any stale queued writes for `cid` atomically and
    /// deduplicating repeated cancels for the same CID.
    fn enqueue_cancel(&self, cid: u32) -> std::result::Result<bool, HidEnqueueError> {
        let mut state = self.state.lock().expect("HID command queue mutex poisoned");
        if state.worker_exited || state.shutdown {
            return Err(HidEnqueueError::Disconnected);
        }
        state.writes.retain(|pkt| extract_cid(pkt) != cid);
        if state.cancels.contains(&cid) {
            return Ok(true);
        }
        if state.cancels.len() >= self.max_cancels {
            return Ok(false);
        }
        state.cancels.push_back(cid);
        drop(state);
        self.not_empty.notify_one();
        Ok(true)
    }

    fn request_shutdown(&self) {
        let mut state = self.state.lock().expect("HID command queue mutex poisoned");
        state.shutdown = true;
        drop(state);
        self.not_empty.notify_all();
    }

    fn mark_worker_exited(&self) {
        let mut state = self.state.lock().expect("HID command queue mutex poisoned");
        state.worker_exited = true;
        drop(state);
        self.not_empty.notify_all();
    }

    fn recv_next_idle(&self) -> HidWorkerCommand {
        let mut state = self.state.lock().expect("HID command queue mutex poisoned");
        loop {
            if state.shutdown {
                return HidWorkerCommand::Shutdown;
            }
            if let Some(cid) = state.cancels.pop_front() {
                return HidWorkerCommand::Cancel(cid);
            }
            if let Some(pkt) = state.writes.pop_front() {
                return HidWorkerCommand::WriteReport(pkt);
            }
            state = self
                .not_empty
                .wait(state)
                .expect("HID command queue mutex poisoned");
        }
    }

    fn try_pop_priority(&self) -> Option<HidWorkerCommand> {
        let mut state = self.state.lock().expect("HID command queue mutex poisoned");
        if state.shutdown {
            return Some(HidWorkerCommand::Shutdown);
        }
        state.cancels.pop_front().map(HidWorkerCommand::Cancel)
    }

    fn try_pop_next(&self) -> Option<HidWorkerCommand> {
        let mut state = self.state.lock().expect("HID command queue mutex poisoned");
        if state.shutdown {
            return Some(HidWorkerCommand::Shutdown);
        }
        if let Some(cid) = state.cancels.pop_front() {
            return Some(HidWorkerCommand::Cancel(cid));
        }
        state.writes.pop_front().map(HidWorkerCommand::WriteReport)
    }
}

struct WorkerExitGuard {
    queue: sync::Arc<HidCommandQueue>,
}

impl Drop for WorkerExitGuard {
    fn drop(&mut self) {
        self.queue.mark_worker_exited();
    }
}

enum HidEvent {
    Report([u8; HID_REPORT_LEN]),
    NoDeviceForPacket { cid: u32 },
    Disconnected,
}

fn poll_interruptible(fds: &mut [PollFd<'_>], timeout: PollTimeout) -> io::Result<i32> {
    loop {
        match nix::poll::poll(fds, timeout) {
            Ok(ready) => return Ok(ready),
            Err(Errno::EINTR) => continue,
            Err(err) => return Err(io::Error::from(err)),
        }
    }
}

fn timeout_until(deadline: BootTime) -> Option<PollTimeout> {
    let remaining = deadline.checked_duration_since(BootTime::now())?;
    let ms = remaining.as_millis().min(u128::from(u16::MAX)) as u16;
    Some(PollTimeout::from(ms.max(1)))
}

fn read_server_handshake(
    stream: &mut UnixStream,
    decoder: &mut FrameDecoder,
    shutdown_fd: BorrowedFd<'_>,
    deadline: BootTime,
) -> Result<()> {
    let mut magic = [0u8; MAGIC_HEADER.len()];
    let mut magic_read = 0usize;
    while magic_read < magic.len() {
        let Some(timeout) = timeout_until(deadline) else {
            bail!("Timed out waiting for fidofwdd protocol header.");
        };
        let mut fds = [
            PollFd::new(stream.as_fd(), PollFlags::POLLIN),
            PollFd::new(shutdown_fd, PollFlags::POLLIN),
        ];
        let ready = poll_interruptible(&mut fds, timeout)?;
        if ready == 0 {
            continue;
        }
        if fds[1]
            .revents()
            .is_some_and(|flags| flags.intersects(PollFlags::POLLIN | PollFlags::POLLERR))
        {
            bail!("Client shutting down during handshake.");
        }
        match stream.read(&mut magic[magic_read..]) {
            Ok(0) => return Err(ProtocolError::UnexpectedEof.into()),
            Ok(n) => magic_read += n,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) if err.kind() == io::ErrorKind::WouldBlock => continue,
            Err(err) => return Err(err.into()),
        }
    }
    if &magic != MAGIC_HEADER {
        return Err(ProtocolError::InvalidMagic(magic).into());
    }

    let mut scratch = [0u8; 512];
    loop {
        if let Some(frame) = decoder.next_frame()? {
            return match frame {
                Frame::DeviceReady => Ok(()),
                Frame::Error(msg) => bail!("fidofwdd rejected session: {msg}"),
                other => bail!("Unexpected handshake response from fidofwdd: {other:?}."),
            };
        }
        let Some(timeout) = timeout_until(deadline) else {
            bail!("Timed out waiting for fidofwdd DeviceReady frame.");
        };
        let mut fds = [
            PollFd::new(stream.as_fd(), PollFlags::POLLIN),
            PollFd::new(shutdown_fd, PollFlags::POLLIN),
        ];
        let ready = poll_interruptible(&mut fds, timeout)?;
        if ready == 0 {
            continue;
        }
        if fds[1]
            .revents()
            .is_some_and(|flags| flags.intersects(PollFlags::POLLIN | PollFlags::POLLERR))
        {
            bail!("Client shutting down during handshake.");
        }
        let read_cap = scratch.len().min(decoder.remaining_capacity());
        if read_cap == 0 {
            return Err(ProtocolError::BufferOverflow {
                buffered: decoder.buffered_len(),
                incoming: 1,
                max: MAX_DECODER_BUFFER_BYTES,
            }
            .into());
        }
        match stream.read(&mut scratch[..read_cap]) {
            Ok(0) => return Err(ProtocolError::UnexpectedEof.into()),
            Ok(n) => decoder.push_bytes(&scratch[..n])?,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) if err.kind() == io::ErrorKind::WouldBlock => continue,
            Err(err) => return Err(err.into()),
        }
    }
}

fn open_first_fido_device<B: HidBackend>(
    backend: &mut B,
    filter: Option<&str>,
) -> Option<B::Device> {
    let devices = match backend.enumerate_fido_devices(filter) {
        Ok(list) => list,
        Err(err) => {
            warn!("Failed to enumerate local FIDO HID devices: {err:#}");
            return None;
        },
    };
    for meta in devices {
        match backend.open_device(&meta) {
            Ok(dev) => {
                info!(
                    path = %meta.path,
                    vid = format_args!("{:04x}", meta.vendor_id),
                    pid = format_args!("{:04x}", meta.product_id),
                    product = ?meta.product_string,
                    "Opened local physical FIDO security key.",
                );
                return Some(dev);
            },
            Err(err) => {
                warn!(path = %meta.path, "Failed to open local FIDO device: {err:#}");
            },
        }
    }
    None
}

fn emit_hid_event(ev_tx: &Sender<HidEvent>, wakeup: &EventFd, event: HidEvent) {
    if ev_tx.send(event).is_ok() {
        let _ = wakeup.write(1);
    }
}

fn drain_priority_commands<B: HidBackend>(
    cmd_queue: &HidCommandQueue,
    active_device: &mut Option<B::Device>,
    last_activity: &mut BootTime,
    ev_tx: &Sender<HidEvent>,
    wakeup: &EventFd,
) -> bool {
    while let Some(cmd) = cmd_queue.try_pop_priority() {
        match cmd {
            HidWorkerCommand::Shutdown => return true,
            HidWorkerCommand::Cancel(cid) => {
                if let Some(dev) = active_device.as_mut() {
                    *last_activity = BootTime::now();
                    let cancel_pkt = build_cancel_packet(cid);
                    if let Err(err) = dev.write_report(&cancel_pkt) {
                        warn!(
                            path = %dev.metadata().path,
                            "Local FIDO key cancel write failed: {err}",
                        );
                        *active_device = None;
                        emit_hid_event(ev_tx, wakeup, HidEvent::Disconnected);
                    }
                }
            },
            HidWorkerCommand::WriteReport(_) => {
                unreachable!("try_pop_priority only returns Shutdown or Cancel")
            },
        }
    }
    false
}

fn run_hid_worker<B: HidBackend>(
    mut backend: B,
    device_path_filter: Option<String>,
    cmd_queue: sync::Arc<HidCommandQueue>,
    ev_tx: Sender<HidEvent>,
    wakeup: Arc<EventFd>,
) -> B {
    let _exit_guard = WorkerExitGuard {
        queue: sync::Arc::clone(&cmd_queue),
    };
    let mut active_device: Option<B::Device> = None;
    let mut last_activity = BootTime::now();

    loop {
        if drain_priority_commands::<B>(
            &cmd_queue,
            &mut active_device,
            &mut last_activity,
            &ev_tx,
            &wakeup,
        ) {
            break;
        }

        if active_device.is_none() {
            match cmd_queue.recv_next_idle() {
                HidWorkerCommand::Shutdown => break,
                HidWorkerCommand::Cancel(_) => {
                    // No device is open and `enqueue_cancel` already purged
                    // any stale queued writes for this CID.
                    continue;
                },
                HidWorkerCommand::WriteReport(pkt) => {
                    let Some(mut dev) =
                        open_first_fido_device(&mut backend, device_path_filter.as_deref())
                    else {
                        debug!("No physical FIDO key present for outgoing CTAPHID packet.");
                        emit_hid_event(
                            &ev_tx,
                            &wakeup,
                            HidEvent::NoDeviceForPacket {
                                cid: extract_cid(&pkt),
                            },
                        );
                        continue;
                    };
                    if let Err(err) = dev.write_report(&pkt) {
                        warn!(
                            path = %dev.metadata().path,
                            "Failed writing initial report to local FIDO key: {err}",
                        );
                        emit_hid_event(
                            &ev_tx,
                            &wakeup,
                            HidEvent::NoDeviceForPacket {
                                cid: extract_cid(&pkt),
                            },
                        );
                        continue;
                    }
                    active_device = Some(dev);
                    last_activity = BootTime::now();
                },
            }
        }

        // Drain a bounded batch of commands while prioritizing cancel and
        // shutdown commands, so sustained HidOut traffic cannot starve USB
        // reads or delay user CTAPHID_CANCEL.
        let mut shutdown = false;
        for _ in 0..MAX_WRITES_PER_READ_TURN {
            let Some(cmd) = cmd_queue.try_pop_next() else {
                break;
            };
            match cmd {
                HidWorkerCommand::Shutdown => {
                    shutdown = true;
                    break;
                },
                HidWorkerCommand::Cancel(cid) => {
                    if let Some(dev) = active_device.as_mut() {
                        last_activity = BootTime::now();
                        let cancel_pkt = build_cancel_packet(cid);
                        if let Err(err) = dev.write_report(&cancel_pkt) {
                            warn!(
                                path = %dev.metadata().path,
                                "Local FIDO key cancel write failed: {err}",
                            );
                            active_device = None;
                            emit_hid_event(&ev_tx, &wakeup, HidEvent::Disconnected);
                            break;
                        }
                    }
                },
                HidWorkerCommand::WriteReport(pkt) => {
                    let Some(dev) = active_device.as_mut() else {
                        break;
                    };
                    last_activity = BootTime::now();
                    if let Err(err) = dev.write_report(&pkt) {
                        warn!(
                            path = %dev.metadata().path,
                            "Local FIDO key write failed (unplugged?): {err}",
                        );
                        active_device = None;
                        emit_hid_event(&ev_tx, &wakeup, HidEvent::Disconnected);
                        // Re-try opening a freshly plugged-in replacement key
                        // immediately so hot-swap works seamlessly.
                        if let Some(mut replacement) =
                            open_first_fido_device(&mut backend, device_path_filter.as_deref())
                        {
                            if replacement.write_report(&pkt).is_ok() {
                                active_device = Some(replacement);
                                last_activity = BootTime::now();
                            } else {
                                emit_hid_event(
                                    &ev_tx,
                                    &wakeup,
                                    HidEvent::NoDeviceForPacket {
                                        cid: extract_cid(&pkt),
                                    },
                                );
                            }
                        } else {
                            emit_hid_event(
                                &ev_tx,
                                &wakeup,
                                HidEvent::NoDeviceForPacket {
                                    cid: extract_cid(&pkt),
                                },
                            );
                        }
                        break;
                    }
                },
            }
        }
        if shutdown {
            break;
        }

        if let Some(dev) = active_device.as_mut() {
            let poll_slice = if last_activity.elapsed() < HID_ACTIVE_WINDOW {
                HID_READ_POLL_ACTIVE
            } else {
                HID_READ_POLL_IDLE
            };
            match dev.read_report(poll_slice) {
                Ok(Some(pkt)) => {
                    last_activity = BootTime::now();
                    emit_hid_event(&ev_tx, &wakeup, HidEvent::Report(pkt));
                },
                Ok(None) => {},
                Err(err) => {
                    info!(
                        path = %dev.metadata().path,
                        "Local FIDO key disconnected: {err}",
                    );
                    active_device = None;
                    emit_hid_event(&ev_tx, &wakeup, HidEvent::Disconnected);
                },
            }
        }
    }
    backend
}

struct PromptState<'a, P: PromptController> {
    controller: &'a mut P,
    enable_prompt: bool,
    prompt_delay: Duration,
    pending: Option<(BootTime, PromptRequest)>,
    shown_cid: Option<u32>,
    cancel_tx: Sender<u32>,
    wakeup: Arc<EventFd>,
}

impl<P: PromptController> PromptState<'_, P> {
    fn show_now(&mut self, request: PromptRequest) {
        let cid = request.cid;
        let cancel_tx = self.cancel_tx.clone();
        let wakeup = Arc::clone(&self.wakeup);
        self.shown_cid = Some(cid);
        self.pending = None;
        self.controller.show(
            request,
            Box::new(move || {
                if cancel_tx.send(cid).is_ok() {
                    let _ = wakeup.write(1);
                }
            }),
        );
    }

    fn apply_event(&mut self, event: TrackerEvent) {
        match event {
            TrackerEvent::ShowPrompt(info) => {
                if !self.enable_prompt {
                    return;
                }
                let req = PromptRequest::from(info);
                if self.prompt_delay.is_zero() {
                    self.show_now(req);
                } else {
                    self.pending = Some((BootTime::now() + self.prompt_delay, req));
                }
            },
            TrackerEvent::ClosePrompt { cid } => {
                if self.pending.as_ref().is_some_and(|(_, req)| req.cid == cid) {
                    self.pending = None;
                }
                if self.shown_cid == Some(cid) {
                    self.shown_cid = None;
                    self.controller.close();
                }
            },
        }
    }

    fn flush_due(&mut self, now: BootTime) {
        if let Some((deadline, _)) = &self.pending
            && now >= *deadline
        {
            let (_, req) = self.pending.take().expect("pending verified Some");
            self.show_now(req);
        }
    }

    fn close_all(&mut self) {
        self.pending = None;
        if self.shown_cid.take().is_some() {
            self.controller.close();
        }
    }

    fn next_deadline(&self) -> Option<BootTime> {
        self.pending.as_ref().map(|(deadline, _)| *deadline)
    }
}

fn compute_poll_timeout(
    has_buffered_frame: bool,
    prompt_deadline: Option<BootTime>,
    keepalive_deadline: Option<BootTime>,
    now: BootTime,
) -> PollTimeout {
    if has_buffered_frame {
        return PollTimeout::ZERO;
    }
    let earliest = match (prompt_deadline, keepalive_deadline) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (Some(a), None) | (None, Some(a)) => Some(a),
        (None, None) => None,
    };
    let Some(deadline) = earliest else {
        return PollTimeout::NONE;
    };
    let remaining = deadline.saturating_duration_since(now);
    let ms = remaining.as_millis().min(u128::from(u16::MAX)) as u16;
    PollTimeout::from(ms)
}

fn enqueue_error_packet(write_queue: &mut WriteQueue, err_pkt: [u8; HID_REPORT_LEN]) -> Result<()> {
    if !write_queue.enqueue_frame(&Frame::HidIn(err_pkt))? {
        bail!("Outbound write queue overflowed.");
    }
    Ok(())
}

fn handle_server_frame<P: PromptController>(
    frame: Frame,
    policy: CommandPolicy,
    tracker: &mut CtapHidTracker,
    prompt_state: &mut PromptState<'_, P>,
    cmd_queue: &HidCommandQueue,
    write_queue: &mut WriteQueue,
) -> Result<bool> {
    match frame {
        Frame::HidOut(pkt) => {
            match tracker.filter_and_track_host_packet(&pkt, policy) {
                HostPacketAction::Buffered | HostPacketAction::Drop => {},
                HostPacketAction::Reject {
                    error_packet,
                    reason,
                } => {
                    warn!(
                        cid = format_args!("{:#010x}", extract_cid(&pkt)),
                        reason, "Blocked remote FIDO command before forwarding to physical key.",
                    );
                    enqueue_error_packet(write_queue, error_packet)?;
                },
                HostPacketAction::Forward { packets, event } => {
                    if let Some(ev) = event {
                        prompt_state.apply_event(ev);
                    }
                    for raw_pkt in packets {
                        if raw_pkt[4] == CTAPHID_CANCEL {
                            let cid = extract_cid(&raw_pkt);
                            match cmd_queue.enqueue_cancel(cid) {
                                Ok(true) => {},
                                Ok(false) => {
                                    warn!(
                                        cid = format_args!("{cid:#010x}"),
                                        "Priority HID cancel queue full; dropping duplicate cancel.",
                                    );
                                },
                                Err(HidEnqueueError::Disconnected) => {
                                    bail!("HID worker thread terminated unexpectedly.");
                                },
                                Err(HidEnqueueError::Full) => {
                                    unreachable!("enqueue_cancel never returns Full")
                                },
                            }
                            continue;
                        }
                        match cmd_queue.try_enqueue_write(raw_pkt) {
                            Ok(()) => {},
                            Err(HidEnqueueError::Full) => {
                                let cid = extract_cid(&raw_pkt);
                                warn!(
                                    cid = format_args!("{cid:#010x}"),
                                    "HID worker write queue full; returning CTAPHID_ERR_CHANNEL_BUSY.",
                                );
                                if let Some(ev) = tracker.clear_cid_event(cid) {
                                    prompt_state.apply_event(ev);
                                }
                                enqueue_error_packet(
                                    write_queue,
                                    build_error_packet(cid, CTAPHID_ERR_CHANNEL_BUSY),
                                )?;
                                break;
                            },
                            Err(HidEnqueueError::Disconnected) => {
                                bail!("HID worker thread terminated unexpectedly.");
                            },
                        }
                    }
                },
            }
            Ok(true)
        },
        Frame::Ping => {
            if !write_queue.enqueue_frame(&Frame::Pong)? {
                bail!("Outbound write queue overflowed.");
            }
            Ok(true)
        },
        Frame::Pong => Ok(true),
        Frame::Error(msg) => {
            warn!("fidofwdd sent error: {msg}");
            Ok(false)
        },
        other => {
            bail!("Unexpected frame from fidofwdd after handshake: {other:?}.");
        },
    }
}

enum SessionEnd {
    Shutdown,
    PeerClosed,
}

fn run_client_event_loop<P: PromptController>(
    stream: &mut UnixStream,
    config: &ClientConfig,
    decoder: &mut FrameDecoder,
    tracker: &mut CtapHidTracker,
    prompt_state: &mut PromptState<'_, P>,
    cmd_queue: &HidCommandQueue,
    ev_rx: &Receiver<HidEvent>,
    cancel_rx: &Receiver<u32>,
    wakeup: &EventFd,
    shutdown_fd: BorrowedFd<'_>,
) -> Result<SessionEnd> {
    let mut write_queue = WriteQueue::default();
    let mut keepalive = KeepaliveState::new(
        config.keepalive_interval,
        config.keepalive_timeout,
        BootTime::now(),
    );

    // Process any frames that arrived pipelined right behind DeviceReady.
    let mut running = true;
    while running {
        match decoder.next_frame()? {
            Some(frame) => {
                keepalive.on_rx(BootTime::now());
                running = handle_server_frame(
                    frame,
                    config.command_policy,
                    tracker,
                    prompt_state,
                    cmd_queue,
                    &mut write_queue,
                )?;
            },
            None => break,
        }
    }
    if running && !write_queue.is_empty() {
        write_queue.flush_to(stream)?;
    }

    let mut read_buf = [0u8; READ_CHUNK_SIZE];
    while running {
        let now = BootTime::now();
        prompt_state.flush_due(now);
        match keepalive.poll(now) {
            KeepaliveAction::Idle => {},
            KeepaliveAction::SendPing => {
                if !write_queue.enqueue_frame(&Frame::Ping)? {
                    bail!("Outbound write queue overflowed while sending keepalive Ping.");
                }
                write_queue.flush_to(stream)?;
            },
            KeepaliveAction::TimedOut => {
                bail!("fidofwdd keepalive pong timed out.");
            },
        }

        let timeout = compute_poll_timeout(
            decoder.has_complete_frame(),
            prompt_state.next_deadline(),
            keepalive.next_deadline(),
            BootTime::now(),
        );

        let mut sock_events = PollFlags::POLLIN;
        if !write_queue.is_empty() {
            sock_events |= PollFlags::POLLOUT;
        }
        let mut fds = [
            PollFd::new(stream.as_fd(), sock_events),
            PollFd::new(wakeup.as_fd(), PollFlags::POLLIN),
            PollFd::new(shutdown_fd, PollFlags::POLLIN),
        ];
        poll_interruptible(&mut fds, timeout)?;
        prompt_state.flush_due(BootTime::now());

        let sock_revents = fds[0].revents().unwrap_or_else(PollFlags::empty);
        let wake_revents = fds[1].revents().unwrap_or_else(PollFlags::empty);
        let shut_revents = fds[2].revents().unwrap_or_else(PollFlags::empty);

        if shut_revents.intersects(PollFlags::POLLIN | PollFlags::POLLERR | PollFlags::POLLNVAL) {
            debug!("Client received shutdown signal.");
            return Ok(SessionEnd::Shutdown);
        }

        if wake_revents.contains(PollFlags::POLLIN) {
            let _ = wakeup.read();

            // Prompt cancellations route over the dedicated priority channel so
            // CTAPHID_CANCEL jumps ahead of any queued HidOut writes.
            while let Ok(cid) = cancel_rx.try_recv() {
                info!(
                    cid = format_args!("{cid:#010x}"),
                    "User cancelled touch prompt; sending CTAPHID_CANCEL.",
                );
                if let Some(ev) = tracker.mark_cancelled_event(cid) {
                    prompt_state.apply_event(ev);
                } else {
                    prompt_state.apply_event(TrackerEvent::ClosePrompt { cid });
                }
                let _ = cmd_queue.enqueue_cancel(cid);
            }

            while let Ok(ev) = ev_rx.try_recv() {
                match ev {
                    HidEvent::Report(pkt) => {
                        if let Some(tracker_ev) = tracker.on_device_packet(&pkt) {
                            prompt_state.apply_event(tracker_ev);
                        }
                        if !write_queue.enqueue_frame(&Frame::HidIn(pkt))? {
                            bail!("Outbound write queue overflowed.");
                        }
                    },
                    HidEvent::NoDeviceForPacket { cid } => {
                        if let Some(tracker_ev) = tracker.clear_cid_event(cid) {
                            prompt_state.apply_event(tracker_ev);
                        } else {
                            prompt_state.apply_event(TrackerEvent::ClosePrompt { cid });
                        }
                        enqueue_error_packet(
                            &mut write_queue,
                            build_error_packet(cid, CTAPHID_ERR_OTHER),
                        )?;
                    },
                    HidEvent::Disconnected => {
                        tracker.clear_all();
                        prompt_state.close_all();
                    },
                }
            }

            if !write_queue.is_empty() {
                write_queue.flush_to(stream)?;
            }
        }

        if sock_revents.intersects(PollFlags::POLLIN | PollFlags::POLLHUP)
            || decoder.has_complete_frame()
        {
            let mut eof = false;
            let mut frames_handled = 0usize;

            while running && frames_handled < MAX_FRAMES_PER_TICK {
                while running && frames_handled < MAX_FRAMES_PER_TICK {
                    match decoder.next_frame()? {
                        Some(frame) => {
                            frames_handled += 1;
                            keepalive.on_rx(BootTime::now());
                            running = handle_server_frame(
                                frame,
                                config.command_policy,
                                tracker,
                                prompt_state,
                                cmd_queue,
                                &mut write_queue,
                            )?;
                        },
                        None => break,
                    }
                }
                if !running || frames_handled >= MAX_FRAMES_PER_TICK {
                    break;
                }
                let read_cap = read_buf.len().min(decoder.remaining_capacity());
                if read_cap == 0 {
                    return Err(ProtocolError::BufferOverflow {
                        buffered: decoder.buffered_len(),
                        incoming: 1,
                        max: MAX_DECODER_BUFFER_BYTES,
                    }
                    .into());
                }
                match stream.read(&mut read_buf[..read_cap]) {
                    Ok(0) => {
                        eof = true;
                        break;
                    },
                    Ok(n) => decoder.push_bytes(&read_buf[..n])?,
                    Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                    Err(err) if err.kind() == io::ErrorKind::WouldBlock => break,
                    Err(err) => return Err(err.into()),
                }
            }

            if !write_queue.is_empty() {
                write_queue.flush_to(stream)?;
            }
            if eof && !decoder.has_complete_frame() {
                break;
            }
        }

        if !write_queue.is_empty() && sock_revents.contains(PollFlags::POLLOUT) {
            write_queue.flush_to(stream)?;
        }

        if sock_revents.intersects(PollFlags::POLLERR | PollFlags::POLLNVAL) {
            break;
        }
    }
    Ok(SessionEnd::PeerClosed)
}

fn shutdown_requested(shutdown_fd: BorrowedFd<'_>) -> bool {
    let mut fds = [PollFd::new(shutdown_fd, PollFlags::POLLIN)];
    matches!(poll_interruptible(&mut fds, PollTimeout::ZERO), Ok(n) if n > 0)
}

fn sleep_or_shutdown(shutdown_fd: BorrowedFd<'_>, delay: Duration) -> io::Result<bool> {
    let deadline = BootTime::now() + delay;
    loop {
        let Some(timeout) = timeout_until(deadline) else {
            return Ok(false);
        };
        let mut fds = [PollFd::new(shutdown_fd, PollFlags::POLLIN)];
        let ready = poll_interruptible(&mut fds, timeout)?;
        if ready > 0 {
            return Ok(true);
        }
    }
}

fn run_client_session_borrowed<B: HidBackend, P: PromptController>(
    mut stream: UnixStream,
    config: &ClientConfig,
    mut backend: B,
    prompt: &mut P,
    shutdown_fd: BorrowedFd<'_>,
) -> (B, Result<SessionEnd>) {
    // Initial non-fatal probe so Hello carries real key display metadata when
    // a physical key is already plugged in at connect time.
    let hello = match backend.enumerate_fido_devices(config.device_path_filter.as_deref()) {
        Ok(devices) => match devices.first() {
            Some(dev) => HelloMetadata::new(
                dev.product_string.as_deref(),
                Some((dev.vendor_id, dev.product_id)),
            ),
            None => HelloMetadata::default(),
        },
        Err(err) => {
            debug!("Initial FIDO enumeration failed (will retry on demand): {err:#}");
            HelloMetadata::default()
        },
    };

    let hello_wire = match encode_frame_vec(&Frame::Hello(hello)) {
        Ok(frame) => {
            let mut buf = Vec::from(MAGIC_HEADER.as_slice());
            buf.extend_from_slice(&frame);
            buf
        },
        Err(err) => return (backend, Err(err.into())),
    };
    if let Err(err) = stream
        .write_all(&hello_wire)
        .context("Failed to send initial Hello handshake to fidofwdd.")
    {
        return (backend, Err(err));
    }

    if let Err(err) = stream
        .set_nonblocking(true)
        .context("Failed to set client socket non-blocking.")
    {
        return (backend, Err(err));
    }

    let mut decoder = FrameDecoder::new();
    let deadline = BootTime::now() + HANDSHAKE_TIMEOUT;
    if let Err(err) = read_server_handshake(&mut stream, &mut decoder, shutdown_fd, deadline) {
        return (backend, Err(err));
    }
    info!("Connected to fidofwdd; virtual FIDO2 key is ready.");

    let wakeup =
        match EventFd::from_value_and_flags(0, EfdFlags::EFD_NONBLOCK | EfdFlags::EFD_CLOEXEC)
            .context("Failed to create client wakeup eventfd.")
        {
            Ok(fd) => Arc::new(fd),
            Err(err) => return (backend, Err(err)),
        };
    let cmd_queue = HidCommandQueue::new(MAX_HID_CMD_QUEUE, MAX_PRIORITY_CMD_QUEUE);
    let (ev_tx, ev_rx) = mpsc::channel::<HidEvent>();
    let (cancel_tx, cancel_rx) = mpsc::channel::<u32>();

    let worker_queue = sync::Arc::clone(&cmd_queue);
    let worker_wakeup = Arc::clone(&wakeup);
    let worker_filter = config.device_path_filter.clone();
    let worker_handle = thread::spawn(move || {
        run_hid_worker(backend, worker_filter, worker_queue, ev_tx, worker_wakeup)
    });

    let mut prompt_state = PromptState {
        controller: prompt,
        enable_prompt: config.enable_prompt,
        prompt_delay: config.prompt_delay,
        pending: None,
        shown_cid: None,
        cancel_tx,
        wakeup: Arc::clone(&wakeup),
    };
    let mut tracker = CtapHidTracker::new();

    let loop_result = run_client_event_loop(
        &mut stream,
        config,
        &mut decoder,
        &mut tracker,
        &mut prompt_state,
        &cmd_queue,
        &ev_rx,
        &cancel_rx,
        &wakeup,
        shutdown_fd,
    );

    prompt_state.close_all();
    cmd_queue.request_shutdown();
    let backend = worker_handle
        .join()
        .expect("HID worker thread panicked unexpectedly");
    (backend, loop_result)
}

/// Connects to `socket_path` and runs [`run_client_on_stream`], reconnecting
/// with bounded exponential backoff when [`ClientConfig::reconnect`] is set.
pub fn run_client<B: HidBackend, P: PromptController>(
    socket_path: &Path,
    config: ClientConfig,
    mut backend: B,
    mut prompt: P,
    shutdown_fd: BorrowedFd<'_>,
) -> Result<()> {
    let mut backoff = INITIAL_RECONNECT_BACKOFF;
    loop {
        if shutdown_requested(shutdown_fd) {
            return Ok(());
        }
        let stream = match UnixStream::connect(socket_path) {
            Ok(stream) => stream,
            Err(err) => {
                if !config.reconnect {
                    return Err(err).with_context(|| {
                        format!(
                            "Failed to connect to fidofwdd at {}.",
                            socket_path.display()
                        )
                    });
                }
                warn!(
                    socket = %socket_path.display(),
                    backoff_ms = backoff.as_millis() as u64,
                    "Failed to connect to fidofwdd: {err}; retrying.",
                );
                if sleep_or_shutdown(shutdown_fd, backoff)? {
                    return Ok(());
                }
                backoff = (backoff * 2).min(MAX_RECONNECT_BACKOFF);
                continue;
            },
        };

        let started_at = BootTime::now();
        let (returned_backend, session_res) =
            run_client_session_borrowed(stream, &config, backend, &mut prompt, shutdown_fd);
        backend = returned_backend;

        match session_res {
            Ok(SessionEnd::Shutdown) => return Ok(()),
            Ok(SessionEnd::PeerClosed) => {
                if !config.reconnect || shutdown_requested(shutdown_fd) {
                    return Ok(());
                }
                if started_at.elapsed() >= MIN_HEALTHY_SESSION_DURATION {
                    backoff = INITIAL_RECONNECT_BACKOFF;
                }
                info!(
                    backoff_ms = backoff.as_millis() as u64,
                    "fidofwdd connection closed; reconnecting.",
                );
            },
            Err(err) => {
                if shutdown_requested(shutdown_fd) {
                    return Ok(());
                }
                if !config.reconnect {
                    return Err(err);
                }
                if started_at.elapsed() >= MIN_HEALTHY_SESSION_DURATION {
                    backoff = INITIAL_RECONNECT_BACKOFF;
                }
                warn!(
                    backoff_ms = backoff.as_millis() as u64,
                    "fidofwdd session ended: {err:#}; reconnecting.",
                );
            },
        }
        if sleep_or_shutdown(shutdown_fd, backoff)? {
            return Ok(());
        }
        backoff = (backoff * 2).min(MAX_RECONNECT_BACKOFF);
    }
}

/// Runs a single `fidofwd` client forwarding session over an already-connected
/// `UnixStream` until server EOF, fatal error, or `shutdown_fd` readability.
pub fn run_client_on_stream<B: HidBackend, P: PromptController>(
    stream: UnixStream,
    config: ClientConfig,
    backend: B,
    mut prompt: P,
    shutdown_fd: BorrowedFd<'_>,
) -> Result<()> {
    let (_backend, res) =
        run_client_session_borrowed(stream, &config, backend, &mut prompt, shutdown_fd);
    res.map(|_| ())
}

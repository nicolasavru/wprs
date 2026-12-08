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
use std::sync::mpsc::TryRecvError;
use std::thread;
use std::time::Duration;
use std::time::Instant;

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

use crate::ctaphid::CTAPHID_ERR_OTHER;
use crate::ctaphid::CtapHidTracker;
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
use crate::protocol::ProtocolError;
use crate::protocol::WriteQueue;
use crate::protocol::encode_frame_vec;

#[cfg(test)]
#[path = "client_tests.rs"]
mod tests;

const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);
const HID_READ_POLL_ACTIVE: Duration = Duration::from_millis(5);
const HID_READ_POLL_IDLE: Duration = Duration::from_millis(50);
const HID_ACTIVE_WINDOW: Duration = Duration::from_secs(2);
const READ_CHUNK_SIZE: usize = 4096;

/// Configuration for the local `fidofwd` forwarder session.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct ClientConfig {
    /// Whether to display the floating touch prompt on user-presence requests.
    pub enable_prompt: bool,
    /// Optional delay before displaying the touch prompt.
    pub prompt_delay: Duration,
    /// Optional explicit local HID device path filter (e.g. `"/dev/hidraw3"`).
    pub device_path_filter: Option<String>,
}

impl Default for ClientConfig {
    fn default() -> Self {
        Self {
            enable_prompt: true,
            prompt_delay: Duration::ZERO,
            device_path_filter: None,
        }
    }
}

enum HidCommand {
    WriteReport([u8; HID_REPORT_LEN]),
    Shutdown,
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

fn timeout_until(deadline: Instant) -> Option<PollTimeout> {
    let remaining = deadline.checked_duration_since(Instant::now())?;
    let ms = remaining.as_millis().min(u128::from(u16::MAX)) as u16;
    Some(PollTimeout::from(ms.max(1)))
}

fn read_server_handshake(
    stream: &mut UnixStream,
    decoder: &mut FrameDecoder,
    shutdown_fd: BorrowedFd<'_>,
    deadline: Instant,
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
        match stream.read(&mut scratch) {
            Ok(0) => return Err(ProtocolError::UnexpectedEof.into()),
            Ok(n) => decoder.push_bytes(&scratch[..n]),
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

fn run_hid_worker<B: HidBackend>(
    mut backend: B,
    device_path_filter: Option<String>,
    cmd_rx: Receiver<HidCommand>,
    ev_tx: Sender<HidEvent>,
    wakeup: Arc<EventFd>,
) {
    let mut active_device: Option<B::Device> = None;
    let mut last_activity = Instant::now();

    loop {
        if active_device.is_none() {
            match cmd_rx.recv() {
                Ok(HidCommand::Shutdown) | Err(_) => break,
                Ok(HidCommand::WriteReport(pkt)) => {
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
                    last_activity = Instant::now();
                },
            }
        }

        // Drain all queued outbound writes before blocking briefly on read.
        let mut shutdown = false;
        while let Some(dev) = active_device.as_mut() {
            match cmd_rx.try_recv() {
                Ok(HidCommand::Shutdown) | Err(TryRecvError::Disconnected) => {
                    shutdown = true;
                    break;
                },
                Ok(HidCommand::WriteReport(pkt)) => {
                    last_activity = Instant::now();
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
                                last_activity = Instant::now();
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
                Err(TryRecvError::Empty) => break,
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
                    last_activity = Instant::now();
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
}

struct PromptState<P: PromptController> {
    controller: P,
    enable_prompt: bool,
    prompt_delay: Duration,
    pending: Option<(Instant, PromptRequest)>,
    shown_cid: Option<u32>,
    cancel_tx: Sender<u32>,
    wakeup: Arc<EventFd>,
}

impl<P: PromptController> PromptState<P> {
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
                    self.pending = Some((Instant::now() + self.prompt_delay, req));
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

    fn flush_due(&mut self) {
        if let Some((deadline, _)) = &self.pending
            && Instant::now() >= *deadline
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

    fn next_poll_timeout(&self) -> PollTimeout {
        let Some((deadline, _)) = &self.pending else {
            return PollTimeout::NONE;
        };
        let remaining = deadline.saturating_duration_since(Instant::now());
        let ms = remaining.as_millis().min(u128::from(u16::MAX)) as u16;
        PollTimeout::from(ms)
    }
}

fn handle_server_frame<P: PromptController>(
    frame: Frame,
    tracker: &mut CtapHidTracker,
    prompt_state: &mut PromptState<P>,
    cmd_tx: &Sender<HidCommand>,
    write_queue: &mut WriteQueue,
) -> Result<bool> {
    match frame {
        Frame::HidOut(pkt) => {
            if let Some(ev) = tracker.on_host_packet(&pkt) {
                prompt_state.apply_event(ev);
            }
            if cmd_tx.send(HidCommand::WriteReport(pkt)).is_err() {
                bail!("HID worker thread terminated unexpectedly.");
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

fn run_client_event_loop<P: PromptController>(
    stream: &mut UnixStream,
    decoder: &mut FrameDecoder,
    tracker: &mut CtapHidTracker,
    prompt_state: &mut PromptState<P>,
    cmd_tx: &Sender<HidCommand>,
    ev_rx: &Receiver<HidEvent>,
    cancel_rx: &Receiver<u32>,
    wakeup: &EventFd,
    shutdown_fd: BorrowedFd<'_>,
) -> Result<()> {
    let mut write_queue = WriteQueue::default();

    // Process any frames that arrived pipelined right behind DeviceReady.
    let mut running = true;
    while running {
        match decoder.next_frame()? {
            Some(frame) => {
                running =
                    handle_server_frame(frame, tracker, prompt_state, cmd_tx, &mut write_queue)?;
            },
            None => break,
        }
    }
    if running && !write_queue.is_empty() {
        write_queue.flush_to(stream)?;
    }

    let mut read_buf = [0u8; READ_CHUNK_SIZE];
    while running {
        prompt_state.flush_due();
        let timeout = prompt_state.next_poll_timeout();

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
        prompt_state.flush_due();

        let sock_revents = fds[0].revents().unwrap_or_else(PollFlags::empty);
        let wake_revents = fds[1].revents().unwrap_or_else(PollFlags::empty);
        let shut_revents = fds[2].revents().unwrap_or_else(PollFlags::empty);

        if shut_revents.intersects(PollFlags::POLLIN | PollFlags::POLLERR | PollFlags::POLLNVAL) {
            debug!("Client received shutdown signal.");
            break;
        }

        if wake_revents.contains(PollFlags::POLLIN) {
            let _ = wakeup.read();

            // Prompt cancellations take immediate priority so CTAPHID_CANCEL
            // reaches the key promptly.
            while let Ok(cid) = cancel_rx.try_recv() {
                info!(
                    cid = format_args!("{cid:#010x}"),
                    "User cancelled touch prompt; sending CTAPHID_CANCEL.",
                );
                tracker.mark_cancelled(cid);
                prompt_state.apply_event(TrackerEvent::ClosePrompt { cid });
                let _ = cmd_tx.send(HidCommand::WriteReport(build_cancel_packet(cid)));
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
                        tracker.clear_cid(cid);
                        prompt_state.apply_event(TrackerEvent::ClosePrompt { cid });
                        let err_pkt = build_error_packet(cid, CTAPHID_ERR_OTHER);
                        if !write_queue.enqueue_frame(&Frame::HidIn(err_pkt))? {
                            bail!("Outbound write queue overflowed.");
                        }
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

        if sock_revents.intersects(PollFlags::POLLIN | PollFlags::POLLHUP) {
            let mut eof = false;
            loop {
                match stream.read(&mut read_buf) {
                    Ok(0) => {
                        eof = true;
                        break;
                    },
                    Ok(n) => decoder.push_bytes(&read_buf[..n]),
                    Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                    Err(err) if err.kind() == io::ErrorKind::WouldBlock => break,
                    Err(err) => return Err(err.into()),
                }
            }

            while running {
                match decoder.next_frame()? {
                    Some(frame) => {
                        running = handle_server_frame(
                            frame,
                            tracker,
                            prompt_state,
                            cmd_tx,
                            &mut write_queue,
                        )?;
                    },
                    None => break,
                }
            }
            if !write_queue.is_empty() {
                write_queue.flush_to(stream)?;
            }
            if eof {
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
    Ok(())
}

/// Connects to `socket_path` and runs [`run_client_on_stream`].
pub fn run_client<B: HidBackend, P: PromptController>(
    socket_path: &Path,
    config: ClientConfig,
    backend: B,
    prompt: P,
    shutdown_fd: BorrowedFd<'_>,
) -> Result<()> {
    let stream = UnixStream::connect(socket_path).with_context(|| {
        format!(
            "Failed to connect to fidofwdd at {}.",
            socket_path.display()
        )
    })?;
    run_client_on_stream(stream, config, backend, prompt, shutdown_fd)
}

/// Runs a `fidofwd` client forwarding session over an already-connected
/// `UnixStream` until server EOF, fatal error, or `shutdown_fd` readability.
pub fn run_client_on_stream<B: HidBackend, P: PromptController>(
    mut stream: UnixStream,
    config: ClientConfig,
    mut backend: B,
    prompt: P,
    shutdown_fd: BorrowedFd<'_>,
) -> Result<()> {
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

    let mut hello_wire = Vec::from(MAGIC_HEADER.as_slice());
    hello_wire.extend_from_slice(&encode_frame_vec(&Frame::Hello(hello))?);
    stream
        .write_all(&hello_wire)
        .context("Failed to send initial Hello handshake to fidofwdd.")?;

    stream
        .set_nonblocking(true)
        .context("Failed to set client socket non-blocking.")?;

    let mut decoder = FrameDecoder::new();
    let deadline = Instant::now() + HANDSHAKE_TIMEOUT;
    read_server_handshake(&mut stream, &mut decoder, shutdown_fd, deadline)?;
    info!("Connected to fidofwdd; virtual FIDO2 key is ready.");

    let wakeup = Arc::new(
        EventFd::from_value_and_flags(0, EfdFlags::EFD_NONBLOCK | EfdFlags::EFD_CLOEXEC)
            .context("Failed to create client wakeup eventfd.")?,
    );
    let (cmd_tx, cmd_rx) = mpsc::channel::<HidCommand>();
    let (ev_tx, ev_rx) = mpsc::channel::<HidEvent>();
    let (cancel_tx, cancel_rx) = mpsc::channel::<u32>();

    let worker_wakeup = Arc::clone(&wakeup);
    let worker_filter = config.device_path_filter.clone();
    let worker_handle = thread::spawn(move || {
        run_hid_worker(backend, worker_filter, cmd_rx, ev_tx, worker_wakeup);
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
        &mut decoder,
        &mut tracker,
        &mut prompt_state,
        &cmd_tx,
        &ev_rx,
        &cancel_rx,
        &wakeup,
        shutdown_fd,
    );

    prompt_state.close_all();
    let _ = cmd_tx.send(HidCommand::Shutdown);
    let _ = worker_handle.join();
    loop_result
}

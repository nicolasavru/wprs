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

//! Single-active-client `shellfwdd` server with non-blocking pre-handshake
//! isolation, clean post-handshake client displacement, `Ping`/`Pong` liveness,
//! bounded per-tick socket draining, and 0% idle CPU while detached.

#![forbid(unsafe_code)]

#[cfg(not(loom))]
use std::collections::VecDeque;
#[cfg(not(loom))]
use std::io;
#[cfg(not(loom))]
use std::io::Read;
#[cfg(not(loom))]
use std::io::Write;
#[cfg(not(loom))]
use std::os::fd::AsFd;
#[cfg(not(loom))]
use std::os::fd::BorrowedFd;
#[cfg(not(loom))]
use std::os::unix::net::UnixListener;
#[cfg(not(loom))]
use std::os::unix::net::UnixStream;
use std::time::Duration;

#[cfg(not(loom))]
use anyhow::Context;
#[cfg(not(loom))]
use anyhow::Result;
#[cfg(not(loom))]
use nix::errno::Errno;
#[cfg(not(loom))]
use nix::poll::PollFd;
#[cfg(not(loom))]
use nix::poll::PollFlags;
#[cfg(not(loom))]
use nix::poll::PollTimeout;
#[cfg(not(loom))]
use tracing::debug;
#[cfg(not(loom))]
use tracing::info;
#[cfg(not(loom))]
use tracing::warn;

#[cfg(not(loom))]
use crate::dbus::RemoteBusEvent;
#[cfg(not(loom))]
use crate::dbus::RemoteNotificationBus;
#[cfg(not(loom))]
use crate::notifications::CLOSE_REASON_UNDEFINED;
use crate::protocol::CAP_NOTIFICATIONS;
#[cfg(not(loom))]
use crate::protocol::CAP_THEME;
#[cfg(not(loom))]
use crate::protocol::CAP_TRAY;
#[cfg(not(loom))]
use crate::protocol::Frame;
#[cfg(not(loom))]
use crate::protocol::FrameDecoder;
#[cfg(not(loom))]
use crate::protocol::MAGIC_HEADER;
#[cfg(not(loom))]
use crate::protocol::MAX_DECODER_BUFFER_BYTES;
#[cfg(not(loom))]
use crate::protocol::ProtocolError;
#[cfg(not(loom))]
use crate::protocol::WriteQueue;
#[cfg(not(loom))]
use crate::protocol::encode_frame_vec;
#[cfg(not(loom))]
use crate::theme_dbus::RemoteThemeBus;
#[cfg(not(loom))]
use crate::time::BootTime;
#[cfg(not(loom))]
use crate::tray_dbus::RemoteTrayBus;
#[cfg(not(loom))]
use crate::tray_dbus::RemoteTrayEvent;

#[cfg(test)]
#[cfg(not(loom))]
#[path = "server_tests.rs"]
mod tests;

#[cfg(test)]
#[cfg(loom)]
#[path = "server_loom.rs"]
mod loom_tests;

const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(5);
#[cfg(not(loom))]
const READ_CHUNK_SIZE: usize = 16 * 1024;
#[cfg(any(not(loom), test))]
const MAX_PENDING_HANDSHAKES: usize = 8;
#[cfg(any(not(loom), test))]
const HANDSHAKE_MAX_BUFFER_BYTES: usize = 64 * 1024;
#[cfg(not(loom))]
const MAX_READ_BYTES_PER_TICK: usize = 256 * 1024;
#[cfg(not(loom))]
const MAX_FRAMES_PER_TICK: usize = 64;

/// Configuration for [`run_server`].
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct ServerConfig {
    /// Capability bitmask advertised by `shellfwdd` during handshake.
    pub supported_capabilities: u32,
    /// Timeout waiting for `MAGIC_HEADER` + `ClientHello` after accepting a
    /// client socket.
    pub handshake_timeout: Duration,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            supported_capabilities: CAP_NOTIFICATIONS,
            handshake_timeout: HANDSHAKE_TIMEOUT,
        }
    }
}

#[cfg(not(loom))]
fn poll_interruptible(fds: &mut [PollFd<'_>], timeout: PollTimeout) -> io::Result<i32> {
    loop {
        match nix::poll::poll(fds, timeout) {
            Ok(ready) => return Ok(ready),
            Err(Errno::EINTR) => continue,
            Err(err) => return Err(io::Error::from(err)),
        }
    }
}

#[cfg(not(loom))]
fn timeout_until(deadline: BootTime) -> Option<PollTimeout> {
    let remaining = deadline.checked_duration_since(BootTime::now())?;
    if remaining.is_zero() {
        return None;
    }
    let ms = remaining.as_millis().min(u128::from(u16::MAX)) as u16;
    Some(PollTimeout::from(ms.max(1)))
}

#[cfg(not(loom))]
fn send_handshake_error(stream: &mut UnixStream, detail: &str) {
    let Ok(encoded) = encode_frame_vec(&Frame::Error(detail.to_string())) else {
        return;
    };
    let mut payload = Vec::with_capacity(MAGIC_HEADER.len() + encoded.len());
    payload.extend_from_slice(MAGIC_HEADER);
    payload.extend_from_slice(&encoded);
    if let Err(err) = stream.write_all(&payload) {
        debug!("Best-effort handshake error write failed: {err}.");
    }
}

#[cfg(not(loom))]
struct PendingHandshake {
    stream: UnixStream,
    magic: [u8; MAGIC_HEADER.len()],
    magic_read: usize,
    decoder: FrameDecoder,
    deadline: BootTime,
}

#[cfg(not(loom))]
enum HandshakeStep {
    InProgress,
    Ready { capabilities: u32 },
    Rejected(String),
}

#[cfg(not(loom))]
impl PendingHandshake {
    fn new(stream: UnixStream, timeout: Duration) -> Self {
        Self {
            stream,
            magic: [0u8; MAGIC_HEADER.len()],
            magic_read: 0,
            decoder: FrameDecoder::with_max_buffer_bytes(HANDSHAKE_MAX_BUFFER_BYTES),
            deadline: BootTime::now() + timeout,
        }
    }

    fn step(&mut self, now: BootTime) -> HandshakeStep {
        while self.magic_read < self.magic.len() {
            match self.stream.read(&mut self.magic[self.magic_read..]) {
                Ok(0) => {
                    return HandshakeStep::Rejected(
                        "Client closed connection before sending protocol header.".to_string(),
                    );
                },
                Ok(n) => self.magic_read += n,
                Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => {
                    return if now >= self.deadline {
                        HandshakeStep::Rejected(
                            "Timed out waiting for shellfwd protocol header.".to_string(),
                        )
                    } else {
                        HandshakeStep::InProgress
                    };
                },
                Err(err) => {
                    return HandshakeStep::Rejected(format!(
                        "Failed reading client header: {err}.",
                    ));
                },
            }
        }
        if &self.magic != MAGIC_HEADER {
            return HandshakeStep::Rejected(format!("{}", ProtocolError::InvalidMagic(self.magic)));
        }

        let mut scratch = [0u8; 1024];
        let mut bytes_read = 0usize;
        loop {
            match self.decoder.next_frame() {
                Ok(Some(Frame::ClientHello { capabilities })) => {
                    return HandshakeStep::Ready { capabilities };
                },
                Ok(Some(other)) => {
                    return HandshakeStep::Rejected(format!(
                        "Expected ClientHello, received {other:?}.",
                    ));
                },
                Ok(None) => {},
                Err(err) => {
                    return HandshakeStep::Rejected(format!("Invalid ClientHello frame: {err}"));
                },
            }
            if bytes_read >= HANDSHAKE_MAX_BUFFER_BYTES {
                return HandshakeStep::Rejected(
                    "Client exceeded handshake read budget before completing ClientHello."
                        .to_string(),
                );
            }
            match self.stream.read(&mut scratch) {
                Ok(0) => {
                    return HandshakeStep::Rejected(
                        "Client closed connection before sending ClientHello.".to_string(),
                    );
                },
                Ok(n) => {
                    bytes_read += n;
                    if let Err(err) = self.decoder.push_bytes(&scratch[..n]) {
                        return HandshakeStep::Rejected(format!(
                            "Client exceeded handshake buffer limit: {err}",
                        ));
                    }
                },
                Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => {
                    return if now >= self.deadline {
                        HandshakeStep::Rejected(
                            "Timed out waiting for shellfwd ClientHello frame.".to_string(),
                        )
                    } else {
                        HandshakeStep::InProgress
                    };
                },
                Err(err) => {
                    return HandshakeStep::Rejected(format!("Failed reading ClientHello: {err}.",));
                },
            }
        }
    }
}

#[cfg(not(loom))]
fn dispatch_client_frame<B: RemoteNotificationBus, T: RemoteTrayBus, H: RemoteThemeBus>(
    frame: Frame,
    negotiated_capabilities: u32,
    write_queue: &mut WriteQueue,
    bus: &mut B,
    tray: &mut T,
    theme: &mut H,
) -> bool {
    match frame {
        Frame::CapabilitiesUpdate { capabilities } => {
            debug!(
                count = capabilities.len(),
                "Updated remote notification capabilities."
            );
            bus.set_capabilities(capabilities);
            true
        },
        Frame::NotificationActivationToken { remote_id, token } => {
            if let Err(err) = bus.emit_activation_token(remote_id, &token) {
                warn!(
                    remote_id,
                    "Failed to emit remote ActivationToken signal: {err:#}",
                );
            }
            true
        },
        Frame::ActionInvoked {
            remote_id,
            action_key,
        } => {
            if let Err(err) = bus.emit_action_invoked(remote_id, &action_key) {
                warn!(
                    remote_id,
                    action_key, "Failed to emit remote ActionInvoked signal: {err:#}",
                );
            }
            true
        },
        Frame::NotificationClosed { remote_id, reason } => {
            if let Err(err) = bus.emit_notification_closed(remote_id, reason) {
                warn!(
                    remote_id,
                    reason, "Failed to emit remote NotificationClosed signal: {err:#}",
                );
            }
            true
        },
        Frame::TrayProvideActivationToken { item_id, token } => {
            if negotiated_capabilities & CAP_TRAY == 0 {
                warn!(
                    item_id,
                    "Ignoring TrayProvideActivationToken because CAP_TRAY was not negotiated.",
                );
                return true;
            }
            if let Err(err) = tray.provide_activation_token(item_id, token) {
                warn!(
                    item_id,
                    "Failed to deliver remote tray activation token: {err:#}",
                );
            }
            true
        },
        Frame::TrayItemAction { item_id, action } => {
            if negotiated_capabilities & CAP_TRAY == 0 {
                warn!(
                    item_id,
                    "Ignoring TrayItemAction because CAP_TRAY was not negotiated.",
                );
                return true;
            }
            if let Err(err) = tray.invoke_item_action(item_id, action) {
                warn!(item_id, "Failed to invoke remote tray item action: {err:#}");
            }
            true
        },
        Frame::TrayMenuEvent(event) => {
            if negotiated_capabilities & CAP_TRAY == 0 {
                warn!(
                    item_id = event.item_id,
                    "Ignoring TrayMenuEvent because CAP_TRAY was not negotiated.",
                );
                return true;
            }
            let item_id = event.item_id;
            if let Err(err) = tray.invoke_menu_event(event) {
                warn!(item_id, "Failed to invoke remote tray menu event: {err:#}");
            }
            true
        },
        Frame::TrayMenuRefreshRequest { item_id, parent_id } => {
            if negotiated_capabilities & CAP_TRAY == 0 {
                warn!(
                    item_id,
                    "Ignoring TrayMenuRefreshRequest because CAP_TRAY was not negotiated.",
                );
                return true;
            }
            if let Err(err) = tray.request_menu_refresh(item_id, parent_id) {
                warn!(
                    item_id,
                    parent_id, "Failed to request remote tray menu refresh: {err:#}",
                );
            }
            true
        },
        Frame::ThemeUpdate(settings) => {
            if negotiated_capabilities & CAP_THEME == 0 {
                warn!("Ignoring ThemeUpdate because CAP_THEME was not negotiated.");
                return true;
            }
            let color_scheme = settings.color_scheme;
            let contrast = settings.contrast;
            if let Err(err) = theme.apply_theme(settings) {
                warn!(
                    color_scheme,
                    contrast, "Failed applying remote theme update: {err:#}",
                );
            }
            true
        },
        Frame::Ping => match write_queue.enqueue_frame(&Frame::Pong) {
            Ok(true) => true,
            Ok(false) => {
                warn!("Client outbound queue full while replying Pong; disconnecting.");
                false
            },
            Err(err) => {
                warn!("Failed to encode Pong frame: {err}");
                false
            },
        },
        Frame::Pong => true,
        Frame::Error(msg) => {
            warn!("Received error frame from shellfwd client: {msg}");
            false
        },
        other => {
            warn!("Received unexpected frame from shellfwd client: {other:?}");
            false
        },
    }
}

#[cfg(not(loom))]
fn enqueue_remote_tray_event(
    event: RemoteTrayEvent,
    negotiated_capabilities: u32,
    write_queue: &mut WriteQueue,
) -> bool {
    if negotiated_capabilities & CAP_TRAY == 0 {
        return true;
    }
    let frame = match event {
        RemoteTrayEvent::ItemUpsert(snapshot) => Frame::TrayItemUpsert(snapshot),
        RemoteTrayEvent::ItemRemoved { item_id } => Frame::TrayItemRemoved { item_id },
        RemoteTrayEvent::MenuUpdate(menu) => Frame::TrayMenuUpdate(menu),
    };
    match write_queue.enqueue_frame(&frame) {
        Ok(true) => true,
        Ok(false) => {
            warn!("Client outbound queue overflowed on tray event; disconnecting stalled client.");
            false
        },
        Err(err) => {
            warn!("Failed encoding outbound tray frame: {err}");
            true
        },
    }
}

#[cfg(not(loom))]
struct ActiveClient {
    stream: UnixStream,
    decoder: FrameDecoder,
    write_queue: WriteQueue,
    negotiated_capabilities: u32,
}

#[cfg(not(loom))]
impl ActiveClient {
    fn handle_client_frame<B: RemoteNotificationBus, T: RemoteTrayBus, H: RemoteThemeBus>(
        &mut self,
        frame: Frame,
        bus: &mut B,
        tray: &mut T,
        theme: &mut H,
    ) -> bool {
        dispatch_client_frame(
            frame,
            self.negotiated_capabilities,
            &mut self.write_queue,
            bus,
            tray,
            theme,
        )
    }

    fn enqueue_tray_event(&mut self, event: RemoteTrayEvent) -> bool {
        enqueue_remote_tray_event(event, self.negotiated_capabilities, &mut self.write_queue)
    }

    fn drain_decoded_frames<B: RemoteNotificationBus, T: RemoteTrayBus, H: RemoteThemeBus>(
        &mut self,
        bus: &mut B,
        tray: &mut T,
        theme: &mut H,
        frames_processed: &mut usize,
        enqueued_output: &mut bool,
    ) -> bool {
        while *frames_processed < MAX_FRAMES_PER_TICK {
            match self.decoder.next_frame() {
                Ok(Some(frame)) => {
                    *frames_processed += 1;
                    let prev_bytes = self.write_queue.queued_bytes();
                    if !self.handle_client_frame(frame, bus, tray, theme) {
                        return false;
                    }
                    if self.write_queue.queued_bytes() > prev_bytes {
                        *enqueued_output = true;
                    }
                },
                Ok(None) => break,
                Err(err) => {
                    warn!("Protocol error from shellfwd client: {err}");
                    return false;
                },
            }
        }
        true
    }

    fn read_and_process_bounded<B: RemoteNotificationBus, T: RemoteTrayBus, H: RemoteThemeBus>(
        &mut self,
        bus: &mut B,
        tray: &mut T,
        theme: &mut H,
        read_buf: &mut [u8],
        socket_readable: bool,
        enqueued_output: &mut bool,
    ) -> bool {
        let mut frames_processed = 0usize;
        if !self.drain_decoded_frames(bus, tray, theme, &mut frames_processed, enqueued_output) {
            return false;
        }
        if !socket_readable {
            return true;
        }
        let mut bytes_read = 0usize;
        while bytes_read < MAX_READ_BYTES_PER_TICK && frames_processed < MAX_FRAMES_PER_TICK {
            match self.stream.read(read_buf) {
                Ok(0) => {
                    info!("shellfwd client disconnected.");
                    return false;
                },
                Ok(n) => {
                    bytes_read += n;
                    if let Err(err) = self.decoder.push_bytes(&read_buf[..n]) {
                        warn!("Client exceeded inbound buffer limit: {err}");
                        return false;
                    }
                    if !self.drain_decoded_frames(
                        bus,
                        tray,
                        theme,
                        &mut frames_processed,
                        enqueued_output,
                    ) {
                        return false;
                    }
                },
                Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => break,
                Err(err) => {
                    debug!("Client socket read error: {err}.");
                    return false;
                },
            }
        }
        true
    }

    fn enqueue_bus_event<B: RemoteNotificationBus>(
        &mut self,
        event: RemoteBusEvent,
        bus: &mut B,
    ) -> bool {
        match event {
            RemoteBusEvent::Notify(req) => {
                if self.negotiated_capabilities & CAP_NOTIFICATIONS == 0 {
                    if let Err(err) =
                        bus.emit_notification_closed(req.remote_id, CLOSE_REASON_UNDEFINED)
                    {
                        debug!(
                            remote_id = req.remote_id,
                            "Failed closing unnegotiated notification: {err:#}",
                        );
                    }
                    return true;
                }
                let remote_id = req.remote_id;
                match self.write_queue.enqueue_frame(&Frame::Notify(req)) {
                    Ok(true) => true,
                    Ok(false) => {
                        warn!(
                            remote_id,
                            "Client outbound queue overflowed; disconnecting stalled client.",
                        );
                        if let Err(err) =
                            bus.emit_notification_closed(remote_id, CLOSE_REASON_UNDEFINED)
                        {
                            debug!(remote_id, "Failed closing dropped notification: {err:#}");
                        }
                        false
                    },
                    Err(err) => {
                        warn!(remote_id, "Failed encoding Notify frame: {err}");
                        if let Err(close_err) =
                            bus.emit_notification_closed(remote_id, CLOSE_REASON_UNDEFINED)
                        {
                            debug!(
                                remote_id,
                                "Failed closing unencodable notification: {close_err:#}"
                            );
                        }
                        true
                    },
                }
            },
            RemoteBusEvent::CloseNotification { remote_id } => {
                if self.negotiated_capabilities & CAP_NOTIFICATIONS == 0 {
                    return true;
                }
                match self
                    .write_queue
                    .enqueue_frame(&Frame::CloseNotification { remote_id })
                {
                    Ok(true) => true,
                    Ok(false) => {
                        warn!(
                            remote_id,
                            "Client outbound queue overflowed on CloseNotification; disconnecting.",
                        );
                        false
                    },
                    Err(err) => {
                        warn!(remote_id, "Failed encoding CloseNotification frame: {err}");
                        true
                    },
                }
            },
            RemoteBusEvent::DetachedClosed { remote_id, reason } => {
                if let Err(err) = bus.emit_notification_closed(remote_id, reason) {
                    debug!(
                        remote_id,
                        reason, "Failed emitting deferred NotificationClosed signal: {err:#}",
                    );
                }
                true
            },
        }
    }
}

#[cfg(not(loom))]
fn promote_pending_client<B: RemoteNotificationBus, T: RemoteTrayBus, H: RemoteThemeBus>(
    mut pending: PendingHandshake,
    client_caps: u32,
    config: &ServerConfig,
    active: &mut Option<ActiveClient>,
    bus: &mut B,
    tray: &mut T,
    theme: &mut H,
) {
    let negotiated_capabilities = client_caps & config.supported_capabilities;
    let mut write_queue = WriteQueue::default();
    let mut hello_wire = Vec::from(MAGIC_HEADER.as_slice());
    let server_hello = Frame::ServerHello {
        capabilities: negotiated_capabilities,
    };
    let encoded_hello =
        encode_frame_vec(&server_hello).expect("validated ServerHello always encodes");
    hello_wire.extend_from_slice(&encoded_hello);
    assert!(
        write_queue.enqueue(hello_wire),
        "initial ServerHello must fit in fresh WriteQueue",
    );

    if active.take().is_some() {
        info!("Authenticated replacement client connected; displacing active shellfwd session.");
        bus.set_client_connected(false);
        let _ = tray.set_tray_client_connected(false);
        let _ = tray.drain_events();
    }

    pending
        .decoder
        .set_max_buffer_bytes(MAX_DECODER_BUFFER_BYTES);
    let mut client = ActiveClient {
        stream: pending.stream,
        decoder: pending.decoder,
        write_queue,
        negotiated_capabilities,
    };

    bus.set_client_connected(true);

    if negotiated_capabilities & CAP_TRAY != 0 {
        for replay_frame in tray.set_tray_client_connected(true) {
            match client.write_queue.enqueue_frame(&replay_frame) {
                Ok(true) => {},
                Ok(false) => {
                    warn!("Client outbound queue overflowed during initial tray replay.");
                    bus.set_client_connected(false);
                    let _ = tray.set_tray_client_connected(false);
                    return;
                },
                Err(err) => {
                    warn!("Failed encoding tray replay frame: {err}");
                },
            }
        }
    } else {
        let _ = tray.set_tray_client_connected(false);
    }

    // Handle any frames pipelined right after ClientHello up to the per-tick
    // budget (any remaining buffered frames run on the next zero-timeout tick).
    let mut frames_processed = 0usize;
    let mut enqueued = false;
    if !client.drain_decoded_frames(bus, tray, theme, &mut frames_processed, &mut enqueued) {
        bus.set_client_connected(false);
        let _ = tray.set_tray_client_connected(false);
        return;
    }
    let _ = enqueued;

    if let Err(err) = client.write_queue.flush_to(&mut client.stream) {
        debug!("Failed flushing ServerHello to client: {err}.");
        bus.set_client_connected(false);
        let _ = tray.set_tray_client_connected(false);
        return;
    }

    info!(
        capabilities = format_args!("0x{negotiated_capabilities:04x}"),
        "Attached shellfwd client.",
    );
    *active = Some(client);
}

#[cfg(not(loom))]
fn accept_pending_clients(
    listener: &UnixListener,
    pending: &mut VecDeque<PendingHandshake>,
    handshake_timeout: Duration,
) {
    const MAX_ACCEPTS_PER_TICK: usize = MAX_PENDING_HANDSHAKES * 2;
    for _ in 0..MAX_ACCEPTS_PER_TICK {
        match listener.accept() {
            Ok((stream, _addr)) => {
                if let Err(err) = stream.set_nonblocking(true) {
                    warn!("Failed to set accepted client socket non-blocking: {err}.");
                    continue;
                }
                if pending.len() >= MAX_PENDING_HANDSHAKES {
                    // Evict oldest unauthenticated connection so silent
                    // connections cannot lock out a legitimate reconnecting client.
                    pending.pop_front();
                    debug!("Evicted oldest pending pre-handshake connection.");
                }
                pending.push_back(PendingHandshake::new(stream, handshake_timeout));
            },
            Err(err) if err.kind() == io::ErrorKind::WouldBlock => break,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => {
                warn!("Accept error on listening socket: {err}.");
                break;
            },
        }
    }
}

#[cfg(not(loom))]
fn advance_pending_handshakes<B: RemoteNotificationBus, T: RemoteTrayBus, H: RemoteThemeBus>(
    pending: &mut VecDeque<PendingHandshake>,
    ready_flags: &[bool],
    config: &ServerConfig,
    active: &mut Option<ActiveClient>,
    bus: &mut B,
    tray: &mut T,
    theme: &mut H,
) {
    let now = BootTime::now();
    let count = pending.len();
    for idx in 0..count {
        let Some(mut entry) = pending.pop_front() else {
            break;
        };
        let should_step = ready_flags.get(idx).copied().unwrap_or(true) || now >= entry.deadline;
        if !should_step {
            pending.push_back(entry);
            continue;
        }
        match entry.step(now) {
            HandshakeStep::InProgress => pending.push_back(entry),
            HandshakeStep::Ready { capabilities } => {
                promote_pending_client(entry, capabilities, config, active, bus, tray, theme);
            },
            HandshakeStep::Rejected(reason) => {
                warn!("Rejected shellfwd client handshake: {reason}");
                send_handshake_error(&mut entry.stream, &reason);
            },
        }
    }
}

#[cfg(not(loom))]
fn handle_detached_bus_events<B: RemoteNotificationBus>(bus: &mut B) {
    for event in bus.drain_events() {
        match event {
            RemoteBusEvent::DetachedClosed { remote_id, reason } => {
                if let Err(err) = bus.emit_notification_closed(remote_id, reason) {
                    debug!(
                        remote_id,
                        reason, "Failed emitting detached NotificationClosed signal: {err:#}",
                    );
                }
            },
            RemoteBusEvent::Notify(req) => {
                if let Err(err) =
                    bus.emit_notification_closed(req.remote_id, CLOSE_REASON_UNDEFINED)
                {
                    debug!(
                        remote_id = req.remote_id,
                        "Failed emitting NotificationClosed for notification racing disconnect: {err:#}",
                    );
                }
            },
            RemoteBusEvent::CloseNotification { remote_id: _ } => {},
        }
    }
}

#[cfg(not(loom))]
fn compute_poll_timeout(
    active: Option<&ActiveClient>,
    pending: &VecDeque<PendingHandshake>,
) -> PollTimeout {
    if active.is_some_and(|client| client.decoder.has_complete_frame()) {
        return PollTimeout::ZERO;
    }
    if let Some(earliest) = pending.iter().map(|entry| entry.deadline).min() {
        timeout_until(earliest).unwrap_or(PollTimeout::ZERO)
    } else {
        PollTimeout::NONE
    }
}

/// Runs the single-active-client `shellfwdd` server loop on `listener` until
/// `shutdown_fd` becomes readable.
///
/// While detached (and while idle with an attached client and no pending
/// handshakes), `poll(2)` sleeps indefinitely with 0% idle CPU. Incoming
/// connections complete `MAGIC_HEADER` + `ClientHello` asynchronously without
/// blocking the event loop or displacing the active client until authenticated.
#[cfg(not(loom))]
pub fn run_server<B: RemoteNotificationBus, T: RemoteTrayBus, H: RemoteThemeBus>(
    listener: UnixListener,
    config: ServerConfig,
    bus: &mut B,
    tray: &mut T,
    theme: &mut H,
    shutdown_fd: BorrowedFd<'_>,
) -> Result<()> {
    listener
        .set_nonblocking(true)
        .context("Failed to set listening socket non-blocking.")?;

    let mut active: Option<ActiveClient> = None;
    let mut pending: VecDeque<PendingHandshake> = VecDeque::new();
    let mut read_buf = [0u8; READ_CHUNK_SIZE];

    loop {
        let timeout = compute_poll_timeout(active.as_ref(), &pending);
        let mut fds = Vec::with_capacity(5 + pending.len());
        fds.push(PollFd::new(listener.as_fd(), PollFlags::POLLIN));
        fds.push(PollFd::new(shutdown_fd, PollFlags::POLLIN));
        fds.push(PollFd::new(bus.wakeup_fd(), PollFlags::POLLIN));

        let tray_poll_idx = tray.wakeup_fd().map(|tray_fd| {
            let idx = fds.len();
            fds.push(PollFd::new(tray_fd, PollFlags::POLLIN));
            idx
        });
        let active_poll_idx = active.as_ref().map(|client| {
            let mut sock_events = PollFlags::POLLIN;
            if !client.write_queue.is_empty() {
                sock_events |= PollFlags::POLLOUT;
            }
            let idx = fds.len();
            fds.push(PollFd::new(client.stream.as_fd(), sock_events));
            idx
        });
        let pending_start_idx = fds.len();
        for entry in &pending {
            fds.push(PollFd::new(entry.stream.as_fd(), PollFlags::POLLIN));
        }

        poll_interruptible(&mut fds, timeout)?;

        let listener_revents = fds[0].revents().unwrap_or_else(PollFlags::empty);
        let shutdown_revents = fds[1].revents().unwrap_or_else(PollFlags::empty);
        let bus_revents = fds[2].revents().unwrap_or_else(PollFlags::empty);
        let tray_revents = tray_poll_idx
            .and_then(|idx| fds[idx].revents())
            .unwrap_or_else(PollFlags::empty);
        let active_revents = active_poll_idx
            .and_then(|idx| fds[idx].revents())
            .unwrap_or_else(PollFlags::empty);
        let pending_ready: Vec<bool> = fds[pending_start_idx..]
            .iter()
            .map(|pfd| {
                pfd.revents().is_some_and(|flags| {
                    flags.intersects(PollFlags::POLLIN | PollFlags::POLLHUP | PollFlags::POLLERR)
                })
            })
            .collect();

        if shutdown_revents.intersects(PollFlags::POLLIN | PollFlags::POLLERR | PollFlags::POLLNVAL)
        {
            info!("Shutdown signal received; stopping shellfwdd.");
            break;
        }

        if !pending.is_empty() {
            advance_pending_handshakes(
                &mut pending,
                &pending_ready,
                &config,
                &mut active,
                bus,
                tray,
                theme,
            );
        }

        if listener_revents.contains(PollFlags::POLLIN) {
            let prev_len = pending.len();
            accept_pending_clients(&listener, &mut pending, config.handshake_timeout);
            if pending.len() > prev_len || !pending.is_empty() {
                // Step newly accepted clients once immediately so fast clients
                // complete handshake without waiting an extra poll cycle, while
                // silent peers return WouldBlock immediately.
                advance_pending_handshakes(
                    &mut pending,
                    &[],
                    &config,
                    &mut active,
                    bus,
                    tray,
                    theme,
                );
            }
        }

        if let Some(client) = active.as_mut() {
            let mut disconnect = false;
            let mut enqueued_output = false;

            let socket_readable = active_revents.intersects(PollFlags::POLLIN | PollFlags::POLLHUP);
            if (socket_readable || client.decoder.has_complete_frame())
                && !client.read_and_process_bounded(
                    bus,
                    tray,
                    theme,
                    &mut read_buf,
                    socket_readable,
                    &mut enqueued_output,
                )
            {
                disconnect = true;
            }

            if !disconnect && bus_revents.contains(PollFlags::POLLIN) {
                for event in bus.drain_events() {
                    let prev_bytes = client.write_queue.queued_bytes();
                    if !client.enqueue_bus_event(event, bus) {
                        disconnect = true;
                        break;
                    }
                    if client.write_queue.queued_bytes() > prev_bytes {
                        enqueued_output = true;
                    }
                }
            }

            if !disconnect && tray_revents.contains(PollFlags::POLLIN) {
                for event in tray.drain_events() {
                    let prev_bytes = client.write_queue.queued_bytes();
                    if !client.enqueue_tray_event(event) {
                        disconnect = true;
                        break;
                    }
                    if client.write_queue.queued_bytes() > prev_bytes {
                        enqueued_output = true;
                    }
                }
            }

            if !disconnect
                && !client.write_queue.is_empty()
                && (active_revents.contains(PollFlags::POLLOUT) || enqueued_output)
                && let Err(err) = client.write_queue.flush_to(&mut client.stream)
            {
                debug!("Client socket write error: {err}.");
                disconnect = true;
            }

            if disconnect || active_revents.intersects(PollFlags::POLLERR | PollFlags::POLLNVAL) {
                drop(active.take());
                bus.set_client_connected(false);
                let _ = tray.set_tray_client_connected(false);
                handle_detached_bus_events(bus);
                let _ = tray.drain_events();
            }
        } else {
            if bus_revents.contains(PollFlags::POLLIN) {
                handle_detached_bus_events(bus);
            }
            if tray_revents.contains(PollFlags::POLLIN) {
                // Keep tray wakeup drained while detached; registry already
                // caches snapshots for replay on next CAP_TRAY client attach.
                let _ = tray.drain_events();
            }
        }
    }

    drop(pending);
    drop(active);
    bus.set_client_connected(false);
    let _ = tray.set_tray_client_connected(false);
    Ok(())
}

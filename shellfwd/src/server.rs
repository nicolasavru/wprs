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

//! Single-active-client `shellfwdd` server with clean client displacement,
//! `Ping`/`Pong` liveness, non-blocking D-Bus notification relay, and 0% idle
//! CPU while detached.

#![forbid(unsafe_code)]

use std::io;
use std::io::Read;
use std::io::Write;
use std::os::fd::AsFd;
use std::os::fd::BorrowedFd;
use std::os::unix::net::UnixListener;
use std::os::unix::net::UnixStream;
use std::time::Duration;
use std::time::Instant;

use anyhow::Context;
use anyhow::Result;
use nix::errno::Errno;
use nix::poll::PollFd;
use nix::poll::PollFlags;
use nix::poll::PollTimeout;
use tracing::debug;
use tracing::info;
use tracing::warn;

use crate::dbus::RemoteBusEvent;
use crate::dbus::RemoteNotificationBus;
use crate::notifications::CLOSE_REASON_UNDEFINED;
use crate::protocol::CAP_NOTIFICATIONS;
use crate::protocol::CAP_THEME;
use crate::protocol::CAP_TRAY;
use crate::protocol::Frame;
use crate::protocol::FrameDecoder;
use crate::protocol::MAGIC_HEADER;
use crate::protocol::ProtocolError;
use crate::protocol::WriteQueue;
use crate::protocol::encode_frame_vec;
use crate::theme_dbus::RemoteThemeBus;
use crate::tray_dbus::RemoteTrayBus;
use crate::tray_dbus::RemoteTrayEvent;

#[cfg(test)]
#[path = "server_tests.rs"]
mod tests;

const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(5);
const READ_CHUNK_SIZE: usize = 16 * 1024;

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

enum ClientHandshakeResult {
    Ready { capabilities: u32 },
    Shutdown,
    Rejected(String),
}

fn read_client_handshake(
    stream: &mut UnixStream,
    decoder: &mut FrameDecoder,
    shutdown_fd: BorrowedFd<'_>,
    deadline: Instant,
) -> ClientHandshakeResult {
    let mut magic = [0u8; MAGIC_HEADER.len()];
    let mut magic_read = 0usize;
    while magic_read < magic.len() {
        let Some(timeout) = timeout_until(deadline) else {
            return ClientHandshakeResult::Rejected(
                "Timed out waiting for shellfwd protocol header.".to_string(),
            );
        };
        let mut fds = [
            PollFd::new(stream.as_fd(), PollFlags::POLLIN),
            PollFd::new(shutdown_fd, PollFlags::POLLIN),
        ];
        let ready = match poll_interruptible(&mut fds, timeout) {
            Ok(ready) => ready,
            Err(err) => {
                return ClientHandshakeResult::Rejected(format!("Handshake poll error: {err}."));
            },
        };
        if ready == 0 {
            continue;
        }
        if fds[1]
            .revents()
            .is_some_and(|flags| flags.intersects(PollFlags::POLLIN | PollFlags::POLLERR))
        {
            return ClientHandshakeResult::Shutdown;
        }
        match stream.read(&mut magic[magic_read..]) {
            Ok(0) => {
                return ClientHandshakeResult::Rejected(
                    "Client closed connection before sending protocol header.".to_string(),
                );
            },
            Ok(n) => magic_read += n,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) if err.kind() == io::ErrorKind::WouldBlock => continue,
            Err(err) => {
                return ClientHandshakeResult::Rejected(format!(
                    "Failed reading client header: {err}."
                ));
            },
        }
    }
    if &magic != MAGIC_HEADER {
        return ClientHandshakeResult::Rejected(format!("{}", ProtocolError::InvalidMagic(magic)));
    }

    let mut scratch = [0u8; 512];
    loop {
        match decoder.next_frame() {
            Ok(Some(Frame::ClientHello { capabilities })) => {
                return ClientHandshakeResult::Ready { capabilities };
            },
            Ok(Some(other)) => {
                return ClientHandshakeResult::Rejected(format!(
                    "Expected ClientHello, received {other:?}."
                ));
            },
            Ok(None) => {},
            Err(err) => {
                return ClientHandshakeResult::Rejected(format!(
                    "Invalid ClientHello frame: {err}"
                ));
            },
        }
        let Some(timeout) = timeout_until(deadline) else {
            return ClientHandshakeResult::Rejected(
                "Timed out waiting for shellfwd ClientHello frame.".to_string(),
            );
        };
        let mut fds = [
            PollFd::new(stream.as_fd(), PollFlags::POLLIN),
            PollFd::new(shutdown_fd, PollFlags::POLLIN),
        ];
        let ready = match poll_interruptible(&mut fds, timeout) {
            Ok(ready) => ready,
            Err(err) => {
                return ClientHandshakeResult::Rejected(format!("Handshake poll error: {err}."));
            },
        };
        if ready == 0 {
            continue;
        }
        if fds[1]
            .revents()
            .is_some_and(|flags| flags.intersects(PollFlags::POLLIN | PollFlags::POLLERR))
        {
            return ClientHandshakeResult::Shutdown;
        }
        match stream.read(&mut scratch) {
            Ok(0) => {
                return ClientHandshakeResult::Rejected(
                    "Client closed connection before sending ClientHello.".to_string(),
                );
            },
            Ok(n) => decoder.push_bytes(&scratch[..n]),
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) if err.kind() == io::ErrorKind::WouldBlock => continue,
            Err(err) => {
                return ClientHandshakeResult::Rejected(format!(
                    "Failed reading ClientHello: {err}."
                ));
            },
        }
    }
}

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
            if let Err(err) = theme.apply_theme(settings) {
                warn!(
                    color_scheme = settings.color_scheme,
                    contrast = settings.contrast,
                    "Failed applying remote theme update: {err:#}",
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

struct ActiveClient {
    stream: UnixStream,
    decoder: FrameDecoder,
    write_queue: WriteQueue,
    negotiated_capabilities: u32,
}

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

enum AttachOutcome {
    Attached(ActiveClient),
    Rejected,
    Shutdown,
}

fn attach_client<B: RemoteNotificationBus, T: RemoteTrayBus, H: RemoteThemeBus>(
    mut stream: UnixStream,
    config: &ServerConfig,
    bus: &mut B,
    tray: &mut T,
    theme: &mut H,
    shutdown_fd: BorrowedFd<'_>,
) -> AttachOutcome {
    if let Err(err) = stream.set_nonblocking(true) {
        warn!("Failed to set accepted client socket non-blocking: {err}.");
        return AttachOutcome::Rejected;
    }

    let mut decoder = FrameDecoder::new();
    let deadline = Instant::now() + config.handshake_timeout;
    let client_caps = match read_client_handshake(&mut stream, &mut decoder, shutdown_fd, deadline)
    {
        ClientHandshakeResult::Ready { capabilities } => capabilities,
        ClientHandshakeResult::Shutdown => return AttachOutcome::Shutdown,
        ClientHandshakeResult::Rejected(reason) => {
            warn!("Rejected shellfwd client handshake: {reason}");
            send_handshake_error(&mut stream, &reason);
            return AttachOutcome::Rejected;
        },
    };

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

    let mut client = ActiveClient {
        stream,
        decoder,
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
                    return AttachOutcome::Rejected;
                },
                Err(err) => {
                    warn!("Failed encoding tray replay frame: {err}");
                },
            }
        }
    } else {
        let _ = tray.set_tray_client_connected(false);
    }

    // Handle any frames pipelined right after ClientHello (for example
    // CapabilitiesUpdate, ThemeUpdate, or Ping).
    loop {
        match client.decoder.next_frame() {
            Ok(Some(frame)) => {
                if !client.handle_client_frame(frame, bus, tray, theme) {
                    bus.set_client_connected(false);
                    let _ = tray.set_tray_client_connected(false);
                    return AttachOutcome::Rejected;
                }
            },
            Ok(None) => break,
            Err(err) => {
                warn!("Invalid pipelined frame from client: {err}");
                bus.set_client_connected(false);
                let _ = tray.set_tray_client_connected(false);
                return AttachOutcome::Rejected;
            },
        }
    }

    if let Err(err) = client.write_queue.flush_to(&mut client.stream) {
        debug!("Failed flushing ServerHello to client: {err}.");
        bus.set_client_connected(false);
        let _ = tray.set_tray_client_connected(false);
        return AttachOutcome::Rejected;
    }

    info!(
        capabilities = format_args!("0x{negotiated_capabilities:04x}"),
        "Attached shellfwd client.",
    );
    AttachOutcome::Attached(client)
}

fn accept_latest_client(listener: &UnixListener) -> Option<UnixStream> {
    let mut latest = None;
    loop {
        match listener.accept() {
            Ok((stream, _addr)) => {
                if latest.replace(stream).is_some() {
                    debug!("Displaced backlogged pending client in accept burst.");
                }
            },
            Err(err) if err.kind() == io::ErrorKind::WouldBlock => break,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => {
                warn!("Accept error on listening socket: {err}.");
                break;
            },
        }
    }
    latest
}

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

/// Runs the single-active-client `shellfwdd` server loop on `listener` until
/// `shutdown_fd` becomes readable.
///
/// While detached (and while idle with an attached client), `poll(2)` sleeps
/// indefinitely with 0% idle CPU. Connecting a second client cleanly displaces
/// the previous client without interrupting the D-Bus services.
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
    let mut read_buf = [0u8; READ_CHUNK_SIZE];

    loop {
        let Some(client) = active.as_mut() else {
            let mut fds = Vec::with_capacity(4);
            fds.push(PollFd::new(listener.as_fd(), PollFlags::POLLIN));
            fds.push(PollFd::new(shutdown_fd, PollFlags::POLLIN));
            fds.push(PollFd::new(bus.wakeup_fd(), PollFlags::POLLIN));
            if let Some(tray_fd) = tray.wakeup_fd() {
                fds.push(PollFd::new(tray_fd, PollFlags::POLLIN));
            }
            poll_interruptible(&mut fds, PollTimeout::NONE)?;

            let listener_revents = fds[0].revents().unwrap_or_else(PollFlags::empty);
            let shutdown_revents = fds[1].revents().unwrap_or_else(PollFlags::empty);
            let bus_revents = fds[2].revents().unwrap_or_else(PollFlags::empty);
            let tray_revents = fds
                .get(3)
                .and_then(PollFd::revents)
                .unwrap_or_else(PollFlags::empty);

            if shutdown_revents
                .intersects(PollFlags::POLLIN | PollFlags::POLLERR | PollFlags::POLLNVAL)
            {
                info!("Shutdown signal received; stopping shellfwdd.");
                break;
            }
            if bus_revents.contains(PollFlags::POLLIN) {
                handle_detached_bus_events(bus);
            }
            if tray_revents.contains(PollFlags::POLLIN) {
                // Keep tray wakeup drained while detached; registry already
                // caches snapshots for replay on next CAP_TRAY client attach.
                let _ = tray.drain_events();
            }
            if listener_revents.contains(PollFlags::POLLIN)
                && let Some(stream) = accept_latest_client(&listener)
            {
                match attach_client(stream, &config, bus, tray, theme, shutdown_fd) {
                    AttachOutcome::Attached(new_client) => active = Some(new_client),
                    AttachOutcome::Rejected => {},
                    AttachOutcome::Shutdown => {
                        info!("Shutdown signal received during client handshake.");
                        break;
                    },
                }
            }
            continue;
        };

        let mut sock_events = PollFlags::POLLIN;
        if !client.write_queue.is_empty() {
            sock_events |= PollFlags::POLLOUT;
        }
        let mut fds = Vec::with_capacity(5);
        fds.push(PollFd::new(listener.as_fd(), PollFlags::POLLIN));
        fds.push(PollFd::new(shutdown_fd, PollFlags::POLLIN));
        fds.push(PollFd::new(client.stream.as_fd(), sock_events));
        fds.push(PollFd::new(bus.wakeup_fd(), PollFlags::POLLIN));
        if let Some(tray_fd) = tray.wakeup_fd() {
            fds.push(PollFd::new(tray_fd, PollFlags::POLLIN));
        }
        poll_interruptible(&mut fds, PollTimeout::NONE)?;

        let listener_revents = fds[0].revents().unwrap_or_else(PollFlags::empty);
        let shutdown_revents = fds[1].revents().unwrap_or_else(PollFlags::empty);
        let sock_revents = fds[2].revents().unwrap_or_else(PollFlags::empty);
        let bus_revents = fds[3].revents().unwrap_or_else(PollFlags::empty);
        let tray_revents = fds
            .get(4)
            .and_then(PollFd::revents)
            .unwrap_or_else(PollFlags::empty);

        if shutdown_revents.intersects(PollFlags::POLLIN | PollFlags::POLLERR | PollFlags::POLLNVAL)
        {
            info!("Shutdown signal received; closing active shellfwd client.");
            break;
        }

        if listener_revents.contains(PollFlags::POLLIN)
            && let Some(new_stream) = accept_latest_client(&listener)
        {
            info!("New client connected; displacing active shellfwd session.");
            drop(active.take());
            bus.set_client_connected(false);
            let _ = tray.set_tray_client_connected(false);
            handle_detached_bus_events(bus);
            let _ = tray.drain_events();
            match attach_client(new_stream, &config, bus, tray, theme, shutdown_fd) {
                AttachOutcome::Attached(new_client) => active = Some(new_client),
                AttachOutcome::Rejected => {},
                AttachOutcome::Shutdown => {
                    info!("Shutdown signal received during replacement handshake.");
                    break;
                },
            }
            continue;
        }

        let mut disconnect = false;
        let mut enqueued_output = false;

        if sock_revents.intersects(PollFlags::POLLIN | PollFlags::POLLHUP) {
            loop {
                match client.stream.read(&mut read_buf) {
                    Ok(0) => {
                        info!("shellfwd client disconnected.");
                        disconnect = true;
                        break;
                    },
                    Ok(n) => {
                        client.decoder.push_bytes(&read_buf[..n]);
                        loop {
                            match client.decoder.next_frame() {
                                Ok(Some(frame)) => {
                                    let prev_bytes = client.write_queue.queued_bytes();
                                    if !client.handle_client_frame(frame, bus, tray, theme) {
                                        disconnect = true;
                                        break;
                                    }
                                    if client.write_queue.queued_bytes() > prev_bytes {
                                        enqueued_output = true;
                                    }
                                },
                                Ok(None) => break,
                                Err(err) => {
                                    warn!("Protocol error from shellfwd client: {err}");
                                    disconnect = true;
                                    break;
                                },
                            }
                        }
                        if disconnect {
                            break;
                        }
                    },
                    Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                    Err(err) if err.kind() == io::ErrorKind::WouldBlock => break,
                    Err(err) => {
                        debug!("Client socket read error: {err}.");
                        disconnect = true;
                        break;
                    },
                }
            }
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
            && (sock_revents.contains(PollFlags::POLLOUT) || enqueued_output)
            && let Err(err) = client.write_queue.flush_to(&mut client.stream)
        {
            debug!("Client socket write error: {err}.");
            disconnect = true;
        }

        if disconnect || sock_revents.intersects(PollFlags::POLLERR | PollFlags::POLLNVAL) {
            drop(active.take());
            bus.set_client_connected(false);
            let _ = tray.set_tray_client_connected(false);
            handle_detached_bus_events(bus);
            let _ = tray.drain_events();
        }
    }

    drop(active);
    bus.set_client_connected(false);
    let _ = tray.set_tray_client_connected(false);
    Ok(())
}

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

//! Local `shellfwd` client connecting to a forwarded `shellfwdd` Unix socket
//! with suspend-aware `CLOCK_BOOTTIME` keepalives, `logind` `PrepareForSleep`
//! resume probing, bounded exponential reconnect backoff, local D-Bus
//! capability reporting, bidirectional notification ID translation, and
//! optional display prefix formatting.

#![forbid(unsafe_code)]

use std::io;
use std::io::Read;
use std::os::fd::AsFd;
use std::os::fd::BorrowedFd;
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::time::Duration;

use anyhow::Context;
use anyhow::Result;
use anyhow::bail;
use nix::errno::Errno;
use nix::poll::PollFd;
use nix::poll::PollFlags;
use nix::poll::PollTimeout;
use tracing::debug;
use tracing::info;
use tracing::warn;

use crate::dbus::LocalBusSignal;
use crate::dbus::LocalNotificationBus;
use crate::dbus::SleepResumeMonitor;
use crate::dbus::ZbusSleepMonitor;
use crate::notifications::CLOSE_REASON_CLOSED;
use crate::notifications::CLOSE_REASON_UNDEFINED;
use crate::notifications::MAX_TRACKED_NOTIFICATIONS;
use crate::notifications::NotificationIdMap;
use crate::notifications::format_summary_with_prefix;
use crate::notifications::validate_prefix;
use crate::protocol::CAP_NOTIFICATIONS;
use crate::protocol::CAP_THEME;
use crate::protocol::CAP_TRAY;
use crate::protocol::Frame;
use crate::protocol::FrameDecoder;
use crate::protocol::MAGIC_HEADER;
use crate::protocol::ProtocolError;
use crate::protocol::WriteQueue;
use crate::protocol::encode_frame_vec;
use crate::theme_dbus::LocalThemeBus;
use crate::time::BootTime;
use crate::time::KeepaliveAction;
use crate::time::KeepaliveTracker;
use crate::tray_dbus::LocalTrayBus;
use crate::tray_dbus::LocalTrayEvent;

#[cfg(test)]
#[path = "client_tests.rs"]
mod tests;

/// Default initial reconnect backoff (`200 ms`).
pub const DEFAULT_RECONNECT_INITIAL_BACKOFF: Duration = Duration::from_millis(200);

/// Default maximum reconnect backoff (`5 s`).
pub const DEFAULT_RECONNECT_MAX_BACKOFF: Duration = Duration::from_secs(5);

const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);
const READ_CHUNK_SIZE: usize = 16 * 1024;
const MAX_READ_BYTES_PER_TICK: usize = 256 * 1024;
const MAX_FRAMES_PER_TICK: usize = 64;
const DEFAULT_KEEPALIVE_INTERVAL: Duration = Duration::from_secs(15);
const DEFAULT_KEEPALIVE_TIMEOUT: Duration = Duration::from_secs(10);

/// Configuration for the local `shellfwd` client.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct ClientConfig {
    /// Optional prefix prepended to forwarded notification summaries (off by
    /// default).
    pub prefix: Option<String>,
    /// Automatically reconnect with bounded exponential backoff on disconnect.
    pub reconnect: bool,
    /// Starting reconnect backoff delay (`200 ms` by default).
    pub reconnect_initial_backoff: Duration,
    /// Maximum reconnect backoff delay (`5 s` by default).
    pub reconnect_max_backoff: Duration,
    /// Idle interval before sending a `Frame::Ping` keepalive probe.
    pub keepalive_interval: Duration,
    /// Maximum wait for `Frame::Pong` after sending a keepalive `Frame::Ping`.
    pub keepalive_timeout: Duration,
    /// Maximum tracked `(remote_id, local_id)` pairs.
    pub max_tracked_notifications: usize,
    /// Opt in to `org.kde.StatusNotifierItem` / `com.canonical.dbusmenu`
    /// system-tray proxying (`false` by default).
    pub tray: bool,
    /// Sync local desktop appearance, interface, and font-rendering settings
    /// (`org.freedesktop.portal.Settings`) to `shellfwdd` (`true` by default).
    pub theme: bool,
}

impl Default for ClientConfig {
    fn default() -> Self {
        Self {
            prefix: None,
            reconnect: true,
            reconnect_initial_backoff: DEFAULT_RECONNECT_INITIAL_BACKOFF,
            reconnect_max_backoff: DEFAULT_RECONNECT_MAX_BACKOFF,
            keepalive_interval: DEFAULT_KEEPALIVE_INTERVAL,
            keepalive_timeout: DEFAULT_KEEPALIVE_TIMEOUT,
            max_tracked_notifications: MAX_TRACKED_NOTIFICATIONS,
            tray: false,
            theme: true,
        }
    }
}

/// Outcome of a single [`run_client_on_stream`] session.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum SessionOutcome {
    /// Terminated cleanly because `shutdown_fd` became readable.
    Shutdown,
    /// Peer closed or errored out; `handshake_completed` indicates whether
    /// `ServerHello` was reached (allowing reconnect backoff reset).
    Disconnected { handshake_completed: bool },
}

/// Computes the next bounded exponential reconnect backoff delay.
pub fn next_reconnect_backoff(current: Duration, max: Duration) -> Duration {
    current.saturating_mul(2).min(max)
}

fn validate_client_config(config: &ClientConfig) -> Result<()> {
    if let Some(prefix) = &config.prefix
        && let Err(reason) = validate_prefix(prefix)
    {
        bail!("Invalid --prefix value {prefix:?}: {reason}.");
    }
    if config.max_tracked_notifications == 0 {
        bail!("max_tracked_notifications must be greater than zero.");
    }
    if config.reconnect_initial_backoff.is_zero()
        || config.reconnect_max_backoff < config.reconnect_initial_backoff
    {
        bail!("Reconnect backoff bounds are invalid.");
    }
    Ok(())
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

fn is_shutdown_signaled(shutdown_fd: BorrowedFd<'_>) -> io::Result<bool> {
    let mut fds = [PollFd::new(shutdown_fd, PollFlags::POLLIN)];
    let ready = poll_interruptible(&mut fds, PollTimeout::ZERO)?;
    Ok(ready > 0
        && fds[0]
            .revents()
            .is_some_and(|flags| flags.intersects(PollFlags::POLLIN | PollFlags::POLLERR)))
}

enum BackoffOutcome {
    Elapsed,
    Resumed,
    Shutdown,
}

fn wait_for_backoff_or_shutdown<R: SleepResumeMonitor>(
    duration: Duration,
    shutdown_fd: BorrowedFd<'_>,
    mut resume: Option<&mut R>,
) -> io::Result<BackoffOutcome> {
    let deadline = BootTime::now() + duration;
    loop {
        let Some(remaining) = deadline.checked_duration_since(BootTime::now()) else {
            return Ok(BackoffOutcome::Elapsed);
        };
        if remaining.is_zero() {
            return Ok(BackoffOutcome::Elapsed);
        }
        let ms = remaining.as_millis().min(u128::from(u16::MAX)) as u16;
        let mut fds = Vec::with_capacity(2);
        fds.push(PollFd::new(shutdown_fd, PollFlags::POLLIN));
        if let Some(mon) = resume.as_deref() {
            fds.push(PollFd::new(mon.wakeup_fd(), PollFlags::POLLIN));
        }
        let ready = poll_interruptible(&mut fds, PollTimeout::from(ms.max(1)))?;
        if ready == 0 {
            continue;
        }
        if fds[0]
            .revents()
            .is_some_and(|flags| flags.intersects(PollFlags::POLLIN | PollFlags::POLLERR))
        {
            return Ok(BackoffOutcome::Shutdown);
        }
        if fds.len() > 1
            && fds[1]
                .revents()
                .is_some_and(|flags| flags.contains(PollFlags::POLLIN))
            && let Some(mon) = resume.as_deref_mut()
            && mon.take_resumed()
        {
            return Ok(BackoffOutcome::Resumed);
        }
    }
}

fn timeout_until(deadline: BootTime) -> Option<PollTimeout> {
    let remaining = deadline.checked_duration_since(BootTime::now())?;
    if remaining.is_zero() {
        return None;
    }
    let ms = remaining.as_millis().min(u128::from(u16::MAX)) as u16;
    Some(PollTimeout::from(ms.max(1)))
}

enum ServerHandshakeResult {
    Ready { capabilities: u32 },
    Shutdown,
}

fn flush_handshake_queue(
    stream: &mut UnixStream,
    write_queue: &mut WriteQueue,
    shutdown_fd: BorrowedFd<'_>,
    deadline: BootTime,
) -> Result<bool> {
    while !write_queue.is_empty() {
        write_queue
            .flush_to(stream)
            .context("Failed writing ClientHello to shellfwdd.")?;
        if write_queue.is_empty() {
            break;
        }
        let Some(timeout) = timeout_until(deadline) else {
            bail!("Timed out flushing shellfwd ClientHello.");
        };
        let mut fds = [
            PollFd::new(stream.as_fd(), PollFlags::POLLOUT),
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
            return Ok(true);
        }
    }
    Ok(false)
}

fn read_server_handshake(
    stream: &mut UnixStream,
    decoder: &mut FrameDecoder,
    shutdown_fd: BorrowedFd<'_>,
    deadline: BootTime,
) -> Result<ServerHandshakeResult> {
    let mut magic = [0u8; MAGIC_HEADER.len()];
    let mut magic_read = 0usize;
    while magic_read < magic.len() {
        let Some(timeout) = timeout_until(deadline) else {
            bail!("Timed out waiting for shellfwdd protocol header.");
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
            return Ok(ServerHandshakeResult::Shutdown);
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
                Frame::ServerHello { capabilities } => {
                    Ok(ServerHandshakeResult::Ready { capabilities })
                },
                Frame::Error(msg) => bail!("shellfwdd rejected session: {msg}"),
                other => bail!("Unexpected handshake response from shellfwdd: {other:?}."),
            };
        }
        let Some(timeout) = timeout_until(deadline) else {
            bail!("Timed out waiting for shellfwdd ServerHello frame.");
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
            return Ok(ServerHandshakeResult::Shutdown);
        }
        match stream.read(&mut scratch) {
            Ok(0) => return Err(ProtocolError::UnexpectedEof.into()),
            Ok(n) => decoder.push_bytes(&scratch[..n])?,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) if err.kind() == io::ErrorKind::WouldBlock => continue,
            Err(err) => return Err(err.into()),
        }
    }
}

fn handle_local_signals<B: LocalNotificationBus>(
    bus: &mut B,
    id_map: &mut NotificationIdMap,
    write_queue: &mut WriteQueue,
) -> bool {
    for signal in bus.drain_signals() {
        match signal {
            LocalBusSignal::ActivationToken { local_id, token } => {
                let Some(remote_id) = id_map.remote_for_local(local_id) else {
                    continue;
                };
                match write_queue
                    .enqueue_frame(&Frame::NotificationActivationToken { remote_id, token })
                {
                    Ok(true) => {},
                    Ok(false) => {
                        warn!(
                            "Outbound queue full while forwarding ActivationToken; disconnecting.",
                        );
                        return false;
                    },
                    Err(err) => {
                        warn!(remote_id, "Failed encoding ActivationToken frame: {err}");
                    },
                }
            },
            LocalBusSignal::ActionInvoked {
                local_id,
                action_key,
            } => {
                let Some(remote_id) = id_map.remote_for_local(local_id) else {
                    continue;
                };
                match write_queue.enqueue_frame(&Frame::ActionInvoked {
                    remote_id,
                    action_key,
                }) {
                    Ok(true) => {},
                    Ok(false) => {
                        warn!("Outbound queue full while forwarding ActionInvoked; disconnecting.");
                        return false;
                    },
                    Err(err) => {
                        warn!(remote_id, "Failed encoding ActionInvoked frame: {err}");
                    },
                }
            },
            LocalBusSignal::NotificationClosed { local_id, reason } => {
                let Some(remote_id) = id_map.remove_by_local(local_id) else {
                    continue;
                };
                match write_queue.enqueue_frame(&Frame::NotificationClosed { remote_id, reason }) {
                    Ok(true) => {},
                    Ok(false) => {
                        warn!(
                            "Outbound queue full while forwarding NotificationClosed; disconnecting.",
                        );
                        return false;
                    },
                    Err(err) => {
                        warn!(remote_id, "Failed encoding NotificationClosed frame: {err}");
                    },
                }
            },
        }
    }
    true
}

fn handle_local_tray_events<T: LocalTrayBus>(
    tray: &mut T,
    negotiated_caps: u32,
    write_queue: &mut WriteQueue,
) -> bool {
    let events = tray.drain_events();
    if negotiated_caps & CAP_TRAY == 0 {
        return true;
    }
    for event in events {
        let frame = match event {
            LocalTrayEvent::ProvideActivationToken { item_id, token } => {
                Frame::TrayProvideActivationToken { item_id, token }
            },
            LocalTrayEvent::ItemAction { item_id, action } => {
                Frame::TrayItemAction { item_id, action }
            },
            LocalTrayEvent::MenuEvent(menu_event) => Frame::TrayMenuEvent(menu_event),
            LocalTrayEvent::MenuRefreshRequest { item_id, parent_id } => {
                Frame::TrayMenuRefreshRequest { item_id, parent_id }
            },
        };
        match write_queue.enqueue_frame(&frame) {
            Ok(true) => {},
            Ok(false) => {
                warn!("Outbound queue full while forwarding local tray event; disconnecting.");
                return false;
            },
            Err(err) => {
                warn!("Failed encoding local tray event frame: {err}");
            },
        }
    }
    true
}

fn handle_local_theme_updates<H: LocalThemeBus>(
    theme: &mut H,
    negotiated_caps: u32,
    write_queue: &mut WriteQueue,
) -> bool {
    let updates = theme.drain_updates();
    if negotiated_caps & CAP_THEME == 0 {
        return true;
    }
    for settings in updates {
        match write_queue.enqueue_frame(&Frame::ThemeUpdate(settings)) {
            Ok(true) => {},
            Ok(false) => {
                warn!("Outbound queue full while forwarding ThemeUpdate; disconnecting.");
                return false;
            },
            Err(err) => {
                warn!("Failed encoding local ThemeUpdate frame: {err}");
            },
        }
    }
    true
}

fn handle_server_frame<B: LocalNotificationBus, T: LocalTrayBus>(
    frame: Frame,
    config: &ClientConfig,
    negotiated_caps: u32,
    bus: &mut B,
    tray: &mut T,
    id_map: &mut NotificationIdMap,
    write_queue: &mut WriteQueue,
    keepalive: &mut KeepaliveTracker,
) -> bool {
    match frame {
        Frame::Notify(req) => {
            let replaces_local_id = id_map.local_id_for_replace(req.replaces_remote_id);
            let summary = format_summary_with_prefix(config.prefix.as_deref(), &req.summary);
            match bus.notify(&req, replaces_local_id, &summary) {
                Ok(local_id) if local_id != 0 => {
                    id_map.insert(req.remote_id, local_id);
                    true
                },
                Ok(_) => {
                    warn!(
                        remote_id = req.remote_id,
                        "Local notification daemon returned invalid id 0; closing remote notification.",
                    );
                    matches!(
                        write_queue.enqueue_frame(&Frame::NotificationClosed {
                            remote_id: req.remote_id,
                            reason: CLOSE_REASON_UNDEFINED,
                        }),
                        Ok(true)
                    )
                },
                Err(err) => {
                    warn!(
                        remote_id = req.remote_id,
                        "Failed to display forwarded notification locally: {err:#}",
                    );
                    matches!(
                        write_queue.enqueue_frame(&Frame::NotificationClosed {
                            remote_id: req.remote_id,
                            reason: CLOSE_REASON_UNDEFINED,
                        }),
                        Ok(true)
                    )
                },
            }
        },
        Frame::CloseNotification { remote_id } => {
            let Some(local_id) = id_map.local_for_remote(remote_id) else {
                return true;
            };
            if let Err(err) = bus.close_notification(local_id) {
                warn!(
                    remote_id,
                    local_id, "Failed to close local notification: {err:#}",
                );
                id_map.remove_by_remote(remote_id);
                return matches!(
                    write_queue.enqueue_frame(&Frame::NotificationClosed {
                        remote_id,
                        reason: CLOSE_REASON_CLOSED,
                    }),
                    Ok(true)
                );
            }
            true
        },
        Frame::TrayItemUpsert(snapshot) => {
            if negotiated_caps & CAP_TRAY == 0 {
                debug!(
                    item_id = snapshot.item_id,
                    "Ignoring TrayItemUpsert because CAP_TRAY was not negotiated.",
                );
                return true;
            }
            let item_id = snapshot.item_id;
            if let Err(err) = tray.upsert_item(snapshot, config.prefix.as_deref()) {
                warn!(item_id, "Failed exporting local proxied tray item: {err:#}");
            }
            true
        },
        Frame::TrayItemRemoved { item_id } => {
            if negotiated_caps & CAP_TRAY != 0 {
                tray.remove_item(item_id);
            }
            true
        },
        Frame::TrayMenuUpdate(menu) => {
            if negotiated_caps & CAP_TRAY == 0 {
                debug!(
                    item_id = menu.item_id,
                    "Ignoring TrayMenuUpdate because CAP_TRAY was not negotiated.",
                );
                return true;
            }
            let item_id = menu.item_id;
            if let Err(err) = tray.update_menu(menu) {
                warn!(item_id, "Failed updating local proxied tray menu: {err:#}");
            }
            true
        },
        Frame::Ping => matches!(write_queue.enqueue_frame(&Frame::Pong), Ok(true)),
        Frame::Pong => {
            keepalive.on_pong(BootTime::now());
            true
        },
        Frame::Error(msg) => {
            warn!("Received error frame from shellfwdd: {msg}");
            false
        },
        other => {
            warn!("Received unexpected frame from shellfwdd: {other:?}");
            false
        },
    }
}

fn drain_server_frames<B: LocalNotificationBus, T: LocalTrayBus>(
    decoder: &mut FrameDecoder,
    config: &ClientConfig,
    negotiated_caps: u32,
    bus: &mut B,
    tray: &mut T,
    id_map: &mut NotificationIdMap,
    write_queue: &mut WriteQueue,
    keepalive: &mut KeepaliveTracker,
    frames_processed: &mut usize,
    enqueued_output: &mut bool,
) -> bool {
    while *frames_processed < MAX_FRAMES_PER_TICK {
        match decoder.next_frame() {
            Ok(Some(frame)) => {
                *frames_processed += 1;
                keepalive.on_rx(BootTime::now());
                let prev_bytes = write_queue.queued_bytes();
                if !handle_server_frame(
                    frame,
                    config,
                    negotiated_caps,
                    bus,
                    tray,
                    id_map,
                    write_queue,
                    keepalive,
                ) {
                    return false;
                }
                if write_queue.queued_bytes() > prev_bytes {
                    *enqueued_output = true;
                }
            },
            Ok(None) => break,
            Err(err) => {
                warn!("Protocol error from shellfwdd: {err}");
                return false;
            },
        }
    }
    true
}

fn run_client_session_body<
    B: LocalNotificationBus,
    T: LocalTrayBus,
    H: LocalThemeBus,
    R: SleepResumeMonitor,
>(
    mut stream: UnixStream,
    config: &ClientConfig,
    bus: &mut B,
    tray: &mut T,
    theme: &mut H,
    shutdown_fd: BorrowedFd<'_>,
    mut resume: Option<&mut R>,
) -> Result<SessionOutcome> {
    stream
        .set_nonblocking(true)
        .context("Failed to set client socket non-blocking.")?;

    let mut requested_caps = CAP_NOTIFICATIONS;
    if config.tray {
        requested_caps |= CAP_TRAY;
    }
    if config.theme {
        requested_caps |= CAP_THEME;
    }

    let deadline = BootTime::now() + HANDSHAKE_TIMEOUT;
    let mut write_queue = WriteQueue::default();
    let mut hello_wire = Vec::from(MAGIC_HEADER.as_slice());
    let encoded_hello = encode_frame_vec(&Frame::ClientHello {
        capabilities: requested_caps,
    })
    .expect("ClientHello always encodes");
    hello_wire.extend_from_slice(&encoded_hello);
    assert!(
        write_queue.enqueue(hello_wire),
        "ClientHello must fit in fresh WriteQueue",
    );

    if flush_handshake_queue(&mut stream, &mut write_queue, shutdown_fd, deadline)? {
        return Ok(SessionOutcome::Shutdown);
    }

    let mut decoder = FrameDecoder::new();
    let negotiated_caps =
        match read_server_handshake(&mut stream, &mut decoder, shutdown_fd, deadline)? {
            ServerHandshakeResult::Ready { capabilities } => capabilities,
            ServerHandshakeResult::Shutdown => return Ok(SessionOutcome::Shutdown),
        };

    info!(
        capabilities = format_args!("0x{negotiated_caps:04x}"),
        "Connected to shellfwdd.",
    );
    if config.tray && negotiated_caps & CAP_TRAY == 0 {
        info!(
            "System-tray proxying was requested (--tray), but shellfwdd did not negotiate CAP_TRAY."
        );
    }
    if config.theme && negotiated_caps & CAP_THEME == 0 {
        info!(
            "Desktop theme sync was requested (--theme), but shellfwdd did not negotiate CAP_THEME."
        );
    }

    // Discard stale local signals, tray events, theme updates, and resume edges
    // accumulated while disconnected.
    let _ = bus.drain_signals();
    let _ = tray.drain_events();
    let _ = theme.drain_updates();
    if let Some(mon) = resume.as_deref_mut() {
        let _ = mon.take_resumed();
    }

    if negotiated_caps & CAP_NOTIFICATIONS != 0 {
        match bus.get_capabilities() {
            Ok(capabilities) => {
                debug!(
                    count = capabilities.len(),
                    "Queried local notification capabilities."
                );
                if let Err(err) =
                    write_queue.enqueue_frame(&Frame::CapabilitiesUpdate { capabilities })
                {
                    warn!("Failed encoding local CapabilitiesUpdate: {err}");
                }
            },
            Err(err) => {
                warn!("Failed querying local org.freedesktop.Notifications capabilities: {err:#}");
            },
        }
    }

    if negotiated_caps & CAP_THEME != 0 {
        match theme.query_current() {
            Ok(Some(settings)) => {
                debug!(
                    color_scheme = settings.color_scheme,
                    contrast = settings.contrast,
                    "Queried local desktop appearance and font settings.",
                );
                if let Err(err) = write_queue.enqueue_frame(&Frame::ThemeUpdate(settings)) {
                    warn!("Failed encoding initial ThemeUpdate: {err}");
                }
            },
            Ok(None) => {
                debug!(
                    "Local org.freedesktop.portal.Settings unavailable; waiting for portal signals."
                );
            },
            Err(err) => {
                warn!("Failed querying local org.freedesktop.portal.Settings: {err:#}");
            },
        }
    }

    let mut id_map = NotificationIdMap::new(config.max_tracked_notifications);
    let mut keepalive = KeepaliveTracker::new(
        BootTime::now(),
        config.keepalive_interval,
        config.keepalive_timeout,
    );
    let mut read_buf = [0u8; READ_CHUNK_SIZE];
    let mut shutdown = false;

    // Handle any frames pipelined right after ServerHello (including initial
    // tray item replays) up to the per-tick budget; remaining buffered frames
    // drain on the next zero-timeout tick.
    let mut initial_frames = 0usize;
    let mut initial_enqueued = false;
    if !drain_server_frames(
        &mut decoder,
        config,
        negotiated_caps,
        bus,
        tray,
        &mut id_map,
        &mut write_queue,
        &mut keepalive,
        &mut initial_frames,
        &mut initial_enqueued,
    ) {
        return Ok(SessionOutcome::Disconnected {
            handshake_completed: true,
        });
    }
    let _ = initial_enqueued;

    if !write_queue.is_empty()
        && let Err(err) = write_queue.flush_to(&mut stream)
    {
        debug!("Failed initial client flush to shellfwdd: {err}.");
        return Ok(SessionOutcome::Disconnected {
            handshake_completed: true,
        });
    }

    loop {
        let timeout = if decoder.has_complete_frame() {
            PollTimeout::ZERO
        } else {
            timeout_until(keepalive.next_deadline()).unwrap_or(PollTimeout::ZERO)
        };

        let mut sock_events = PollFlags::POLLIN;
        if !write_queue.is_empty() {
            sock_events |= PollFlags::POLLOUT;
        }
        let mut fds = Vec::with_capacity(6);
        fds.push(PollFd::new(stream.as_fd(), sock_events));
        fds.push(PollFd::new(bus.wakeup_fd(), PollFlags::POLLIN));
        fds.push(PollFd::new(shutdown_fd, PollFlags::POLLIN));
        let tray_poll_idx = tray.wakeup_fd().map(|tray_fd| {
            let idx = fds.len();
            fds.push(PollFd::new(tray_fd, PollFlags::POLLIN));
            idx
        });
        let theme_poll_idx = theme.wakeup_fd().map(|theme_fd| {
            let idx = fds.len();
            fds.push(PollFd::new(theme_fd, PollFlags::POLLIN));
            idx
        });
        let resume_poll_idx = resume.as_deref().map(|mon| {
            let idx = fds.len();
            fds.push(PollFd::new(mon.wakeup_fd(), PollFlags::POLLIN));
            idx
        });
        poll_interruptible(&mut fds, timeout)?;

        let sock_revents = fds[0].revents().unwrap_or_else(PollFlags::empty);
        let bus_revents = fds[1].revents().unwrap_or_else(PollFlags::empty);
        let shutdown_revents = fds[2].revents().unwrap_or_else(PollFlags::empty);
        let tray_revents = tray_poll_idx
            .and_then(|idx| fds[idx].revents())
            .unwrap_or_else(PollFlags::empty);
        let theme_revents = theme_poll_idx
            .and_then(|idx| fds[idx].revents())
            .unwrap_or_else(PollFlags::empty);
        let resume_revents = resume_poll_idx
            .and_then(|idx| fds[idx].revents())
            .unwrap_or_else(PollFlags::empty);

        if shutdown_revents.intersects(PollFlags::POLLIN | PollFlags::POLLERR | PollFlags::POLLNVAL)
        {
            info!("Shutdown signal received; stopping shellfwd.");
            shutdown = true;
            break;
        }

        let mut disconnect = false;
        let mut enqueued_output = false;
        let just_resumed = if resume_revents.contains(PollFlags::POLLIN)
            && let Some(mon) = resume.as_deref_mut()
        {
            mon.take_resumed()
        } else {
            false
        };
        if just_resumed {
            info!("System resumed from sleep; probing shellfwdd connection.");
        }

        if bus_revents.contains(PollFlags::POLLIN) {
            let prev_bytes = write_queue.queued_bytes();
            if !handle_local_signals(bus, &mut id_map, &mut write_queue) {
                disconnect = true;
            }
            if write_queue.queued_bytes() > prev_bytes {
                enqueued_output = true;
            }
        }

        if !disconnect && tray_revents.contains(PollFlags::POLLIN) {
            let prev_bytes = write_queue.queued_bytes();
            if !handle_local_tray_events(tray, negotiated_caps, &mut write_queue) {
                disconnect = true;
            }
            if write_queue.queued_bytes() > prev_bytes {
                enqueued_output = true;
            }
        }

        if !disconnect && theme_revents.contains(PollFlags::POLLIN) {
            let prev_bytes = write_queue.queued_bytes();
            if !handle_local_theme_updates(theme, negotiated_caps, &mut write_queue) {
                disconnect = true;
            }
            if write_queue.queued_bytes() > prev_bytes {
                enqueued_output = true;
            }
        }

        let socket_readable = sock_revents.intersects(PollFlags::POLLIN | PollFlags::POLLHUP);
        if !disconnect && (socket_readable || decoder.has_complete_frame()) {
            let mut frames_processed = 0usize;
            if !drain_server_frames(
                &mut decoder,
                config,
                negotiated_caps,
                bus,
                tray,
                &mut id_map,
                &mut write_queue,
                &mut keepalive,
                &mut frames_processed,
                &mut enqueued_output,
            ) {
                disconnect = true;
            }
            if !disconnect && socket_readable {
                let mut bytes_read = 0usize;
                while bytes_read < MAX_READ_BYTES_PER_TICK && frames_processed < MAX_FRAMES_PER_TICK
                {
                    match stream.read(&mut read_buf) {
                        Ok(0) => {
                            disconnect = true;
                            break;
                        },
                        Ok(n) => {
                            bytes_read += n;
                            keepalive.on_rx(BootTime::now());
                            if let Err(err) = decoder.push_bytes(&read_buf[..n]) {
                                warn!("shellfwdd exceeded inbound buffer limit: {err}");
                                disconnect = true;
                                break;
                            }
                            if !drain_server_frames(
                                &mut decoder,
                                config,
                                negotiated_caps,
                                bus,
                                tray,
                                &mut id_map,
                                &mut write_queue,
                                &mut keepalive,
                                &mut frames_processed,
                                &mut enqueued_output,
                            ) {
                                disconnect = true;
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
        }

        if !disconnect {
            let now = BootTime::now();
            match keepalive.evaluate(now, just_resumed) {
                KeepaliveAction::None => {},
                KeepaliveAction::TimedOut => {
                    warn!("shellfwdd keepalive Pong timed out; reconnecting.");
                    disconnect = true;
                },
                KeepaliveAction::SendPing => match write_queue.enqueue_frame(&Frame::Ping) {
                    Ok(true) => {
                        keepalive.on_ping_sent(now);
                        enqueued_output = true;
                    },
                    Ok(false) => {
                        warn!("Outbound queue full when sending keepalive Ping; disconnecting.");
                        disconnect = true;
                    },
                    Err(err) => {
                        warn!("Failed encoding keepalive Ping: {err}");
                        disconnect = true;
                    },
                },
            }
        }

        if !disconnect
            && !write_queue.is_empty()
            && (sock_revents.contains(PollFlags::POLLOUT) || enqueued_output)
            && let Err(err) = write_queue.flush_to(&mut stream)
        {
            debug!("Client socket write error: {err}.");
            disconnect = true;
        }

        if disconnect || sock_revents.intersects(PollFlags::POLLERR | PollFlags::POLLNVAL) {
            break;
        }
    }

    if shutdown {
        Ok(SessionOutcome::Shutdown)
    } else {
        Ok(SessionOutcome::Disconnected {
            handshake_completed: true,
        })
    }
}

/// Runs a single connected `shellfwd` session over `stream` until `shutdown_fd`
/// fires or the peer disconnects, always unexporting any proxied local tray
/// objects before returning.
pub fn run_client_on_stream_with_resume<
    B: LocalNotificationBus,
    T: LocalTrayBus,
    H: LocalThemeBus,
    R: SleepResumeMonitor,
>(
    stream: UnixStream,
    config: &ClientConfig,
    bus: &mut B,
    tray: &mut T,
    theme: &mut H,
    shutdown_fd: BorrowedFd<'_>,
    resume: Option<&mut R>,
) -> Result<SessionOutcome> {
    validate_client_config(config)?;
    let outcome = run_client_session_body(stream, config, bus, tray, theme, shutdown_fd, resume);
    tray.clear_all();
    outcome
}

/// Runs a single connected `shellfwd` session over `stream` until `shutdown_fd`
/// fires or the peer disconnects, always unexporting any proxied local tray
/// objects before returning.
pub fn run_client_on_stream<B: LocalNotificationBus, T: LocalTrayBus, H: LocalThemeBus>(
    stream: UnixStream,
    config: &ClientConfig,
    bus: &mut B,
    tray: &mut T,
    theme: &mut H,
    shutdown_fd: BorrowedFd<'_>,
) -> Result<SessionOutcome> {
    run_client_on_stream_with_resume::<B, T, H, ZbusSleepMonitor>(
        stream,
        config,
        bus,
        tray,
        theme,
        shutdown_fd,
        None,
    )
}

/// Connects to `socket_path` and runs [`run_client_on_stream_with_resume`],
/// automatically reconnecting with bounded exponential backoff (`200 ms..=5 s`
/// by default) and waking immediately on OS sleep resume when `resume` is
/// supplied.
pub fn run_client_with_resume<
    B: LocalNotificationBus,
    T: LocalTrayBus,
    H: LocalThemeBus,
    R: SleepResumeMonitor,
>(
    socket_path: &Path,
    config: ClientConfig,
    bus: &mut B,
    tray: &mut T,
    theme: &mut H,
    shutdown_fd: BorrowedFd<'_>,
    mut resume: Option<&mut R>,
) -> Result<()> {
    validate_client_config(&config)?;
    let mut backoff = config.reconnect_initial_backoff;

    loop {
        if is_shutdown_signaled(shutdown_fd)? {
            break;
        }

        match UnixStream::connect(socket_path) {
            Ok(stream) => match run_client_on_stream_with_resume(
                stream,
                &config,
                bus,
                tray,
                theme,
                shutdown_fd,
                resume.as_deref_mut(),
            ) {
                Ok(SessionOutcome::Shutdown) => break,
                Ok(SessionOutcome::Disconnected {
                    handshake_completed,
                }) => {
                    if !config.reconnect {
                        break;
                    }
                    if handshake_completed {
                        backoff = config.reconnect_initial_backoff;
                    }
                    info!(
                        retry_ms = backoff.as_millis(),
                        "Disconnected from shellfwdd; will reconnect.",
                    );
                },
                Err(err) => {
                    if !config.reconnect {
                        return Err(err);
                    }
                    warn!(
                        retry_ms = backoff.as_millis(),
                        "shellfwd session error ({err:#}); will reconnect.",
                    );
                },
            },
            Err(err) => {
                if !config.reconnect {
                    return Err(err).with_context(|| {
                        format!(
                            "Failed to connect to shellfwdd at {}.",
                            socket_path.display(),
                        )
                    });
                }
                debug!(
                    socket = %socket_path.display(),
                    retry_ms = backoff.as_millis(),
                    "Waiting for shellfwdd socket ({err}); will retry.",
                );
            },
        }

        match wait_for_backoff_or_shutdown(backoff, shutdown_fd, resume.as_deref_mut())? {
            BackoffOutcome::Shutdown => break,
            BackoffOutcome::Resumed => {
                info!("System resumed during reconnect backoff; retrying immediately.");
                backoff = config.reconnect_initial_backoff;
            },
            BackoffOutcome::Elapsed => {
                backoff = next_reconnect_backoff(backoff, config.reconnect_max_backoff);
            },
        }
    }

    tray.clear_all();
    Ok(())
}

/// Connects to `socket_path` and runs [`run_client_on_stream`], automatically
/// reconnecting with bounded exponential backoff (`200 ms..=5 s` by default)
/// when `config.reconnect` is `true`.
pub fn run_client<B: LocalNotificationBus, T: LocalTrayBus, H: LocalThemeBus>(
    socket_path: &Path,
    config: ClientConfig,
    bus: &mut B,
    tray: &mut T,
    theme: &mut H,
    shutdown_fd: BorrowedFd<'_>,
) -> Result<()> {
    run_client_with_resume::<B, T, H, ZbusSleepMonitor>(
        socket_path,
        config,
        bus,
        tray,
        theme,
        shutdown_fd,
        None,
    )
}

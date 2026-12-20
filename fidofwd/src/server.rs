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

//! Multi-client `fidofwdd` server with `SO_PEERCRED` peer authentication,
//! bounded per-UID and global concurrency limits, and bidirectional `poll(2)`
//! forwarding between Unix stream sockets and virtual FIDO UHID devices.

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::io;
use std::io::Read;
use std::io::Write;
use std::os::fd::AsFd;
use std::os::fd::BorrowedFd;
use std::os::unix::net::UnixListener;
use std::os::unix::net::UnixStream;
use std::sync::Arc;
use std::thread;
use std::thread::JoinHandle;
use std::time::Duration;

#[cfg(not(loom))]
mod sync {
    pub(super) use std::sync::Arc;
    pub(super) use std::sync::Mutex;
}

#[cfg(loom)]
mod sync {
    pub(super) use loom::sync::Arc;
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
use nix::sys::socket::sockopt::PeerCredentials;
use tracing::debug;
use tracing::info;
use tracing::warn;

use crate::protocol::Frame;
use crate::protocol::FrameDecoder;
use crate::protocol::MAGIC_HEADER;
use crate::protocol::ProtocolError;
use crate::protocol::WriteQueue;
use crate::protocol::encode_frame_vec;
use crate::systemd::notify_stopping;
use crate::time::BootTime;
use crate::uhid::DEFAULT_PRODUCT_ID;
use crate::uhid::DEFAULT_VENDOR_ID;
use crate::uhid::UhidDeviceFactory;
use crate::uhid::UhidDeviceSpec;
use crate::uhid::UhidPollEvent;
use crate::uhid::UhidSessionDevice;
use crate::uhid::sanitize_uhid_name;

#[cfg(test)]
#[cfg(not(loom))]
#[path = "server_tests.rs"]
mod tests;

#[cfg(test)]
#[cfg(loom)]
#[path = "server_loom.rs"]
mod loom_tests;

/// Default maximum number of concurrent sessions across all users.
pub const MAX_CONCURRENT_SESSIONS: usize = 32;

/// Default maximum number of concurrent sessions owned by a single UID.
pub const MAX_SESSIONS_PER_UID: usize = 4;

const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(5);
const READ_CHUNK_SIZE: usize = 1024;
const MAX_FRAMES_PER_TICK: usize = 32;

/// Server configuration for [`run_server`].
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct ServerConfig {
    /// Maximum concurrent client sessions across all UIDs.
    pub max_sessions: usize,
    /// Maximum concurrent client sessions for any single UID.
    pub max_sessions_per_uid: usize,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            max_sessions: MAX_CONCURRENT_SESSIONS,
            max_sessions_per_uid: MAX_SESSIONS_PER_UID,
        }
    }
}

/// Authenticated Unix peer identity extracted from `SO_PEERCRED`.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct PeerCreds {
    /// Effective UID of the connecting process.
    pub uid: u32,
    /// Effective GID of the connecting process.
    pub gid: u32,
    /// PID of the connecting process (`0` if outside namespace).
    pub pid: i32,
}

/// Extracts `SO_PEERCRED` credentials from a connected Unix stream socket,
/// failing closed if retrieval fails or yields unmapped sentinel IDs.
pub fn extract_peer_credentials(stream: &UnixStream) -> Result<PeerCreds> {
    let creds = nix::sys::socket::getsockopt(stream, PeerCredentials)
        .context("Failed to retrieve SO_PEERCRED from client socket.")?;
    let uid = creds.uid();
    let gid = creds.gid();
    if uid == u32::MAX || gid == u32::MAX {
        bail!("Refusing connection with unmapped peer credentials (uid={uid}, gid={gid}).");
    }
    Ok(PeerCreds {
        uid,
        gid,
        pid: creds.pid(),
    })
}

/// Error returned when acquiring a concurrency slot fails.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum SessionLimitError {
    /// Global [`ServerConfig::max_sessions`] cap reached.
    GlobalLimitReached { max: usize },
    /// Per-UID [`ServerConfig::max_sessions_per_uid`] cap reached.
    PerUidLimitReached { uid: u32, max: usize },
}

impl SessionLimitError {
    fn message(self) -> String {
        match self {
            Self::GlobalLimitReached { max } => {
                format!("Server session limit reached ({max} active sessions).")
            },
            Self::PerUidLimitReached { uid, max } => {
                format!("Per-UID session limit reached for uid {uid} ({max} active sessions).")
            },
        }
    }
}

#[derive(Debug, Default)]
struct SessionCounts {
    total: usize,
    per_uid: HashMap<u32, usize>,
}

/// Thread-safe session concurrency tracker with RAII permit release.
#[derive(Debug)]
pub struct SessionRegistry {
    max_total: usize,
    max_per_uid: usize,
    counts: sync::Arc<sync::Mutex<SessionCounts>>,
}

impl SessionRegistry {
    /// Creates a new [`SessionRegistry`] enforcing `max_total` and `max_per_uid`.
    pub fn new(max_total: usize, max_per_uid: usize) -> Self {
        Self {
            max_total,
            max_per_uid,
            counts: sync::Arc::new(sync::Mutex::new(SessionCounts::default())),
        }
    }

    fn try_acquire_inner(&self, uid: u32) -> Result<SessionPermit, SessionLimitError> {
        let mut guard = self.counts.lock().expect("session registry mutex poisoned");
        if guard.total >= self.max_total {
            return Err(SessionLimitError::GlobalLimitReached {
                max: self.max_total,
            });
        }
        let user_count = guard.per_uid.get(&uid).copied().unwrap_or(0);
        if user_count >= self.max_per_uid {
            return Err(SessionLimitError::PerUidLimitReached {
                uid,
                max: self.max_per_uid,
            });
        }
        guard.total += 1;
        *guard.per_uid.entry(uid).or_insert(0) += 1;
        Ok(SessionPermit {
            counts: sync::Arc::clone(&self.counts),
            uid,
        })
    }

    /// Acquires one session slot for `uid` or returns [`SessionLimitError`].
    pub fn try_acquire(self: &Arc<Self>, uid: u32) -> Result<SessionPermit, SessionLimitError> {
        self.try_acquire_inner(uid)
    }

    /// Returns `(total_active, uid_active)` counts for diagnostics and tests.
    pub fn snapshot(&self, uid: u32) -> (usize, usize) {
        let guard = self.counts.lock().expect("session registry mutex poisoned");
        (guard.total, guard.per_uid.get(&uid).copied().unwrap_or(0))
    }

    #[cfg(all(test, loom))]
    fn tracked_uids(&self) -> usize {
        self.counts
            .lock()
            .expect("session registry mutex poisoned")
            .per_uid
            .len()
    }
}

/// RAII session permit that unconditionally releases its slot on drop.
#[derive(Debug)]
pub struct SessionPermit {
    counts: sync::Arc<sync::Mutex<SessionCounts>>,
    uid: u32,
}

impl Drop for SessionPermit {
    fn drop(&mut self) {
        let mut guard = self.counts.lock().expect("session registry mutex poisoned");
        guard.total = guard.total.saturating_sub(1);
        if let Some(count) = guard.per_uid.get_mut(&self.uid) {
            *count = count.saturating_sub(1);
            if *count == 0 {
                guard.per_uid.remove(&self.uid);
            }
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

fn timeout_until(deadline: BootTime) -> Option<PollTimeout> {
    let remaining = deadline.checked_duration_since(BootTime::now())?;
    let ms = remaining.as_millis().min(u128::from(u16::MAX)) as u16;
    Some(PollTimeout::from(ms.max(1)))
}

fn send_handshake_error(stream: &mut UnixStream, message: &str) {
    let mut payload = Vec::from(MAGIC_HEADER.as_slice());
    if let Ok(frame) = encode_frame_vec(&Frame::Error(message.to_string())) {
        payload.extend_from_slice(&frame);
    }
    if let Err(err) = stream.set_nonblocking(false) {
        debug!("Failed to switch socket blocking for error reply: {err}");
        return;
    }
    let _ = stream.set_write_timeout(Some(Duration::from_secs(1)));
    if let Err(err) = stream.write_all(&payload) {
        debug!("Failed to send error frame to client: {err}");
    }
}

fn read_client_handshake(
    stream: &mut UnixStream,
    decoder: &mut FrameDecoder,
    shutdown_fd: BorrowedFd<'_>,
    deadline: BootTime,
) -> Result<crate::protocol::HelloMetadata> {
    // Step 1: read exact 8-byte MAGIC_HEADER before entering frame decoding.
    let mut magic = [0u8; MAGIC_HEADER.len()];
    let mut magic_read = 0usize;
    while magic_read < magic.len() {
        let Some(timeout) = timeout_until(deadline) else {
            bail!("Client handshake timed out waiting for protocol header.");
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
            bail!("Server shutting down during client handshake.");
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

    // Step 2: decode initial Frame::Hello into `decoder` so any pipelined
    // follow-up frames stay preserved for the session loop.
    let mut scratch = [0u8; 512];
    loop {
        if let Some(frame) = decoder.next_frame()? {
            return match frame {
                Frame::Hello(meta) => Ok(meta),
                other => bail!("Expected initial Hello frame, got {other:?}."),
            };
        }
        let Some(timeout) = timeout_until(deadline) else {
            bail!("Client handshake timed out waiting for Hello frame.");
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
            bail!("Server shutting down during client handshake.");
        }
        let read_cap = scratch.len().min(decoder.remaining_capacity());
        if read_cap == 0 {
            return Err(ProtocolError::BufferOverflow {
                buffered: decoder.buffered_len(),
                incoming: 1,
                max: crate::protocol::MAX_DECODER_BUFFER_BYTES,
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

fn handle_client_frame<D: UhidSessionDevice>(
    frame: Frame,
    device: &mut D,
    write_queue: &mut WriteQueue,
) -> Result<bool> {
    match frame {
        Frame::HidIn(report) => {
            device
                .write_input_report(&report)
                .context("Failed to inject HID IN report into virtual UHID device.")?;
            Ok(true)
        },
        Frame::Ping => {
            if !write_queue.enqueue_frame(&Frame::Pong)? {
                bail!("Client outbound write queue overflowed.");
            }
            Ok(true)
        },
        Frame::Pong => Ok(true),
        Frame::Error(msg) => {
            warn!("Client reported error: {msg}");
            Ok(false)
        },
        other => {
            bail!("Unexpected frame from client after handshake: {other:?}.");
        },
    }
}

/// Runs a single authenticated client session until disconnect, error, or
/// shutdown.
pub fn run_session<F: UhidDeviceFactory>(
    mut stream: UnixStream,
    peer: PeerCreds,
    _permit: SessionPermit,
    factory: &F,
    shutdown_fd: BorrowedFd<'_>,
) -> Result<()> {
    stream
        .set_nonblocking(true)
        .context("Failed to set client socket non-blocking.")?;

    let mut decoder = FrameDecoder::new();
    let deadline = BootTime::now() + HANDSHAKE_TIMEOUT;
    let hello = match read_client_handshake(&mut stream, &mut decoder, shutdown_fd, deadline) {
        Ok(hello) => hello,
        Err(err) => {
            send_handshake_error(&mut stream, &format!("Handshake failed: {err}"));
            return Err(err);
        },
    };

    let (vendor_id, product_id) = hello
        .vid_pid
        .map_or((DEFAULT_VENDOR_ID, DEFAULT_PRODUCT_ID), |(vid, pid)| {
            (u32::from(vid), u32::from(pid))
        });
    let spec = UhidDeviceSpec {
        product_name: sanitize_uhid_name(&hello.product_label),
        vendor_id,
        product_id,
        peer_uid: peer.uid,
        peer_gid: peer.gid,
    };

    let mut device = match factory.create_device(&spec) {
        Ok(device) => device,
        Err(err) => {
            send_handshake_error(
                &mut stream,
                &format!("Failed to create virtual FIDO device: {err}"),
            );
            return Err(err);
        },
    };

    let mut write_queue = WriteQueue::default();
    let mut ready_bytes = Vec::from(MAGIC_HEADER.as_slice());
    ready_bytes.extend_from_slice(&encode_frame_vec(&Frame::DeviceReady)?);
    assert!(
        write_queue.enqueue(ready_bytes),
        "initial DeviceReady frame must fit in fresh WriteQueue",
    );

    // Process any frames that arrived pipelined right behind Hello.
    while let Some(frame) = decoder.next_frame()? {
        if !handle_client_frame(frame, &mut device, &mut write_queue)? {
            let _ = device.destroy();
            return Ok(());
        }
    }
    write_queue.flush_to(&mut stream)?;

    let mut read_buf = [0u8; READ_CHUNK_SIZE];
    let loop_result: Result<()> = loop {
        let mut sock_events = PollFlags::POLLIN;
        if !write_queue.is_empty() {
            sock_events |= PollFlags::POLLOUT;
        }
        let poll_timeout = if decoder.has_complete_frame() {
            PollTimeout::ZERO
        } else {
            PollTimeout::NONE
        };
        let mut fds = [
            PollFd::new(stream.as_fd(), sock_events),
            PollFd::new(device.poll_fd(), PollFlags::POLLIN),
            PollFd::new(shutdown_fd, PollFlags::POLLIN),
        ];
        if let Err(err) = poll_interruptible(&mut fds, poll_timeout) {
            break Err(err.into());
        }

        let sock_revents = fds[0].revents().unwrap_or_else(PollFlags::empty);
        let uhid_revents = fds[1].revents().unwrap_or_else(PollFlags::empty);
        let shutdown_revents = fds[2].revents().unwrap_or_else(PollFlags::empty);

        if shutdown_revents.intersects(PollFlags::POLLIN | PollFlags::POLLERR | PollFlags::POLLNVAL)
        {
            debug!(uid = peer.uid, "Closing session on server shutdown.");
            break Ok(());
        }

        if uhid_revents.intersects(PollFlags::POLLIN | PollFlags::POLLHUP | PollFlags::POLLERR) {
            let mut uhid_closed = false;
            for _ in 0..MAX_FRAMES_PER_TICK {
                match device.try_read_event() {
                    Ok(Some(UhidPollEvent::OutputReport(report))) => {
                        match write_queue.enqueue_frame(&Frame::HidOut(report)) {
                            Ok(true) => {},
                            Ok(false) => {
                                warn!(
                                    uid = peer.uid,
                                    "Client outbound write queue overflowed; closing session."
                                );
                                uhid_closed = true;
                                break;
                            },
                            Err(err) => {
                                uhid_closed = true;
                                warn!(uid = peer.uid, "Failed encoding HidOut: {err}");
                                break;
                            },
                        }
                    },
                    Ok(Some(UhidPollEvent::Closed)) => {
                        uhid_closed = true;
                        break;
                    },
                    Ok(None) => break,
                    Err(err) => {
                        warn!(uid = peer.uid, "UHID read error: {err}");
                        uhid_closed = true;
                        break;
                    },
                }
            }
            if uhid_closed {
                break Ok(());
            }
            if let Err(err) = write_queue.flush_to(&mut stream) {
                break Err(err.into());
            }
        }

        if sock_revents.intersects(PollFlags::POLLIN | PollFlags::POLLHUP)
            || decoder.has_complete_frame()
        {
            let mut eof = false;
            let mut keep_running = true;
            let mut frames_handled = 0usize;

            while keep_running && frames_handled < MAX_FRAMES_PER_TICK {
                // Drain buffered complete frames before reading additional
                // bytes so `FrameDecoder::buf` remains tightly bounded.
                while keep_running && frames_handled < MAX_FRAMES_PER_TICK {
                    match decoder.next_frame() {
                        Ok(Some(frame)) => {
                            frames_handled += 1;
                            match handle_client_frame(frame, &mut device, &mut write_queue) {
                                Ok(cont) => keep_running = cont,
                                Err(err) => {
                                    warn!(uid = peer.uid, "Session protocol error: {err:#}");
                                    keep_running = false;
                                },
                            }
                        },
                        Ok(None) => break,
                        Err(err) => {
                            warn!(uid = peer.uid, "Client frame decode error: {err}");
                            keep_running = false;
                        },
                    }
                }
                if !keep_running || frames_handled >= MAX_FRAMES_PER_TICK {
                    break;
                }
                let read_cap = read_buf.len().min(decoder.remaining_capacity());
                if read_cap == 0 {
                    warn!(
                        uid = peer.uid,
                        "Client frame decoder buffer full; closing session."
                    );
                    keep_running = false;
                    break;
                }
                match stream.read(&mut read_buf[..read_cap]) {
                    Ok(0) => {
                        eof = true;
                        break;
                    },
                    Ok(n) => {
                        if let Err(err) = decoder.push_bytes(&read_buf[..n]) {
                            warn!(uid = peer.uid, "Client frame buffer overflow: {err}");
                            keep_running = false;
                            break;
                        }
                    },
                    Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                    Err(err) if err.kind() == io::ErrorKind::WouldBlock => break,
                    Err(err) => {
                        debug!(uid = peer.uid, "Client socket read error: {err}");
                        eof = true;
                        break;
                    },
                }
            }

            if !keep_running || (eof && !decoder.has_complete_frame()) {
                break Ok(());
            }
            if !write_queue.is_empty()
                && let Err(err) = write_queue.flush_to(&mut stream)
            {
                debug!(uid = peer.uid, "Client socket write error: {err}");
                break Ok(());
            }
        }

        if !write_queue.is_empty()
            && sock_revents.contains(PollFlags::POLLOUT)
            && let Err(err) = write_queue.flush_to(&mut stream)
        {
            debug!(uid = peer.uid, "Client socket write error: {err}");
            break Ok(());
        }

        if sock_revents.intersects(PollFlags::POLLERR | PollFlags::POLLNVAL) {
            break Ok(());
        }
    };

    if let Err(err) = device.destroy() {
        debug!(
            uid = peer.uid,
            "UHID destroy on session end returned error: {err}"
        );
    }
    loop_result
}

/// Runs the multi-client `fidofwdd` accept loop on `listener` until
/// `shutdown_fd` becomes readable (e.g. a `SignalFd` or test `EventFd`).
///
/// On shutdown, all active client sessions are signalled immediately to tear
/// down their virtual UHID devices and joined cleanly before returning.
pub fn run_server<F: UhidDeviceFactory>(
    listener: UnixListener,
    config: ServerConfig,
    factory: Arc<F>,
    shutdown_fd: BorrowedFd<'_>,
) -> Result<()> {
    listener
        .set_nonblocking(true)
        .context("Failed to set listening socket non-blocking.")?;

    let registry = Arc::new(SessionRegistry::new(
        config.max_sessions,
        config.max_sessions_per_uid,
    ));
    let session_shutdown = Arc::new(
        EventFd::from_value_and_flags(0, EfdFlags::EFD_NONBLOCK | EfdFlags::EFD_CLOEXEC)
            .context("Failed to create session shutdown eventfd.")?,
    );
    let mut handles: Vec<JoinHandle<()>> = Vec::new();

    loop {
        handles.retain(|handle| !handle.is_finished());

        let mut fds = [
            PollFd::new(listener.as_fd(), PollFlags::POLLIN),
            PollFd::new(shutdown_fd, PollFlags::POLLIN),
        ];
        poll_interruptible(&mut fds, PollTimeout::NONE)?;

        if fds[1]
            .revents()
            .is_some_and(|flags| flags.intersects(PollFlags::POLLIN | PollFlags::POLLERR))
        {
            info!("Shutdown signal received; closing active sessions.");
            notify_stopping();
            break;
        }

        if fds[0]
            .revents()
            .is_some_and(|flags| flags.contains(PollFlags::POLLIN))
        {
            loop {
                match listener.accept() {
                    Ok((mut stream, _addr)) => {
                        let peer = match extract_peer_credentials(&stream) {
                            Ok(peer) => peer,
                            Err(err) => {
                                warn!(
                                    "Rejecting client connection without valid peer creds: {err:#}"
                                );
                                send_handshake_error(
                                    &mut stream,
                                    "Failed to verify peer credentials.",
                                );
                                continue;
                            },
                        };
                        let permit = match registry.try_acquire(peer.uid) {
                            Ok(permit) => permit,
                            Err(limit_err) => {
                                let msg = limit_err.message();
                                warn!(uid = peer.uid, "{msg}");
                                send_handshake_error(&mut stream, &msg);
                                continue;
                            },
                        };
                        let factory = Arc::clone(&factory);
                        let shutdown = Arc::clone(&session_shutdown);
                        let handle = thread::spawn(move || {
                            debug!(
                                uid = peer.uid,
                                gid = peer.gid,
                                pid = peer.pid,
                                "Started fidofwdd session."
                            );
                            if let Err(err) = run_session(
                                stream,
                                peer,
                                permit,
                                factory.as_ref(),
                                shutdown.as_fd(),
                            ) {
                                debug!(uid = peer.uid, "Session ended with error: {err:#}");
                            }
                            debug!(uid = peer.uid, "Ended fidofwdd session.");
                        });
                        handles.push(handle);
                    },
                    Err(err) if err.kind() == io::ErrorKind::WouldBlock => break,
                    Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                    Err(err) => {
                        warn!("Accept error on listening socket: {err}");
                        break;
                    },
                }
            }
        }
    }

    // Wake every active session thread simultaneously without consuming the
    // eventfd counter in worker threads.
    let _ = session_shutdown.write(1);
    for handle in handles {
        let _ = handle.join();
    }
    Ok(())
}

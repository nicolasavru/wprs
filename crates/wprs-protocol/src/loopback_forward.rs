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

//! Non-blocking single-port `calloop` TCP loopback forwarder for `wprs-open`.
//!
//! When a remote application requests opening a validated `http://` or
//! `https://` URL targeting loopback (either directly or via an OAuth callback
//! query parameter such as `redirect_uri`), `wprsd` authorizes that single
//! unprivileged port (`>= 1024`) with a bounded TTL and `wprsc` binds a
//! short-lived local loopback listener before launching the local browser.
//! Accepted connections are tunneled over the existing `wprsc <-> wprsd` wire
//! protocol at `OutboundPriority::Bulk` with zero extra threads.

use std::collections::HashMap;
use std::collections::VecDeque;
use std::fmt;
use std::io;
use std::io::ErrorKind;
use std::io::Read;
use std::io::Write;
use std::net::Ipv4Addr;
use std::net::Ipv6Addr;
use std::net::Shutdown;
use std::net::SocketAddr;
use std::net::SocketAddrV4;
use std::net::SocketAddrV6;
use std::net::TcpListener;
use std::net::TcpStream;
use std::os::fd::AsFd;
use std::os::fd::AsRawFd;
use std::os::fd::OwnedFd;
use std::sync::Arc;
use std::sync::atomic::AtomicU8;
use std::sync::atomic::Ordering;
use std::time::Duration;
use std::time::Instant;

use calloop::EventSource;
use calloop::Interest;
use calloop::LoopHandle;
use calloop::Mode;
use calloop::Poll;
use calloop::PostAction;
use calloop::Readiness;
use calloop::RegistrationToken;
use calloop::Token;
use calloop::TokenFactory;
use calloop::generic::Generic;
use calloop::generic::NoIoDrop;
use calloop::timer::TimeoutAction;
use calloop::timer::Timer;
use nix::errno::Errno;
use nix::sys::socket;
use nix::sys::socket::AddressFamily;
use nix::sys::socket::Backlog;
use nix::sys::socket::SockFlag;
use nix::sys::socket::SockType;
use nix::sys::socket::SockaddrIn;
use nix::sys::socket::SockaddrIn6;
use nix::sys::socket::sockopt;

#[cfg(not(target_os = "linux"))]
use crate::pipe_pump::set_cloexec;
use crate::pipe_pump::set_nonblocking;
use crate::prelude::*;
use crate::serialization::Event;
pub use crate::serialization::MAX_LOOPBACK_CHUNK_BYTES;
use crate::serialization::Request;
use crate::url_open::LoopbackHostKind;
use crate::url_open::LoopbackKind;
use crate::url_open::LoopbackTarget;
use crate::url_open::MIN_LOOPBACK_FORWARD_PORT;

/// Maximum number of simultaneously active loopback port forwards per session.
pub const MAX_ACTIVE_LOOPBACK_FORWARDS: usize = 4;

/// Maximum concurrent forwarded TCP connections allowed on a single port.
pub const MAX_CONNS_PER_LOOPBACK_FORWARD: usize = 16;

/// Maximum total concurrent forwarded TCP connections across all ports.
pub const MAX_TOTAL_LOOPBACK_CONNS: usize = 32;

/// Maximum buffered unwritten bytes queued per forwarded TCP connection before
/// aborting the connection cleanly.
pub const MAX_LOOPBACK_WRITE_BUF_BYTES: usize = 256 * 1024;

/// Default TTL for an OAuth callback forward while waiting for login/2FA.
pub const LOOPBACK_OAUTH_TTL: Duration = Duration::from_secs(300);

/// Grace period before unbinding an OAuth callback forward once at least one
/// connection was accepted and all active connections on that port have closed.
pub const LOOPBACK_OAUTH_POST_COMPLETE_GRACE: Duration = Duration::from_secs(5);

/// Idle timeout for a direct loopback forward (refreshed on connection
/// activity up to [`LOOPBACK_DIRECT_MAX_TTL`]).
pub const LOOPBACK_DIRECT_IDLE_TTL: Duration = Duration::from_secs(300);

/// Hard maximum lifetime for a direct loopback forward.
pub const LOOPBACK_DIRECT_MAX_TTL: Duration = Duration::from_secs(600);

/// Timeout for non-blocking remote loopback TCP connect on `wprsd`.
pub const LOOPBACK_CONNECT_TIMEOUT: Duration = Duration::from_secs(5);

/// Configurable lifetimes for [`ClientLoopbackForwarder`] and
/// [`ServerLoopbackForwarder`].
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct LoopbackTimingConfig {
    pub oauth_ttl: Duration,
    pub oauth_post_complete_grace: Duration,
    pub direct_idle_ttl: Duration,
    pub direct_max_ttl: Duration,
    pub connect_timeout: Duration,
}

impl Default for LoopbackTimingConfig {
    fn default() -> Self {
        Self {
            oauth_ttl: LOOPBACK_OAUTH_TTL,
            oauth_post_complete_grace: LOOPBACK_OAUTH_POST_COMPLETE_GRACE,
            direct_idle_ttl: LOOPBACK_DIRECT_IDLE_TTL,
            direct_max_ttl: LOOPBACK_DIRECT_MAX_TTL,
            connect_timeout: LOOPBACK_CONNECT_TIMEOUT,
        }
    }
}

/// Loopback target addresses dialed by [`ServerLoopbackForwarder`].
///
/// Always restricted to loopback addresses (`127.0.0.0/8` for IPv4, `::1` for
/// IPv6). Production uses [`Self::DEFAULT`] (`127.0.0.1` + `[::1]`); tests can
/// override IPv4 to `127.0.0.2` (on Linux) or IPv6-only `[::1]` (on platforms
/// such as macOS where `lo0` assigns only `127.0.0.1` and `::1`) to run both
/// client and server on one host without a self-connect loop.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct LoopbackDialAddrs {
    ipv4: Option<Ipv4Addr>,
    ipv6: Option<Ipv6Addr>,
}

impl LoopbackDialAddrs {
    /// Standard loopback dial addresses (`127.0.0.1` and `[::1]`).
    pub const DEFAULT: Self = Self {
        ipv4: Some(Ipv4Addr::LOCALHOST),
        ipv6: Some(Ipv6Addr::LOCALHOST),
    };

    /// Creates a validated loopback dial configuration requiring at least one
    /// loopback IPv4 (`127.0.0.0/8`) or IPv6 (`::1`) address.
    pub fn new(ipv4: Option<Ipv4Addr>, ipv6: Option<Ipv6Addr>) -> Result<Self> {
        if ipv4.is_none() && ipv6.is_none() {
            bail!("Loopback dial configuration requires at least one IPv4 or IPv6 address.");
        }
        if let Some(v4) = ipv4
            && !v4.is_loopback()
        {
            bail!("Loopback IPv4 dial address must be in 127.0.0.0/8, got {v4}.");
        }
        if let Some(v6) = ipv6
            && !v6.is_loopback()
        {
            bail!("Loopback IPv6 dial address must be ::1, got {v6}.");
        }
        Ok(Self { ipv4, ipv6 })
    }

    pub(crate) fn plan(&self, port: u16, prefer_ipv6: bool) -> DialPlan {
        let v4 = self
            .ipv4
            .map(|ip| SocketAddr::V4(SocketAddrV4::new(ip, port)));
        let v6 = self
            .ipv6
            .map(|ip| SocketAddr::V6(SocketAddrV6::new(ip, port, 0, 0)));
        match (prefer_ipv6, v4, v6) {
            (true, v4, Some(v6)) => DialPlan {
                first: v6,
                second: v4,
            },
            (_, Some(v4), v6) => DialPlan {
                first: v4,
                second: v6,
            },
            (false, None, Some(v6)) => DialPlan {
                first: v6,
                second: None,
            },
            (_, None, None) => {
                unreachable!("LoopbackDialAddrs::new enforces at least one loopback address")
            },
        }
    }
}

impl Default for LoopbackDialAddrs {
    fn default() -> Self {
        Self::DEFAULT
    }
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) struct DialPlan {
    pub(crate) first: SocketAddr,
    pub(crate) second: Option<SocketAddr>,
}

/// Outcome of [`ClientLoopbackForwarder::ensure_forward`].
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum EnsureForwardOutcome {
    /// Bound a new local loopback listener for the requested port.
    NewlyBound,
    /// Refreshed an already-active local loopback forward for the requested
    /// port.
    Refreshed,
    /// Skipped binding because the port is already bound on a same-host
    /// (`local_shm`) session where the target server is directly reachable.
    SameHostAlreadyBound,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) enum WriteQueueError {
    ChunkTooLarge,
    BufferOverflow,
    DataAfterEof,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) enum WriteDrainResult {
    Drained { made_progress: bool },
    Pending { made_progress: bool },
    NeedsShutdownWrite { made_progress: bool },
    FatalError,
}

/// Pure-Rust bounded FIFO write queue for non-blocking loopback TCP sockets.
#[derive(Debug)]
pub(crate) struct LoopbackWriteQueue {
    queue: VecDeque<Vec<u8>>,
    front_offset: usize,
    queued_bytes: usize,
    max_queued_bytes: usize,
    write_eof: bool,
    shutdown_sent: bool,
}

impl LoopbackWriteQueue {
    pub(crate) fn new(max_queued_bytes: usize) -> Self {
        Self {
            queue: VecDeque::new(),
            front_offset: 0,
            queued_bytes: 0,
            max_queued_bytes,
            write_eof: false,
            shutdown_sent: false,
        }
    }

    pub(crate) fn push_chunk(&mut self, data: Vec<u8>) -> std::result::Result<(), WriteQueueError> {
        if data.len() > MAX_LOOPBACK_CHUNK_BYTES {
            return Err(WriteQueueError::ChunkTooLarge);
        }
        if self.write_eof {
            return Err(WriteQueueError::DataAfterEof);
        }
        let Some(new_queued) = self.queued_bytes.checked_add(data.len()) else {
            return Err(WriteQueueError::BufferOverflow);
        };
        if new_queued > self.max_queued_bytes {
            return Err(WriteQueueError::BufferOverflow);
        }
        if !data.is_empty() {
            self.queued_bytes = new_queued;
            self.queue.push_back(data);
        }
        Ok(())
    }

    pub(crate) fn mark_write_eof(&mut self) {
        self.write_eof = true;
    }

    pub(crate) fn mark_shutdown_sent(&mut self) {
        self.shutdown_sent = true;
    }

    pub(crate) fn is_shutdown_sent(&self) -> bool {
        self.shutdown_sent
    }

    pub(crate) fn has_pending_work(&self) -> bool {
        !self.queue.is_empty() || (self.write_eof && !self.shutdown_sent)
    }

    #[cfg(test)]
    pub(crate) fn queued_bytes(&self) -> usize {
        self.queued_bytes
    }

    pub(crate) fn drain<W: Write>(&mut self, writer: &mut W, max_bytes: usize) -> WriteDrainResult {
        let mut written_this_step = 0usize;

        while let Some(front) = self.queue.front() {
            if written_this_step >= max_bytes {
                return WriteDrainResult::Pending {
                    made_progress: written_this_step > 0,
                };
            }
            let remaining_budget = max_bytes - written_this_step;
            let slice = &front[self.front_offset..];
            let to_write = &slice[..slice.len().min(remaining_budget)];
            match writer.write(to_write) {
                Ok(0) => return WriteDrainResult::FatalError,
                Ok(n) => {
                    written_this_step += n;
                    self.front_offset += n;
                    self.queued_bytes -= n;
                    if self.front_offset == front.len() {
                        self.queue.pop_front();
                        self.front_offset = 0;
                    }
                },
                Err(err) if err.kind() == ErrorKind::Interrupted => continue,
                Err(err) if err.kind() == ErrorKind::WouldBlock => {
                    return WriteDrainResult::Pending {
                        made_progress: written_this_step > 0,
                    };
                },
                Err(_) => return WriteDrainResult::FatalError,
            }
        }

        if self.write_eof && !self.shutdown_sent {
            WriteDrainResult::NeedsShutdownWrite {
                made_progress: written_this_step > 0,
            }
        } else {
            WriteDrainResult::Drained {
                made_progress: written_this_step > 0,
            }
        }
    }
}

/// Pure-Rust TTL and connection-count tracker for a single forwarded port.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) struct ForwardLifecycle {
    kind: LoopbackKind,
    active_conns: usize,
    accepted_any: bool,
    idle_deadline: Instant,
    hard_deadline: Instant,
}

impl ForwardLifecycle {
    pub(crate) fn new(kind: LoopbackKind, now: Instant, timing: LoopbackTimingConfig) -> Self {
        let (idle_deadline, hard_deadline) = match kind {
            LoopbackKind::OAuthRedirect => (now + timing.oauth_ttl, now + timing.oauth_ttl),
            LoopbackKind::Direct => (now + timing.direct_idle_ttl, now + timing.direct_max_ttl),
        };
        Self {
            kind,
            active_conns: 0,
            accepted_any: false,
            idle_deadline,
            hard_deadline,
        }
    }

    pub(crate) fn refresh(
        &mut self,
        new_kind: LoopbackKind,
        now: Instant,
        timing: LoopbackTimingConfig,
    ) {
        match new_kind {
            LoopbackKind::Direct => {
                self.kind = LoopbackKind::Direct;
                self.idle_deadline = now + timing.direct_idle_ttl;
                self.hard_deadline = now + timing.direct_max_ttl;
            },
            LoopbackKind::OAuthRedirect => match self.kind {
                LoopbackKind::Direct => {
                    self.idle_deadline = self.idle_deadline.max(now + timing.oauth_ttl);
                    self.hard_deadline = self.hard_deadline.max(now + timing.direct_max_ttl);
                },
                LoopbackKind::OAuthRedirect => {
                    self.accepted_any = false;
                    self.idle_deadline = now + timing.oauth_ttl;
                    self.hard_deadline = now + timing.oauth_ttl;
                },
            },
        }
    }

    pub(crate) fn on_conn_opened(&mut self, now: Instant, timing: LoopbackTimingConfig) {
        self.active_conns += 1;
        self.accepted_any = true;
        if self.kind == LoopbackKind::Direct {
            self.idle_deadline = (now + timing.direct_idle_ttl).min(self.hard_deadline);
        }
    }

    pub(crate) fn on_conn_activity(&mut self, now: Instant, timing: LoopbackTimingConfig) {
        if self.kind == LoopbackKind::Direct {
            self.idle_deadline = (now + timing.direct_idle_ttl).min(self.hard_deadline);
        }
    }

    pub(crate) fn on_conn_closed(&mut self, now: Instant, timing: LoopbackTimingConfig) {
        self.active_conns = self.active_conns.saturating_sub(1);
        match self.kind {
            LoopbackKind::OAuthRedirect => {
                if self.active_conns == 0 && self.accepted_any {
                    self.idle_deadline = self
                        .idle_deadline
                        .min(now + timing.oauth_post_complete_grace);
                    self.hard_deadline = self.hard_deadline.min(self.idle_deadline);
                }
            },
            LoopbackKind::Direct => {
                self.idle_deadline = (now + timing.direct_idle_ttl).min(self.hard_deadline);
            },
        }
    }

    pub(crate) fn active_conns(&self) -> usize {
        self.active_conns
    }

    pub(crate) fn effective_deadline(&self) -> Instant {
        self.idle_deadline.min(self.hard_deadline)
    }

    pub(crate) fn is_expired(&self, now: Instant) -> bool {
        now >= self.effective_deadline()
    }
}

/// Pure-Rust server-side port authorization table (Miri-verifiable).
#[derive(Debug, Default)]
pub(crate) struct ServerAuthTable {
    ports: HashMap<u16, AuthorizedPort>,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
struct AuthorizedPort {
    lifecycle: ForwardLifecycle,
    confirmed: bool,
    pending_requests: usize,
}

impl ServerAuthTable {
    pub(crate) fn authorize_pending(
        &mut self,
        target: LoopbackTarget,
        now: Instant,
        timing: LoopbackTimingConfig,
    ) -> Result<()> {
        if target.port < MIN_LOOPBACK_FORWARD_PORT {
            bail!(
                "Refusing to authorize privileged loopback port {} (minimum is {}).",
                target.port,
                MIN_LOOPBACK_FORWARD_PORT
            );
        }
        if let Some(entry) = self.ports.get_mut(&target.port) {
            entry.lifecycle.refresh(target.kind, now, timing);
            entry.pending_requests += 1;
            return Ok(());
        }
        if self.ports.len() >= MAX_ACTIVE_LOOPBACK_FORWARDS {
            bail!("Too many active loopback forwards (limit: {MAX_ACTIVE_LOOPBACK_FORWARDS}).");
        }
        self.ports.insert(
            target.port,
            AuthorizedPort {
                lifecycle: ForwardLifecycle::new(target.kind, now, timing),
                confirmed: false,
                pending_requests: 1,
            },
        );
        Ok(())
    }

    pub(crate) fn authorize_confirmed(
        &mut self,
        target: LoopbackTarget,
        now: Instant,
        timing: LoopbackTimingConfig,
    ) -> Result<()> {
        if target.port < MIN_LOOPBACK_FORWARD_PORT {
            bail!(
                "Refusing to authorize privileged loopback port {} (minimum is {}).",
                target.port,
                MIN_LOOPBACK_FORWARD_PORT
            );
        }
        if let Some(entry) = self.ports.get_mut(&target.port) {
            entry.lifecycle.refresh(target.kind, now, timing);
            entry.confirmed = true;
            return Ok(());
        }
        if self.ports.len() >= MAX_ACTIVE_LOOPBACK_FORWARDS {
            bail!("Too many active loopback forwards (limit: {MAX_ACTIVE_LOOPBACK_FORWARDS}).");
        }
        self.ports.insert(
            target.port,
            AuthorizedPort {
                lifecycle: ForwardLifecycle::new(target.kind, now, timing),
                confirmed: true,
                pending_requests: 0,
            },
        );
        Ok(())
    }

    pub(crate) fn confirm_pending(&mut self, port: u16) {
        if let Some(entry) = self.ports.get_mut(&port) {
            entry.pending_requests = entry.pending_requests.saturating_sub(1);
            entry.confirmed = true;
        }
    }

    pub(crate) fn revoke_pending_if_unused(&mut self, port: u16) -> bool {
        let should_remove = if let Some(entry) = self.ports.get_mut(&port) {
            entry.pending_requests = entry.pending_requests.saturating_sub(1);
            !entry.confirmed && entry.pending_requests == 0 && entry.lifecycle.active_conns() == 0
        } else {
            false
        };
        if should_remove {
            self.ports.remove(&port);
        }
        should_remove
    }

    pub(crate) fn can_accept_conn(&self, port: u16, now: Instant) -> bool {
        if port < MIN_LOOPBACK_FORWARD_PORT {
            return false;
        }
        self.ports.get(&port).is_some_and(|entry| {
            !entry.lifecycle.is_expired(now)
                && entry.lifecycle.active_conns() < MAX_CONNS_PER_LOOPBACK_FORWARD
        })
    }

    pub(crate) fn on_conn_opened(&mut self, port: u16, now: Instant, timing: LoopbackTimingConfig) {
        if let Some(entry) = self.ports.get_mut(&port) {
            entry.confirmed = true;
            entry.lifecycle.on_conn_opened(now, timing);
        }
    }

    pub(crate) fn on_conn_activity(
        &mut self,
        port: u16,
        now: Instant,
        timing: LoopbackTimingConfig,
    ) {
        if let Some(entry) = self.ports.get_mut(&port) {
            entry.lifecycle.on_conn_activity(now, timing);
        }
    }

    pub(crate) fn on_conn_closed(&mut self, port: u16, now: Instant, timing: LoopbackTimingConfig) {
        if let Some(entry) = self.ports.get_mut(&port) {
            entry.lifecycle.on_conn_closed(now, timing);
        }
    }

    pub(crate) fn take_expired_ports(&mut self, now: Instant) -> Vec<u16> {
        let expired: Vec<u16> = self
            .ports
            .iter()
            .filter_map(|(&port, entry)| entry.lifecycle.is_expired(now).then_some(port))
            .collect();
        for &port in &expired {
            self.ports.remove(&port);
        }
        expired
    }

    pub(crate) fn next_deadline(&self) -> Option<Instant> {
        self.ports
            .values()
            .map(|entry| entry.lifecycle.effective_deadline())
            .min()
    }

    pub(crate) fn is_authorized(&self, port: u16) -> bool {
        self.ports.contains_key(&port)
    }

    pub(crate) fn len(&self) -> usize {
        self.ports.len()
    }

    pub(crate) fn clear(&mut self) {
        self.ports.clear();
    }
}

const INTEREST_READ: u8 = 1 << 0;
const INTEREST_WRITE: u8 = 1 << 1;

fn interest_from_bits(bits: u8) -> Interest {
    Interest {
        readable: (bits & INTEREST_READ) != 0,
        writable: (bits & INTEREST_WRITE) != 0,
    }
}

/// Safe `calloop` `EventSource` wrapper over [`Generic`] supporting live
/// `READ`/`WRITE` interest updates and idempotent disable/remove without
/// `unsafe` or duplicate epoll registrations.
struct DynamicInterestSource<F: AsFd> {
    inner: Generic<F>,
    desired_interest: Arc<AtomicU8>,
    registered: bool,
}

impl<F: AsFd> DynamicInterestSource<F> {
    fn new(file: F, desired_interest: Arc<AtomicU8>) -> Self {
        let bits = desired_interest.load(Ordering::Acquire);
        Self {
            inner: Generic::new(file, interest_from_bits(bits), Mode::Level),
            desired_interest,
            registered: false,
        }
    }
}

impl<F: AsFd> EventSource for DynamicInterestSource<F> {
    type Event = Readiness;
    type Metadata = NoIoDrop<F>;
    type Ret = io::Result<PostAction>;
    type Error = io::Error;

    fn process_events<C>(
        &mut self,
        readiness: Readiness,
        token: Token,
        callback: C,
    ) -> io::Result<PostAction>
    where
        C: FnMut(Self::Event, &mut Self::Metadata) -> Self::Ret,
    {
        self.inner.process_events(readiness, token, callback)
    }

    fn register(
        &mut self,
        poll: &mut Poll,
        token_factory: &mut TokenFactory,
    ) -> calloop::Result<()> {
        let bits = self.desired_interest.load(Ordering::Acquire);
        if bits == 0 {
            if self.registered {
                self.inner.unregister(poll)?;
                self.registered = false;
            }
            return Ok(());
        }
        self.inner.interest = interest_from_bits(bits);
        if self.registered {
            self.inner.reregister(poll, token_factory)
        } else {
            self.inner.register(poll, token_factory)?;
            self.registered = true;
            Ok(())
        }
    }

    fn reregister(
        &mut self,
        poll: &mut Poll,
        token_factory: &mut TokenFactory,
    ) -> calloop::Result<()> {
        self.register(poll, token_factory)
    }

    fn unregister(&mut self, poll: &mut Poll) -> calloop::Result<()> {
        if self.registered {
            self.inner.unregister(poll)?;
            self.registered = false;
        }
        Ok(())
    }
}

fn shutdown_write_ignore_not_connected(stream: &TcpStream) -> io::Result<()> {
    match stream.shutdown(Shutdown::Write) {
        Ok(()) => Ok(()),
        Err(err) if err.kind() == ErrorKind::NotConnected => Ok(()),
        Err(err) => Err(err),
    }
}

fn create_nonblocking_cloexec_tcp_socket(family: AddressFamily) -> io::Result<OwnedFd> {
    #[cfg(target_os = "linux")]
    {
        socket::socket(
            family,
            SockType::Stream,
            SockFlag::SOCK_NONBLOCK | SockFlag::SOCK_CLOEXEC,
            None,
        )
        .map_err(io::Error::from)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let fd = socket::socket(family, SockType::Stream, SockFlag::empty(), None)
            .map_err(io::Error::from)?;
        set_cloexec(fd.as_fd())?;
        set_nonblocking(fd.as_fd())?;
        Ok(fd)
    }
}

fn bind_loopback_listener(addr: SocketAddr) -> io::Result<TcpListener> {
    let family = match addr {
        SocketAddr::V4(_) => AddressFamily::Inet,
        SocketAddr::V6(_) => AddressFamily::Inet6,
    };
    let fd = create_nonblocking_cloexec_tcp_socket(family)?;
    // Allow rebinding across TIME_WAIT without enabling SO_REUSEPORT so an
    // active listener on the same port still fails loudly with AddrInUse.
    socket::setsockopt(&fd, sockopt::ReuseAddr, &true).map_err(io::Error::from)?;
    match addr {
        SocketAddr::V4(v4) => {
            socket::bind(fd.as_raw_fd(), &SockaddrIn::from(v4)).map_err(io::Error::from)?;
        },
        SocketAddr::V6(v6) => {
            socket::setsockopt(&fd, sockopt::Ipv6V6Only, &true).map_err(io::Error::from)?;
            socket::bind(fd.as_raw_fd(), &SockaddrIn6::from(v6)).map_err(io::Error::from)?;
        },
    }
    socket::listen(&fd, Backlog::MAXCONN).map_err(io::Error::from)?;
    Ok(TcpListener::from(fd))
}

fn bind_target_listeners(target: LoopbackTarget) -> io::Result<Vec<(TcpListener, bool)>> {
    let v4_addr = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, target.port));
    let v6_addr = SocketAddr::V6(SocketAddrV6::new(Ipv6Addr::LOCALHOST, target.port, 0, 0));
    match target.host_kind {
        LoopbackHostKind::Ipv4 => Ok(vec![(bind_loopback_listener(v4_addr)?, false)]),
        LoopbackHostKind::Ipv6 => Ok(vec![(bind_loopback_listener(v6_addr)?, true)]),
        LoopbackHostKind::Localhost => {
            let v4 = bind_loopback_listener(v4_addr)?;
            let mut listeners = vec![(v4, false)];
            match bind_loopback_listener(v6_addr) {
                Ok(v6) => listeners.push((v6, true)),
                Err(err) => {
                    debug!(
                        port = target.port,
                        "Best-effort IPv6 loopback listener bind skipped after IPv4 succeeded: {err}"
                    );
                },
            }
            Ok(listeners)
        },
    }
}

enum ConnectStart {
    Connected(TcpStream),
    InProgress(TcpStream),
}

fn start_nonblocking_connect(addr: SocketAddr) -> io::Result<ConnectStart> {
    let family = match addr {
        SocketAddr::V4(_) => AddressFamily::Inet,
        SocketAddr::V6(_) => AddressFamily::Inet6,
    };
    let fd = create_nonblocking_cloexec_tcp_socket(family)?;
    // Best-effort low-latency TCP framing on loopback.
    let _ = socket::setsockopt(&fd, sockopt::TcpNoDelay, &true);
    let res = match addr {
        SocketAddr::V4(v4) => socket::connect(fd.as_raw_fd(), &SockaddrIn::from(v4)),
        SocketAddr::V6(v6) => socket::connect(fd.as_raw_fd(), &SockaddrIn6::from(v6)),
    };
    match res {
        Ok(()) => Ok(ConnectStart::Connected(TcpStream::from(fd))),
        Err(Errno::EINPROGRESS) => Ok(ConnectStart::InProgress(TcpStream::from(fd))),
        Err(errno) => Err(io::Error::from(errno)),
    }
}

/// Maximum `MAX_LOOPBACK_CHUNK_BYTES` chunks pumped per `calloop` dispatch
/// turn so bulk loopback payloads cannot starve Wayland input or frame events.
const MAX_CHUNKS_PER_DISPATCH: usize = 4;

/// Maximum bytes written synchronously per step before yielding back to
/// `calloop`.
const MAX_WRITE_BYTES_PER_STEP: usize = MAX_CHUNKS_PER_DISPATCH * MAX_LOOPBACK_CHUNK_BYTES;

#[derive(Debug, Copy, Clone)]
struct ArmedTimer {
    token: RegistrationToken,
    deadline: Instant,
    generation: u64,
}

/// Host state exposing its owned [`ClientLoopbackForwarder`] and outbound
/// [`Event`] sink to `calloop` callbacks without interior mutability.
pub trait LoopbackClientHost: Sized + 'static {
    fn with_loopback_client<R>(
        &mut self,
        f: impl FnOnce(&mut ClientLoopbackForwarder<Self>, &mut dyn FnMut(Event) -> bool) -> R,
    ) -> R;
}

/// Host state exposing its owned [`ServerLoopbackForwarder`] and outbound
/// [`Request`] sink to `calloop` callbacks without interior mutability.
pub trait LoopbackServerHost: Sized + 'static {
    fn with_loopback_server<R>(
        &mut self,
        f: impl FnOnce(&mut ServerLoopbackForwarder<Self>, &mut dyn FnMut(Request) -> bool) -> R,
    ) -> R;
}

struct ClientForward {
    lifecycle: ForwardLifecycle,
    ipv4_token: Option<RegistrationToken>,
    ipv6_token: Option<RegistrationToken>,
}

struct ClientConn {
    port: u16,
    stream: Arc<TcpStream>,
    token: RegistrationToken,
    source_gen: u64,
    desired_interest: Arc<AtomicU8>,
    write_queue: LoopbackWriteQueue,
    local_read_eof: bool,
}

impl ClientConn {
    fn desired_interest_bits(&self) -> u8 {
        let mut bits = 0u8;
        if !self.local_read_eof {
            bits |= INTEREST_READ;
        }
        if self.write_queue.has_pending_work() {
            bits |= INTEREST_WRITE;
        }
        bits
    }
}

/// Client-side (`wprsc`) non-blocking loopback listener & connection relay.
pub struct ClientLoopbackForwarder<D: LoopbackClientHost> {
    lh: LoopHandle<'static, D>,
    timing: LoopbackTimingConfig,
    forwards: HashMap<u16, ClientForward>,
    conns: HashMap<u64, ClientConn>,
    next_conn_id: u64,
    next_source_gen: u64,
    next_timer_gen: u64,
    timer: Option<ArmedTimer>,
    read_scratch: Vec<u8>,
}

impl<D: LoopbackClientHost> fmt::Debug for ClientLoopbackForwarder<D> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ClientLoopbackForwarder")
            .field("timing", &self.timing)
            .field("active_forwards", &self.forwards.len())
            .field("active_conns", &self.conns.len())
            .field("has_timer", &self.timer.is_some())
            .finish()
    }
}

impl<D: LoopbackClientHost> ClientLoopbackForwarder<D> {
    pub fn new(lh: LoopHandle<'static, D>) -> Self {
        Self::with_timing(lh, LoopbackTimingConfig::default())
    }

    pub fn with_timing(lh: LoopHandle<'static, D>, timing: LoopbackTimingConfig) -> Self {
        Self {
            lh,
            timing,
            forwards: HashMap::new(),
            conns: HashMap::new(),
            next_conn_id: 1,
            next_source_gen: 1,
            next_timer_gen: 0,
            timer: None,
            read_scratch: vec![0u8; MAX_LOOPBACK_CHUNK_BYTES],
        }
    }

    pub fn active_forward_count(&self) -> usize {
        self.forwards.len()
    }

    pub fn active_conn_count(&self) -> usize {
        self.conns.len()
    }

    pub fn has_forward(&self, port: u16) -> bool {
        self.forwards.contains_key(&port)
    }

    pub fn has_active_timer(&self) -> bool {
        self.timer.is_some()
    }

    fn next_deadline(&self) -> Option<Instant> {
        self.forwards
            .values()
            .map(|fwd| fwd.lifecycle.effective_deadline())
            .min()
    }

    fn sync_timer(&mut self) {
        let desired = self.next_deadline();
        match (self.timer, desired) {
            (Some(old), None) => {
                self.lh.remove(old.token);
                self.timer = None;
            },
            (None, None) => {},
            (Some(armed), Some(target)) if target >= armed.deadline => {},
            (old_opt, Some(target)) => {
                if let Some(old) = old_opt {
                    self.lh.remove(old.token);
                    self.timer = None;
                }
                self.next_timer_gen += 1;
                let generation = self.next_timer_gen;
                match self
                    .lh
                    .insert_source(Timer::from_deadline(target), move |_, _, host| {
                        host.with_loopback_client(|fwd, send| fwd.on_timer(generation, send))
                    }) {
                    Ok(token) => {
                        self.timer = Some(ArmedTimer {
                            token,
                            deadline: target,
                            generation,
                        });
                    },
                    Err(err) => {
                        warn!("Failed to arm client loopback expiry timer: {err}");
                    },
                }
            },
        }
    }

    fn register_listener(
        &self,
        port: u16,
        listener: TcpListener,
        is_ipv6: bool,
    ) -> io::Result<RegistrationToken> {
        self.lh
            .insert_source(
                Generic::new(listener, Interest::READ, Mode::Level),
                move |_, listener, host| {
                    host.with_loopback_client(|fwd, send| {
                        fwd.on_listener_readable(port, is_ipv6, listener, send)
                    })
                },
            )
            .map_err(|err| io::Error::other(err.error))
    }

    fn remove_conn_outside_callback(
        &mut self,
        conn_id: u64,
        now: Instant,
        send_abort_close: bool,
        send: &mut dyn FnMut(Event) -> bool,
    ) {
        if let Some(conn) = self.conns.remove(&conn_id) {
            self.lh.remove(conn.token);
            if let Some(fwd) = self.forwards.get_mut(&conn.port) {
                fwd.lifecycle.on_conn_closed(now, self.timing);
            }
            drop(conn);
            if send_abort_close {
                _ = send(Event::LoopbackClose {
                    conn_id,
                    write_eof: false,
                });
            }
        }
    }

    fn remove_forward_entry(&mut self, port: u16, send: &mut dyn FnMut(Event) -> bool) {
        if let Some(fwd) = self.forwards.remove(&port) {
            if let Some(tok) = fwd.ipv4_token {
                self.lh.remove(tok);
            }
            if let Some(tok) = fwd.ipv6_token {
                self.lh.remove(tok);
            }
        }
        let port_conns: Vec<u64> = self
            .conns
            .iter()
            .filter_map(|(&id, conn)| (conn.port == port).then_some(id))
            .collect();
        for conn_id in port_conns {
            if let Some(conn) = self.conns.remove(&conn_id) {
                self.lh.remove(conn.token);
                drop(conn);
                _ = send(Event::LoopbackClose {
                    conn_id,
                    write_eof: false,
                });
            }
        }
    }

    fn reap_expired_inner(&mut self, now: Instant, send: &mut dyn FnMut(Event) -> bool) {
        let expired_ports: Vec<u16> = self
            .forwards
            .iter()
            .filter_map(|(&port, fwd)| fwd.lifecycle.is_expired(now).then_some(port))
            .collect();
        for port in expired_ports {
            debug!(port, "Expiring client loopback forward.");
            self.remove_forward_entry(port, send);
        }
    }

    fn on_timer(&mut self, generation: u64, send: &mut dyn FnMut(Event) -> bool) -> TimeoutAction {
        if self.timer.is_none_or(|t| t.generation != generation) {
            return TimeoutAction::Drop;
        }
        self.reap_expired_inner(Instant::now(), send);
        if let Some(next) = self.next_deadline() {
            if let Some(t) = self.timer.as_mut() {
                t.deadline = next;
            }
            TimeoutAction::ToInstant(next)
        } else {
            self.timer = None;
            TimeoutAction::Drop
        }
    }

    /// Ensures a local loopback listener is bound for `target.port` before
    /// launching the local browser.
    pub fn ensure_forward(
        &mut self,
        target: LoopbackTarget,
        local_same_host: bool,
        now: Instant,
        send: &mut dyn FnMut(Event) -> bool,
    ) -> Result<EnsureForwardOutcome> {
        if target.port < MIN_LOOPBACK_FORWARD_PORT {
            bail!(
                "Refusing to forward privileged loopback port {} (minimum is {}).",
                target.port,
                MIN_LOOPBACK_FORWARD_PORT
            );
        }

        self.reap_expired_inner(now, send);

        if let Some(existing) = self.forwards.get(&target.port) {
            let need_v4 = existing.ipv4_token.is_none()
                && matches!(
                    target.host_kind,
                    LoopbackHostKind::Ipv4 | LoopbackHostKind::Localhost
                );
            let need_v6 = existing.ipv6_token.is_none()
                && matches!(
                    target.host_kind,
                    LoopbackHostKind::Ipv6 | LoopbackHostKind::Localhost
                );
            let mut extra_v4 = None;
            if need_v4 {
                let v4_addr = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, target.port));
                let listener = bind_loopback_listener(v4_addr).map_err(|err| {
                    if err.kind() == ErrorKind::AddrInUse {
                        anyhow!(
                            "Cannot forward remote loopback port {}: local loopback port {} is already in use.",
                            target.port,
                            target.port
                        )
                    } else {
                        anyhow!("Failed to bind local loopback port {}: {err}.", target.port)
                    }
                })?;
                extra_v4 = Some(
                    self.register_listener(target.port, listener, false)
                        .map_err(|err| {
                            anyhow!(
                                "Failed to register local loopback listener on port {}: {err}.",
                                target.port
                            )
                        })?,
                );
            }
            let mut extra_v6 = None;
            if need_v6 {
                let v6_addr =
                    SocketAddr::V6(SocketAddrV6::new(Ipv6Addr::LOCALHOST, target.port, 0, 0));
                match bind_loopback_listener(v6_addr) {
                    Ok(listener) => match self.register_listener(target.port, listener, true) {
                        Ok(token) => extra_v6 = Some(token),
                        Err(err) if target.host_kind == LoopbackHostKind::Ipv6 => {
                            if let Some(tok) = extra_v4 {
                                self.lh.remove(tok);
                            }
                            bail!(
                                "Failed to register local IPv6 loopback listener on port {}: {err}.",
                                target.port
                            );
                        },
                        Err(err) => {
                            debug!(
                                port = target.port,
                                "Best-effort IPv6 loopback listener registration skipped: {err}"
                            );
                        },
                    },
                    Err(err) if target.host_kind == LoopbackHostKind::Ipv6 => {
                        if let Some(tok) = extra_v4 {
                            self.lh.remove(tok);
                        }
                        if err.kind() == ErrorKind::AddrInUse {
                            bail!(
                                "Cannot forward remote loopback port {}: local loopback port {} is already in use.",
                                target.port,
                                target.port
                            );
                        }
                        bail!("Failed to bind local loopback port {}: {err}.", target.port);
                    },
                    Err(err) => {
                        debug!(
                            port = target.port,
                            "Best-effort IPv6 loopback listener bind skipped: {err}"
                        );
                    },
                }
            }
            if let Some(fwd) = self.forwards.get_mut(&target.port) {
                if extra_v4.is_some() {
                    fwd.ipv4_token = extra_v4;
                }
                if extra_v6.is_some() {
                    fwd.ipv6_token = extra_v6;
                }
                fwd.lifecycle.refresh(target.kind, now, self.timing);
            }
            self.sync_timer();
            return Ok(EnsureForwardOutcome::Refreshed);
        }

        if self.forwards.len() >= MAX_ACTIVE_LOOPBACK_FORWARDS {
            self.sync_timer();
            bail!("Too many active loopback forwards (limit: {MAX_ACTIVE_LOOPBACK_FORWARDS}).");
        }

        let listeners = match bind_target_listeners(target) {
            Ok(listeners) => listeners,
            Err(err) if err.kind() == ErrorKind::AddrInUse => {
                self.sync_timer();
                if local_same_host {
                    debug!(
                        port = target.port,
                        "Local loopback port is already in use on same-host session; skipping loopback forwarding."
                    );
                    return Ok(EnsureForwardOutcome::SameHostAlreadyBound);
                }
                bail!(
                    "Cannot forward remote loopback port {}: local loopback port {} is already in use.",
                    target.port,
                    target.port
                );
            },
            Err(err) => {
                self.sync_timer();
                bail!("Failed to bind local loopback port {}: {err}.", target.port);
            },
        };

        let mut ipv4_token = None;
        let mut ipv6_token = None;
        for (listener, is_ipv6) in listeners {
            match self.register_listener(target.port, listener, is_ipv6) {
                Ok(token) => {
                    if is_ipv6 {
                        ipv6_token = Some(token);
                    } else {
                        ipv4_token = Some(token);
                    }
                },
                Err(err) => {
                    if let Some(tok) = ipv4_token.take() {
                        self.lh.remove(tok);
                    }
                    if let Some(tok) = ipv6_token.take() {
                        self.lh.remove(tok);
                    }
                    self.sync_timer();
                    bail!(
                        "Failed to register local loopback listener on port {}: {err}.",
                        target.port
                    );
                },
            }
        }

        self.forwards.insert(
            target.port,
            ClientForward {
                lifecycle: ForwardLifecycle::new(target.kind, now, self.timing),
                ipv4_token,
                ipv6_token,
            },
        );
        self.sync_timer();
        Ok(EnsureForwardOutcome::NewlyBound)
    }

    /// Removes a newly bound forward if no connections are active on `port`
    /// (for rolling back after a browser launch failure).
    pub fn remove_forward_if_idle(&mut self, port: u16) {
        let should_remove = self
            .forwards
            .get(&port)
            .is_some_and(|fwd| fwd.lifecycle.active_conns() == 0);
        if should_remove {
            if let Some(fwd) = self.forwards.remove(&port) {
                if let Some(tok) = fwd.ipv4_token {
                    self.lh.remove(tok);
                }
                if let Some(tok) = fwd.ipv6_token {
                    self.lh.remove(tok);
                }
            }
            self.sync_timer();
        }
    }

    fn on_listener_readable(
        &mut self,
        port: u16,
        is_ipv6: bool,
        listener: &TcpListener,
        send: &mut dyn FnMut(Event) -> bool,
    ) -> io::Result<PostAction> {
        let now = Instant::now();
        loop {
            if !self.forwards.contains_key(&port) {
                return Ok(PostAction::Remove);
            }
            match listener.accept() {
                Ok((stream, _)) => {
                    let at_total_cap = self.conns.len() >= MAX_TOTAL_LOOPBACK_CONNS;
                    let at_port_cap = self.forwards.get(&port).is_none_or(|fwd| {
                        fwd.lifecycle.active_conns() >= MAX_CONNS_PER_LOOPBACK_FORWARD
                    });
                    if at_total_cap || at_port_cap {
                        warn!(
                            port,
                            total_conns = self.conns.len(),
                            "Rejecting incoming local loopback connection: concurrency limit reached."
                        );
                        drop(stream);
                        continue;
                    }
                    if let Err(err) = set_nonblocking(stream.as_fd()) {
                        warn!(
                            port,
                            "Failed to mark accepted loopback socket non-blocking: {err}"
                        );
                        drop(stream);
                        continue;
                    }
                    let _ = stream.set_nodelay(true);

                    let conn_id = self.next_conn_id;
                    self.next_conn_id = self
                        .next_conn_id
                        .checked_add(1)
                        .expect("client loopback conn_id overflowed u64");
                    let source_gen = self.next_source_gen;
                    self.next_source_gen = self
                        .next_source_gen
                        .checked_add(1)
                        .expect("client loopback source_gen overflowed u64");

                    let stream = Arc::new(stream);
                    let desired_interest = Arc::new(AtomicU8::new(INTEREST_READ));
                    let source = DynamicInterestSource::new(
                        Arc::clone(&stream),
                        Arc::clone(&desired_interest),
                    );
                    let Ok(token) = self.lh.insert_source(source, move |readiness, _, host| {
                        host.with_loopback_client(|fwd, send| {
                            fwd.on_socket_ready(conn_id, source_gen, readiness, send)
                        })
                    }) else {
                        warn!(
                            port,
                            conn_id, "Failed to register accepted loopback socket on event loop."
                        );
                        drop(stream);
                        continue;
                    };

                    if !send(Event::LoopbackOpen {
                        conn_id,
                        port,
                        prefer_ipv6: is_ipv6,
                    }) {
                        self.lh.remove(token);
                        drop(stream);
                        return Ok(PostAction::Continue);
                    }

                    if let Some(fwd) = self.forwards.get_mut(&port) {
                        fwd.lifecycle.on_conn_opened(now, self.timing);
                    }
                    self.conns.insert(
                        conn_id,
                        ClientConn {
                            port,
                            stream,
                            token,
                            source_gen,
                            desired_interest,
                            write_queue: LoopbackWriteQueue::new(MAX_LOOPBACK_WRITE_BUF_BYTES),
                            local_read_eof: false,
                        },
                    );
                },
                Err(err) if err.kind() == ErrorKind::WouldBlock => {
                    return Ok(PostAction::Continue);
                },
                Err(err) if err.kind() == ErrorKind::Interrupted => continue,
                Err(err)
                    if matches!(
                        err.kind(),
                        ErrorKind::ConnectionAborted | ErrorKind::ConnectionReset
                    ) =>
                {
                    continue;
                },
                Err(err) => {
                    warn!(port, "Local loopback listener accept failed: {err}");
                    return Ok(PostAction::Continue);
                },
            }
        }
    }

    fn on_socket_ready(
        &mut self,
        conn_id: u64,
        source_gen: u64,
        readiness: Readiness,
        send: &mut dyn FnMut(Event) -> bool,
    ) -> io::Result<PostAction> {
        let now = Instant::now();
        let Some(port) = self
            .conns
            .get(&conn_id)
            .filter(|conn| conn.source_gen == source_gen)
            .map(|conn| conn.port)
        else {
            return Ok(PostAction::Remove);
        };

        let mut had_activity = false;
        let mut abort_with_close = false;

        // `calloop` maps `POLLERR`/`POLLHUP` onto `readable`/`writable` and
        // never sets `readiness.error`, so rely on non-blocking I/O errors/EOF.
        if readiness.writable {
            let Some(conn) = self.conns.get_mut(&conn_id) else {
                return Ok(PostAction::Remove);
            };
            if conn.write_queue.has_pending_work() {
                let mut stream_ref = &*conn.stream;
                match conn
                    .write_queue
                    .drain(&mut stream_ref, MAX_WRITE_BYTES_PER_STEP)
                {
                    WriteDrainResult::Drained { made_progress }
                    | WriteDrainResult::Pending { made_progress } => {
                        had_activity |= made_progress;
                    },
                    WriteDrainResult::NeedsShutdownWrite { made_progress } => {
                        had_activity |= made_progress;
                        if shutdown_write_ignore_not_connected(&conn.stream).is_ok() {
                            conn.write_queue.mark_shutdown_sent();
                        } else {
                            abort_with_close = true;
                        }
                    },
                    WriteDrainResult::FatalError => {
                        abort_with_close = true;
                    },
                }
            }
        }

        if !abort_with_close && readiness.readable {
            let mut chunks_sent = 0usize;
            while chunks_sent < MAX_CHUNKS_PER_DISPATCH {
                let Some(conn) = self.conns.get_mut(&conn_id) else {
                    return Ok(PostAction::Remove);
                };
                if conn.local_read_eof {
                    break;
                }
                match (&*conn.stream).read(&mut self.read_scratch) {
                    Ok(0) => {
                        conn.local_read_eof = true;
                        if !send(Event::LoopbackClose {
                            conn_id,
                            write_eof: true,
                        }) {
                            abort_with_close = true;
                        }
                        break;
                    },
                    Ok(n) => {
                        had_activity = true;
                        chunks_sent += 1;
                        if !send(Event::LoopbackData {
                            conn_id,
                            data: self.read_scratch[..n].to_vec(),
                        }) {
                            abort_with_close = true;
                            break;
                        }
                    },
                    Err(err) if err.kind() == ErrorKind::Interrupted => continue,
                    Err(err) if err.kind() == ErrorKind::WouldBlock => break,
                    Err(_) => {
                        abort_with_close = true;
                        break;
                    },
                }
            }
        }

        if had_activity && let Some(fwd) = self.forwards.get_mut(&port) {
            fwd.lifecycle.on_conn_activity(now, self.timing);
        }

        if abort_with_close {
            if let Some(conn) = self.conns.remove(&conn_id) {
                if let Some(fwd) = self.forwards.get_mut(&conn.port) {
                    fwd.lifecycle.on_conn_closed(now, self.timing);
                }
                drop(conn);
                _ = send(Event::LoopbackClose {
                    conn_id,
                    write_eof: false,
                });
            }
            self.sync_timer();
            return Ok(PostAction::Remove);
        }

        let Some(conn) = self.conns.get(&conn_id) else {
            return Ok(PostAction::Remove);
        };
        if conn.local_read_eof && conn.write_queue.is_shutdown_sent() {
            if let Some(conn) = self.conns.remove(&conn_id) {
                if let Some(fwd) = self.forwards.get_mut(&conn.port) {
                    fwd.lifecycle.on_conn_closed(now, self.timing);
                }
                drop(conn);
            }
            self.sync_timer();
            return Ok(PostAction::Remove);
        }

        let new_bits = conn.desired_interest_bits();
        let prev_bits = conn.desired_interest.swap(new_bits, Ordering::AcqRel);
        if new_bits == 0 {
            Ok(PostAction::Disable)
        } else if new_bits != prev_bits {
            Ok(PostAction::Reregister)
        } else {
            Ok(PostAction::Continue)
        }
    }

    /// Handles an inbound [`Request::LoopbackData`] chunk from `wprsd`.
    pub fn handle_data(
        &mut self,
        conn_id: u64,
        data: Vec<u8>,
        now: Instant,
        send: &mut dyn FnMut(Event) -> bool,
    ) {
        let Some(conn) = self.conns.get_mut(&conn_id) else {
            debug!(
                conn_id,
                len = data.len(),
                "Dropping loopback data for unknown or closed client connection."
            );
            return;
        };
        if let Err(err) = conn.write_queue.push_chunk(data) {
            warn!(
                conn_id,
                ?err,
                "Aborting client loopback connection due to invalid or overflowing inbound data."
            );
            self.remove_conn_outside_callback(conn_id, now, true, send);
            self.sync_timer();
            return;
        }
        let port = conn.port;
        let mut stream_ref = &*conn.stream;
        let drain_res = conn
            .write_queue
            .drain(&mut stream_ref, MAX_WRITE_BYTES_PER_STEP);
        self.finish_outside_write_drain(conn_id, port, drain_res, now, send);
    }

    /// Handles an inbound [`Request::LoopbackClose`] from `wprsd`.
    pub fn handle_close(
        &mut self,
        conn_id: u64,
        write_eof: bool,
        now: Instant,
        send: &mut dyn FnMut(Event) -> bool,
    ) {
        if !write_eof {
            self.remove_conn_outside_callback(conn_id, now, false, send);
            self.sync_timer();
            return;
        }
        let Some(conn) = self.conns.get_mut(&conn_id) else {
            return;
        };
        conn.write_queue.mark_write_eof();
        let port = conn.port;
        let mut stream_ref = &*conn.stream;
        let drain_res = conn
            .write_queue
            .drain(&mut stream_ref, MAX_WRITE_BYTES_PER_STEP);
        self.finish_outside_write_drain(conn_id, port, drain_res, now, send);
    }

    fn finish_outside_write_drain(
        &mut self,
        conn_id: u64,
        port: u16,
        drain_res: WriteDrainResult,
        now: Instant,
        send: &mut dyn FnMut(Event) -> bool,
    ) {
        match drain_res {
            WriteDrainResult::FatalError => {
                self.remove_conn_outside_callback(conn_id, now, true, send);
                self.sync_timer();
                return;
            },
            WriteDrainResult::NeedsShutdownWrite { made_progress } => {
                if made_progress && let Some(fwd) = self.forwards.get_mut(&port) {
                    fwd.lifecycle.on_conn_activity(now, self.timing);
                }
                let shutdown_ok = self.conns.get_mut(&conn_id).is_some_and(|conn| {
                    let ok = shutdown_write_ignore_not_connected(&conn.stream).is_ok();
                    if ok {
                        conn.write_queue.mark_shutdown_sent();
                    }
                    ok
                });
                if !shutdown_ok {
                    self.remove_conn_outside_callback(conn_id, now, true, send);
                    self.sync_timer();
                    return;
                }
            },
            WriteDrainResult::Drained { made_progress }
            | WriteDrainResult::Pending { made_progress } => {
                if made_progress && let Some(fwd) = self.forwards.get_mut(&port) {
                    fwd.lifecycle.on_conn_activity(now, self.timing);
                }
            },
        }

        let Some(conn) = self.conns.get(&conn_id) else {
            return;
        };
        if conn.local_read_eof && conn.write_queue.is_shutdown_sent() {
            self.remove_conn_outside_callback(conn_id, now, false, send);
            self.sync_timer();
            return;
        }
        let new_bits = conn.desired_interest_bits();
        let prev_bits = conn.desired_interest.swap(new_bits, Ordering::AcqRel);
        if new_bits != prev_bits
            && let Err(err) = self.lh.update(&conn.token)
        {
            warn!(
                conn_id,
                "Failed to update client loopback socket event-loop interest: {err}"
            );
            self.remove_conn_outside_callback(conn_id, now, true, send);
            self.sync_timer();
        }
    }

    /// Immediately unregisters and drops all listeners, active connections,
    /// and the expiry timer (e.g. on disconnect or shutdown).
    pub fn clear_all(&mut self) {
        if let Some(timer) = self.timer.take() {
            self.lh.remove(timer.token);
        }
        for (_, fwd) in self.forwards.drain() {
            if let Some(tok) = fwd.ipv4_token {
                self.lh.remove(tok);
            }
            if let Some(tok) = fwd.ipv6_token {
                self.lh.remove(tok);
            }
        }
        for (_, conn) in self.conns.drain() {
            self.lh.remove(conn.token);
            drop(conn);
        }
    }
}

impl<D: LoopbackClientHost> Drop for ClientLoopbackForwarder<D> {
    fn drop(&mut self) {
        self.clear_all();
    }
}

enum ServerConnPhase {
    Connecting {
        deadline: Instant,
        fallback: Option<SocketAddr>,
    },
    Connected,
}

struct ServerConn {
    port: u16,
    stream: Arc<TcpStream>,
    token: RegistrationToken,
    source_gen: u64,
    desired_interest: Arc<AtomicU8>,
    write_queue: LoopbackWriteQueue,
    local_read_eof: bool,
    phase: ServerConnPhase,
}

impl ServerConn {
    fn desired_interest_bits(&self) -> u8 {
        match self.phase {
            ServerConnPhase::Connecting { .. } => INTEREST_WRITE,
            ServerConnPhase::Connected => {
                let mut bits = 0u8;
                if !self.local_read_eof {
                    bits |= INTEREST_READ;
                }
                if self.write_queue.has_pending_work() {
                    bits |= INTEREST_WRITE;
                }
                bits
            },
        }
    }
}

/// Server-side (`wprsd`) authorized-port tracker and non-blocking loopback
/// dialer/relay.
pub struct ServerLoopbackForwarder<D: LoopbackServerHost> {
    lh: LoopHandle<'static, D>,
    timing: LoopbackTimingConfig,
    dial_addrs: LoopbackDialAddrs,
    auth: ServerAuthTable,
    conns: HashMap<u64, ServerConn>,
    next_source_gen: u64,
    next_timer_gen: u64,
    timer: Option<ArmedTimer>,
    read_scratch: Vec<u8>,
}

impl<D: LoopbackServerHost> fmt::Debug for ServerLoopbackForwarder<D> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ServerLoopbackForwarder")
            .field("timing", &self.timing)
            .field("dial_addrs", &self.dial_addrs)
            .field("authorized_ports", &self.auth.len())
            .field("active_conns", &self.conns.len())
            .field("has_timer", &self.timer.is_some())
            .finish()
    }
}

impl<D: LoopbackServerHost> ServerLoopbackForwarder<D> {
    pub fn new(lh: LoopHandle<'static, D>) -> Self {
        Self::with_config(
            lh,
            LoopbackTimingConfig::default(),
            LoopbackDialAddrs::DEFAULT,
        )
    }

    pub fn with_config(
        lh: LoopHandle<'static, D>,
        timing: LoopbackTimingConfig,
        dial_addrs: LoopbackDialAddrs,
    ) -> Self {
        Self {
            lh,
            timing,
            dial_addrs,
            auth: ServerAuthTable::default(),
            conns: HashMap::new(),
            next_source_gen: 1,
            next_timer_gen: 0,
            timer: None,
            read_scratch: vec![0u8; MAX_LOOPBACK_CHUNK_BYTES],
        }
    }

    pub fn set_dial_addrs(&mut self, dial_addrs: LoopbackDialAddrs) {
        self.dial_addrs = dial_addrs;
    }

    pub fn is_port_authorized(&self, port: u16) -> bool {
        self.auth.is_authorized(port)
    }

    pub fn authorized_port_count(&self) -> usize {
        self.auth.len()
    }

    pub fn active_conn_count(&self) -> usize {
        self.conns.len()
    }

    pub fn has_active_timer(&self) -> bool {
        self.timer.is_some()
    }

    fn next_deadline(&self) -> Option<Instant> {
        let port_min = self.auth.next_deadline();
        let conn_min = self
            .conns
            .values()
            .filter_map(|conn| match conn.phase {
                ServerConnPhase::Connecting { deadline, .. } => Some(deadline),
                ServerConnPhase::Connected => None,
            })
            .min();
        match (port_min, conn_min) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        }
    }

    fn sync_timer(&mut self) {
        let desired = self.next_deadline();
        match (self.timer, desired) {
            (Some(old), None) => {
                self.lh.remove(old.token);
                self.timer = None;
            },
            (None, None) => {},
            (Some(armed), Some(target)) if target >= armed.deadline => {},
            (old_opt, Some(target)) => {
                if let Some(old) = old_opt {
                    self.lh.remove(old.token);
                    self.timer = None;
                }
                self.next_timer_gen += 1;
                let generation = self.next_timer_gen;
                match self
                    .lh
                    .insert_source(Timer::from_deadline(target), move |_, _, host| {
                        host.with_loopback_server(|fwd, send| fwd.on_timer(generation, send))
                    }) {
                    Ok(token) => {
                        self.timer = Some(ArmedTimer {
                            token,
                            deadline: target,
                            generation,
                        });
                    },
                    Err(err) => {
                        warn!("Failed to arm server loopback expiry timer: {err}");
                    },
                }
            },
        }
    }

    fn remove_conn_outside_callback(
        &mut self,
        conn_id: u64,
        now: Instant,
        send_abort_close: bool,
        send: &mut dyn FnMut(Request) -> bool,
    ) {
        if let Some(conn) = self.conns.remove(&conn_id) {
            self.lh.remove(conn.token);
            self.auth.on_conn_closed(conn.port, now, self.timing);
            drop(conn);
            if send_abort_close {
                _ = send(Request::LoopbackClose {
                    conn_id,
                    write_eof: false,
                });
            }
        }
    }

    fn reap_expired_inner(&mut self, now: Instant, send: &mut dyn FnMut(Request) -> bool) {
        let timed_out_conns: Vec<u64> = self
            .conns
            .iter()
            .filter_map(|(&id, conn)| match conn.phase {
                ServerConnPhase::Connecting { deadline, .. } if now >= deadline => Some(id),
                _ => None,
            })
            .collect();
        for conn_id in timed_out_conns {
            debug!(conn_id, "Non-blocking remote loopback connect timed out.");
            self.remove_conn_outside_callback(conn_id, now, true, send);
        }

        let expired_ports = self.auth.take_expired_ports(now);
        for port in expired_ports {
            debug!(port, "Expiring authorized remote loopback port.");
            let port_conns: Vec<u64> = self
                .conns
                .iter()
                .filter_map(|(&id, conn)| (conn.port == port).then_some(id))
                .collect();
            for conn_id in port_conns {
                if let Some(conn) = self.conns.remove(&conn_id) {
                    self.lh.remove(conn.token);
                    drop(conn);
                    _ = send(Request::LoopbackClose {
                        conn_id,
                        write_eof: false,
                    });
                }
            }
        }
    }

    fn on_timer(
        &mut self,
        generation: u64,
        send: &mut dyn FnMut(Request) -> bool,
    ) -> TimeoutAction {
        if self.timer.is_none_or(|t| t.generation != generation) {
            return TimeoutAction::Drop;
        }
        self.reap_expired_inner(Instant::now(), send);
        if let Some(next) = self.next_deadline() {
            if let Some(t) = self.timer.as_mut() {
                t.deadline = next;
            }
            TimeoutAction::ToInstant(next)
        } else {
            self.timer = None;
            TimeoutAction::Drop
        }
    }

    /// Authorizes `target.port` for an in-flight `OpenUrl` request; call
    /// [`Self::confirm_pending_port`] when `OpenUrlResult` succeeds or
    /// [`Self::revoke_pending_port_if_unused`] if it fails or expires.
    pub fn authorize_port_pending(
        &mut self,
        target: LoopbackTarget,
        now: Instant,
        send: &mut dyn FnMut(Request) -> bool,
    ) -> Result<()> {
        self.reap_expired_inner(now, send);
        let res = self.auth.authorize_pending(target, now, self.timing);
        self.sync_timer();
        res
    }

    /// Authorizes `target.port` directly without a pending `OpenUrl` handshake.
    pub fn authorize_port(
        &mut self,
        target: LoopbackTarget,
        now: Instant,
        send: &mut dyn FnMut(Request) -> bool,
    ) -> Result<()> {
        self.reap_expired_inner(now, send);
        let res = self.auth.authorize_confirmed(target, now, self.timing);
        self.sync_timer();
        res
    }

    pub fn confirm_pending_port(&mut self, port: u16) {
        self.auth.confirm_pending(port);
    }

    pub fn revoke_pending_port_if_unused(&mut self, port: u16) {
        if self.auth.revoke_pending_if_unused(port) {
            self.sync_timer();
        }
    }

    fn register_conn_socket(
        &mut self,
        conn_id: u64,
        stream: &Arc<TcpStream>,
        desired_interest: &Arc<AtomicU8>,
    ) -> io::Result<(RegistrationToken, u64)> {
        let source_gen = self.next_source_gen;
        self.next_source_gen = self
            .next_source_gen
            .checked_add(1)
            .expect("server loopback source_gen overflowed u64");
        let source = DynamicInterestSource::new(Arc::clone(stream), Arc::clone(desired_interest));
        let token = self
            .lh
            .insert_source(source, move |readiness, _, host| {
                host.with_loopback_server(|fwd, send| {
                    fwd.on_socket_ready(conn_id, source_gen, readiness, send)
                })
            })
            .map_err(|err| io::Error::other(err.error))?;
        Ok((token, source_gen))
    }

    fn try_dial_plan(
        &self,
        plan: DialPlan,
        now: Instant,
    ) -> io::Result<(TcpStream, ServerConnPhase)> {
        match start_nonblocking_connect(plan.first) {
            Ok(ConnectStart::Connected(stream)) => Ok((stream, ServerConnPhase::Connected)),
            Ok(ConnectStart::InProgress(stream)) => Ok((
                stream,
                ServerConnPhase::Connecting {
                    deadline: now + self.timing.connect_timeout,
                    fallback: plan.second,
                },
            )),
            Err(first_err) => {
                let Some(second_addr) = plan.second else {
                    return Err(first_err);
                };
                match start_nonblocking_connect(second_addr) {
                    Ok(ConnectStart::Connected(stream)) => Ok((stream, ServerConnPhase::Connected)),
                    Ok(ConnectStart::InProgress(stream)) => Ok((
                        stream,
                        ServerConnPhase::Connecting {
                            deadline: now + self.timing.connect_timeout,
                            fallback: None,
                        },
                    )),
                    Err(second_err) => Err(second_err),
                }
            },
        }
    }

    /// Handles an inbound [`Event::LoopbackOpen`] from `wprsc`.
    pub fn handle_open(
        &mut self,
        conn_id: u64,
        port: u16,
        prefer_ipv6: bool,
        now: Instant,
        send: &mut dyn FnMut(Request) -> bool,
    ) {
        self.reap_expired_inner(now, send);

        if port < MIN_LOOPBACK_FORWARD_PORT
            || self.conns.contains_key(&conn_id)
            || self.conns.len() >= MAX_TOTAL_LOOPBACK_CONNS
            || !self.auth.can_accept_conn(port, now)
        {
            debug!(
                conn_id,
                port,
                active_conns = self.conns.len(),
                authorized = self.auth.is_authorized(port),
                "Rejecting unauthorized or over-limit loopback open request."
            );
            _ = send(Request::LoopbackClose {
                conn_id,
                write_eof: false,
            });
            self.sync_timer();
            return;
        }

        let plan = self.dial_addrs.plan(port, prefer_ipv6);
        let (stream, phase) = match self.try_dial_plan(plan, now) {
            Ok(res) => res,
            Err(err) => {
                debug!(
                    conn_id,
                    port, "Remote loopback connect failed immediately: {err}"
                );
                _ = send(Request::LoopbackClose {
                    conn_id,
                    write_eof: false,
                });
                self.sync_timer();
                return;
            },
        };

        let initial_bits = match phase {
            ServerConnPhase::Connecting { .. } => INTEREST_WRITE,
            ServerConnPhase::Connected => INTEREST_READ,
        };
        let stream = Arc::new(stream);
        let desired_interest = Arc::new(AtomicU8::new(initial_bits));
        let Ok((token, source_gen)) =
            self.register_conn_socket(conn_id, &stream, &desired_interest)
        else {
            warn!(
                conn_id,
                port, "Failed to register remote loopback socket on event loop."
            );
            drop(stream);
            _ = send(Request::LoopbackClose {
                conn_id,
                write_eof: false,
            });
            self.sync_timer();
            return;
        };

        self.auth.on_conn_opened(port, now, self.timing);
        self.conns.insert(
            conn_id,
            ServerConn {
                port,
                stream,
                token,
                source_gen,
                desired_interest,
                write_queue: LoopbackWriteQueue::new(MAX_LOOPBACK_WRITE_BUF_BYTES),
                local_read_eof: false,
                phase,
            },
        );
        self.sync_timer();
    }

    fn on_socket_ready(
        &mut self,
        conn_id: u64,
        source_gen: u64,
        readiness: Readiness,
        send: &mut dyn FnMut(Request) -> bool,
    ) -> io::Result<PostAction> {
        let now = Instant::now();
        let Some((port, connecting_info)) = self
            .conns
            .get(&conn_id)
            .filter(|conn| conn.source_gen == source_gen)
            .map(|conn| {
                let connecting = match conn.phase {
                    ServerConnPhase::Connecting { deadline, fallback } => {
                        Some((deadline, fallback))
                    },
                    ServerConnPhase::Connected => None,
                };
                (conn.port, connecting)
            })
        else {
            return Ok(PostAction::Remove);
        };

        if let Some((deadline, fallback)) = connecting_info {
            let connect_err = self
                .conns
                .get(&conn_id)
                .map(|conn| conn.stream.take_error())
                .unwrap_or(Ok(None));
            match connect_err {
                Ok(None) => {
                    if let Some(conn) = self.conns.get_mut(&conn_id) {
                        conn.phase = ServerConnPhase::Connected;
                    }
                    // Fall through to drain queued writes and read any early bytes.
                },
                Ok(Some(err)) | Err(err) => {
                    debug!(
                        conn_id,
                        port, "Remote loopback non-blocking connect failed: {err}"
                    );
                    if let Some(next_addr) = fallback
                        && self.try_switch_to_fallback(conn_id, next_addr, deadline, now)
                    {
                        self.sync_timer();
                        return Ok(PostAction::Remove);
                    }
                    if let Some(conn) = self.conns.remove(&conn_id) {
                        self.auth.on_conn_closed(conn.port, now, self.timing);
                        drop(conn);
                        _ = send(Request::LoopbackClose {
                            conn_id,
                            write_eof: false,
                        });
                    }
                    self.sync_timer();
                    return Ok(PostAction::Remove);
                },
            }
        }

        let mut had_activity = false;
        let mut abort_with_close = false;

        // `calloop` maps `POLLERR`/`POLLHUP` onto `readable`/`writable` and
        // never sets `readiness.error`, so rely on `SO_ERROR` and I/O EOF.
        if readiness.writable || connecting_info.is_some() {
            let Some(conn) = self.conns.get_mut(&conn_id) else {
                return Ok(PostAction::Remove);
            };
            if conn.write_queue.has_pending_work() {
                let mut stream_ref = &*conn.stream;
                match conn
                    .write_queue
                    .drain(&mut stream_ref, MAX_WRITE_BYTES_PER_STEP)
                {
                    WriteDrainResult::Drained { made_progress }
                    | WriteDrainResult::Pending { made_progress } => {
                        had_activity |= made_progress;
                    },
                    WriteDrainResult::NeedsShutdownWrite { made_progress } => {
                        had_activity |= made_progress;
                        if shutdown_write_ignore_not_connected(&conn.stream).is_ok() {
                            conn.write_queue.mark_shutdown_sent();
                        } else {
                            abort_with_close = true;
                        }
                    },
                    WriteDrainResult::FatalError => {
                        abort_with_close = true;
                    },
                }
            }
        }

        if !abort_with_close && (readiness.readable || connecting_info.is_some()) {
            let mut chunks_sent = 0usize;
            while chunks_sent < MAX_CHUNKS_PER_DISPATCH {
                let Some(conn) = self.conns.get_mut(&conn_id) else {
                    return Ok(PostAction::Remove);
                };
                if conn.local_read_eof {
                    break;
                }
                match (&*conn.stream).read(&mut self.read_scratch) {
                    Ok(0) => {
                        conn.local_read_eof = true;
                        if !send(Request::LoopbackClose {
                            conn_id,
                            write_eof: true,
                        }) {
                            abort_with_close = true;
                        }
                        break;
                    },
                    Ok(n) => {
                        had_activity = true;
                        chunks_sent += 1;
                        if !send(Request::LoopbackData {
                            conn_id,
                            data: self.read_scratch[..n].to_vec(),
                        }) {
                            abort_with_close = true;
                            break;
                        }
                    },
                    Err(err) if err.kind() == ErrorKind::Interrupted => continue,
                    Err(err) if err.kind() == ErrorKind::WouldBlock => break,
                    Err(_) => {
                        abort_with_close = true;
                        break;
                    },
                }
            }
        }

        if had_activity {
            self.auth.on_conn_activity(port, now, self.timing);
        }

        if abort_with_close {
            if let Some(conn) = self.conns.remove(&conn_id) {
                self.auth.on_conn_closed(conn.port, now, self.timing);
                drop(conn);
                _ = send(Request::LoopbackClose {
                    conn_id,
                    write_eof: false,
                });
            }
            self.sync_timer();
            return Ok(PostAction::Remove);
        }

        let Some(conn) = self.conns.get(&conn_id) else {
            return Ok(PostAction::Remove);
        };
        if conn.local_read_eof && conn.write_queue.is_shutdown_sent() {
            if let Some(conn) = self.conns.remove(&conn_id) {
                self.auth.on_conn_closed(conn.port, now, self.timing);
                drop(conn);
            }
            self.sync_timer();
            return Ok(PostAction::Remove);
        }

        let new_bits = conn.desired_interest_bits();
        let prev_bits = conn.desired_interest.swap(new_bits, Ordering::AcqRel);
        if connecting_info.is_some() {
            self.sync_timer();
        }
        if new_bits == 0 {
            Ok(PostAction::Disable)
        } else if new_bits != prev_bits {
            Ok(PostAction::Reregister)
        } else {
            Ok(PostAction::Continue)
        }
    }

    fn try_switch_to_fallback(
        &mut self,
        conn_id: u64,
        fallback_addr: SocketAddr,
        deadline: Instant,
        now: Instant,
    ) -> bool {
        let (new_stream, new_phase) = match start_nonblocking_connect(fallback_addr) {
            Ok(ConnectStart::Connected(stream)) => (Arc::new(stream), ServerConnPhase::Connected),
            Ok(ConnectStart::InProgress(stream)) => (
                Arc::new(stream),
                ServerConnPhase::Connecting {
                    deadline,
                    fallback: None,
                },
            ),
            Err(err) => {
                debug!(
                    conn_id,
                    addr = %fallback_addr,
                    "Remote loopback fallback connect failed immediately: {err}"
                );
                return false;
            },
        };

        let Some(conn) = self.conns.get_mut(&conn_id) else {
            return false;
        };
        conn.stream = Arc::clone(&new_stream);
        conn.phase = new_phase;

        if matches!(conn.phase, ServerConnPhase::Connected) && conn.write_queue.has_pending_work() {
            let mut stream_ref = &*conn.stream;
            match conn
                .write_queue
                .drain(&mut stream_ref, MAX_WRITE_BYTES_PER_STEP)
            {
                WriteDrainResult::Drained { made_progress }
                | WriteDrainResult::Pending { made_progress } => {
                    if made_progress {
                        self.auth.on_conn_activity(conn.port, now, self.timing);
                    }
                },
                WriteDrainResult::NeedsShutdownWrite { made_progress } => {
                    if made_progress {
                        self.auth.on_conn_activity(conn.port, now, self.timing);
                    }
                    if shutdown_write_ignore_not_connected(&conn.stream).is_ok() {
                        conn.write_queue.mark_shutdown_sent();
                    } else {
                        return false;
                    }
                },
                WriteDrainResult::FatalError => return false,
            }
        }

        let initial_bits = conn.desired_interest_bits();
        let desired_interest = Arc::new(AtomicU8::new(initial_bits));
        let Ok((new_token, new_source_gen)) =
            self.register_conn_socket(conn_id, &new_stream, &desired_interest)
        else {
            warn!(
                conn_id,
                "Failed to register remote loopback fallback socket on event loop."
            );
            return false;
        };
        if let Some(conn) = self.conns.get_mut(&conn_id) {
            conn.token = new_token;
            conn.source_gen = new_source_gen;
            conn.desired_interest = desired_interest;
        }
        true
    }

    /// Handles an inbound [`Event::LoopbackData`] chunk from `wprsc`.
    pub fn handle_data(
        &mut self,
        conn_id: u64,
        data: Vec<u8>,
        now: Instant,
        send: &mut dyn FnMut(Request) -> bool,
    ) {
        let Some(conn) = self.conns.get_mut(&conn_id) else {
            debug!(
                conn_id,
                len = data.len(),
                "Dropping loopback data for unknown or closed server connection."
            );
            return;
        };
        if let Err(err) = conn.write_queue.push_chunk(data) {
            warn!(
                conn_id,
                ?err,
                "Aborting server loopback connection due to invalid or overflowing inbound data."
            );
            self.remove_conn_outside_callback(conn_id, now, true, send);
            self.sync_timer();
            return;
        }
        if matches!(conn.phase, ServerConnPhase::Connecting { .. }) {
            return;
        }
        let port = conn.port;
        let mut stream_ref = &*conn.stream;
        let drain_res = conn
            .write_queue
            .drain(&mut stream_ref, MAX_WRITE_BYTES_PER_STEP);
        self.finish_outside_write_drain(conn_id, port, drain_res, now, send);
    }

    /// Handles an inbound [`Event::LoopbackClose`] from `wprsc`.
    pub fn handle_close(
        &mut self,
        conn_id: u64,
        write_eof: bool,
        now: Instant,
        send: &mut dyn FnMut(Request) -> bool,
    ) {
        if !write_eof {
            self.remove_conn_outside_callback(conn_id, now, false, send);
            self.sync_timer();
            return;
        }
        let Some(conn) = self.conns.get_mut(&conn_id) else {
            return;
        };
        conn.write_queue.mark_write_eof();
        if matches!(conn.phase, ServerConnPhase::Connecting { .. }) {
            return;
        }
        let port = conn.port;
        let mut stream_ref = &*conn.stream;
        let drain_res = conn
            .write_queue
            .drain(&mut stream_ref, MAX_WRITE_BYTES_PER_STEP);
        self.finish_outside_write_drain(conn_id, port, drain_res, now, send);
    }

    fn finish_outside_write_drain(
        &mut self,
        conn_id: u64,
        port: u16,
        drain_res: WriteDrainResult,
        now: Instant,
        send: &mut dyn FnMut(Request) -> bool,
    ) {
        match drain_res {
            WriteDrainResult::FatalError => {
                self.remove_conn_outside_callback(conn_id, now, true, send);
                self.sync_timer();
                return;
            },
            WriteDrainResult::NeedsShutdownWrite { made_progress } => {
                if made_progress {
                    self.auth.on_conn_activity(port, now, self.timing);
                }
                let shutdown_ok = self.conns.get_mut(&conn_id).is_some_and(|conn| {
                    let ok = shutdown_write_ignore_not_connected(&conn.stream).is_ok();
                    if ok {
                        conn.write_queue.mark_shutdown_sent();
                    }
                    ok
                });
                if !shutdown_ok {
                    self.remove_conn_outside_callback(conn_id, now, true, send);
                    self.sync_timer();
                    return;
                }
            },
            WriteDrainResult::Drained { made_progress }
            | WriteDrainResult::Pending { made_progress } => {
                if made_progress {
                    self.auth.on_conn_activity(port, now, self.timing);
                }
            },
        }

        let Some(conn) = self.conns.get(&conn_id) else {
            return;
        };
        if conn.local_read_eof && conn.write_queue.is_shutdown_sent() {
            self.remove_conn_outside_callback(conn_id, now, false, send);
            self.sync_timer();
            return;
        }
        let new_bits = conn.desired_interest_bits();
        let prev_bits = conn.desired_interest.swap(new_bits, Ordering::AcqRel);
        if new_bits != prev_bits
            && let Err(err) = self.lh.update(&conn.token)
        {
            warn!(
                conn_id,
                "Failed to update server loopback socket event-loop interest: {err}"
            );
            self.remove_conn_outside_callback(conn_id, now, true, send);
            self.sync_timer();
        }
    }

    /// Immediately revokes all authorized ports, tears down all active
    /// connections, and disarms the expiry timer (e.g. on disconnect or drop).
    pub fn clear_all(&mut self) {
        if let Some(timer) = self.timer.take() {
            self.lh.remove(timer.token);
        }
        self.auth.clear();
        for (_, conn) in self.conns.drain() {
            self.lh.remove(conn.token);
            drop(conn);
        }
    }
}

impl<D: LoopbackServerHost> Drop for ServerLoopbackForwarder<D> {
    fn drop(&mut self) {
        self.clear_all();
    }
}

#[cfg(test)]
#[path = "loopback_forward_tests.rs"]
mod tests;

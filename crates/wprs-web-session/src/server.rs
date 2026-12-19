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

//! Control Unix socket server loop with `SO_PEERCRED` enforcement, bounded
//! connection concurrency, suspend-aware `BootTime` clocks, `Condvar`-backed
//! client draining, background worker/TTL reaping, and clean shutdown.

use std::io;
use std::os::fd::AsFd;
use std::os::fd::BorrowedFd;
use std::os::fd::OwnedFd;
use std::os::unix::net::UnixListener;
use std::os::unix::net::UnixStream;
use std::sync::Arc;
use std::sync::Condvar;
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;
use std::thread;
use std::time::Duration;

use anyhow::Context;
use anyhow::Result;
use nix::errno::Errno;
use nix::poll::PollFd;
use nix::poll::PollFlags;
use nix::poll::PollTimeout;
use nix::poll::poll;
use tracing::debug;
use tracing::info;
use tracing::warn;

use crate::fd_passing::PeerPolicy;
use crate::fd_passing::peer_credentials;
use crate::passwd::UserLookup;
use crate::protocol::ControlRequest;
use crate::protocol::ControlResponse;
use crate::protocol::recv_request;
use crate::protocol::send_response;
use crate::session_manager::OpenSessionOutcome;
use crate::session_manager::SessionIdGenerator;
use crate::session_manager::SessionLauncher;
use crate::session_manager::SessionManager;
use crate::time::BootTime;
use crate::zeroize::ZeroizingBytes;

const MAX_CONCURRENT_CONTROL_CLIENTS: usize = 64;
const CONTROL_IO_TIMEOUT: Duration = Duration::from_secs(15);
const POLL_SLICE_MS: u16 = 100;
const CLIENT_DRAIN_TIMEOUT: Duration = Duration::from_secs(2);

/// Default periodic interval for reaping exited workers and expired sessions.
pub const DEFAULT_REAP_INTERVAL: Duration = Duration::from_millis(200);

fn elapsed_now_ms(start: BootTime) -> u64 {
    1_000u64.saturating_add(u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX))
}

struct ActiveClients {
    count: Mutex<usize>,
    idle: Condvar,
}

impl ActiveClients {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            count: Mutex::new(0),
            idle: Condvar::new(),
        })
    }

    fn try_acquire(self: &Arc<Self>, max: usize) -> Option<ActiveClientGuard> {
        let mut count = self.count.lock().expect("Active clients mutex poisoned.");
        if *count >= max {
            return None;
        }
        *count += 1;
        Some(ActiveClientGuard {
            tracker: Arc::clone(self),
        })
    }

    fn wait_until_empty(&self, timeout: Duration) {
        let deadline = BootTime::now() + timeout;
        let mut count = self.count.lock().expect("Active clients mutex poisoned.");
        while *count > 0 {
            let now = BootTime::now();
            if now >= deadline {
                break;
            }
            let remaining = deadline.saturating_duration_since(now);
            let (guard, _) = self
                .idle
                .wait_timeout(count, remaining)
                .expect("Active clients condvar wait failed.");
            count = guard;
        }
    }
}

struct ActiveClientGuard {
    tracker: Arc<ActiveClients>,
}

impl Drop for ActiveClientGuard {
    fn drop(&mut self) {
        let mut count = self
            .tracker
            .count
            .lock()
            .expect("Active clients mutex poisoned.");
        *count = count.saturating_sub(1);
        if *count == 0 {
            self.tracker.idle.notify_all();
        }
    }
}

fn poll_fd_readable(fd: BorrowedFd<'_>, timeout_ms: u16) -> io::Result<bool> {
    let mut pfd = [PollFd::new(fd, PollFlags::POLLIN)];
    match poll(&mut pfd, PollTimeout::from(timeout_ms)) {
        Ok(0) => Ok(false),
        Ok(_) => Ok(pfd[0].revents().is_some_and(|revents| {
            revents.intersects(PollFlags::POLLIN | PollFlags::POLLERR | PollFlags::POLLHUP)
        })),
        Err(Errno::EINTR) => Ok(false),
        Err(err) => Err(io::Error::from_raw_os_error(err as i32)),
    }
}

fn wait_for_client_request(
    stream: &UnixStream,
    client_stop: &AtomicBool,
    idle_timeout: Duration,
) -> io::Result<bool> {
    let deadline = BootTime::now() + idle_timeout;
    loop {
        if client_stop.load(Ordering::Acquire) {
            return Ok(false);
        }
        let now = BootTime::now();
        if now >= deadline {
            return Ok(false);
        }
        let remaining_ms =
            u16::try_from(deadline.saturating_duration_since(now).as_millis()).unwrap_or(u16::MAX);
        let slice = remaining_ms.clamp(1, POLL_SLICE_MS);
        if poll_fd_readable(stream.as_fd(), slice)? {
            return Ok(true);
        }
    }
}

fn handle_control_connection<L, U, G>(
    stream: UnixStream,
    peer_policy: PeerPolicy,
    manager: Arc<SessionManager<L, U, G>>,
    start_time: BootTime,
    client_stop: Arc<AtomicBool>,
) where
    L: SessionLauncher<Channel = OwnedFd> + 'static,
    U: UserLookup + 'static,
    G: SessionIdGenerator + 'static,
{
    let creds = match peer_credentials(stream.as_fd()) {
        Ok(c) => c,
        Err(err) => {
            warn!(error = %err, "Failed reading SO_PEERCRED on control connection; closing.");
            return;
        },
    };
    if let Err(err) = peer_policy.check(creds) {
        warn!(error = %err, "Unauthorized control socket peer rejected.");
        return;
    }

    if let Err(err) = stream.set_read_timeout(Some(CONTROL_IO_TIMEOUT)) {
        warn!(error = %err, "Failed setting read timeout on control connection.");
        return;
    }
    if let Err(err) = stream.set_write_timeout(Some(CONTROL_IO_TIMEOUT)) {
        warn!(error = %err, "Failed setting write timeout on control connection.");
        return;
    }

    loop {
        match wait_for_client_request(&stream, &client_stop, CONTROL_IO_TIMEOUT) {
            Ok(true) => {},
            Ok(false) => return,
            Err(err) => {
                debug!(error = %err, "Control connection poll error; closing.");
                return;
            },
        }

        let req = match recv_request(stream.as_fd()) {
            Ok(Some(req)) => req,
            Ok(None) => return,
            Err(err) => {
                debug!(error = %err, "Control connection closed with read error.");
                return;
            },
        };

        match req {
            ControlRequest::Ping {} => {
                if let Err(err) = send_response(stream.as_fd(), &ControlResponse::Pong {}, None) {
                    debug!(error = %err, "Failed sending Pong response.");
                    return;
                }
            },
            ControlRequest::CloseSession { session_id } => {
                manager.close_session(&session_id);
                if let Err(err) = send_response(stream.as_fd(), &ControlResponse::Ok {}, None) {
                    debug!(error = %err, "Failed sending CloseSession Ok response.");
                    return;
                }
            },
            ControlRequest::OpenSession {
                username,
                password,
                client_ip,
            } => {
                let secret = ZeroizingBytes::from_string(password);
                let now_ms = elapsed_now_ms(start_time);
                match manager.open_session(username, secret, client_ip, now_ms) {
                    OpenSessionOutcome::Opened {
                        session_id,
                        username,
                        uid,
                        ttl_secs,
                        channel,
                    } => {
                        let resp = ControlResponse::SessionOpened {
                            session_id: session_id.clone(),
                            username,
                            uid,
                            ttl_secs,
                        };
                        if let Err(err) =
                            send_response(stream.as_fd(), &resp, Some(channel.as_fd()))
                        {
                            warn!(
                                session_id = %session_id,
                                error = %err,
                                "Front-end disconnected before receiving SessionOpened fd; rolling back session."
                            );
                            drop(channel);
                            manager.close_session(&session_id);
                            return;
                        }
                        // Close our copy of `frontend_fd` immediately after
                        // handing it to the front-end via `SCM_RIGHTS` so the
                        // worker observes EOF as soon as the front-end drops
                        // its descriptor.
                        drop(channel);
                    },
                    OpenSessionOutcome::AuthFailed(reason) => {
                        let resp = ControlResponse::AuthFailed { reason };
                        if let Err(err) = send_response(stream.as_fd(), &resp, None) {
                            debug!(error = %err, "Failed sending AuthFailed response.");
                            return;
                        }
                    },
                    OpenSessionOutcome::RateLimited { retry_after_secs } => {
                        let resp = ControlResponse::RateLimited { retry_after_secs };
                        if let Err(err) = send_response(stream.as_fd(), &resp, None) {
                            debug!(error = %err, "Failed sending RateLimited response.");
                            return;
                        }
                    },
                    OpenSessionOutcome::Error(message) => {
                        let resp = ControlResponse::Error { message };
                        if let Err(err) = send_response(stream.as_fd(), &resp, None) {
                            debug!(error = %err, "Failed sending Error response.");
                            return;
                        }
                    },
                }
            },
        }
    }
}

/// Serves the control Unix socket until `shutdown` becomes `true`, invoking
/// `on_stopping` immediately at shutdown onset (before draining clients or
/// tearing down sessions so systemd sees `STOPPING=1` on time).
pub fn serve_control_listener_with_notify<L, U, G>(
    listener: UnixListener,
    peer_policy: PeerPolicy,
    manager: Arc<SessionManager<L, U, G>>,
    shutdown: &AtomicBool,
    reap_interval: Duration,
    on_stopping: impl FnOnce(),
) -> Result<()>
where
    L: SessionLauncher<Channel = OwnedFd> + 'static,
    U: UserLookup + 'static,
    G: SessionIdGenerator + 'static,
{
    listener
        .set_nonblocking(true)
        .context("Failed to set control Unix listener nonblocking.")?;

    let start_time = BootTime::now();
    let active_clients = ActiveClients::new();
    let client_stop = Arc::new(AtomicBool::new(false));
    let reaper_stop = Arc::new((Mutex::new(false), Condvar::new()));

    let reaper_manager = Arc::clone(&manager);
    let reaper_stop_bg = Arc::clone(&reaper_stop);
    let reaper_thread = thread::Builder::new()
        .name("session-reaper".to_string())
        .spawn(move || {
            let (lock, cvar) = &*reaper_stop_bg;
            let mut stopped = lock.lock().expect("Reaper condvar mutex poisoned.");
            while !*stopped {
                let (guard, _) = cvar
                    .wait_timeout(stopped, reap_interval)
                    .expect("Reaper condvar wait failed.");
                stopped = guard;
                if *stopped {
                    break;
                }
                drop(stopped);
                let now_ms = elapsed_now_ms(start_time);
                let reaped = reaper_manager.reap_expired_and_exited(now_ms);
                if reaped > 0 {
                    debug!(reaped, "Reaped exited or expired web sessions.");
                }
                stopped = lock.lock().expect("Reaper condvar mutex poisoned.");
            }
        })
        .context("Failed to spawn session reaper thread.")?;

    while !shutdown.load(Ordering::Acquire) {
        match poll_fd_readable(listener.as_fd(), POLL_SLICE_MS) {
            Ok(false) => continue,
            Ok(true) => {},
            Err(err) => {
                warn!(error = %err, "Error polling control Unix listener.");
                thread::sleep(Duration::from_millis(50));
                continue;
            },
        }

        loop {
            match listener.accept() {
                Ok((stream, _)) => {
                    if let Err(err) = stream.set_nonblocking(false) {
                        warn!(error = %err, "Failed setting accepted control stream blocking.");
                        continue;
                    }
                    let Some(guard) = active_clients.try_acquire(MAX_CONCURRENT_CONTROL_CLIENTS)
                    else {
                        warn!(
                            max = MAX_CONCURRENT_CONTROL_CLIENTS,
                            "Rejecting control connection: concurrent client limit reached."
                        );
                        continue;
                    };
                    let mgr = Arc::clone(&manager);
                    let stop_flag = Arc::clone(&client_stop);
                    if let Err(err) = thread::Builder::new()
                        .name("session-ctrl".to_string())
                        .spawn(move || {
                            let _guard = guard;
                            handle_control_connection(
                                stream,
                                peer_policy,
                                mgr,
                                start_time,
                                stop_flag,
                            );
                        })
                    {
                        warn!(error = %err, "Failed spawning control connection thread.");
                    }
                },
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => break,
                Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                Err(err) => {
                    warn!(error = %err, "Control listener accept error.");
                    break;
                },
            }
        }
    }

    // Signal systemd `STOPPING=1` immediately and close the session-open gate
    // BEFORE draining in-flight control clients and tearing down sessions (`P7`).
    on_stopping();
    manager.begin_shutdown();
    client_stop.store(true, Ordering::Release);

    // Stop the reaper thread cleanly before final teardown.
    {
        let (lock, cvar) = &*reaper_stop;
        let mut stopped = lock.lock().expect("Reaper condvar mutex poisoned.");
        *stopped = true;
        cvar.notify_all();
    }
    let _ = reaper_thread.join();

    // Wait on condvar for active control threads to drain without spin-sleeping.
    active_clients.wait_until_empty(CLIENT_DRAIN_TIMEOUT);

    let closed = manager.shutdown_all();
    if closed > 0 {
        info!(closed, "Closed active web sessions during helper shutdown.");
    }
    Ok(())
}

/// Serves the control Unix socket until `shutdown` becomes `true`, running a
/// dedicated reaper thread and tearing down all sessions on exit.
pub fn serve_control_listener<L, U, G>(
    listener: UnixListener,
    peer_policy: PeerPolicy,
    manager: Arc<SessionManager<L, U, G>>,
    shutdown: &AtomicBool,
    reap_interval: Duration,
) -> Result<()>
where
    L: SessionLauncher<Channel = OwnedFd> + 'static,
    U: UserLookup + 'static,
    G: SessionIdGenerator + 'static,
{
    serve_control_listener_with_notify(
        listener,
        peer_policy,
        manager,
        shutdown,
        reap_interval,
        || {},
    )
}

#[cfg(test)]
#[path = "server_tests.rs"]
mod tests;

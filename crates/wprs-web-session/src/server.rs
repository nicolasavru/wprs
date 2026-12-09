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
//! connection concurrency, background worker/TTL reaping, and clean shutdown.

use std::io;
use std::os::fd::AsFd;
use std::os::fd::AsRawFd;
use std::os::fd::OwnedFd;
use std::os::unix::net::UnixListener;
use std::os::unix::net::UnixStream;
use std::sync::Arc;
use std::sync::Condvar;
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use std::thread;
use std::time::Duration;
use std::time::Instant;

use anyhow::Context;
use anyhow::Result;
use tracing::debug;
use tracing::info;
use tracing::warn;

use crate::fd_passing::PeerPolicy;
use crate::fd_passing::peer_credentials;
use crate::pam::PamSessionBackend;
use crate::passwd::UserLookup;
use crate::protocol::ControlRequest;
use crate::protocol::ControlResponse;
use crate::protocol::recv_request;
use crate::protocol::send_response;
use crate::session_manager::OpenSessionOutcome;
use crate::session_manager::SessionIdGenerator;
use crate::session_manager::SessionManager;
use crate::worker::WorkerSpawner;
use crate::zeroize::ZeroizingBytes;

const MAX_CONCURRENT_CONTROL_CLIENTS: usize = 64;
const CONTROL_IO_TIMEOUT: Duration = Duration::from_secs(15);
const ACCEPT_POLL_TIMEOUT_MS: libc::c_int = 100;

/// Default periodic interval for reaping exited workers and expired sessions.
pub const DEFAULT_REAP_INTERVAL: Duration = Duration::from_millis(200);

fn elapsed_now_ms(start: Instant) -> u64 {
    1_000u64.saturating_add(u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX))
}

struct ActiveClientGuard {
    counter: Arc<AtomicUsize>,
}

impl Drop for ActiveClientGuard {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::AcqRel);
    }
}

fn handle_control_connection<P, S, U, G>(
    stream: UnixStream,
    peer_policy: PeerPolicy,
    manager: Arc<SessionManager<P, S, U, G>>,
    start_instant: Instant,
) where
    P: PamSessionBackend + 'static,
    S: WorkerSpawner<Channel = OwnedFd> + 'static,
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
                let now_ms = elapsed_now_ms(start_instant);
                match manager.open_session(username, secret, client_ip, now_ms) {
                    OpenSessionOutcome::Opened {
                        session_id,
                        username,
                        uid,
                        channel,
                    } => {
                        let resp = ControlResponse::SessionOpened {
                            session_id: session_id.clone(),
                            username,
                            uid,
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

fn poll_listener_readable(listener: &UnixListener, timeout_ms: libc::c_int) -> io::Result<bool> {
    let mut pfd = libc::pollfd {
        fd: listener.as_raw_fd(),
        events: libc::POLLIN,
        revents: 0,
    };
    // SAFETY:
    // Operation: `libc::poll(&mut pfd, 1, timeout_ms)`.
    // Contract: `pfd` points to 1 initialized `pollfd` valid for the call.
    // Evidence: `pfd` is a live stack local with `nfds = 1`.
    let rc = unsafe { libc::poll(&raw mut pfd, 1, timeout_ms) };
    if rc < 0 {
        let err = io::Error::last_os_error();
        if err.kind() == io::ErrorKind::Interrupted {
            return Ok(false);
        }
        return Err(err);
    }
    Ok(rc > 0 && (pfd.revents & (libc::POLLIN | libc::POLLERR | libc::POLLHUP)) != 0)
}

/// Serves the control Unix socket until `shutdown` becomes `true`, running a
/// dedicated reaper thread and tearing down all sessions on exit.
pub fn serve_control_listener<P, S, U, G>(
    listener: UnixListener,
    peer_policy: PeerPolicy,
    manager: Arc<SessionManager<P, S, U, G>>,
    shutdown: &AtomicBool,
    reap_interval: Duration,
) -> Result<()>
where
    P: PamSessionBackend + 'static,
    S: WorkerSpawner<Channel = OwnedFd> + 'static,
    U: UserLookup + 'static,
    G: SessionIdGenerator + 'static,
{
    listener
        .set_nonblocking(true)
        .context("Failed to set control Unix listener nonblocking.")?;

    let start_instant = Instant::now();
    let active_clients = Arc::new(AtomicUsize::new(0));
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
                let now_ms = elapsed_now_ms(start_instant);
                let reaped = reaper_manager.reap_expired_and_exited(now_ms);
                if reaped > 0 {
                    debug!(reaped, "Reaped exited or expired web sessions.");
                }
                stopped = lock.lock().expect("Reaper condvar mutex poisoned.");
            }
        })
        .context("Failed to spawn session reaper thread.")?;

    while !shutdown.load(Ordering::Acquire) {
        match poll_listener_readable(&listener, ACCEPT_POLL_TIMEOUT_MS) {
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
                    let prev = active_clients.fetch_add(1, Ordering::AcqRel);
                    if prev >= MAX_CONCURRENT_CONTROL_CLIENTS {
                        active_clients.fetch_sub(1, Ordering::AcqRel);
                        warn!(
                            max = MAX_CONCURRENT_CONTROL_CLIENTS,
                            "Rejecting control connection: concurrent client limit reached."
                        );
                        continue;
                    }
                    let guard = ActiveClientGuard {
                        counter: Arc::clone(&active_clients),
                    };
                    let mgr = Arc::clone(&manager);
                    if let Err(err) = thread::Builder::new()
                        .name("session-ctrl".to_string())
                        .spawn(move || {
                            let _guard = guard;
                            handle_control_connection(stream, peer_policy, mgr, start_instant);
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

    // Stop the reaper thread cleanly before final teardown.
    {
        let (lock, cvar) = &*reaper_stop;
        let mut stopped = lock.lock().expect("Reaper condvar mutex poisoned.");
        *stopped = true;
        cvar.notify_all();
    }
    let _ = reaper_thread.join();

    // Give brief grace for in-flight control threads to finish before draining
    // all remaining sessions.
    let drain_deadline = Instant::now() + Duration::from_secs(2);
    while active_clients.load(Ordering::Acquire) > 0 && Instant::now() < drain_deadline {
        thread::sleep(Duration::from_millis(10));
    }

    let closed = manager.shutdown_all();
    if closed > 0 {
        info!(closed, "Closed active web sessions during helper shutdown.");
    }
    Ok(())
}

#[cfg(test)]
#[path = "server_tests.rs"]
mod tests;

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

//! Session table, concurrency limits, defense-in-depth rate limiting,
//! per-session PAM/worker lifecycle coordination, uniform auth-failure floor,
//! and parallel teardown reaping.

use std::collections::HashMap;
use std::fmt;
use std::net::IpAddr;
use std::path::Path;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::Mutex;
use std::thread;
use std::time::Duration;

use anyhow::Result;
use anyhow::anyhow;
use rand::TryRng;
use rand::rngs::SysRng;
use tracing::debug;
use tracing::info;
use tracing::warn;

use crate::pam::ActivePamSession;
use crate::pam::PamOpenError;
use crate::pam::PamSessionBackend;
use crate::passwd::UserAccount;
use crate::passwd::UserLookup;
use crate::passwd::build_worker_env;
use crate::passwd::validate_account_policy;
use crate::passwd::validate_username;
use crate::rate_limit::LoginRateLimiter;
use crate::time::BootTime;
use crate::worker::WorkerHandle;
use crate::worker::WorkerSpawner;
use crate::zeroize::ZeroizingBytes;

/// Default maximum number of concurrent in-flight PAM authentications (`S2`).
pub const DEFAULT_MAX_CONCURRENT_AUTHS: usize = 8;

/// Default randomized `(min_ms, max_ms)` floor applied uniformly to all
/// authentication failures to close username-enumeration timing oracles (`S12`).
pub const DEFAULT_PAM_FAILURE_DELAY_MS: (u64, u64) = (1_500, 2_500);

/// Generates opaque session identifiers for newly opened sessions.
pub trait SessionIdGenerator: Send + Sync + fmt::Debug {
    fn generate(&self) -> Result<String>;
}

/// Production 256-bit OS-CSPRNG hex session ID generator.
#[derive(Debug, Default)]
pub struct OsSessionIdGenerator;

fn encode_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[usize::from(b >> 4)] as char);
        out.push(HEX[usize::from(b & 0x0f)] as char);
    }
    out
}

impl SessionIdGenerator for OsSessionIdGenerator {
    fn generate(&self) -> Result<String> {
        let mut raw = [0u8; 32];
        SysRng
            .try_fill_bytes(&mut raw)
            .map_err(|err| anyhow!("Failed to read OS CSPRNG for session ID: {err}."))?;
        Ok(encode_hex(&raw))
    }
}

/// Error returned when [`SessionLauncher::launch_session`] fails.
#[derive(Debug)]
pub enum SessionLaunchError {
    AuthDenied(String),
    SystemError(anyhow::Error),
}

/// Lifecycle handle for one active session managed by [`SessionManager`].
pub trait ManagedSessionHandle: Send + fmt::Debug {
    /// Non-blocking check whether the session process has exited.
    fn try_wait(&mut self) -> Result<bool>;

    /// Initiates graceful termination without blocking so multiple sessions
    /// can be torn down in parallel against a single deadline.
    fn request_terminate(&mut self);

    /// Escalates immediately to `SIGKILL` and reaps the session process.
    fn force_kill_and_reap(&mut self);

    /// Completes any remaining cleanup (such as closing an in-process PAM
    /// session) after the session process has exited.
    fn finish_exited(&mut self);
}

/// Strategy launching an authenticated user session and returning its front-end
/// channel plus [`ManagedSessionHandle`].
pub trait SessionLauncher: Send + Sync + fmt::Debug {
    type Channel: Send + fmt::Debug;
    type Handle: ManagedSessionHandle;

    fn launch_session(
        &self,
        pam_service: &str,
        account: &UserAccount,
        groups: &[u32],
        password: ZeroizingBytes,
        client_ip: &str,
        runtime_dir_override: Option<&Path>,
    ) -> std::result::Result<(Self::Channel, Self::Handle), SessionLaunchError>;
}

/// In-process [`ManagedSessionHandle`] pairing an [`ActivePamSession`] with a
/// [`WorkerHandle`] (used by unit tests and embedded harnesses).
#[derive(Debug)]
pub struct InProcessSessionHandle<P: PamSessionBackend, W: WorkerHandle> {
    pam: Option<ActivePamSession<P>>,
    worker: W,
}

impl<P: PamSessionBackend, W: WorkerHandle> ManagedSessionHandle for InProcessSessionHandle<P, W> {
    fn try_wait(&mut self) -> Result<bool> {
        self.worker.try_wait()
    }

    fn request_terminate(&mut self) {
        self.worker.request_terminate();
    }

    fn force_kill_and_reap(&mut self) {
        self.worker.force_kill_and_reap();
    }

    fn finish_exited(&mut self) {
        if let Some(pam) = self.pam.take() {
            pam.close();
        }
    }
}

impl<P: PamSessionBackend, W: WorkerHandle> Drop for InProcessSessionHandle<P, W> {
    fn drop(&mut self) {
        if let Some(pam) = self.pam.take() {
            self.worker.terminate_and_reap(Duration::from_millis(200));
            pam.close();
        }
    }
}

/// In-process [`SessionLauncher`] built from a [`PamSessionBackend`] and a
/// [`WorkerSpawner`].
#[derive(Debug)]
pub struct InProcessSessionLauncher<P: PamSessionBackend, S: WorkerSpawner> {
    pam_backend: Arc<P>,
    spawner: Arc<S>,
}

impl<P: PamSessionBackend, S: WorkerSpawner> InProcessSessionLauncher<P, S> {
    pub fn new(pam_backend: Arc<P>, spawner: Arc<S>) -> Self {
        Self {
            pam_backend,
            spawner,
        }
    }
}

impl<P: PamSessionBackend, S: WorkerSpawner> SessionLauncher for InProcessSessionLauncher<P, S> {
    type Channel = S::Channel;
    type Handle = InProcessSessionHandle<P, S::Worker>;

    fn launch_session(
        &self,
        pam_service: &str,
        account: &UserAccount,
        groups: &[u32],
        password: ZeroizingBytes,
        client_ip: &str,
        runtime_dir_override: Option<&Path>,
    ) -> std::result::Result<(Self::Channel, Self::Handle), SessionLaunchError> {
        let (pam_session, pam_env) = ActivePamSession::open(
            Arc::clone(&self.pam_backend),
            pam_service,
            &account.username,
            password,
            client_ip,
        )
        .map_err(|err| match err {
            PamOpenError::AuthDenied(msg) => SessionLaunchError::AuthDenied(msg),
            PamOpenError::SystemError(err) => SessionLaunchError::SystemError(err),
        })?;

        let worker_env = build_worker_env(account, &pam_env, runtime_dir_override);
        let (channel, worker) = match self.spawner.spawn_worker(account, groups, &worker_env) {
            Ok(pair) => pair,
            Err(err) => {
                warn!(
                    username = %account.username,
                    error = %err,
                    "Worker spawn failed; rolling back PAM session."
                );
                pam_session.close();
                return Err(SessionLaunchError::SystemError(err));
            },
        };
        Ok((
            channel,
            InProcessSessionHandle {
                pam: Some(pam_session),
                worker,
            },
        ))
    }
}

/// Policy and limits governing [`SessionManager`].
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct SessionManagerPolicy {
    pub pam_service: String,
    pub min_uid: u32,
    pub allow_root: bool,
    pub max_sessions: usize,
    pub max_sessions_per_user: usize,
    pub session_ttl_ms: u64,
    pub terminate_grace: Duration,
    pub runtime_dir_override: Option<PathBuf>,
    /// Randomized `(min_ms, max_ms)` floor applied uniformly on every
    /// `AuthFailed` path (`S12`). Use `(0, 0)` only in unit tests.
    pub failure_delay_ms: (u64, u64),
    /// Maximum concurrent in-flight PAM authentications (`S2`).
    pub max_concurrent_auths: usize,
}

/// Outcome of handling an `OpenSession` request.
#[derive(Debug)]
pub enum OpenSessionOutcome<C> {
    Opened {
        session_id: String,
        username: String,
        uid: u32,
        ttl_secs: u64,
        channel: C,
    },
    AuthFailed(String),
    RateLimited {
        retry_after_secs: u64,
    },
    Error(String),
}

#[derive(Debug)]
struct ActiveSession<H: ManagedSessionHandle> {
    session_id: String,
    username: String,
    uid: u32,
    expires_at_ms: u64,
    handle: H,
}

fn teardown_sessions_parallel<H: ManagedSessionHandle>(
    sessions: Vec<(ActiveSession<H>, &'static str)>,
    grace: Duration,
) {
    if sessions.is_empty() {
        return;
    }

    // Phase 1: signal every non-exited session simultaneously so graceful
    // shutdown waits overlap against one shared deadline (`P7`).
    let mut alive: Vec<(ActiveSession<H>, &'static str)> = Vec::with_capacity(sessions.len());
    for (mut session, reason) in sessions {
        debug!(
            session_id = %session.session_id,
            username = %session.username,
            uid = session.uid,
            reason,
            "Tearing down web session."
        );
        if matches!(session.handle.try_wait(), Ok(true)) {
            session.handle.finish_exited();
        } else {
            session.handle.request_terminate();
            alive.push((session, reason));
        }
    }

    // Phase 2: poll surviving sessions until all exit or the shared grace
    // period expires.
    let deadline = BootTime::now() + grace;
    while !alive.is_empty() && BootTime::now() < deadline {
        let mut still_alive = Vec::with_capacity(alive.len());
        for (mut session, reason) in alive {
            if matches!(session.handle.try_wait(), Ok(true)) {
                session.handle.finish_exited();
            } else {
                still_alive.push((session, reason));
            }
        }
        alive = still_alive;
        if !alive.is_empty() {
            thread::sleep(Duration::from_millis(10));
        }
    }

    // Phase 3: force-kill and reap any stubborn survivors, then run final cleanup.
    for (mut session, _reason) in alive {
        session.handle.force_kill_and_reap();
        session.handle.finish_exited();
    }
}

fn sample_failure_delay(range_ms: (u64, u64)) -> Duration {
    let (min_ms, max_ms) = range_ms;
    if max_ms == 0 {
        return Duration::ZERO;
    }
    let hi = max_ms.max(min_ms);
    let span = hi.saturating_sub(min_ms);
    if span == 0 {
        return Duration::from_millis(min_ms);
    }
    let jitter = SysRng
        .try_next_u64()
        .map(|raw| raw % (span.saturating_add(1)))
        .unwrap_or(0);
    Duration::from_millis(min_ms.saturating_add(jitter))
}

struct AuthSlotGuard<'a> {
    counter: &'a Mutex<usize>,
}

impl Drop for AuthSlotGuard<'_> {
    fn drop(&mut self) {
        let mut count = self
            .counter
            .lock()
            .expect("In-flight auth counter mutex poisoned.");
        *count = count.saturating_sub(1);
    }
}

#[derive(Debug)]
struct SessionTable<H: ManagedSessionHandle> {
    entries: HashMap<String, ActiveSession<H>>,
    shutting_down: bool,
}

/// Manages authenticated PAM sessions, per-user session leaders/workers, rate
/// limits, concurrency caps, and guaranteed parallel teardown.
#[derive(Debug)]
pub struct SessionManager<L, U, G = OsSessionIdGenerator>
where
    L: SessionLauncher,
    U: UserLookup,
    G: SessionIdGenerator,
{
    policy: SessionManagerPolicy,
    launcher: Arc<L>,
    user_lookup: Arc<U>,
    id_gen: Arc<G>,
    rate_limiter: Mutex<LoginRateLimiter>,
    in_flight_auths: Mutex<usize>,
    sessions: Mutex<SessionTable<L::Handle>>,
}

impl<P, S, U, G> SessionManager<InProcessSessionLauncher<P, S>, U, G>
where
    P: PamSessionBackend,
    S: WorkerSpawner,
    U: UserLookup,
    G: SessionIdGenerator,
{
    /// Creates a [`SessionManager`] backed by an in-process PAM backend and
    /// worker spawner.
    pub fn new(
        policy: SessionManagerPolicy,
        pam_backend: Arc<P>,
        spawner: Arc<S>,
        user_lookup: Arc<U>,
        id_gen: Arc<G>,
        rate_limiter: LoginRateLimiter,
    ) -> Self {
        Self::with_launcher(
            policy,
            Arc::new(InProcessSessionLauncher::new(pam_backend, spawner)),
            user_lookup,
            id_gen,
            rate_limiter,
        )
    }
}

impl<L, U, G> SessionManager<L, U, G>
where
    L: SessionLauncher,
    U: UserLookup,
    G: SessionIdGenerator,
{
    /// Creates a [`SessionManager`] using an explicit [`SessionLauncher`]
    /// implementation (such as [`crate::leader::SubprocessSessionLauncher`]).
    pub fn with_launcher(
        policy: SessionManagerPolicy,
        launcher: Arc<L>,
        user_lookup: Arc<U>,
        id_gen: Arc<G>,
        rate_limiter: LoginRateLimiter,
    ) -> Self {
        assert!(policy.max_sessions > 0, "max_sessions must be non-zero.");
        assert!(
            policy.max_sessions_per_user > 0,
            "max_sessions_per_user must be non-zero."
        );
        assert!(
            policy.session_ttl_ms > 0,
            "session_ttl_ms must be non-zero."
        );
        assert!(
            policy.max_concurrent_auths > 0,
            "max_concurrent_auths must be non-zero."
        );
        Self {
            policy,
            launcher,
            user_lookup,
            id_gen,
            rate_limiter: Mutex::new(rate_limiter),
            in_flight_auths: Mutex::new(0),
            sessions: Mutex::new(SessionTable {
                entries: HashMap::new(),
                shutting_down: false,
            }),
        }
    }

    /// Returns the number of currently tracked active sessions.
    pub fn active_count(&self) -> usize {
        self.sessions
            .lock()
            .expect("Session table mutex poisoned.")
            .entries
            .len()
    }

    /// Marks the session manager as shutting down so new or racing
    /// `OpenSession` calls fail immediately while control connections drain
    /// (`P7`).
    pub fn begin_shutdown(&self) {
        self.sessions
            .lock()
            .expect("Session table mutex poisoned.")
            .shutting_down = true;
    }

    fn has_capacity_locked(
        &self,
        sessions: &HashMap<String, ActiveSession<L::Handle>>,
        username: &str,
    ) -> bool {
        if sessions.len() >= self.policy.max_sessions {
            return false;
        }
        let per_user = sessions.values().filter(|s| s.username == username).count();
        per_user < self.policy.max_sessions_per_user
    }

    fn enforce_failure_floor(&self, started: BootTime) {
        let target = sample_failure_delay(self.policy.failure_delay_ms);
        if target.is_zero() {
            return;
        }
        let remaining = target.saturating_sub(started.elapsed());
        if !remaining.is_zero() {
            thread::sleep(remaining);
        }
    }

    fn auth_failed(&self, started: BootTime) -> OpenSessionOutcome<L::Channel> {
        self.enforce_failure_floor(started);
        OpenSessionOutcome::AuthFailed("Invalid credentials.".to_string())
    }

    fn try_acquire_auth_slot(&self) -> Option<AuthSlotGuard<'_>> {
        let mut count = self
            .in_flight_auths
            .lock()
            .expect("In-flight auth counter mutex poisoned.");
        if *count >= self.policy.max_concurrent_auths {
            return None;
        }
        *count += 1;
        Some(AuthSlotGuard {
            counter: &self.in_flight_auths,
        })
    }

    /// Reaps any sessions whose TTL expired or whose session process exited,
    /// tearing them down in parallel outside the table lock.
    pub fn reap_expired_and_exited(&self, now_ms: u64) -> usize {
        let mut to_teardown: Vec<(ActiveSession<L::Handle>, &'static str)> = Vec::new();
        {
            let mut table = self.sessions.lock().expect("Session table mutex poisoned.");
            let mut dead_ids: Vec<(String, &'static str)> = Vec::new();
            for (id, entry) in table.entries.iter_mut() {
                if now_ms >= entry.expires_at_ms {
                    dead_ids.push((id.clone(), "ttl_expired"));
                } else {
                    match entry.handle.try_wait() {
                        Ok(true) => dead_ids.push((id.clone(), "worker_exited")),
                        Ok(false) => {},
                        Err(err) => {
                            warn!(
                                session_id = %id,
                                error = %err,
                                "Failed polling session process status; reaping session."
                            );
                            dead_ids.push((id.clone(), "worker_wait_error"));
                        },
                    }
                }
            }
            for (id, reason) in dead_ids {
                if let Some(entry) = table.entries.remove(&id) {
                    to_teardown.push((entry, reason));
                }
            }
        }

        let count = to_teardown.len();
        teardown_sessions_parallel(to_teardown, self.policy.terminate_grace);
        count
    }

    /// Authenticates `username`/`password` via Linux-PAM, opens a PAM session,
    /// launches the per-user session process with dropped privileges, and
    /// records the active session.
    pub fn open_session(
        &self,
        username: String,
        password: ZeroizingBytes,
        client_ip_raw: String,
        now_ms: u64,
    ) -> OpenSessionOutcome<L::Channel> {
        let auth_started = BootTime::now();

        let Ok(client_ip) = client_ip_raw.trim().parse::<IpAddr>() else {
            drop(password);
            return OpenSessionOutcome::Error("Invalid client IP address.".to_string());
        };

        // Defense-in-depth brute-force rate limit inside the privileged helper.
        {
            let mut limiter = self
                .rate_limiter
                .lock()
                .expect("Rate limiter mutex poisoned.");
            if let Err(limit) = limiter.check_and_record(client_ip, &username, now_ms) {
                drop(password);
                return OpenSessionOutcome::RateLimited {
                    retry_after_secs: limit.retry_after_secs,
                };
            }
        }

        if validate_username(&username).is_err() || password.is_empty() {
            drop(password);
            return self.auth_failed(auth_started);
        }

        let account = match self.user_lookup.lookup_by_name(&username) {
            Ok(Some(acc)) => acc,
            Ok(None) => {
                drop(password);
                return self.auth_failed(auth_started);
            },
            Err(err) => {
                drop(password);
                warn!(username = %username, error = %err, "Passwd lookup failed.");
                return OpenSessionOutcome::Error("User account lookup failed.".to_string());
            },
        };

        if let Err(err) =
            validate_account_policy(&account, self.policy.min_uid, self.policy.allow_root)
        {
            drop(password);
            debug!(
                username = %account.username,
                uid = account.uid,
                error = %err,
                "Rejected account policy."
            );
            return self.auth_failed(auth_started);
        }

        // Reap dead/expired sessions before checking capacity so stale entries
        // do not block legitimate logins.
        self.reap_expired_and_exited(now_ms);
        {
            let table = self.sessions.lock().expect("Session table mutex poisoned.");
            if table.shutting_down {
                drop(password);
                return OpenSessionOutcome::Error("Session helper is shutting down.".to_string());
            }
            if !self.has_capacity_locked(&table.entries, &account.username) {
                drop(password);
                return OpenSessionOutcome::Error(
                    "Maximum active session limit reached.".to_string(),
                );
            }
        }

        let groups = match self.user_lookup.supplementary_groups(&account) {
            Ok(g) => g,
            Err(err) => {
                drop(password);
                warn!(
                    username = %account.username,
                    error = %err,
                    "Failed resolving supplementary groups."
                );
                return OpenSessionOutcome::Error("Failed resolving user groups.".to_string());
            },
        };

        let Some(_auth_slot) = self.try_acquire_auth_slot() else {
            drop(password);
            return OpenSessionOutcome::Error(
                "Too many concurrent authentication attempts.".to_string(),
            );
        };

        let client_ip_str = client_ip.to_string();
        let (channel, handle) = match self.launcher.launch_session(
            &self.policy.pam_service,
            &account,
            &groups,
            password,
            &client_ip_str,
            self.policy.runtime_dir_override.as_deref(),
        ) {
            Ok(pair) => pair,
            Err(SessionLaunchError::AuthDenied(_)) => {
                return self.auth_failed(auth_started);
            },
            Err(SessionLaunchError::SystemError(err)) => {
                warn!(
                    username = %account.username,
                    error = %err,
                    "Session launch failed."
                );
                return OpenSessionOutcome::Error("PAM session setup failed.".to_string());
            },
        };

        let session_id = match self.id_gen.generate() {
            Ok(id) => id,
            Err(err) => {
                warn!(error = %err, "Failed generating session ID; rolling back session.");
                let rollback = ActiveSession {
                    session_id: "<unassigned>".to_string(),
                    username: account.username,
                    uid: account.uid,
                    expires_at_ms: 0,
                    handle,
                };
                teardown_sessions_parallel(
                    vec![(rollback, "id_gen_failed")],
                    self.policy.terminate_grace,
                );
                return OpenSessionOutcome::Error("Failed to generate session ID.".to_string());
            },
        };

        let expires_at_ms = now_ms.saturating_add(self.policy.session_ttl_ms);
        let entry = ActiveSession {
            session_id: session_id.clone(),
            username: account.username.clone(),
            uid: account.uid,
            expires_at_ms,
            handle,
        };

        // Re-check shutdown and capacity atomically under the session-table lock
        // in case shutdown or concurrent logins raced past the pre-check.
        let rejected = {
            let mut table = self.sessions.lock().expect("Session table mutex poisoned.");
            if table.shutting_down {
                Some((entry, "shutdown_race", "Session helper is shutting down."))
            } else if self.has_capacity_locked(&table.entries, &entry.username) {
                table.entries.insert(session_id.clone(), entry);
                None
            } else {
                Some((
                    entry,
                    "capacity_race",
                    "Maximum active session limit reached.",
                ))
            }
        };
        if let Some((entry, reason, msg)) = rejected {
            teardown_sessions_parallel(vec![(entry, reason)], self.policy.terminate_grace);
            return OpenSessionOutcome::Error(msg.to_string());
        }

        let ttl_secs = (self.policy.session_ttl_ms / 1000).max(1);
        info!(
            session_id = %session_id,
            username = %account.username,
            uid = account.uid,
            ttl_secs,
            client_ip = %client_ip_str,
            "Opened authenticated multi-user web session."
        );
        OpenSessionOutcome::Opened {
            session_id,
            username: account.username,
            uid: account.uid,
            ttl_secs,
            channel,
        }
    }

    /// Closes an active session by ID, terminating its worker/leader and
    /// closing its PAM session cleanly. Returns `true` if a live session
    /// existed.
    pub fn close_session(&self, session_id: &str) -> bool {
        let removed = self
            .sessions
            .lock()
            .expect("Session table mutex poisoned.")
            .entries
            .remove(session_id);
        if let Some(session) = removed {
            teardown_sessions_parallel(
                vec![(session, "close_session")],
                self.policy.terminate_grace,
            );
            true
        } else {
            false
        }
    }

    /// Marks the manager shutting down, rejects any racing logins, and tears
    /// down all active sessions in parallel against one shared grace deadline
    /// (`P7`).
    pub fn shutdown_all(&self) -> usize {
        let drained: Vec<(ActiveSession<L::Handle>, &'static str)> = {
            let mut table = self.sessions.lock().expect("Session table mutex poisoned.");
            table.shutting_down = true;
            table
                .entries
                .drain()
                .map(|(_, s)| (s, "shutdown"))
                .collect()
        };
        let count = drained.len();
        teardown_sessions_parallel(drained, self.policy.terminate_grace);
        count
    }
}

#[cfg(test)]
#[path = "session_manager_tests.rs"]
mod tests;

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

//! Session table, concurrency limits, defense-in-depth rate limiting, PAM
//! lifecycle coordination, and active-worker reaping.

use std::collections::HashMap;
use std::fmt;
use std::net::IpAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::Mutex;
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
use crate::passwd::UserLookup;
use crate::passwd::build_worker_env;
use crate::passwd::validate_account_policy;
use crate::passwd::validate_username;
use crate::rate_limit::LoginRateLimiter;
use crate::worker::WorkerHandle;
use crate::worker::WorkerSpawner;
use crate::zeroize::ZeroizingBytes;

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
}

/// Outcome of handling an `OpenSession` request.
#[derive(Debug)]
pub enum OpenSessionOutcome<C> {
    Opened {
        session_id: String,
        username: String,
        uid: u32,
        channel: C,
    },
    AuthFailed(String),
    RateLimited {
        retry_after_secs: u64,
    },
    Error(String),
}

#[derive(Debug)]
struct ActiveSession<P: PamSessionBackend, W: WorkerHandle> {
    session_id: String,
    username: String,
    uid: u32,
    expires_at_ms: u64,
    pam: ActivePamSession<P>,
    worker: W,
}

impl<P: PamSessionBackend, W: WorkerHandle> ActiveSession<P, W> {
    fn teardown(mut self, grace: Duration, reason: &str) {
        debug!(
            session_id = %self.session_id,
            username = %self.username,
            uid = self.uid,
            reason,
            "Tearing down web session."
        );
        self.worker.terminate_and_reap(grace);
        self.pam.close();
    }
}

#[derive(Debug)]
struct SessionTable<P: PamSessionBackend, W: WorkerHandle> {
    entries: HashMap<String, ActiveSession<P, W>>,
    shutting_down: bool,
}

/// Manages authenticated PAM sessions, per-user worker processes, rate limits,
/// concurrency caps, and guaranteed teardown.
#[derive(Debug)]
pub struct SessionManager<P, S, U, G = OsSessionIdGenerator>
where
    P: PamSessionBackend,
    S: WorkerSpawner,
    U: UserLookup,
    G: SessionIdGenerator,
{
    policy: SessionManagerPolicy,
    pam_backend: Arc<P>,
    spawner: Arc<S>,
    user_lookup: Arc<U>,
    id_gen: Arc<G>,
    rate_limiter: Mutex<LoginRateLimiter>,
    sessions: Mutex<SessionTable<P, S::Worker>>,
}

impl<P, S, U, G> SessionManager<P, S, U, G>
where
    P: PamSessionBackend,
    S: WorkerSpawner,
    U: UserLookup,
    G: SessionIdGenerator,
{
    /// Creates a new [`SessionManager`] with explicit policy, backends, and
    /// rate limiter.
    pub fn new(
        policy: SessionManagerPolicy,
        pam_backend: Arc<P>,
        spawner: Arc<S>,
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
        Self {
            policy,
            pam_backend,
            spawner,
            user_lookup,
            id_gen,
            rate_limiter: Mutex::new(rate_limiter),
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

    fn has_capacity_locked(
        &self,
        sessions: &HashMap<String, ActiveSession<P, S::Worker>>,
        username: &str,
    ) -> bool {
        if sessions.len() >= self.policy.max_sessions {
            return false;
        }
        let per_user = sessions.values().filter(|s| s.username == username).count();
        per_user < self.policy.max_sessions_per_user
    }

    /// Reaps any sessions whose TTL expired or whose worker process exited,
    /// terminating workers and closing PAM sessions outside the table lock.
    pub fn reap_expired_and_exited(&self, now_ms: u64) -> usize {
        let mut to_teardown: Vec<(ActiveSession<P, S::Worker>, &'static str)> = Vec::new();
        {
            let mut table = self.sessions.lock().expect("Session table mutex poisoned.");
            let mut dead_ids: Vec<(String, &'static str)> = Vec::new();
            for (id, entry) in table.entries.iter_mut() {
                if now_ms >= entry.expires_at_ms {
                    dead_ids.push((id.clone(), "ttl_expired"));
                } else {
                    match entry.worker.try_wait() {
                        Ok(true) => dead_ids.push((id.clone(), "worker_exited")),
                        Ok(false) => {},
                        Err(err) => {
                            warn!(
                                session_id = %id,
                                error = %err,
                                "Failed polling worker status; reaping session."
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
        for (session, reason) in to_teardown {
            session.teardown(self.policy.terminate_grace, reason);
        }
        count
    }

    /// Authenticates `username`/`password` via Linux-PAM, opens a PAM session,
    /// spawns the per-user worker with dropped privileges, and records the
    /// active session.
    pub fn open_session(
        &self,
        username: String,
        password: ZeroizingBytes,
        client_ip_raw: String,
        now_ms: u64,
    ) -> OpenSessionOutcome<S::Channel> {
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
            return OpenSessionOutcome::AuthFailed("Invalid credentials.".to_string());
        }

        let account = match self.user_lookup.lookup_by_name(&username) {
            Ok(Some(acc)) => acc,
            Ok(None) => {
                drop(password);
                return OpenSessionOutcome::AuthFailed("Invalid credentials.".to_string());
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
            debug!(username = %account.username, uid = account.uid, error = %err, "Rejected account policy.");
            return OpenSessionOutcome::AuthFailed("Account is not permitted.".to_string());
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
                warn!(username = %account.username, error = %err, "Failed resolving supplementary groups.");
                return OpenSessionOutcome::Error("Failed resolving user groups.".to_string());
            },
        };

        let client_ip_str = client_ip.to_string();
        let (pam_session, pam_env) = match ActivePamSession::open(
            Arc::clone(&self.pam_backend),
            &self.policy.pam_service,
            &account.username,
            password,
            &client_ip_str,
        ) {
            Ok(pair) => pair,
            Err(PamOpenError::AuthDenied(_)) => {
                return OpenSessionOutcome::AuthFailed("Invalid credentials.".to_string());
            },
            Err(PamOpenError::SystemError(err)) => {
                warn!(username = %account.username, error = %err, "PAM session open error.");
                return OpenSessionOutcome::Error("PAM session setup failed.".to_string());
            },
        };

        let worker_env = build_worker_env(
            &account,
            &pam_env,
            self.policy.runtime_dir_override.as_deref(),
        );
        let (channel, mut worker) = match self.spawner.spawn_worker(&account, &groups, &worker_env)
        {
            Ok(pair) => pair,
            Err(err) => {
                warn!(username = %account.username, error = %err, "Worker spawn failed; rolling back PAM session.");
                pam_session.close();
                return OpenSessionOutcome::Error("Failed to launch user worker.".to_string());
            },
        };

        let session_id = match self.id_gen.generate() {
            Ok(id) => id,
            Err(err) => {
                warn!(error = %err, "Failed generating session ID; rolling back session.");
                worker.terminate_and_reap(self.policy.terminate_grace);
                pam_session.close();
                return OpenSessionOutcome::Error("Failed to generate session ID.".to_string());
            },
        };

        let expires_at_ms = now_ms.saturating_add(self.policy.session_ttl_ms);
        let entry = ActiveSession {
            session_id: session_id.clone(),
            username: account.username.clone(),
            uid: account.uid,
            expires_at_ms,
            pam: pam_session,
            worker,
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
            entry.teardown(self.policy.terminate_grace, reason);
            return OpenSessionOutcome::Error(msg.to_string());
        }

        info!(
            session_id = %session_id,
            username = %account.username,
            uid = account.uid,
            client_ip = %client_ip_str,
            "Opened authenticated multi-user web session."
        );
        OpenSessionOutcome::Opened {
            session_id,
            username: account.username,
            uid: account.uid,
            channel,
        }
    }

    /// Closes an active session by ID, terminating its worker and closing its
    /// PAM session in strict order. Returns `true` if a live session existed.
    pub fn close_session(&self, session_id: &str) -> bool {
        let removed = self
            .sessions
            .lock()
            .expect("Session table mutex poisoned.")
            .entries
            .remove(session_id);
        if let Some(session) = removed {
            session.teardown(self.policy.terminate_grace, "close_session");
            true
        } else {
            false
        }
    }

    /// Marks the manager shutting down, rejects any racing logins, and tears
    /// down all active sessions and PAM handles cleanly.
    pub fn shutdown_all(&self) -> usize {
        let drained: Vec<ActiveSession<P, S::Worker>> = {
            let mut table = self.sessions.lock().expect("Session table mutex poisoned.");
            table.shutting_down = true;
            table.entries.drain().map(|(_, s)| s).collect()
        };
        let count = drained.len();
        for session in drained {
            session.teardown(self.policy.terminate_grace, "shutdown");
        }
        count
    }
}

#[cfg(test)]
#[path = "session_manager_tests.rs"]
mod tests;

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

//! Server-side authenticated session table, active stream cancellation signals,
//! and `wprs_session` cookie helpers.

use std::collections::HashMap;

use anyhow::Result;
use anyhow::anyhow;
use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use http::HeaderMap;
use http::header;
use rand::TryRng;
use rand::rngs::SysRng;
#[cfg(not(loom))]
use tokio::sync::watch;

#[cfg(loom)]
pub(crate) mod watch {
    use loom::sync::Arc;
    use loom::sync::Condvar;
    use loom::sync::Mutex;

    #[derive(Debug, Default)]
    struct WatchState {
        value: bool,
        sender_dropped: bool,
    }

    #[derive(Debug)]
    pub struct Sender<T = bool> {
        state: Arc<Mutex<WatchState>>,
        cv: Arc<Condvar>,
        _marker: std::marker::PhantomData<T>,
    }

    #[derive(Clone, Debug)]
    pub struct Receiver<T = bool> {
        state: Arc<Mutex<WatchState>>,
        cv: Arc<Condvar>,
        _marker: std::marker::PhantomData<T>,
    }

    pub fn channel(initial: bool) -> (Sender<bool>, Receiver<bool>) {
        let state = Arc::new(Mutex::new(WatchState {
            value: initial,
            sender_dropped: false,
        }));
        let cv = Arc::new(Condvar::new());
        (
            Sender {
                state: Arc::clone(&state),
                cv: Arc::clone(&cv),
                _marker: std::marker::PhantomData,
            },
            Receiver {
                state,
                cv,
                _marker: std::marker::PhantomData,
            },
        )
    }

    impl Sender<bool> {
        pub fn send(&self, value: bool) -> Result<(), ()> {
            self.state.lock().unwrap().value = value;
            self.cv.notify_all();
            Ok(())
        }

        pub fn subscribe(&self) -> Receiver<bool> {
            Receiver {
                state: Arc::clone(&self.state),
                cv: Arc::clone(&self.cv),
                _marker: std::marker::PhantomData,
            }
        }
    }

    impl<T> Drop for Sender<T> {
        fn drop(&mut self) {
            self.state.lock().unwrap().sender_dropped = true;
            self.cv.notify_all();
        }
    }

    impl Receiver<bool> {
        /// Mirrors `ws_bridge::wait_cancelled`: returns `true` once cancellation
        /// is signaled, or `false` if the sender drops without signaling `true`.
        pub fn wait_cancelled(&self) -> bool {
            let mut guard = self.state.lock().unwrap();
            if guard.value {
                return true;
            }
            while !guard.value && !guard.sender_dropped {
                guard = self.cv.wait(guard).unwrap();
            }
            guard.value
        }

        pub fn is_cancelled(&self) -> bool {
            self.state.lock().unwrap().value
        }
    }
}

/// Name of the HTTP session cookie issued after login.
pub const SESSION_COOKIE_NAME: &str = "wprs_session";

/// Default idle session timeout in milliseconds (8 hours).
pub const DEFAULT_SESSION_IDLE_TTL_MS: u64 = 8 * 60 * 60 * 1000;

/// Default absolute session lifetime in milliseconds (24 hours).
pub const DEFAULT_SESSION_MAX_TTL_MS: u64 = 24 * 60 * 60 * 1000;

/// Default maximum concurrent live sessions tracked in memory.
pub const DEFAULT_MAX_SESSIONS: usize = 1024;

#[derive(Debug)]
struct SessionEntry {
    username: String,
    created_ms: u64,
    last_seen_ms: u64,
    cancel_tx: watch::Sender<bool>,
}

impl SessionEntry {
    fn is_expired(&self, now_ms: u64, idle_ttl_ms: u64, max_ttl_ms: u64) -> bool {
        now_ms.saturating_sub(self.last_seen_ms) >= idle_ttl_ms
            || now_ms.saturating_sub(self.created_ms) >= max_ttl_ms
    }

    fn cancel(&self) {
        let _ = self.cancel_tx.send(true);
    }
}

/// Bounded in-memory session table mapping random 256-bit tokens to usernames
/// and per-session WebSocket/WebTransport cancellation channels.
#[derive(Debug)]
pub struct SessionStore {
    sessions: HashMap<String, SessionEntry>,
    idle_ttl_ms: u64,
    max_ttl_ms: u64,
    max_sessions: usize,
}

impl Default for SessionStore {
    fn default() -> Self {
        Self::new(
            DEFAULT_SESSION_IDLE_TTL_MS,
            DEFAULT_SESSION_MAX_TTL_MS,
            DEFAULT_MAX_SESSIONS,
        )
    }
}

impl SessionStore {
    /// Creates a bounded session store with explicit idle/max TTLs and capacity.
    pub fn new(idle_ttl_ms: u64, max_ttl_ms: u64, max_sessions: usize) -> Self {
        assert!(idle_ttl_ms > 0, "Session idle TTL must be non-zero.");
        assert!(max_ttl_ms > 0, "Session max TTL must be non-zero.");
        assert!(max_sessions > 0, "Session max_sessions must be non-zero.");
        Self {
            sessions: HashMap::new(),
            idle_ttl_ms,
            max_ttl_ms,
            max_sessions,
        }
    }

    /// Returns the absolute session lifetime in whole seconds for `Max-Age`.
    pub fn max_ttl_secs(&self) -> u64 {
        (self.max_ttl_ms / 1000).max(1)
    }

    /// Reaps all idle-expired or max-TTL-expired sessions as of `now_ms`,
    /// signalling cancellation to any active streams bound to them.
    pub fn reap_expired(&mut self, now_ms: u64) -> usize {
        let idle = self.idle_ttl_ms;
        let max = self.max_ttl_ms;
        let mut reaped = 0usize;
        self.sessions.retain(|_, entry| {
            if entry.is_expired(now_ms, idle, max) {
                entry.cancel();
                reaped += 1;
                false
            } else {
                true
            }
        });
        reaped
    }

    fn evict_if_full(&mut self, now_ms: u64) {
        if self.sessions.len() < self.max_sessions {
            return;
        }
        self.reap_expired(now_ms);
        if self.sessions.len() < self.max_sessions {
            return;
        }
        if let Some(oldest_id) = self
            .sessions
            .iter()
            .min_by_key(|(_, entry)| entry.last_seen_ms)
            .map(|(id, _)| id.clone())
            && let Some(evicted) = self.sessions.remove(&oldest_id)
        {
            evicted.cancel();
        }
    }

    /// Inserts a session with a caller-supplied opaque token.
    pub fn insert_session(&mut self, session_id: String, username: String, now_ms: u64) {
        self.evict_if_full(now_ms);
        let (cancel_tx, _) = watch::channel(false);
        if let Some(prev) = self.sessions.insert(
            session_id,
            SessionEntry {
                username,
                created_ms: now_ms,
                last_seen_ms: now_ms,
                cancel_tx,
            },
        ) {
            prev.cancel();
        }
    }

    /// Generates a 256-bit OS-CSPRNG session token, stores the session, and
    /// returns the token.
    pub fn create(&mut self, username: String, now_ms: u64) -> Result<String> {
        let mut raw = [0u8; 32];
        SysRng
            .try_fill_bytes(&mut raw)
            .map_err(|err| anyhow!("Failed to read OS CSPRNG for session token: {err}."))?;
        let token = URL_SAFE_NO_PAD.encode(raw);
        self.insert_session(token.clone(), username, now_ms);
        Ok(token)
    }

    /// Validates `session_id` at `now_ms`, refreshing `last_seen_ms` on hit and
    /// returning both the authenticated username and a cancellation receiver
    /// triggered when the session is revoked, expired, or evicted.
    pub fn validate_with_cancel(
        &mut self,
        session_id: &str,
        now_ms: u64,
    ) -> Option<(String, watch::Receiver<bool>)> {
        let idle = self.idle_ttl_ms;
        let max = self.max_ttl_ms;
        let expired = self
            .sessions
            .get(session_id)
            .map(|entry| entry.is_expired(now_ms, idle, max))?;
        if expired {
            if let Some(removed) = self.sessions.remove(session_id) {
                removed.cancel();
            }
            return None;
        }
        let entry = self.sessions.get_mut(session_id)?;
        entry.last_seen_ms = now_ms;
        Some((entry.username.clone(), entry.cancel_tx.subscribe()))
    }

    /// Validates `session_id` at `now_ms`, refreshing `last_seen_ms` on hit and
    /// returning the authenticated username.
    pub fn validate(&mut self, session_id: &str, now_ms: u64) -> Option<String> {
        self.validate_with_cancel(session_id, now_ms)
            .map(|(user, _)| user)
    }

    /// Revokes `session_id`, signalling cancellation to active streams and
    /// returning `true` if a live session was removed.
    pub fn revoke(&mut self, session_id: &str) -> bool {
        match self.sessions.remove(session_id) {
            Some(entry) => {
                entry.cancel();
                true
            },
            None => false,
        }
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.sessions.len()
    }
}

/// Extracts the `wprs_session` cookie value from HTTP `Cookie` headers.
pub fn extract_session_cookie(headers: &HeaderMap) -> Option<&str> {
    for header_val in headers.get_all(header::COOKIE) {
        let Ok(raw) = header_val.to_str() else {
            continue;
        };
        for part in raw.split(';') {
            let trimmed = part.trim();
            if let Some((name, value)) = trimmed.split_once('=')
                && name.trim() == SESSION_COOKIE_NAME
            {
                let value = value.trim();
                if !value.is_empty() {
                    return Some(value);
                }
            }
        }
    }
    None
}

/// Formats a `Set-Cookie` header value storing `session_id`.
pub fn format_set_cookie(session_id: &str, secure: bool, max_age_secs: u64) -> String {
    let mut out = format!(
        "{SESSION_COOKIE_NAME}={session_id}; Path=/; HttpOnly; SameSite=Strict; Max-Age={max_age_secs}"
    );
    if secure {
        out.push_str("; Secure");
    }
    out
}

/// Formats a `Set-Cookie` header value that immediately expires the cookie.
pub fn format_clear_cookie(secure: bool) -> String {
    let mut out = format!("{SESSION_COOKIE_NAME}=; Path=/; HttpOnly; SameSite=Strict; Max-Age=0");
    if secure {
        out.push_str("; Secure");
    }
    out
}

#[cfg(test)]
#[cfg(not(loom))]
#[path = "session_tests.rs"]
mod tests;

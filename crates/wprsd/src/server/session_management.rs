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

//! Pure-Rust persisted application-session registry backing `wprsd`'s
//! `xdg_session_manager_v1` and `xx_session_manager_v1` globals.

use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::collections::HashMap;
use std::fs;
use std::io;
use std::path::Path;

use serde_derive::Deserialize;
use serde_derive::Serialize;
use wprs_protocol::prelude::*;
use wprs_protocol::serialization::ClientId;
use wprs_protocol::serialization::wayland::WlSurfaceId;
use wprs_protocol::serialization::xdg_shell::ToplevelSessionBinding;
use wprs_protocol::serialization::xdg_shell::ToplevelSessionMode;
use wprs_protocol::state_dir;

#[cfg(test)]
#[path = "session_management_tests.rs"]
mod tests;

/// File name inside `state_dir` storing persisted `wprsd` app sessions.
pub(crate) const APP_SESSIONS_FILE_NAME: &str = "app-sessions.json";

/// Maximum number of app sessions retained in `<state_dir>/app-sessions.json`
/// (including active sessions) before rejecting new sessions or evicting the
/// least-recently-used inactive sessions.
#[cfg(not(miri))]
pub(crate) const MAX_PERSISTED_APP_SESSIONS: usize = 256;
#[cfg(miri)]
pub(crate) const MAX_PERSISTED_APP_SESSIONS: usize = 32;

/// Maximum number of concurrently active persisted app sessions held by a
/// single Wayland client.
pub(crate) const MAX_ACTIVE_APP_SESSIONS_PER_CLIENT: usize = 16;

/// Maximum number of persisted toplevel names stored inside a single app
/// session.
pub(crate) const MAX_TOPLEVEL_NAMES_PER_APP_SESSION: usize = 64;

/// Maximum total `"app:<session_id>:<name>"` keys persisted globally and
/// emitted in `Request::ActiveAppSessionKeys`.
pub(crate) const MAX_TOTAL_PERSISTED_APP_SESSION_KEYS: usize = 2048;

/// Maximum aggregate UTF-8 byte length of keys persisted globally and emitted
/// in `Request::ActiveAppSessionKeys` (strictly bounded well below wire object
/// framing caps even with max-length toplevel names).
pub(crate) const MAX_ACTIVE_APP_SESSION_KEYS_WIRE_BYTES: usize = 1024 * 1024;

/// Time-to-live (90 days) for inactive persisted app sessions before pruning.
pub(crate) const APP_SESSION_TTL_SECS: u64 = 90 * 24 * 60 * 60;

/// Wayland session-management protocol variant used by a remote application.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) enum SessionProtocol {
    /// Staging `xdg_session_manager_v1` (v1).
    Xdg,
    /// Experimental `xx_session_manager_v1` (v1).
    Xx,
}

/// Reason supplied by a remote application to `get_session`.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) enum SessionReason {
    Launch,
    Recover,
    SessionRestore,
}

/// Monotonic internal handle for a live `xdg_session_v1` or `xx_session_v1`.
#[derive(Debug, Copy, Clone, Hash, Eq, PartialEq, Ord, PartialOrd)]
pub(crate) struct SessionHandleId(u64);

/// Monotonic internal handle for a live `xdg_toplevel_session_v1` or
/// `xx_toplevel_session_v1`.
#[derive(Debug, Copy, Clone, Hash, Eq, PartialEq, Ord, PartialOrd)]
pub(crate) struct ToplevelSessionHandleId(u64);

/// Protocol error surfaced by [`AppSessionRegistry`] operations.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) enum AppSessionError {
    InUse,
    InvalidSessionId,
    NameInUse,
    AlreadyMapped,
    InvalidName,
    AlreadyAdded,
    LimitExceeded,
}

/// Persisted metadata for a single remote application session.
#[derive(Debug, Clone, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub(crate) struct AppSessionRecord {
    pub(crate) toplevel_names: BTreeSet<String>,
    pub(crate) last_used_epoch_secs: u64,
}

#[derive(Debug, Clone, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(default)]
struct SerializedAppSessionsFile {
    sessions: BTreeMap<String, AppSessionRecord>,
}

#[derive(Debug, Clone, Eq, PartialEq)]
struct ActiveSessionHandle {
    session_id: String,
    client_id: ClientId,
    protocol: SessionProtocol,
    inert: bool,
}

#[derive(Debug, Clone, Eq, PartialEq)]
struct LiveToplevelBinding {
    session_handle_id: SessionHandleId,
    toplevel_handle_id: Option<ToplevelSessionHandleId>,
    session_id: String,
    name: String,
    protocol: SessionProtocol,
    mode: ToplevelSessionMode,
    pending_restore_ack: bool,
    ever_synced_to_client: bool,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
struct ActiveToplevelHandle {
    session_handle_id: SessionHandleId,
    surface_id: WlSurfaceId,
    inert: bool,
}

/// Outcome of [`AppSessionRegistry::get_session`].
#[derive(Debug, Clone, Eq, PartialEq)]
pub(crate) enum GetSessionOutcome {
    Created {
        handle_id: SessionHandleId,
        session_id: String,
        pruned_keys: Vec<String>,
    },
    Restored {
        handle_id: SessionHandleId,
        session_id: String,
        replaced_handle: Option<SessionHandleId>,
        detached_surfaces: Vec<WlSurfaceId>,
        pruned_keys: Vec<String>,
    },
}

/// Outcome of [`AppSessionRegistry::add_toplevel`] or
/// [`AppSessionRegistry::restore_toplevel`].
#[derive(Debug, Clone, Eq, PartialEq)]
pub(crate) enum BindToplevelOutcome {
    Inert,
    Bound {
        toplevel_handle_id: ToplevelSessionHandleId,
        binding: ToplevelSessionBinding,
    },
}

/// Outcome of [`AppSessionRegistry::rename_toplevel`].
#[derive(Debug, Clone, Eq, PartialEq)]
pub(crate) enum RenameToplevelOutcome {
    Noop,
    Renamed {
        surface_id: WlSurfaceId,
        new_binding: ToplevelSessionBinding,
    },
}

/// Outcome of removing a single toplevel from a session.
#[derive(Debug, Clone, Eq, PartialEq)]
pub(crate) enum RemoveToplevelOutcome {
    Noop,
    Removed {
        removed_key: String,
        detached_surface: Option<WlSurfaceId>,
    },
}

/// Outcome of permanently removing an entire session (`session.remove()`).
#[derive(Debug, Clone, Eq, PartialEq)]
pub(crate) enum RemoveSessionOutcome {
    Noop,
    Removed {
        removed_keys: Vec<String>,
        detached_surfaces: Vec<WlSurfaceId>,
    },
}

/// Outcome of destroying a session handle or disconnecting its owning client.
#[derive(Debug, Clone, Default, Eq, PartialEq)]
pub(crate) struct DestroySessionOutcome {
    pub(crate) detached_surfaces: Vec<WlSurfaceId>,
    pub(crate) pruned_keys: Vec<String>,
}

/// Pure-Rust registry enforcing `xdg_session_manager_v1` and
/// `xx_session_manager_v1` invariants and persisting known app sessions to
/// `<state_dir>/app-sessions.json`.
#[derive(Debug)]
pub(crate) struct AppSessionRegistry {
    sessions: BTreeMap<String, AppSessionRecord>,
    dirty: bool,
    next_session_handle_id: u64,
    next_toplevel_handle_id: u64,
    active_sessions: HashMap<SessionHandleId, ActiveSessionHandle>,
    active_counts_by_client: HashMap<ClientId, usize>,
    active_owner_by_session_id: HashMap<String, SessionHandleId>,
    active_toplevel_handles: HashMap<ToplevelSessionHandleId, ActiveToplevelHandle>,
    live_toplevels: HashMap<WlSurfaceId, LiveToplevelBinding>,
    active_names_by_session: HashMap<String, HashMap<String, WlSurfaceId>>,
}

fn load_persisted_sessions(state_dir: &Path) -> BTreeMap<String, AppSessionRecord> {
    let path = state_dir.join(APP_SESSIONS_FILE_NAME);
    let bytes = match fs::read(&path) {
        Ok(bytes) => bytes,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return BTreeMap::new(),
        Err(err) => {
            warn!(
                path = %path.display(),
                "Failed to read app sessions store: {err}; starting with empty store.",
            );
            return BTreeMap::new();
        },
    };
    match AppSessionRegistry::from_json_bytes(&bytes) {
        Ok(sessions) => sessions,
        Err(err) => {
            warn!(
                path = %path.display(),
                "Ignoring corrupt app sessions store: {err}; starting with empty store.",
            );
            BTreeMap::new()
        },
    }
}

impl AppSessionRegistry {
    pub(crate) fn load_from_dir(state_dir: Option<&Path>) -> Self {
        let sessions = match state_dir {
            Some(dir) => load_persisted_sessions(dir),
            None => BTreeMap::new(),
        };
        Self {
            sessions,
            dirty: false,
            next_session_handle_id: 1,
            next_toplevel_handle_id: 1,
            active_sessions: HashMap::new(),
            active_counts_by_client: HashMap::new(),
            active_owner_by_session_id: HashMap::new(),
            active_toplevel_handles: HashMap::new(),
            live_toplevels: HashMap::new(),
            active_names_by_session: HashMap::new(),
        }
    }

    pub(crate) fn from_json_bytes(
        bytes: &[u8],
    ) -> serde_json::Result<BTreeMap<String, AppSessionRecord>> {
        let wire: SerializedAppSessionsFile = serde_json::from_slice(bytes)?;
        let mut candidates: Vec<(String, AppSessionRecord)> = wire
            .sessions
            .into_iter()
            .filter_map(|(session_id, record)| {
                if !state_dir::is_valid_app_session_id(&session_id) {
                    return None;
                }
                let toplevel_names: BTreeSet<String> = record
                    .toplevel_names
                    .into_iter()
                    .filter(|name| state_dir::is_valid_app_toplevel_name(&session_id, name))
                    .take(MAX_TOPLEVEL_NAMES_PER_APP_SESSION)
                    .collect();
                if toplevel_names.is_empty() {
                    return None;
                }
                Some((
                    session_id,
                    AppSessionRecord {
                        toplevel_names,
                        last_used_epoch_secs: record.last_used_epoch_secs,
                    },
                ))
            })
            .collect();
        // Prioritize most-recently-used sessions if a disk file exceeded caps.
        candidates.sort_by(|(sid1, r1), (sid2, r2)| {
            r2.last_used_epoch_secs
                .cmp(&r1.last_used_epoch_secs)
                .then_with(|| sid1.cmp(sid2))
        });
        let mut sessions = BTreeMap::new();
        let mut total_keys = 0usize;
        let mut total_bytes = 0usize;
        for (session_id, record) in candidates.into_iter().take(MAX_PERSISTED_APP_SESSIONS) {
            let mut bounded_names = BTreeSet::new();
            for name in record.toplevel_names {
                let key_len =
                    state_dir::APP_SESSION_KEY_PREFIX.len() + session_id.len() + 1 + name.len();
                if total_keys >= MAX_TOTAL_PERSISTED_APP_SESSION_KEYS
                    || total_bytes.saturating_add(key_len) > MAX_ACTIVE_APP_SESSION_KEYS_WIRE_BYTES
                {
                    break;
                }
                total_keys += 1;
                total_bytes += key_len;
                bounded_names.insert(name);
            }
            if !bounded_names.is_empty() {
                sessions.insert(
                    session_id,
                    AppSessionRecord {
                        toplevel_names: bounded_names,
                        last_used_epoch_secs: record.last_used_epoch_secs,
                    },
                );
            }
        }
        Ok(sessions)
    }

    pub(crate) fn to_json_bytes(&self) -> serde_json::Result<Vec<u8>> {
        let wire = SerializedAppSessionsFile {
            sessions: self.sessions.clone(),
        };
        serde_json::to_vec_pretty(&wire)
    }

    #[cfg(test)]
    pub(crate) fn save_to_dir(&self, state_dir: Option<&Path>) -> io::Result<()> {
        let Some(state_dir) = state_dir else {
            return Ok(());
        };
        let bytes = self
            .to_json_bytes()
            .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err))?;
        let path = state_dir.join(APP_SESSIONS_FILE_NAME);
        state_dir::write_private_file_atomic(&path, &bytes)
    }

    fn mark_dirty(&mut self) {
        self.dirty = true;
    }

    /// Serializes and clears the dirty flag when mutations have occurred since
    /// the last scheduled or synchronous flush.
    pub(crate) fn take_dirty_json_bytes(&mut self) -> Option<Vec<u8>> {
        if !self.dirty {
            return None;
        }
        self.dirty = false;
        match self.to_json_bytes() {
            Ok(bytes) => Some(bytes),
            Err(err) => {
                warn!("Failed to serialize wprsd app sessions: {err}.");
                None
            },
        }
    }

    /// Synchronously writes pending dirty mutations to `state_dir` (used by
    /// unit tests without an event loop).
    #[cfg(test)]
    pub(crate) fn flush_to_dir(&mut self, state_dir: &Path) -> io::Result<()> {
        if !self.dirty {
            return Ok(());
        }
        self.dirty = false;
        self.save_to_dir(Some(state_dir))
    }

    fn active_session_count_for_client(&self, client_id: ClientId) -> usize {
        self.active_counts_by_client
            .get(&client_id)
            .copied()
            .unwrap_or(0)
    }

    fn increment_active_client_count(&mut self, client_id: ClientId) {
        *self.active_counts_by_client.entry(client_id).or_insert(0) += 1;
    }

    fn decrement_active_client_count(&mut self, client_id: ClientId) {
        if let Some(count) = self.active_counts_by_client.get_mut(&client_id) {
            *count = count.saturating_sub(1);
            if *count == 0 {
                self.active_counts_by_client.remove(&client_id);
            }
        }
    }

    fn total_persisted_key_count_and_bytes(&self) -> (usize, usize) {
        let mut count = 0usize;
        let mut bytes = 0usize;
        for (sid, record) in &self.sessions {
            let prefix_len = state_dir::APP_SESSION_KEY_PREFIX.len() + sid.len() + 1;
            for name in &record.toplevel_names {
                count = count.saturating_add(1);
                bytes = bytes.saturating_add(prefix_len + name.len());
            }
        }
        (count, bytes)
    }

    fn allocate_session_handle_id(&mut self) -> SessionHandleId {
        let id = self.next_session_handle_id;
        self.next_session_handle_id = self
            .next_session_handle_id
            .checked_add(1)
            .expect("SessionHandleId counter overflowed u64");
        SessionHandleId(id)
    }

    fn allocate_toplevel_handle_id(&mut self) -> ToplevelSessionHandleId {
        let id = self.next_toplevel_handle_id;
        self.next_toplevel_handle_id = self
            .next_toplevel_handle_id
            .checked_add(1)
            .expect("ToplevelSessionHandleId counter overflowed u64");
        ToplevelSessionHandleId(id)
    }

    fn mint_unique_session_id(&self) -> String {
        loop {
            let sid = state_dir::format_id_128_hex(state_dir::mint_random_id_128([0u8; 16]));
            if !self.sessions.contains_key(&sid) {
                return sid;
            }
        }
    }

    fn detach_session_live_bindings(&mut self, handle_id: SessionHandleId) -> Vec<WlSurfaceId> {
        let mut detached_surfaces: Vec<WlSurfaceId> = self
            .live_toplevels
            .iter()
            .filter_map(|(&surface_id, binding)| {
                (binding.session_handle_id == handle_id).then_some(surface_id)
            })
            .collect();
        detached_surfaces.sort_unstable_by_key(|id| id.0);
        for &surface_id in &detached_surfaces {
            if let Some(binding) = self.live_toplevels.remove(&surface_id) {
                if let Some(names) = self.active_names_by_session.get_mut(&binding.session_id) {
                    if names.get(&binding.name) == Some(&surface_id) {
                        names.remove(&binding.name);
                    }
                    if names.is_empty() {
                        self.active_names_by_session.remove(&binding.session_id);
                    }
                }
                if let Some(th_id) = binding.toplevel_handle_id
                    && let Some(th) = self.active_toplevel_handles.get_mut(&th_id)
                {
                    th.inert = true;
                }
            }
        }
        for th in self.active_toplevel_handles.values_mut() {
            if th.session_handle_id == handle_id {
                th.inert = true;
            }
        }
        detached_surfaces
    }

    fn mark_session_handle_inert(&mut self, handle_id: SessionHandleId) -> Vec<WlSurfaceId> {
        let mut deactivated_client = None;
        if let Some(active) = self.active_sessions.get_mut(&handle_id) {
            if self.active_owner_by_session_id.get(&active.session_id) == Some(&handle_id) {
                self.active_owner_by_session_id.remove(&active.session_id);
            }
            if !active.inert {
                active.inert = true;
                deactivated_client = Some(active.client_id);
            }
        }
        if let Some(client_id) = deactivated_client {
            self.decrement_active_client_count(client_id);
        }
        self.detach_session_live_bindings(handle_id)
    }

    fn prune_stale_inactive_sessions_to_cap(
        &mut self,
        now_epoch_secs: u64,
        max_sessions: usize,
    ) -> Vec<String> {
        if self.active_owner_by_session_id.len() >= self.sessions.len() {
            return Vec::new();
        }
        let removed_session_ids: Vec<String> = self
            .sessions
            .iter()
            .filter(|&(sid, record)| {
                !self.active_owner_by_session_id.contains_key(sid)
                    && now_epoch_secs.saturating_sub(record.last_used_epoch_secs)
                        > APP_SESSION_TTL_SECS
            })
            .map(|(sid, _)| sid.clone())
            .collect();

        let mut pruned_keys = Vec::new();
        for sid in removed_session_ids {
            if let Some(record) = self.sessions.remove(&sid) {
                for name in record.toplevel_names {
                    pruned_keys.push(state_dir::format_app_session_key(&sid, &name));
                }
            }
        }

        while self.sessions.len() > max_sessions {
            let victim = self
                .sessions
                .iter()
                .filter(|(sid, _)| !self.active_owner_by_session_id.contains_key(*sid))
                .min_by(|(sid1, r1), (sid2, r2)| {
                    r1.last_used_epoch_secs
                        .cmp(&r2.last_used_epoch_secs)
                        .then_with(|| sid1.cmp(sid2))
                })
                .map(|(sid, _)| sid.clone());
            let Some(victim) = victim else {
                break;
            };
            if let Some(record) = self.sessions.remove(&victim) {
                for name in record.toplevel_names {
                    pruned_keys.push(state_dir::format_app_session_key(&victim, &name));
                }
            }
        }

        if !pruned_keys.is_empty() {
            pruned_keys.sort();
            self.mark_dirty();
        }
        pruned_keys
    }

    /// Prunes inactive persisted sessions expired past [`APP_SESSION_TTL_SECS`]
    /// or exceeding [`MAX_PERSISTED_APP_SESSIONS`], never evicting any session
    /// currently `in_use`.
    ///
    /// Returns the deterministic sorted list of `"app:<sid>:<name>"` keys whose
    /// sessions were pruned.
    pub(crate) fn prune_stale_inactive_sessions(&mut self, now_epoch_secs: u64) -> Vec<String> {
        self.prune_stale_inactive_sessions_to_cap(now_epoch_secs, MAX_PERSISTED_APP_SESSIONS)
    }

    /// Handles `xdg_session_manager_v1.get_session` and
    /// `xx_session_manager_v1.get_session`.
    pub(crate) fn get_session(
        &mut self,
        client_id: ClientId,
        protocol: SessionProtocol,
        _reason: SessionReason,
        requested_id: Option<&str>,
        now_epoch_secs: u64,
    ) -> std::result::Result<GetSessionOutcome, AppSessionError> {
        let validated_id = match requested_id {
            Some(req_id) if !state_dir::is_valid_session_string(req_id) => match protocol {
                SessionProtocol::Xdg => return Err(AppSessionError::InvalidSessionId),
                SessionProtocol::Xx => None,
            },
            Some(req_id) => Some(req_id),
            None => None,
        };

        if let Some(req_id) = validated_id
            && self.sessions.contains_key(req_id)
        {
            if let Some(&existing_handle_id) = self.active_owner_by_session_id.get(req_id) {
                let existing_client = self
                    .active_sessions
                    .get(&existing_handle_id)
                    .expect("active_owner_by_session_id entry must exist in active_sessions")
                    .client_id;
                if existing_client == client_id {
                    return Err(AppSessionError::InUse);
                }
            }
            if self.active_session_count_for_client(client_id) >= MAX_ACTIVE_APP_SESSIONS_PER_CLIENT
            {
                return Err(AppSessionError::LimitExceeded);
            }
            let mut replaced_handle = None;
            let mut detached_surfaces = Vec::new();
            if let Some(&existing_handle_id) = self.active_owner_by_session_id.get(req_id) {
                detached_surfaces = self.mark_session_handle_inert(existing_handle_id);
                replaced_handle = Some(existing_handle_id);
            }

            let session_id = req_id.to_owned();
            let handle_id = self.allocate_session_handle_id();
            self.active_sessions.insert(
                handle_id,
                ActiveSessionHandle {
                    session_id: session_id.clone(),
                    client_id,
                    protocol,
                    inert: false,
                },
            );
            self.increment_active_client_count(client_id);
            self.active_owner_by_session_id
                .insert(session_id.clone(), handle_id);
            self.sessions
                .get_mut(&session_id)
                .expect("restored session_id must exist in sessions")
                .last_used_epoch_secs = now_epoch_secs;
            let pruned_keys = self.prune_stale_inactive_sessions(now_epoch_secs);
            self.mark_dirty();
            return Ok(GetSessionOutcome::Restored {
                handle_id,
                session_id,
                replaced_handle,
                detached_surfaces,
                pruned_keys,
            });
        }

        if self.active_session_count_for_client(client_id) >= MAX_ACTIVE_APP_SESSIONS_PER_CLIENT {
            return Err(AppSessionError::LimitExceeded);
        }
        // Evict expired or oldest LRU inactive sessions to make room for one
        // new session; if all `MAX_PERSISTED_APP_SESSIONS` slots are actively
        // held, reject instead of growing unboundedly.
        let mut pruned_keys = if self.sessions.len() >= MAX_PERSISTED_APP_SESSIONS {
            self.prune_stale_inactive_sessions_to_cap(
                now_epoch_secs,
                MAX_PERSISTED_APP_SESSIONS.saturating_sub(1),
            )
        } else {
            Vec::new()
        };
        if self.sessions.len() >= MAX_PERSISTED_APP_SESSIONS {
            return Err(AppSessionError::LimitExceeded);
        }

        let session_id = self.mint_unique_session_id();
        let handle_id = self.allocate_session_handle_id();
        self.sessions.insert(
            session_id.clone(),
            AppSessionRecord {
                toplevel_names: BTreeSet::new(),
                last_used_epoch_secs: now_epoch_secs,
            },
        );
        self.active_sessions.insert(
            handle_id,
            ActiveSessionHandle {
                session_id: session_id.clone(),
                client_id,
                protocol,
                inert: false,
            },
        );
        self.increment_active_client_count(client_id);
        self.active_owner_by_session_id
            .insert(session_id.clone(), handle_id);
        let extra_pruned = self.prune_stale_inactive_sessions(now_epoch_secs);
        if !extra_pruned.is_empty() {
            pruned_keys.extend(extra_pruned);
            pruned_keys.sort();
        }
        self.mark_dirty();
        Ok(GetSessionOutcome::Created {
            handle_id,
            session_id,
            pruned_keys,
        })
    }

    /// Handles `xdg_session_v1.add_toplevel` and `xx_session_v1.add_toplevel`.
    pub(crate) fn add_toplevel(
        &mut self,
        handle_id: SessionHandleId,
        surface_id: WlSurfaceId,
        name: String,
        now_epoch_secs: u64,
    ) -> std::result::Result<BindToplevelOutcome, AppSessionError> {
        let Some(active) = self.active_sessions.get(&handle_id) else {
            return Ok(BindToplevelOutcome::Inert);
        };
        if active.inert {
            return Ok(BindToplevelOutcome::Inert);
        }
        let session_id = active.session_id.clone();
        let protocol = active.protocol;

        if !state_dir::is_valid_app_toplevel_name(&session_id, &name) {
            return Err(AppSessionError::InvalidName);
        }
        if self.live_toplevels.contains_key(&surface_id) {
            return Err(AppSessionError::AlreadyAdded);
        }
        let name_active = self
            .active_names_by_session
            .get(&session_id)
            .is_some_and(|names| names.contains_key(&name));
        let name_persisted = self
            .sessions
            .get(&session_id)
            .is_some_and(|rec| rec.toplevel_names.contains(&name));
        if name_active || name_persisted {
            return Err(AppSessionError::NameInUse);
        }

        let key = state_dir::format_app_session_key(&session_id, &name);
        let session_name_count = self
            .sessions
            .get(&session_id)
            .expect("active session must exist in sessions")
            .toplevel_names
            .len();
        let (total_keys, total_bytes) = self.total_persisted_key_count_and_bytes();
        if session_name_count >= MAX_TOPLEVEL_NAMES_PER_APP_SESSION
            || total_keys >= MAX_TOTAL_PERSISTED_APP_SESSION_KEYS
            || total_bytes.saturating_add(key.len()) > MAX_ACTIVE_APP_SESSION_KEYS_WIRE_BYTES
        {
            return Err(AppSessionError::LimitExceeded);
        }

        let record = self
            .sessions
            .get_mut(&session_id)
            .expect("active session must exist in sessions");
        record.toplevel_names.insert(name.clone());
        record.last_used_epoch_secs = now_epoch_secs;

        let toplevel_handle_id = self.allocate_toplevel_handle_id();
        self.active_toplevel_handles.insert(
            toplevel_handle_id,
            ActiveToplevelHandle {
                session_handle_id: handle_id,
                surface_id,
                inert: false,
            },
        );
        self.active_names_by_session
            .entry(session_id.clone())
            .or_default()
            .insert(name.clone(), surface_id);
        self.live_toplevels.insert(
            surface_id,
            LiveToplevelBinding {
                session_handle_id: handle_id,
                toplevel_handle_id: Some(toplevel_handle_id),
                session_id,
                name,
                protocol,
                mode: ToplevelSessionMode::Add,
                pending_restore_ack: false,
                ever_synced_to_client: false,
            },
        );
        self.mark_dirty();
        Ok(BindToplevelOutcome::Bound {
            toplevel_handle_id,
            binding: ToplevelSessionBinding {
                key,
                mode: ToplevelSessionMode::Add,
            },
        })
    }

    /// Handles `xdg_session_v1.restore_toplevel` and
    /// `xx_session_v1.restore_toplevel`.
    pub(crate) fn restore_toplevel(
        &mut self,
        handle_id: SessionHandleId,
        surface_id: WlSurfaceId,
        name: String,
        has_committed: bool,
        now_epoch_secs: u64,
    ) -> std::result::Result<BindToplevelOutcome, AppSessionError> {
        let Some(active) = self.active_sessions.get(&handle_id) else {
            return Ok(BindToplevelOutcome::Inert);
        };
        if active.inert {
            return Ok(BindToplevelOutcome::Inert);
        }
        let session_id = active.session_id.clone();
        let protocol = active.protocol;

        if !state_dir::is_valid_app_toplevel_name(&session_id, &name) {
            return Err(AppSessionError::InvalidName);
        }
        if has_committed {
            return Err(AppSessionError::AlreadyMapped);
        }
        if self.live_toplevels.contains_key(&surface_id) {
            return Err(AppSessionError::AlreadyAdded);
        }
        let name_active = self
            .active_names_by_session
            .get(&session_id)
            .is_some_and(|names| names.contains_key(&name));
        if name_active {
            return Err(AppSessionError::NameInUse);
        }

        let key = state_dir::format_app_session_key(&session_id, &name);
        let (was_known, session_name_count) = {
            let record = self
                .sessions
                .get(&session_id)
                .expect("active session must exist in sessions");
            (
                record.toplevel_names.contains(&name),
                record.toplevel_names.len(),
            )
        };
        if !was_known {
            let (total_keys, total_bytes) = self.total_persisted_key_count_and_bytes();
            if session_name_count >= MAX_TOPLEVEL_NAMES_PER_APP_SESSION
                || total_keys >= MAX_TOTAL_PERSISTED_APP_SESSION_KEYS
                || total_bytes.saturating_add(key.len()) > MAX_ACTIVE_APP_SESSION_KEYS_WIRE_BYTES
            {
                return Err(AppSessionError::LimitExceeded);
            }
        }

        let record = self
            .sessions
            .get_mut(&session_id)
            .expect("active session must exist in sessions");
        let (mode, pending_restore_ack) = if was_known {
            (ToplevelSessionMode::Restore, true)
        } else {
            record.toplevel_names.insert(name.clone());
            (ToplevelSessionMode::Add, false)
        };
        record.last_used_epoch_secs = now_epoch_secs;

        let toplevel_handle_id = self.allocate_toplevel_handle_id();
        self.active_toplevel_handles.insert(
            toplevel_handle_id,
            ActiveToplevelHandle {
                session_handle_id: handle_id,
                surface_id,
                inert: false,
            },
        );
        self.active_names_by_session
            .entry(session_id.clone())
            .or_default()
            .insert(name.clone(), surface_id);
        self.live_toplevels.insert(
            surface_id,
            LiveToplevelBinding {
                session_handle_id: handle_id,
                toplevel_handle_id: Some(toplevel_handle_id),
                session_id,
                name,
                protocol,
                mode,
                pending_restore_ack,
                ever_synced_to_client: false,
            },
        );
        self.mark_dirty();
        Ok(BindToplevelOutcome::Bound {
            toplevel_handle_id,
            binding: ToplevelSessionBinding { key, mode },
        })
    }

    /// Returns the owning active [`SessionHandleId`] for a non-inert
    /// `xdg_toplevel_session_v1` handle so protocol errors on `rename` can be
    /// posted on the parent `xdg_session_v1`.
    pub(crate) fn session_handle_for_toplevel_handle(
        &self,
        handle_id: ToplevelSessionHandleId,
    ) -> Option<SessionHandleId> {
        let th = self.active_toplevel_handles.get(&handle_id)?;
        if th.inert {
            return None;
        }
        Some(th.session_handle_id)
    }

    /// Handles `xdg_toplevel_session_v1.rename`.
    pub(crate) fn rename_toplevel(
        &mut self,
        toplevel_handle_id: ToplevelSessionHandleId,
        new_name: String,
        now_epoch_secs: u64,
    ) -> std::result::Result<RenameToplevelOutcome, AppSessionError> {
        let Some(th) = self.active_toplevel_handles.get(&toplevel_handle_id) else {
            return Ok(RenameToplevelOutcome::Noop);
        };
        if th.inert {
            return Ok(RenameToplevelOutcome::Noop);
        }
        let surface_id = th.surface_id;
        let Some(binding) = self.live_toplevels.get(&surface_id) else {
            return Ok(RenameToplevelOutcome::Noop);
        };
        let session_id = binding.session_id.clone();
        let old_name = binding.name.clone();

        if !state_dir::is_valid_app_toplevel_name(&session_id, &new_name) {
            return Err(AppSessionError::InvalidName);
        }
        if old_name == new_name {
            return Ok(RenameToplevelOutcome::Noop);
        }
        let name_active = self
            .active_names_by_session
            .get(&session_id)
            .is_some_and(|names| names.contains_key(&new_name));
        let name_persisted = self
            .sessions
            .get(&session_id)
            .is_some_and(|rec| rec.toplevel_names.contains(&new_name));
        if name_active || name_persisted {
            return Err(AppSessionError::NameInUse);
        }

        let extra_bytes = new_name.len().saturating_sub(old_name.len());
        if extra_bytes > 0 {
            let (_, total_bytes) = self.total_persisted_key_count_and_bytes();
            if total_bytes.saturating_add(extra_bytes) > MAX_ACTIVE_APP_SESSION_KEYS_WIRE_BYTES {
                return Err(AppSessionError::LimitExceeded);
            }
        }

        let record = self
            .sessions
            .get_mut(&session_id)
            .expect("active session must exist in sessions");
        record.toplevel_names.remove(&old_name);
        record.toplevel_names.insert(new_name.clone());
        record.last_used_epoch_secs = now_epoch_secs;

        let names = self
            .active_names_by_session
            .entry(session_id.clone())
            .or_default();
        names.remove(&old_name);
        names.insert(new_name.clone(), surface_id);

        let binding = self
            .live_toplevels
            .get_mut(&surface_id)
            .expect("checked live_toplevels entry must exist");
        binding.name = new_name.clone();
        let mode = binding.mode;
        let new_binding = ToplevelSessionBinding {
            key: state_dir::format_app_session_key(&session_id, &new_name),
            mode,
        };
        self.mark_dirty();
        Ok(RenameToplevelOutcome::Renamed {
            surface_id,
            new_binding,
        })
    }

    /// Handles `xdg_session_v1.remove_toplevel(name)`.
    pub(crate) fn remove_toplevel_by_name(
        &mut self,
        handle_id: SessionHandleId,
        name: &str,
        now_epoch_secs: u64,
    ) -> std::result::Result<RemoveToplevelOutcome, AppSessionError> {
        let Some(active) = self.active_sessions.get(&handle_id) else {
            return Ok(RemoveToplevelOutcome::Noop);
        };
        if active.inert {
            return Ok(RemoveToplevelOutcome::Noop);
        }
        let session_id = active.session_id.clone();

        if !state_dir::is_valid_app_toplevel_name(&session_id, name) {
            return Err(AppSessionError::InvalidName);
        }

        let removed_from_persisted = self.sessions.get_mut(&session_id).is_some_and(|rec| {
            let removed = rec.toplevel_names.remove(name);
            if removed {
                rec.last_used_epoch_secs = now_epoch_secs;
            }
            removed
        });

        let detached_surface =
            if let Some(names) = self.active_names_by_session.get_mut(&session_id) {
                let surface_id = names.remove(name);
                let remove_entry = names.is_empty();
                if remove_entry {
                    self.active_names_by_session.remove(&session_id);
                }
                surface_id
            } else {
                None
            };

        if let Some(surface_id) = detached_surface
            && let Some(binding) = self.live_toplevels.remove(&surface_id)
            && let Some(th_id) = binding.toplevel_handle_id
            && let Some(th) = self.active_toplevel_handles.get_mut(&th_id)
        {
            th.inert = true;
        }

        if !removed_from_persisted && detached_surface.is_none() {
            return Ok(RemoveToplevelOutcome::Noop);
        }

        let removed_key = state_dir::format_app_session_key(&session_id, name);
        self.mark_dirty();
        Ok(RemoveToplevelOutcome::Removed {
            removed_key,
            detached_surface,
        })
    }

    /// Handles `xx_toplevel_session_v1.remove()`.
    pub(crate) fn remove_toplevel_by_handle(
        &mut self,
        toplevel_handle_id: ToplevelSessionHandleId,
        now_epoch_secs: u64,
    ) -> RemoveToplevelOutcome {
        let Some(th) = self.active_toplevel_handles.remove(&toplevel_handle_id) else {
            return RemoveToplevelOutcome::Noop;
        };
        if th.inert {
            return RemoveToplevelOutcome::Noop;
        }
        let surface_id = th.surface_id;
        let Some(binding) = self.live_toplevels.remove(&surface_id) else {
            return RemoveToplevelOutcome::Noop;
        };
        if let Some(names) = self.active_names_by_session.get_mut(&binding.session_id) {
            if names.get(&binding.name) == Some(&surface_id) {
                names.remove(&binding.name);
            }
            if names.is_empty() {
                self.active_names_by_session.remove(&binding.session_id);
            }
        }
        if let Some(rec) = self.sessions.get_mut(&binding.session_id) {
            rec.toplevel_names.remove(&binding.name);
            rec.last_used_epoch_secs = now_epoch_secs;
        }
        let removed_key = state_dir::format_app_session_key(&binding.session_id, &binding.name);
        self.mark_dirty();
        RemoveToplevelOutcome::Removed {
            removed_key,
            detached_surface: Some(surface_id),
        }
    }

    /// Handles `xdg_toplevel_session_v1.destroy()` and
    /// `xx_toplevel_session_v1.destroy()` (and `Dispatch::destroyed`).
    ///
    /// Per both protocol specs, destroying the toplevel-session handle object
    /// has no effect on window management of the associated toplevel: the
    /// surface remains bound in `live_toplevels` and persisted in `sessions`.
    pub(crate) fn destroy_toplevel_handle(&mut self, toplevel_handle_id: ToplevelSessionHandleId) {
        let Some(th) = self.active_toplevel_handles.remove(&toplevel_handle_id) else {
            return;
        };
        if th.inert {
            return;
        }
        if let Some(binding) = self.live_toplevels.get_mut(&th.surface_id)
            && binding.toplevel_handle_id == Some(toplevel_handle_id)
        {
            binding.toplevel_handle_id = None;
            binding.pending_restore_ack = false;
        }
    }

    /// Handles `xdg_session_v1.remove()` and `xx_session_v1.remove()`.
    pub(crate) fn remove_session(&mut self, handle_id: SessionHandleId) -> RemoveSessionOutcome {
        let Some(active) = self.active_sessions.remove(&handle_id) else {
            return RemoveSessionOutcome::Noop;
        };
        if active.inert {
            return RemoveSessionOutcome::Noop;
        }
        self.decrement_active_client_count(active.client_id);
        if self.active_owner_by_session_id.get(&active.session_id) == Some(&handle_id) {
            self.active_owner_by_session_id.remove(&active.session_id);
        }
        let detached_surfaces = self.detach_session_live_bindings(handle_id);
        let mut removed_keys = Vec::new();
        if let Some(record) = self.sessions.remove(&active.session_id) {
            for name in record.toplevel_names {
                removed_keys.push(state_dir::format_app_session_key(&active.session_id, &name));
            }
        }
        self.mark_dirty();
        RemoveSessionOutcome::Removed {
            removed_keys,
            detached_surfaces,
        }
    }

    /// Handles `xdg_session_v1.destroy()`, `xx_session_v1.destroy()`, and
    /// implicit resource teardown on client disconnect.
    ///
    /// Preserves non-empty `session.toplevel_names`, deletes empty sessions,
    /// and prunes stale inactive sessions without ever evicting `in_use`
    /// sessions.
    pub(crate) fn destroy_session(
        &mut self,
        handle_id: SessionHandleId,
        now_epoch_secs: u64,
    ) -> DestroySessionOutcome {
        let Some(active) = self.active_sessions.remove(&handle_id) else {
            return DestroySessionOutcome::default();
        };
        if active.inert {
            return DestroySessionOutcome::default();
        }
        self.decrement_active_client_count(active.client_id);
        if self.active_owner_by_session_id.get(&active.session_id) == Some(&handle_id) {
            self.active_owner_by_session_id.remove(&active.session_id);
        }
        let detached_surfaces = self.detach_session_live_bindings(handle_id);
        let mut removed_empty = false;
        if let Some(record) = self.sessions.get(&active.session_id)
            && record.toplevel_names.is_empty()
        {
            self.sessions.remove(&active.session_id);
            removed_empty = true;
        }
        let pruned_keys = self.prune_stale_inactive_sessions(now_epoch_secs);
        if removed_empty && pruned_keys.is_empty() {
            self.mark_dirty();
        }
        DestroySessionOutcome {
            detached_surfaces,
            pruned_keys,
        }
    }

    /// Releases every active session handle owned by `client_id` on client
    /// disconnect, preserving non-empty sessions while pruning empty and stale
    /// inactive sessions.
    #[cfg(test)]
    pub(crate) fn on_client_disconnected(
        &mut self,
        client_id: ClientId,
        now_epoch_secs: u64,
    ) -> DestroySessionOutcome {
        let mut handle_ids: Vec<SessionHandleId> = self
            .active_sessions
            .iter()
            .filter_map(|(&hid, active)| (active.client_id == client_id).then_some(hid))
            .collect();
        handle_ids.sort_unstable();
        let mut combined = DestroySessionOutcome::default();
        for handle_id in handle_ids {
            let outcome = self.destroy_session(handle_id, now_epoch_secs);
            combined.detached_surfaces.extend(outcome.detached_surfaces);
            combined.pruned_keys.extend(outcome.pruned_keys);
        }
        combined.detached_surfaces.sort_unstable_by_key(|id| id.0);
        combined.pruned_keys.sort();
        combined
    }

    /// Handles `xdg_toplevel` destruction.
    ///
    /// Per `xx-session-management-v1.xml`, surfaces bound to an active
    /// `xx_session_v1` are automatically removed from the session when a live
    /// client explicitly calls `xdg_toplevel.destroy` (`client_still_alive ==
    /// true`). On abrupt client crash/disconnect (`client_still_alive ==
    /// false`), after `xx_session_v1.destroy`, or under staging
    /// `xdg_session_v1`, only the live surface binding is detached while the
    /// persisted entry stays intact.
    pub(crate) fn on_toplevel_destroyed(
        &mut self,
        surface_id: WlSurfaceId,
        client_still_alive: bool,
        now_epoch_secs: u64,
    ) -> Option<String> {
        let binding = self.live_toplevels.remove(&surface_id)?;
        if let Some(names) = self.active_names_by_session.get_mut(&binding.session_id) {
            if names.get(&binding.name) == Some(&surface_id) {
                names.remove(&binding.name);
            }
            if names.is_empty() {
                self.active_names_by_session.remove(&binding.session_id);
            }
        }
        if let Some(th_id) = binding.toplevel_handle_id
            && let Some(th) = self.active_toplevel_handles.get_mut(&th_id)
        {
            th.inert = true;
        }
        let session_still_active = self
            .active_sessions
            .get(&binding.session_handle_id)
            .is_some_and(|s| !s.inert);
        if binding.protocol == SessionProtocol::Xx && client_still_alive && session_still_active {
            if let Some(rec) = self.sessions.get_mut(&binding.session_id) {
                rec.toplevel_names.remove(&binding.name);
                rec.last_used_epoch_secs = now_epoch_secs;
            }
            let removed_key = state_dir::format_app_session_key(&binding.session_id, &binding.name);
            self.mark_dirty();
            return Some(removed_key);
        }
        None
    }

    /// Returns the wire [`ToplevelSessionBinding`] for `surface_id` during a
    /// live commit or reconnect sync.
    ///
    /// Once a `ToplevelSessionMode::Add` binding has been transmitted to a
    /// connected `wprsc` (`mark_synced == true`), subsequent reconnect syncs
    /// emit `ToplevelSessionMode::Restore` so the window restores its saved
    /// host placement across `wprsc` detach/reattach instead of wiping it.
    pub(crate) fn binding_for_wire(
        &mut self,
        surface_id: WlSurfaceId,
        mark_synced: bool,
    ) -> Option<ToplevelSessionBinding> {
        let binding = self.live_toplevels.get_mut(&surface_id)?;
        let mode = if binding.mode == ToplevelSessionMode::Add && !binding.ever_synced_to_client {
            ToplevelSessionMode::Add
        } else {
            ToplevelSessionMode::Restore
        };
        if mark_synced {
            binding.ever_synced_to_client = true;
        }
        Some(ToplevelSessionBinding {
            key: state_dir::format_app_session_key(&binding.session_id, &binding.name),
            mode,
        })
    }

    /// Marks `surface_id`'s live binding as having been sent to a connected
    /// `wprsc` (used after sending `SetSessionBinding` on an already-committed
    /// toplevel).
    pub(crate) fn mark_binding_synced(&mut self, surface_id: WlSurfaceId) {
        if let Some(binding) = self.live_toplevels.get_mut(&surface_id) {
            binding.ever_synced_to_client = true;
        }
    }

    /// Consumes `pending_restore_ack` on `surface_id`'s initial configure,
    /// returning the live [`ToplevelSessionHandleId`] to emit `restored` on
    /// only when `host_restored` is `true` and a restore was pending.
    pub(crate) fn take_restore_ack_handle(
        &mut self,
        surface_id: WlSurfaceId,
        host_restored: bool,
    ) -> Option<ToplevelSessionHandleId> {
        let binding = self.live_toplevels.get_mut(&surface_id)?;
        if !binding.pending_restore_ack {
            return None;
        }
        binding.pending_restore_ack = false;
        host_restored
            .then_some(binding.toplevel_handle_id)
            .flatten()
    }

    /// Clears `pending_restore_ack` without emitting a fake `restored` event
    /// (used for headless initial configure while detached).
    pub(crate) fn clear_pending_restore_ack(&mut self, surface_id: WlSurfaceId) {
        if let Some(binding) = self.live_toplevels.get_mut(&surface_id) {
            binding.pending_restore_ack = false;
        }
    }

    pub(crate) fn all_persisted_app_keys_bounded(
        &self,
        max_keys: usize,
        max_bytes: usize,
    ) -> Vec<String> {
        let mut ordered_sessions: Vec<(&String, &AppSessionRecord)> =
            self.sessions.iter().collect();
        ordered_sessions.sort_by(|(sid1, r1), (sid2, r2)| {
            r2.last_used_epoch_secs
                .cmp(&r1.last_used_epoch_secs)
                .then_with(|| sid1.cmp(sid2))
        });
        let mut keys = Vec::new();
        let mut total_bytes = 0usize;
        for (sid, record) in ordered_sessions {
            let prefix_len = state_dir::APP_SESSION_KEY_PREFIX.len() + sid.len() + 1;
            for name in &record.toplevel_names {
                let key_len = prefix_len.saturating_add(name.len());
                if keys.len() >= max_keys || total_bytes.saturating_add(key_len) > max_bytes {
                    break;
                }
                total_bytes += key_len;
                keys.push(state_dir::format_app_session_key(sid, name));
            }
            if keys.len() >= max_keys {
                break;
            }
        }
        keys.sort();
        keys
    }

    /// Returns the deterministic sorted list of persisted
    /// `"app:<session_id>:<name>"` keys currently retained by `wprsd`, strictly
    /// bounded by [`MAX_TOTAL_PERSISTED_APP_SESSION_KEYS`] and
    /// [`MAX_ACTIVE_APP_SESSION_KEYS_WIRE_BYTES`] so `Request::ActiveAppSessionKeys`
    /// never exceeds wire object framing limits.
    pub(crate) fn all_persisted_app_keys(&self) -> Vec<String> {
        self.all_persisted_app_keys_bounded(
            MAX_TOTAL_PERSISTED_APP_SESSION_KEYS,
            MAX_ACTIVE_APP_SESSION_KEYS_WIRE_BYTES,
        )
    }

    #[cfg(test)]
    pub(crate) fn persisted_session_count(&self) -> usize {
        self.sessions.len()
    }

    #[cfg(test)]
    pub(crate) fn persisted_names(&self, session_id: &str) -> Option<&BTreeSet<String>> {
        self.sessions
            .get(session_id)
            .map(|record| &record.toplevel_names)
    }

    #[cfg(test)]
    pub(crate) fn is_session_in_use(&self, session_id: &str) -> bool {
        self.active_owner_by_session_id.contains_key(session_id)
    }

    #[cfg(test)]
    pub(crate) fn has_live_binding(&self, surface_id: WlSurfaceId) -> bool {
        self.live_toplevels.contains_key(&surface_id)
    }

    #[cfg(test)]
    pub(crate) fn insert_persisted_for_test(
        &mut self,
        session_id: String,
        record: AppSessionRecord,
    ) {
        self.sessions.insert(session_id, record);
    }
}

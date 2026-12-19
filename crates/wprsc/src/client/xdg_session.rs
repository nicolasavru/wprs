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

//! Host `xdg_session_manager_v1` / `xx_session_manager_v1` client wrappers,
//! pure-Rust persisted session store, key reconciliation helpers, and dynamic
//! registry handler for `wprsc`.

use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::collections::HashSet;
use std::fs;
use std::fs::DirBuilder;
use std::fs::OpenOptions;
use std::io;
use std::mem;
use std::os::unix::fs::DirBuilderExt;
use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;

use nix::errno::Errno;
use nix::fcntl::Flock;
use nix::fcntl::FlockArg;
use serde_derive::Deserialize;
use serde_derive::Serialize;
use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::QueueHandle;
use smithay_client_toolkit::reexports::client::globals::GlobalList;
use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_toplevel::XdgToplevel;
use smithay_client_toolkit::registry::RegistryHandler;
use smithay_client_toolkit::registry::RegistryState;
use wayland_protocols_experimental::session_management::v1::client::xx_session_manager_v1::Reason as XxReason;
use wayland_protocols_experimental::session_management::v1::client::xx_session_manager_v1::XxSessionManagerV1;
use wayland_protocols_experimental::session_management::v1::client::xx_session_v1::XxSessionV1;
use wayland_protocols_experimental::session_management::v1::client::xx_toplevel_session_v1::XxToplevelSessionV1;
use wprs_protocol::prelude::*;
use wprs_protocol::serialization::ClientId;
use wprs_protocol::serialization::wayland::WlSurfaceId;
use wprs_protocol::state_dir;

use crate::client::WprsClientState;
use crate::xdg_session_protocol::client::xdg_session_manager_v1::Reason as XdgReason;
use crate::xdg_session_protocol::client::xdg_session_manager_v1::XdgSessionManagerV1;
use crate::xdg_session_protocol::client::xdg_session_v1::XdgSessionV1;
use crate::xdg_session_protocol::client::xdg_toplevel_session_v1::XdgToplevelSessionV1;

#[cfg(test)]
#[path = "xdg_session_tests.rs"]
mod tests;

/// Namespace prefix for `wprsc`-native per-surface session keys inside the host
/// `xdg_session_v1`.
pub(crate) const SURFACE_SESSION_KEY_PREFIX: &str = "surf:";

/// Maximum number of `(remote_host_id, desktop_env)` sessions persisted in
/// `<state_dir>/host-sessions.json` before evicting the least-recently-used
/// inactive entries.
pub(crate) const MAX_PERSISTED_HOST_SESSIONS: usize = 64;

/// Time-to-live (90 days) for inactive persisted host sessions before pruning.
pub(crate) const HOST_SESSION_TTL_SECS: u64 = 90 * 24 * 60 * 60;

const HOST_SESSIONS_FILE_NAME: &str = "host-sessions.json";
const HOST_SESSIONS_LOCK_FILE_NAME: &str = "host-sessions.lock";

/// Pending key-scoped updates merged into `<state_dir>/host-sessions.json`
/// under an exclusive advisory `flock`.
pub(crate) type HostSessionWriteBatch = BTreeMap<HostSessionKey, (HostSessionEntry, u64)>;

/// Normalizes `$XDG_CURRENT_DESKTOP` for use in [`HostSessionKey`].
pub(crate) fn normalize_desktop_env(raw: &str) -> String {
    raw.trim().to_owned()
}

pub(crate) use state_dir::is_app_session_key;
pub(crate) use state_dir::is_valid_session_string;
pub(crate) use state_dir::unix_epoch_secs_now;

/// Formats a `wprsc`-native toplevel session key for `(server_instance_id, surface_id)`.
pub(crate) fn format_surface_session_key(
    server_instance_id: [u8; 16],
    surface_id: WlSurfaceId,
) -> String {
    format!(
        "{SURFACE_SESSION_KEY_PREFIX}{}:{}",
        state_dir::format_id_128_hex(server_instance_id),
        surface_id.0,
    )
}

/// Returns whether `key` belongs to `wprsc`'s `"surf:"` toplevel key namespace.
pub(crate) fn is_surface_session_key(key: &str) -> bool {
    key.starts_with(SURFACE_SESSION_KEY_PREFIX)
}

/// Returns the deterministic sorted list of stale `"surf:..."` keys present in
/// `persisted` that are absent from `live`, ignoring non-`"surf:"` keys.
pub(crate) fn reconcile_surface_session_keys(
    persisted: &BTreeSet<String>,
    live: &HashSet<String>,
) -> Vec<String> {
    persisted
        .iter()
        .filter(|key| is_surface_session_key(key) && !live.contains(key.as_str()))
        .cloned()
        .collect()
}

/// Returns the deterministic sorted list of stale `"app:..."` keys present in
/// `persisted` that are absent from `authoritative`, ignoring non-`"app:"`
/// keys.
pub(crate) fn reconcile_app_session_keys(
    persisted: &BTreeSet<String>,
    authoritative: &HashSet<String>,
) -> Vec<String> {
    persisted
        .iter()
        .filter(|key| is_app_session_key(key) && !authoritative.contains(key.as_str()))
        .cloned()
        .collect()
}

/// Composite lookup key identifying one host compositor session for a given
/// remote `wprsd` host and local desktop environment.
#[derive(Debug, Clone, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub(crate) struct HostSessionKey {
    pub(crate) remote_host_id: String,
    pub(crate) desktop_env: String,
}

impl HostSessionKey {
    pub(crate) fn new(remote_host_id: [u8; 16], desktop_env: &str) -> Self {
        Self {
            remote_host_id: state_dir::format_id_128_hex(remote_host_id),
            desktop_env: normalize_desktop_env(desktop_env),
        }
    }
}

/// Persisted metadata for one host `xdg_session_v1`.
#[derive(Debug, Clone, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub(crate) struct HostSessionEntry {
    pub(crate) session_id: String,
    pub(crate) last_used_epoch_secs: u64,
    pub(crate) tracked_surf_keys: BTreeSet<String>,
    pub(crate) tracked_app_keys: BTreeSet<String>,
}

#[derive(Debug, Clone, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(default)]
struct SerializedHostSessionRecord {
    remote_host_id: String,
    desktop_env: String,
    session_id: String,
    last_used_epoch_secs: u64,
    tracked_surf_keys: BTreeSet<String>,
    tracked_app_keys: BTreeSet<String>,
}

#[derive(Debug, Clone, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(default)]
struct SerializedHostSessionStore {
    entries: Vec<SerializedHostSessionRecord>,
}

/// Pure-Rust store of persisted host `xdg_session_v1` IDs and tracked
/// `"surf:..."` toplevel keys backed by `<state_dir>/host-sessions.json`.
#[derive(Debug, Clone, Default, Eq, PartialEq)]
pub(crate) struct HostSessionStore {
    entries: BTreeMap<HostSessionKey, HostSessionEntry>,
}

impl HostSessionStore {
    pub(crate) fn load_from_dir(state_dir: Option<&Path>) -> Self {
        let Some(state_dir) = state_dir else {
            return Self::default();
        };
        let path = state_dir.join(HOST_SESSIONS_FILE_NAME);
        let bytes = match fs::read(&path) {
            Ok(bytes) => bytes,
            Err(err) if err.kind() == io::ErrorKind::NotFound => return Self::default(),
            Err(err) => {
                warn!(
                    path = %path.display(),
                    "Failed to read host session store: {err}; starting with empty store.",
                );
                return Self::default();
            },
        };
        match Self::from_json_bytes(&bytes) {
            Ok(store) => store,
            Err(err) => {
                warn!(
                    path = %path.display(),
                    "Ignoring corrupt host session store: {err}; starting with empty store.",
                );
                Self::default()
            },
        }
    }

    pub(crate) fn from_json_bytes(bytes: &[u8]) -> serde_json::Result<Self> {
        let wire: SerializedHostSessionStore = serde_json::from_slice(bytes)?;
        let mut entries: BTreeMap<HostSessionKey, HostSessionEntry> = BTreeMap::new();
        for record in wire.entries {
            let Some(host_id) =
                state_dir::parse_id_128_hex(&record.remote_host_id).filter(|id| *id != [0u8; 16])
            else {
                continue;
            };
            if !is_valid_session_string(&record.session_id) {
                continue;
            }
            let key = HostSessionKey::new(host_id, &record.desktop_env);
            let tracked_surf_keys: BTreeSet<String> = record
                .tracked_surf_keys
                .into_iter()
                .filter(|k| is_valid_session_string(k))
                .collect();
            let tracked_app_keys: BTreeSet<String> = record
                .tracked_app_keys
                .into_iter()
                .filter(|k| is_valid_session_string(k))
                .collect();
            let entry = HostSessionEntry {
                session_id: record.session_id,
                last_used_epoch_secs: record.last_used_epoch_secs,
                tracked_surf_keys,
                tracked_app_keys,
            };
            match entries.get(&key) {
                Some(existing) if existing.last_used_epoch_secs > entry.last_used_epoch_secs => {},
                _ => {
                    entries.insert(key, entry);
                },
            }
        }
        Ok(Self { entries })
    }

    pub(crate) fn to_json_bytes(&self) -> serde_json::Result<Vec<u8>> {
        let wire = SerializedHostSessionStore {
            entries: self
                .entries
                .iter()
                .map(|(key, entry)| SerializedHostSessionRecord {
                    remote_host_id: key.remote_host_id.clone(),
                    desktop_env: key.desktop_env.clone(),
                    session_id: entry.session_id.clone(),
                    last_used_epoch_secs: entry.last_used_epoch_secs,
                    tracked_surf_keys: entry.tracked_surf_keys.clone(),
                    tracked_app_keys: entry.tracked_app_keys.clone(),
                })
                .collect(),
        };
        serde_json::to_vec_pretty(&wire)
    }

    /// Acquires an exclusive advisory `flock` on `<state_dir>/host-sessions.lock`,
    /// re-reads `<state_dir>/host-sessions.json`, merges ONLY the keys in
    /// `updates` (preserving all other hosts and desktop environments), prunes
    /// expired/excess inactive entries, and writes atomically.
    pub(crate) fn save_merged_entries_to_dir(
        state_dir: &Path,
        updates: &HostSessionWriteBatch,
    ) -> io::Result<()> {
        if updates.is_empty() {
            return Ok(());
        }
        DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(state_dir)?;
        fs::set_permissions(state_dir, fs::Permissions::from_mode(0o700))?;

        let lock_path = state_dir.join(HOST_SESSIONS_LOCK_FILE_NAME);
        let mut lock_file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .mode(0o600)
            .open(&lock_path)?;
        lock_file.set_permissions(fs::Permissions::from_mode(0o600))?;
        let _lock = loop {
            match Flock::lock(lock_file, FlockArg::LockExclusive) {
                Ok(locked) => break locked,
                Err((file, Errno::EINTR)) => lock_file = file,
                Err((_, err)) => return Err(io::Error::from(err)),
            }
        };

        let mut disk_store = Self::load_from_dir(Some(state_dir));
        let mut max_now = 0u64;
        for (key, (entry, now_epoch_secs)) in updates {
            max_now = max_now.max(*now_epoch_secs);
            disk_store.entries.insert(key.clone(), entry.clone());
        }
        disk_store.prune_stale_entries_keeping(max_now, |key| updates.contains_key(key));

        let bytes = disk_store
            .to_json_bytes()
            .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err))?;
        let path = state_dir.join(HOST_SESSIONS_FILE_NAME);
        state_dir::write_private_file_atomic(&path, &bytes)
    }

    #[cfg(test)]
    pub(crate) fn save_key_to_dir(
        &self,
        state_dir: Option<&Path>,
        key: &HostSessionKey,
        now_epoch_secs: u64,
    ) -> io::Result<()> {
        let Some(state_dir) = state_dir else {
            return Ok(());
        };
        let Some(entry) = self.entries.get(key) else {
            return Ok(());
        };
        let mut updates = HostSessionWriteBatch::new();
        updates.insert(key.clone(), (entry.clone(), now_epoch_secs));
        Self::save_merged_entries_to_dir(state_dir, &updates)
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    pub(crate) fn get(&self, key: &HostSessionKey) -> Option<&HostSessionEntry> {
        self.entries.get(key)
    }

    pub(crate) fn session_id(&self, key: &HostSessionKey) -> Option<&str> {
        self.entries.get(key).map(|entry| entry.session_id.as_str())
    }

    fn prune_stale_entries_keeping(
        &mut self,
        now_epoch_secs: u64,
        is_protected: impl Fn(&HostSessionKey) -> bool,
    ) -> bool {
        let before = self.entries.len();
        self.entries.retain(|key, entry| {
            is_protected(key)
                || now_epoch_secs.saturating_sub(entry.last_used_epoch_secs)
                    <= HOST_SESSION_TTL_SECS
        });
        while self.entries.len() > MAX_PERSISTED_HOST_SESSIONS {
            let victim = self
                .entries
                .iter()
                .filter(|(key, _)| !is_protected(key))
                .min_by(|(k1, e1), (k2, e2)| {
                    e1.last_used_epoch_secs
                        .cmp(&e2.last_used_epoch_secs)
                        .then_with(|| k1.cmp(k2))
                })
                .map(|(k, _)| k.clone());
            let Some(victim) = victim else {
                break;
            };
            self.entries.remove(&victim);
        }
        self.entries.len() != before
    }

    /// Removes entries expired past [`HOST_SESSION_TTL_SECS`] and evicts oldest
    /// LRU entries above [`MAX_PERSISTED_HOST_SESSIONS`], never evicting
    /// `active_key`.
    pub(crate) fn prune_stale_entries(
        &mut self,
        now_epoch_secs: u64,
        active_key: Option<&HostSessionKey>,
    ) -> bool {
        self.prune_stale_entries_keeping(now_epoch_secs, |key| active_key == Some(key))
    }

    /// Records a newly created host session, resetting `tracked_surf_keys` and
    /// `tracked_app_keys` to only the keys already registered on this live
    /// session and pruning stale remote-host entries.
    pub(crate) fn record_created(
        &mut self,
        key: HostSessionKey,
        session_id: String,
        active_surf_keys: BTreeSet<String>,
        active_app_keys: BTreeSet<String>,
        now_epoch_secs: u64,
    ) {
        self.entries.insert(
            key.clone(),
            HostSessionEntry {
                session_id,
                last_used_epoch_secs: now_epoch_secs,
                tracked_surf_keys: active_surf_keys,
                tracked_app_keys: active_app_keys,
            },
        );
        self.prune_stale_entries(now_epoch_secs, Some(&key));
    }

    /// Touches `last_used_epoch_secs` on a restored host session and prunes
    /// stale remote-host entries while preserving its reconciled
    /// `tracked_surf_keys` and `tracked_app_keys`.
    pub(crate) fn record_restored(
        &mut self,
        key: &HostSessionKey,
        session_id: &str,
        active_surf_keys: &BTreeSet<String>,
        active_app_keys: &BTreeSet<String>,
        now_epoch_secs: u64,
    ) {
        match self.entries.get_mut(key) {
            Some(entry) => {
                entry.session_id = session_id.to_owned();
                entry.last_used_epoch_secs = now_epoch_secs;
                for active in active_surf_keys {
                    entry.tracked_surf_keys.insert(active.clone());
                }
                for active in active_app_keys {
                    entry.tracked_app_keys.insert(active.clone());
                }
            },
            None => {
                self.entries.insert(
                    key.clone(),
                    HostSessionEntry {
                        session_id: session_id.to_owned(),
                        last_used_epoch_secs: now_epoch_secs,
                        tracked_surf_keys: active_surf_keys.clone(),
                        tracked_app_keys: active_app_keys.clone(),
                    },
                );
            },
        }
        self.prune_stale_entries(now_epoch_secs, Some(key));
    }

    /// Inserts a newly registered `"surf:..."` key into an existing persisted
    /// entry for `key`, returning `true` when the store changed.
    pub(crate) fn insert_tracked_surface_key(
        &mut self,
        key: &HostSessionKey,
        surf_key: String,
        now_epoch_secs: u64,
    ) -> bool {
        let Some(entry) = self.entries.get_mut(key) else {
            return false;
        };
        let inserted = entry.tracked_surf_keys.insert(surf_key);
        if inserted {
            entry.last_used_epoch_secs = now_epoch_secs;
        }
        inserted
    }

    /// Removes a closed `"surf:..."` key from `key`'s persisted entry,
    /// returning `true` when the key was present.
    pub(crate) fn remove_tracked_surface_key(
        &mut self,
        key: &HostSessionKey,
        surf_key: &str,
    ) -> bool {
        self.entries
            .get_mut(key)
            .is_some_and(|entry| entry.tracked_surf_keys.remove(surf_key))
    }

    /// Inserts a newly registered `"app:..."` key into an existing persisted
    /// entry for `key`, returning `true` when the store changed.
    pub(crate) fn insert_tracked_app_key(
        &mut self,
        key: &HostSessionKey,
        app_key: String,
        now_epoch_secs: u64,
    ) -> bool {
        let Some(entry) = self.entries.get_mut(key) else {
            return false;
        };
        let inserted = entry.tracked_app_keys.insert(app_key);
        if inserted {
            entry.last_used_epoch_secs = now_epoch_secs;
        }
        inserted
    }

    /// Removes an explicitly deleted `"app:..."` key from `key`'s persisted
    /// entry, returning `true` when the key was present.
    pub(crate) fn remove_tracked_app_key(&mut self, key: &HostSessionKey, app_key: &str) -> bool {
        self.entries
            .get_mut(key)
            .is_some_and(|entry| entry.tracked_app_keys.remove(app_key))
    }

    /// Reconciles `key`'s persisted `"surf:..."` keys against `live_surf_keys`,
    /// returning `(stale_keys_to_remove, store_modified)`.
    pub(crate) fn reconcile_surface_keys(
        &mut self,
        key: &HostSessionKey,
        live_surf_keys: &HashSet<String>,
        now_epoch_secs: u64,
    ) -> (Vec<String>, bool) {
        let Some(entry) = self.entries.get_mut(key) else {
            return (Vec::new(), false);
        };
        let stale = reconcile_surface_session_keys(&entry.tracked_surf_keys, live_surf_keys);
        let mut modified = false;
        for key in &stale {
            if entry.tracked_surf_keys.remove(key) {
                modified = true;
            }
        }
        for live in live_surf_keys {
            if is_surface_session_key(live) && entry.tracked_surf_keys.insert(live.clone()) {
                modified = true;
            }
        }
        if modified {
            entry.last_used_epoch_secs = now_epoch_secs;
        }
        (stale, modified)
    }

    /// Reconciles `key`'s persisted `"app:..."` keys against `wprsd`'s
    /// authoritative `authoritative_app_keys` (and currently mapped
    /// `live_app_keys`), returning `(stale_keys_to_remove, store_modified)`.
    pub(crate) fn reconcile_app_keys(
        &mut self,
        key: &HostSessionKey,
        authoritative_app_keys: &HashSet<String>,
        live_app_keys: &HashSet<String>,
        now_epoch_secs: u64,
    ) -> (Vec<String>, bool) {
        let Some(entry) = self.entries.get_mut(key) else {
            return (Vec::new(), false);
        };
        let stale = reconcile_app_session_keys(&entry.tracked_app_keys, authoritative_app_keys);
        let mut modified = false;
        for stale_key in &stale {
            if entry.tracked_app_keys.remove(stale_key) {
                modified = true;
            }
        }
        for live in live_app_keys {
            if is_app_session_key(live)
                && authoritative_app_keys.contains(live.as_str())
                && entry.tracked_app_keys.insert(live.clone())
            {
                modified = true;
            }
        }
        if modified {
            entry.last_used_epoch_secs = now_epoch_secs;
        }
        (stale, modified)
    }
}

/// Which host Wayland session-management protocol `wprsc` bound.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum HostSessionProtocol {
    /// Staging `xdg_session_manager_v1` (preferred when both globals exist).
    Xdg,
    /// Experimental `xx_session_manager_v1` fallback (e.g. KWin 6.x).
    Xx,
}

#[derive(Debug)]
enum HostSessionManagerProxy {
    Xdg(XdgSessionManagerV1),
    Xx(XxSessionManagerV1),
}

#[derive(Debug)]
enum HostSessionProxy {
    Xdg(XdgSessionV1),
    Xx(XxSessionV1),
}

#[derive(Copy, Clone)]
pub(crate) enum HostSessionProxyRef<'a> {
    Xdg(&'a XdgSessionV1),
    Xx(&'a XxSessionV1),
}

#[derive(Debug)]
enum HostToplevelSessionProxy {
    Xdg(XdgToplevelSessionV1),
    Xx(XxToplevelSessionV1),
}

#[derive(Copy, Clone)]
pub(crate) enum HostToplevelSessionProxyRef<'a> {
    Xdg(&'a XdgToplevelSessionV1),
    Xx(&'a XxToplevelSessionV1),
}

/// User data attached to each host `xdg_toplevel_session_v1` /
/// `xx_toplevel_session_v1` proxy so `Event::Restored` routes back to the
/// owning remote toplevel.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) struct HostXdgToplevelSessionData {
    pub(crate) client_id: ClientId,
    pub(crate) surface_id: WlSurfaceId,
}

/// RAII wrapper around a host `xdg_toplevel_session_v1` or
/// `xx_toplevel_session_v1` proxy that sends `destroy` (never `remove`) on
/// drop so saved placement persists across `wprsc` detach or exit.
///
/// Must always be declared ahead of `local_window` on [`super::RemoteXdgToplevel`]
/// so toplevel-session teardown strictly precedes `xdg_toplevel.destroy()` and
/// `wl_surface.destroy()`.
#[derive(Debug)]
pub(crate) struct HostXdgToplevelSession {
    proxy: Option<HostToplevelSessionProxy>,
    name: String,
}

impl HostXdgToplevelSession {
    pub(crate) fn matches_proxy(&self, other: HostToplevelSessionProxyRef<'_>) -> bool {
        match (self.proxy.as_ref(), other) {
            (Some(HostToplevelSessionProxy::Xdg(a)), HostToplevelSessionProxyRef::Xdg(b)) => a == b,
            (Some(HostToplevelSessionProxy::Xx(a)), HostToplevelSessionProxyRef::Xx(b)) => a == b,
            _ => false,
        }
    }

    pub(crate) fn name(&self) -> &str {
        &self.name
    }

    /// Consumes the toplevel session handle for a genuinely closed remote
    /// window: sends `xx_toplevel_session_v1.remove()` on experimental `xx`
    /// sessions (which lack `session.remove_toplevel`), or `destroy()` on
    /// staging `xdg` sessions (where the caller sends `session.remove_toplevel`).
    pub(crate) fn remove_and_destroy(mut self) -> String {
        match self.proxy.take() {
            Some(HostToplevelSessionProxy::Xdg(proxy)) => proxy.destroy(),
            Some(HostToplevelSessionProxy::Xx(proxy)) => proxy.remove(),
            None => {},
        }
        mem::take(&mut self.name)
    }
}

impl Drop for HostXdgToplevelSession {
    fn drop(&mut self) {
        match self.proxy.take() {
            Some(HostToplevelSessionProxy::Xdg(proxy)) => proxy.destroy(),
            Some(HostToplevelSessionProxy::Xx(proxy)) => proxy.destroy(),
            None => {},
        }
    }
}

/// Lifecycle state of an active host [`HostXdgSession`].
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) enum HostSessionLifecycle {
    /// `get_session` was issued; awaiting `created` or `restored`.
    Pending,
    /// Host compositor created a new empty session and delivered `session_id`.
    Created,
    /// Host compositor restored an existing session.
    Restored,
}

/// RAII wrapper around the single active host `xdg_session_v1` /
/// `xx_session_v1` proxy.
///
/// Always sends `destroy()` (NEVER `remove()`) on drop so host compositor
/// window placement survives `wprsc` detach, exit, and local reboot.
#[derive(Debug)]
pub(crate) struct HostXdgSession {
    proxy: HostSessionProxy,
    key: HostSessionKey,
    session_id: Option<String>,
    lifecycle: HostSessionLifecycle,
    active_names: HashSet<String>,
}

impl HostXdgSession {
    pub(crate) fn matches_proxy(&self, other: HostSessionProxyRef<'_>) -> bool {
        match (&self.proxy, other) {
            (HostSessionProxy::Xdg(a), HostSessionProxyRef::Xdg(b)) => a == b,
            (HostSessionProxy::Xx(a), HostSessionProxyRef::Xx(b)) => a == b,
            _ => false,
        }
    }

    pub(crate) fn protocol(&self) -> HostSessionProtocol {
        match self.proxy {
            HostSessionProxy::Xdg(_) => HostSessionProtocol::Xdg,
            HostSessionProxy::Xx(_) => HostSessionProtocol::Xx,
        }
    }

    pub(crate) fn is_pending(&self) -> bool {
        self.lifecycle == HostSessionLifecycle::Pending
    }

    pub(crate) fn key(&self) -> &HostSessionKey {
        &self.key
    }

    pub(crate) fn session_id(&self) -> Option<&str> {
        self.session_id.as_deref()
    }

    pub(crate) fn active_surface_keys(&self) -> BTreeSet<String> {
        self.active_names
            .iter()
            .filter(|name| is_surface_session_key(name))
            .cloned()
            .collect()
    }

    pub(crate) fn active_app_keys(&self) -> BTreeSet<String> {
        self.active_names
            .iter()
            .filter(|name| is_app_session_key(name))
            .cloned()
            .collect()
    }

    pub(crate) fn is_active_name(&self, name: &str) -> bool {
        self.active_names.contains(name)
    }

    /// Calls `add_toplevel` on an already-configured or mapped host toplevel,
    /// issuing `remove_toplevel(name)` first on staging `xdg_session_v1` so any
    /// stale persisted entry on this host cannot trigger `name_in_use`.
    pub(crate) fn add_toplevel(
        &mut self,
        toplevel: &XdgToplevel,
        name: String,
        udata: HostXdgToplevelSessionData,
        qh: &QueueHandle<WprsClientState>,
    ) -> Option<HostXdgToplevelSession> {
        if !is_valid_session_string(&name) {
            warn!(name = %name, "Skipping invalid host session toplevel key.");
            return None;
        }
        if !self.active_names.insert(name.clone()) {
            warn!(
                name = %name,
                "Skipping duplicate add_toplevel for already-active host session key.",
            );
            return None;
        }
        let proxy =
            match &self.proxy {
                HostSessionProxy::Xdg(session) => {
                    // Clear any stale persisted entry on this host compositor
                    // before `add_toplevel` so cross-laptop or post-crash reuse
                    // never hits `name_in_use`.
                    session.remove_toplevel(name.clone());
                    HostToplevelSessionProxy::Xdg(session.add_toplevel(
                        toplevel,
                        name.clone(),
                        qh,
                        udata,
                    ))
                },
                HostSessionProxy::Xx(session) => HostToplevelSessionProxy::Xx(
                    session.add_toplevel(toplevel, name.clone(), qh, udata),
                ),
            };
        Some(HostXdgToplevelSession {
            proxy: Some(proxy),
            name,
        })
    }

    /// Renames `toplevel_session` to `new_name`.
    ///
    /// On staging `xdg_session_v1`, clears any stale persisted entry for
    /// `new_name` first and issues `xdg_toplevel_session_v1.rename`. On
    /// experimental `xx_session_v1` (which lacks `rename`), removes the old
    /// `xx_toplevel_session_v1` handle and re-adds the toplevel under
    /// `new_name`. Returns the previous name when renamed.
    pub(crate) fn rename_toplevel(
        &mut self,
        toplevel_session: &mut HostXdgToplevelSession,
        toplevel: &XdgToplevel,
        new_name: String,
        udata: HostXdgToplevelSessionData,
        qh: &QueueHandle<WprsClientState>,
    ) -> Option<String> {
        if !is_valid_session_string(&new_name) {
            warn!(name = %new_name, "Skipping invalid host session rename target.");
            return None;
        }
        if toplevel_session.name == new_name {
            return None;
        }
        if self.active_names.contains(&new_name) {
            warn!(
                name = %new_name,
                "Skipping host session rename onto already-active key.",
            );
            return None;
        }
        match (&self.proxy, &mut toplevel_session.proxy) {
            (HostSessionProxy::Xdg(session), Some(HostToplevelSessionProxy::Xdg(ts_proxy))) => {
                session.remove_toplevel(new_name.clone());
                ts_proxy.rename(new_name.clone());
            },
            (HostSessionProxy::Xx(session), slot @ Some(HostToplevelSessionProxy::Xx(_))) => {
                if let Some(HostToplevelSessionProxy::Xx(old_proxy)) = slot.take() {
                    old_proxy.remove();
                }
                *slot = Some(HostToplevelSessionProxy::Xx(session.add_toplevel(
                    toplevel,
                    new_name.clone(),
                    qh,
                    udata,
                )));
            },
            _ => return None,
        }
        let old_name = mem::replace(&mut toplevel_session.name, new_name.clone());
        self.active_names.remove(&old_name);
        self.active_names.insert(new_name);
        Some(old_name)
    }

    /// Calls `restore_toplevel` strictly prior to initial `wl_surface.commit()`,
    /// guarding against duplicate `name_in_use` on the live session.
    pub(crate) fn restore_toplevel(
        &mut self,
        toplevel: &XdgToplevel,
        name: String,
        udata: HostXdgToplevelSessionData,
        qh: &QueueHandle<WprsClientState>,
    ) -> Option<HostXdgToplevelSession> {
        if !is_valid_session_string(&name) {
            warn!(name = %name, "Skipping invalid host session toplevel key.");
            return None;
        }
        if !self.active_names.insert(name.clone()) {
            warn!(
                name = %name,
                "Skipping duplicate restore_toplevel for already-active host session key.",
            );
            return None;
        }
        let proxy = match &self.proxy {
            HostSessionProxy::Xdg(session) => HostToplevelSessionProxy::Xdg(
                session.restore_toplevel(toplevel, name.clone(), qh, udata),
            ),
            HostSessionProxy::Xx(session) => HostToplevelSessionProxy::Xx(
                session.restore_toplevel(toplevel, name.clone(), qh, udata),
            ),
        };
        Some(HostXdgToplevelSession {
            proxy: Some(proxy),
            name,
        })
    }

    /// Releases `name` from `active_names` when a local toplevel handle is torn
    /// down without calling `remove_toplevel` (e.g., `wprsd` restart teardown).
    pub(crate) fn release_active_name(&mut self, name: &str) {
        self.active_names.remove(name);
    }

    /// Removes `name` from `active_names` and, on staging `xdg_session_v1`,
    /// sends `remove_toplevel(name)` to purge saved compositor state for a
    /// closed remote window (`xx_session_v1` has no session-level
    /// `remove_toplevel`; live closures send `xx_toplevel_session_v1.remove`).
    pub(crate) fn remove_toplevel(&mut self, name: &str) {
        self.active_names.remove(name);
        if is_valid_session_string(name)
            && let HostSessionProxy::Xdg(session) = &self.proxy
        {
            session.remove_toplevel(name.to_owned());
        }
    }

    pub(crate) fn on_created(&mut self, session_id: String) -> bool {
        if self.lifecycle != HostSessionLifecycle::Pending {
            return false;
        }
        self.session_id = Some(session_id);
        self.lifecycle = HostSessionLifecycle::Created;
        true
    }

    pub(crate) fn on_restored(&mut self) -> bool {
        if self.lifecycle != HostSessionLifecycle::Pending {
            return false;
        }
        self.lifecycle = HostSessionLifecycle::Restored;
        true
    }
}

impl Drop for HostXdgSession {
    fn drop(&mut self) {
        match &self.proxy {
            HostSessionProxy::Xdg(session) => session.destroy(),
            HostSessionProxy::Xx(session) => session.destroy(),
        }
    }
}

// TODO: Switch to `smithay-client-toolkit`'s built-in wrapper once
// `smithay-client-toolkit` adds `xdg_session_manager_v1` support (verified
// absent in 0.21.1).
/// Bound host `xdg_session_manager_v1` (preferred) or `xx_session_manager_v1`
/// (fallback) global with RAII `destroy()` on drop and dynamic registry
/// attach/remove support.
#[derive(Debug)]
pub(crate) struct HostXdgSessionManager {
    global_name: u32,
    manager: HostSessionManagerProxy,
}

impl HostXdgSessionManager {
    pub(crate) fn bind(globals: &GlobalList, qh: &QueueHandle<WprsClientState>) -> Option<Self> {
        let (xdg_name, xx_name) = globals.contents().with_list(|list| {
            let xdg = list
                .iter()
                .find(|g| g.interface == XdgSessionManagerV1::interface().name)
                .map(|g| g.name);
            let xx = list
                .iter()
                .find(|g| g.interface == XxSessionManagerV1::interface().name)
                .map(|g| g.name);
            (xdg, xx)
        });
        if let Some(global_name) = xdg_name {
            match globals.bind::<XdgSessionManagerV1, _, _>(qh, 1..=1, ()) {
                Ok(manager) => {
                    return Some(Self {
                        global_name,
                        manager: HostSessionManagerProxy::Xdg(manager),
                    });
                },
                Err(err) => {
                    warn!("xdg_session_manager_v1 is not available: {err}");
                },
            }
        }
        if let Some(global_name) = xx_name {
            match globals.bind::<XxSessionManagerV1, _, _>(qh, 1..=1, ()) {
                Ok(manager) => {
                    return Some(Self {
                        global_name,
                        manager: HostSessionManagerProxy::Xx(manager),
                    });
                },
                Err(err) => {
                    warn!("xx_session_manager_v1 is not available: {err}");
                },
            }
        }
        debug!("Neither xdg_session_manager_v1 nor xx_session_manager_v1 is available.");
        None
    }

    pub(crate) fn bind_runtime(
        registry: &RegistryState,
        qh: &QueueHandle<WprsClientState>,
        name: u32,
        protocol: HostSessionProtocol,
    ) -> Option<Self> {
        match protocol {
            HostSessionProtocol::Xdg => {
                match registry.bind_specific::<XdgSessionManagerV1, _, _>(qh, name, 1..=1, ()) {
                    Ok(manager) => Some(Self {
                        global_name: name,
                        manager: HostSessionManagerProxy::Xdg(manager),
                    }),
                    Err(err) => {
                        warn!(name, "Failed to bind runtime xdg_session_manager_v1: {err}");
                        None
                    },
                }
            },
            HostSessionProtocol::Xx => {
                match registry.bind_specific::<XxSessionManagerV1, _, _>(qh, name, 1..=1, ()) {
                    Ok(manager) => Some(Self {
                        global_name: name,
                        manager: HostSessionManagerProxy::Xx(manager),
                    }),
                    Err(err) => {
                        warn!(name, "Failed to bind runtime xx_session_manager_v1: {err}");
                        None
                    },
                }
            },
        }
    }

    pub(crate) fn global_name(&self) -> u32 {
        self.global_name
    }

    pub(crate) fn protocol(&self) -> HostSessionProtocol {
        match self.manager {
            HostSessionManagerProxy::Xdg(_) => HostSessionProtocol::Xdg,
            HostSessionManagerProxy::Xx(_) => HostSessionProtocol::Xx,
        }
    }

    pub(crate) fn open_session(
        &self,
        key: HostSessionKey,
        persisted_session_id: Option<String>,
        qh: &QueueHandle<WprsClientState>,
    ) -> HostXdgSession {
        let session_id = persisted_session_id.filter(|sid| is_valid_session_string(sid));
        let proxy = match &self.manager {
            HostSessionManagerProxy::Xdg(manager) => {
                let reason = if session_id.is_some() {
                    XdgReason::SessionRestore
                } else {
                    XdgReason::Launch
                };
                HostSessionProxy::Xdg(manager.get_session(reason, session_id.clone(), qh, ()))
            },
            HostSessionManagerProxy::Xx(manager) => {
                let reason = if session_id.is_some() {
                    XxReason::SessionRestore
                } else {
                    XxReason::Launch
                };
                HostSessionProxy::Xx(manager.get_session(reason, session_id.clone(), qh, ()))
            },
        };
        HostXdgSession {
            proxy,
            key,
            session_id,
            lifecycle: HostSessionLifecycle::Pending,
            active_names: HashSet::new(),
        }
    }
}

impl Drop for HostXdgSessionManager {
    fn drop(&mut self) {
        match &self.manager {
            HostSessionManagerProxy::Xdg(manager) => manager.destroy(),
            HostSessionManagerProxy::Xx(manager) => manager.destroy(),
        }
    }
}

impl RegistryHandler<WprsClientState> for HostXdgSessionManager {
    fn new_global(
        data: &mut WprsClientState,
        _conn: &Connection,
        qh: &QueueHandle<WprsClientState>,
        name: u32,
        interface: &str,
        _version: u32,
    ) {
        if interface == XdgSessionManagerV1::interface().name {
            data.on_xdg_session_manager_global_added(qh, name, HostSessionProtocol::Xdg);
        } else if interface == XxSessionManagerV1::interface().name {
            data.on_xdg_session_manager_global_added(qh, name, HostSessionProtocol::Xx);
        }
    }

    fn remove_global(
        data: &mut WprsClientState,
        _conn: &Connection,
        _qh: &QueueHandle<WprsClientState>,
        name: u32,
        interface: &str,
    ) {
        if interface == XdgSessionManagerV1::interface().name
            || interface == XxSessionManagerV1::interface().name
        {
            data.on_xdg_session_manager_global_removed(name);
        }
    }
}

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

//! Host `xdg_session_manager_v1` client wrappers, pure-Rust persisted session
//! store, key reconciliation helpers, and dynamic registry handler for `wprsc`.

use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::collections::HashSet;
use std::fs;
use std::io;
use std::path::Path;

use serde_derive::Deserialize;
use serde_derive::Serialize;
use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::QueueHandle;
use smithay_client_toolkit::reexports::client::globals::GlobalList;
use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_toplevel::XdgToplevel;
use smithay_client_toolkit::registry::RegistryHandler;
use smithay_client_toolkit::registry::RegistryState;
use wprs_proto::prelude::*;
use wprs_proto::serialization::ClientId;
use wprs_proto::serialization::wayland::WlSurfaceId;
use wprs_proto::state_dir;

use crate::client::WprsClientState;
use crate::xdg_session_protocol::client::xdg_session_manager_v1::Reason;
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

    pub(crate) fn save_to_dir(&self, state_dir: Option<&Path>) -> io::Result<()> {
        let Some(state_dir) = state_dir else {
            return Ok(());
        };
        let bytes = self
            .to_json_bytes()
            .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err))?;
        let path = state_dir.join(HOST_SESSIONS_FILE_NAME);
        state_dir::write_private_file_atomic(&path, &bytes)
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    #[cfg(test)]
    pub(crate) fn get(&self, key: &HostSessionKey) -> Option<&HostSessionEntry> {
        self.entries.get(key)
    }

    pub(crate) fn session_id(&self, key: &HostSessionKey) -> Option<&str> {
        self.entries.get(key).map(|entry| entry.session_id.as_str())
    }

    /// Removes entries expired past [`HOST_SESSION_TTL_SECS`] and evicts oldest
    /// LRU entries above [`MAX_PERSISTED_HOST_SESSIONS`], never evicting
    /// `active_key`.
    pub(crate) fn prune_stale_entries(
        &mut self,
        now_epoch_secs: u64,
        active_key: Option<&HostSessionKey>,
    ) -> bool {
        let before = self.entries.len();
        self.entries.retain(|key, entry| {
            active_key == Some(key)
                || now_epoch_secs.saturating_sub(entry.last_used_epoch_secs)
                    <= HOST_SESSION_TTL_SECS
        });
        while self.entries.len() > MAX_PERSISTED_HOST_SESSIONS {
            let victim = self
                .entries
                .iter()
                .filter(|(key, _)| active_key != Some(*key))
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

/// User data attached to each host `xdg_toplevel_session_v1` proxy so
/// `Event::Restored` routes back to the owning remote toplevel.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) struct HostXdgToplevelSessionData {
    pub(crate) client_id: ClientId,
    pub(crate) surface_id: WlSurfaceId,
}

/// RAII wrapper around a host `xdg_toplevel_session_v1` proxy that sends
/// `destroy` (never `remove_toplevel`) on drop so saved placement persists
/// across `wprsc` detach or exit.
///
/// Must always be declared ahead of `local_window` on [`super::RemoteXdgToplevel`]
/// so `xdg_toplevel_session_v1.destroy()` strictly precedes
/// `xdg_toplevel.destroy()` and `wl_surface.destroy()`.
#[derive(Debug)]
pub(crate) struct HostXdgToplevelSession {
    proxy: XdgToplevelSessionV1,
    name: String,
}

impl HostXdgToplevelSession {
    pub(crate) fn proxy(&self) -> &XdgToplevelSessionV1 {
        &self.proxy
    }

    pub(crate) fn name(&self) -> &str {
        &self.name
    }
}

impl Drop for HostXdgToplevelSession {
    fn drop(&mut self) {
        self.proxy.destroy();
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

/// RAII wrapper around the single active host `xdg_session_v1` proxy.
///
/// Always sends `xdg_session_v1.destroy()` (NEVER `remove()`) on drop so host
/// compositor window placement survives `wprsc` detach, exit, and local reboot.
#[derive(Debug)]
pub(crate) struct HostXdgSession {
    proxy: XdgSessionV1,
    key: HostSessionKey,
    session_id: Option<String>,
    lifecycle: HostSessionLifecycle,
    active_names: HashSet<String>,
}

impl HostXdgSession {
    pub(crate) fn proxy(&self) -> &XdgSessionV1 {
        &self.proxy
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

    /// Calls `xdg_session_v1.add_toplevel` after first issuing
    /// `remove_toplevel(name)` so any stale persisted entry on this host
    /// compositor cannot trigger `xdg_session_v1::Error::NameInUse`.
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
        // Clear any stale persisted entry on this host compositor before
        // `add_toplevel` so cross-laptop or post-crash reuse never hits
        // `name_in_use`.
        self.proxy.remove_toplevel(name.clone());
        let proxy = self.proxy.add_toplevel(toplevel, name.clone(), qh, udata);
        Some(HostXdgToplevelSession { proxy, name })
    }

    /// Renames `toplevel_session` to `new_name` via
    /// `xdg_toplevel_session_v1.rename`, clearing any stale persisted entry for
    /// `new_name` first so cross-laptop reuse cannot trigger `name_in_use`.
    ///
    /// Returns the previous name when renamed.
    pub(crate) fn rename_toplevel(
        &mut self,
        toplevel_session: &mut HostXdgToplevelSession,
        new_name: String,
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
        self.proxy.remove_toplevel(new_name.clone());
        toplevel_session.proxy.rename(new_name.clone());
        let old_name = std::mem::replace(&mut toplevel_session.name, new_name.clone());
        self.active_names.remove(&old_name);
        self.active_names.insert(new_name);
        Some(old_name)
    }

    /// Calls `xdg_session_v1.restore_toplevel` strictly prior to initial
    /// `wl_surface.commit()`, guarding against duplicate `name_in_use` on the
    /// live session.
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
        let proxy = self
            .proxy
            .restore_toplevel(toplevel, name.clone(), qh, udata);
        Some(HostXdgToplevelSession { proxy, name })
    }

    /// Releases `name` from `active_names` when a local toplevel handle is torn
    /// down without calling `remove_toplevel` (e.g., `wprsd` restart teardown).
    pub(crate) fn release_active_name(&mut self, name: &str) {
        self.active_names.remove(name);
    }

    /// Removes `name` from `active_names` and sends
    /// `xdg_session_v1.remove_toplevel(name)` to purge saved compositor state
    /// for a closed remote window.
    pub(crate) fn remove_toplevel(&mut self, name: &str) {
        self.active_names.remove(name);
        if is_valid_session_string(name) {
            self.proxy.remove_toplevel(name.to_owned());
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
        self.proxy.destroy();
    }
}

// TODO: Switch to `smithay-client-toolkit`'s built-in wrapper once
// `smithay-client-toolkit` adds `xdg_session_manager_v1` support (verified
// absent in 0.21.1).
/// Bound host `xdg_session_manager_v1` (v1) global with RAII `destroy()` on
/// drop and dynamic registry attach/remove support.
#[derive(Debug)]
pub(crate) struct HostXdgSessionManager {
    global_name: u32,
    manager: XdgSessionManagerV1,
}

impl HostXdgSessionManager {
    pub(crate) fn bind(globals: &GlobalList, qh: &QueueHandle<WprsClientState>) -> Option<Self> {
        let global_name = globals.contents().with_list(|list| {
            list.iter()
                .find(|g| g.interface == XdgSessionManagerV1::interface().name)
                .map(|g| g.name)
        });
        let Some(global_name) = global_name else {
            debug!("xdg_session_manager_v1 is not available.");
            return None;
        };
        match globals.bind::<XdgSessionManagerV1, _, _>(qh, 1..=1, ()) {
            Ok(manager) => Some(Self {
                global_name,
                manager,
            }),
            Err(err) => {
                warn!("xdg_session_manager_v1 is not available: {err}");
                None
            },
        }
    }

    pub(crate) fn bind_runtime(
        registry: &RegistryState,
        qh: &QueueHandle<WprsClientState>,
        name: u32,
    ) -> Option<Self> {
        match registry.bind_specific::<XdgSessionManagerV1, _, _>(qh, name, 1..=1, ()) {
            Ok(manager) => Some(Self {
                global_name: name,
                manager,
            }),
            Err(err) => {
                warn!(name, "Failed to bind runtime xdg_session_manager_v1: {err}");
                None
            },
        }
    }

    pub(crate) fn global_name(&self) -> u32 {
        self.global_name
    }

    pub(crate) fn open_session(
        &self,
        key: HostSessionKey,
        persisted_session_id: Option<String>,
        qh: &QueueHandle<WprsClientState>,
    ) -> HostXdgSession {
        let session_id = persisted_session_id.filter(|sid| is_valid_session_string(sid));
        let reason = if session_id.is_some() {
            Reason::SessionRestore
        } else {
            Reason::Launch
        };
        let proxy = self.manager.get_session(reason, session_id.clone(), qh, ());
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
        self.manager.destroy();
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
            data.on_xdg_session_manager_global_added(qh, name);
        }
    }

    fn remove_global(
        data: &mut WprsClientState,
        _conn: &Connection,
        _qh: &QueueHandle<WprsClientState>,
        name: u32,
        interface: &str,
    ) {
        if interface == XdgSessionManagerV1::interface().name {
            data.on_xdg_session_manager_global_removed(name);
        }
    }
}

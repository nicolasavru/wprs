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

//! Host `ext_idle_notify_v1` (v1 & v2) client wrappers, multi-seat aggregate
//! idle state tracker, `idled`/`resumed` relay, and dynamic registry handlers
//! for `wprsc`.

use std::collections::HashMap;

use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::Dispatch;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::QueueHandle;
use smithay_client_toolkit::reexports::client::backend::ObjectId as SctkObjectId;
use smithay_client_toolkit::reexports::client::globals::GlobalList;
use smithay_client_toolkit::reexports::client::protocol::wl_seat::WlSeat;
use smithay_client_toolkit::reexports::protocols::ext::idle_notify::v1::client::ext_idle_notification_v1;
use smithay_client_toolkit::reexports::protocols::ext::idle_notify::v1::client::ext_idle_notification_v1::ExtIdleNotificationV1;
use smithay_client_toolkit::reexports::protocols::ext::idle_notify::v1::client::ext_idle_notifier_v1;
use smithay_client_toolkit::reexports::protocols::ext::idle_notify::v1::client::ext_idle_notifier_v1::ExtIdleNotifierV1;
use smithay_client_toolkit::registry::RegistryHandler;
use smithay_client_toolkit::registry::RegistryState;

use crate::client::WprsClientState;
use wprs_proto::prelude::*;
use wprs_proto::serialization::wayland::IdleNotifyKey;

/// Returns whether a bound `ext_idle_notifier_v1` at `version` supports the v2
/// `get_input_idle_notification` request.
#[inline]
pub(crate) const fn supports_input_idle_notification(version: u32) -> bool {
    version >= ext_idle_notifier_v1::REQ_GET_INPUT_IDLE_NOTIFICATION_SINCE
}

#[derive(Debug)]
struct HostIdleNotificationSlot<P> {
    proxy: P,
    idled: bool,
}

#[derive(Debug)]
struct DesiredIdleNotify<S, P> {
    proxies: Vec<(S, HostIdleNotificationSlot<P>)>,
}

impl<S, P> Default for DesiredIdleNotify<S, P> {
    fn default() -> Self {
        Self {
            proxies: Vec::new(),
        }
    }
}

impl<S, P> DesiredIdleNotify<S, P> {
    /// A key is aggregate-idle iff at least one host seat proxy is
    /// materialized and every materialized seat proxy reports `idled == true`.
    fn is_idled(&self) -> bool {
        !self.proxies.is_empty() && self.proxies.iter().all(|(_, slot)| slot.idled)
    }
}

/// Pure-Rust state tracker for desired and materialized `ext_idle_notify_v1`
/// subscriptions on `wprsc`.
///
/// Key presence tracks whether `wprsd` currently subscribes to an
/// [`IdleNotifyKey`]; each entry holds one RAII host `ext_idle_notification_v1`
/// proxy per live host `wl_seat` together with that seat's `idled` state.
///
/// Multi-seat aggregation reports `idled` iff at least one host seat proxy is
/// materialized and **all** materialized seats are idle. Idle notifications
/// intentionally remain active across `SessionLocked` so remote apps continue
/// observing user idle/away transitions while the host screen is locked.
#[derive(Debug)]
pub(crate) struct ClientIdleNotifyState<S, P> {
    keys: HashMap<IdleNotifyKey, DesiredIdleNotify<S, P>>,
}

impl<S, P> Default for ClientIdleNotifyState<S, P> {
    fn default() -> Self {
        Self::new()
    }
}

impl<S, P> ClientIdleNotifyState<S, P> {
    pub(crate) fn new() -> Self {
        Self {
            keys: HashMap::new(),
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    #[cfg(test)]
    pub(crate) fn desired_count(&self) -> usize {
        self.keys.len()
    }

    pub(crate) fn materialized_count(&self) -> usize {
        self.keys.values().map(|entry| entry.proxies.len()).sum()
    }

    pub(crate) fn is_desired(&self, key: IdleNotifyKey) -> bool {
        self.keys.contains_key(&key)
    }

    #[cfg(test)]
    pub(crate) fn is_idled(&self, key: IdleNotifyKey) -> bool {
        self.keys.get(&key).is_some_and(DesiredIdleNotify::is_idled)
    }

    pub(crate) fn has_proxy(&self, key: IdleNotifyKey, seat: &S) -> bool
    where
        S: PartialEq,
    {
        self.keys
            .get(&key)
            .is_some_and(|entry| entry.proxies.iter().any(|(s, _)| s == seat))
    }

    /// Updates desired subscription state for `key`.
    ///
    /// Returns `true` when `active == true` so callers can materialize proxies
    /// for any live host seats not yet subscribed; setting `active == false`
    /// removes `key` and immediately drops every materialized host proxy.
    pub(crate) fn set_active(&mut self, key: IdleNotifyKey, active: bool) -> bool {
        if active {
            let _ = self.keys.entry(key).or_default();
            true
        } else {
            let _ = self.keys.remove(&key);
            false
        }
    }

    /// Stores a newly created (initially active / non-idle) host notification
    /// proxy for `(key, seat)`.
    ///
    /// Returns `true` iff inserting this non-idle seat transitioned `key`'s
    /// aggregate state from `idled` to `resumed`, so the caller must emit
    /// `IdleNotifyEvent { idled: false }`.
    pub(crate) fn insert_proxy(&mut self, key: IdleNotifyKey, seat: S, proxy: P) -> bool
    where
        S: PartialEq,
    {
        let entry = self
            .keys
            .get_mut(&key)
            .expect("insert_proxy called for non-desired IdleNotifyKey");
        assert!(
            !entry.proxies.iter().any(|(s, _)| s == &seat),
            "Duplicate host idle notification created for {key:?}"
        );
        let was_idled = entry.is_idled();
        entry.proxies.push((
            seat,
            HostIdleNotificationSlot {
                proxy,
                idled: false,
            },
        ));
        was_idled && !entry.is_idled()
    }

    /// Returns all desired keys sorted deterministically by
    /// `(timeout_ms, ignore_inhibitors)`.
    pub(crate) fn desired_keys_sorted(&self) -> Vec<IdleNotifyKey> {
        let mut keys: Vec<IdleNotifyKey> = self.keys.keys().copied().collect();
        keys.sort_unstable();
        keys
    }

    /// Records a host `idled` event on `(key, seat)`, returning `true` iff the
    /// event matched a live proxy and transitioned `key`'s aggregate state from
    /// active to idle (all materialized seats are now idle).
    pub(crate) fn on_host_idled(
        &mut self,
        key: IdleNotifyKey,
        seat: &S,
        matches_proxy: impl FnOnce(&P) -> bool,
    ) -> bool
    where
        S: PartialEq,
    {
        let Some(entry) = self.keys.get_mut(&key) else {
            return false;
        };
        let was_idled = entry.is_idled();
        let Some((_, slot)) = entry.proxies.iter_mut().find(|(s, _)| s == seat) else {
            return false;
        };
        if !matches_proxy(&slot.proxy) || slot.idled {
            return false;
        }
        slot.idled = true;
        !was_idled && entry.is_idled()
    }

    /// Records a host `resumed` event on `(key, seat)`, returning `true` iff
    /// the event matched an idle live proxy and transitioned `key`'s aggregate
    /// state from idle to active.
    pub(crate) fn on_host_resumed(
        &mut self,
        key: IdleNotifyKey,
        seat: &S,
        matches_proxy: impl FnOnce(&P) -> bool,
    ) -> bool
    where
        S: PartialEq,
    {
        let Some(entry) = self.keys.get_mut(&key) else {
            return false;
        };
        let was_idled = entry.is_idled();
        let Some((_, slot)) = entry.proxies.iter_mut().find(|(s, _)| s == seat) else {
            return false;
        };
        if !matches_proxy(&slot.proxy) || !slot.idled {
            return false;
        }
        slot.idled = false;
        was_idled && !entry.is_idled()
    }

    /// Drops every materialized host proxy in deterministic key order while
    /// retaining desired keys for restore on dynamic global re-advertisement.
    ///
    /// Returns the sorted list of keys that transitioned from `idled` to
    /// `resumed` so the caller can notify `wprsd`.
    pub(crate) fn clear_all_proxies(&mut self) -> Vec<IdleNotifyKey> {
        let keys = self.desired_keys_sorted();
        let mut resumed = Vec::new();
        for key in keys {
            if let Some(entry) = self.keys.get_mut(&key) {
                if entry.is_idled() {
                    resumed.push(key);
                }
                entry.proxies.clear();
            }
        }
        resumed
    }

    /// Drops every materialized host proxy in deterministic key order and
    /// forgets all desired subscriptions (used on transport disconnect).
    pub(crate) fn clear(&mut self) {
        let _ = self.clear_all_proxies();
        self.keys.clear();
    }

    /// Drops every materialized host proxy belonging to removed `seat` in
    /// deterministic key order, returning `(key, now_idled)` for every key
    /// whose aggregate idle state changed (either `idled -> resumed` when the
    /// last seat is removed, or `resumed -> idled` when the last active seat is
    /// removed leaving only idle seats).
    pub(crate) fn on_seat_removed(&mut self, seat: &S) -> Vec<(IdleNotifyKey, bool)>
    where
        S: PartialEq,
    {
        let keys = self.desired_keys_sorted();
        let mut transitions = Vec::new();
        for key in keys {
            if let Some(entry) = self.keys.get_mut(&key) {
                let was_idled = entry.is_idled();
                if let Some(pos) = entry.proxies.iter().position(|(s, _)| s == seat) {
                    let _ = entry.proxies.remove(pos);
                    let now_idled = entry.is_idled();
                    if now_idled != was_idled {
                        transitions.push((key, now_idled));
                    }
                }
            }
        }
        transitions
    }
}

/// User data attached to a host `ext_idle_notification_v1` proxy, pairing it
/// with its wire [`IdleNotifyKey`] and owning host `wl_seat`.
#[derive(Debug, Clone, Eq, PartialEq)]
pub(crate) struct IdleNotificationProxyData {
    pub(crate) key: IdleNotifyKey,
    pub(crate) seat_id: SctkObjectId,
}

/// RAII holder for a host `ext_idle_notification_v1` proxy, sending
/// `ext_idle_notification_v1.destroy` on drop.
#[derive(Debug)]
pub(crate) struct HostIdleNotification(ExtIdleNotificationV1);

impl HostIdleNotification {
    pub(crate) fn matches(&self, proxy: &ExtIdleNotificationV1) -> bool {
        &self.0 == proxy
    }
}

impl Drop for HostIdleNotification {
    fn drop(&mut self) {
        self.0.destroy();
    }
}

// TODO: Replace this thin wrapper with an upstream `smithay-client-toolkit`
// `ext_idle_notify_v1` helper if SCTK adds one (0.21.1 does not provide a
// client-side wrapper for `ext-idle-notify-v1`).
/// Bound host `ext_idle_notifier_v1` (v1 & v2) global with RAII `destroy()` on
/// drop and dynamic registry attach/remove support.
#[derive(Debug)]
pub(crate) struct HostIdleNotifier {
    global_name: u32,
    version: u32,
    notifier: ExtIdleNotifierV1,
}

impl HostIdleNotifier {
    pub(crate) fn bind(globals: &GlobalList, qh: &QueueHandle<WprsClientState>) -> Option<Self> {
        let global_name = globals.contents().with_list(|list| {
            list.iter()
                .find(|g| g.interface == ExtIdleNotifierV1::interface().name)
                .map(|g| g.name)
        });
        let Some(global_name) = global_name else {
            warn!("ext_idle_notifier_v1 is not available.");
            return None;
        };
        match globals.bind::<ExtIdleNotifierV1, _, _>(qh, 1..=2, ()) {
            Ok(notifier) => Some(Self {
                global_name,
                version: notifier.version(),
                notifier,
            }),
            Err(err) => {
                warn!("ext_idle_notifier_v1 is not available: {err}");
                None
            },
        }
    }

    pub(crate) fn bind_runtime(
        registry: &RegistryState,
        qh: &QueueHandle<WprsClientState>,
        name: u32,
    ) -> Option<Self> {
        match registry.bind_specific::<ExtIdleNotifierV1, _, _>(qh, name, 1..=2, ()) {
            Ok(notifier) => Some(Self {
                global_name: name,
                version: notifier.version(),
                notifier,
            }),
            Err(err) => {
                warn!(name, "Failed to bind runtime ext_idle_notifier_v1: {err}");
                None
            },
        }
    }

    pub(crate) fn global_name(&self) -> u32 {
        self.global_name
    }

    #[cfg(test)]
    pub(crate) fn version(&self) -> u32 {
        self.version
    }

    /// Creates a host `ext_idle_notification_v1` for `(key, seat)`.
    ///
    /// Uses v2 `get_input_idle_notification` when `key.ignore_inhibitors` is
    /// set and the bound host global supports v2, gracefully falling back to
    /// v1 `get_idle_notification` when the host only advertises v1.
    pub(crate) fn create_notification(
        &self,
        key: IdleNotifyKey,
        seat: &WlSeat,
        qh: &QueueHandle<WprsClientState>,
    ) -> HostIdleNotification {
        let data = IdleNotificationProxyData {
            key,
            seat_id: seat.id(),
        };
        let proxy = if key.ignore_inhibitors && supports_input_idle_notification(self.version) {
            self.notifier
                .get_input_idle_notification(key.timeout_ms, seat, qh, data)
        } else {
            if key.ignore_inhibitors {
                debug!(
                    timeout_ms = key.timeout_ms,
                    version = self.version,
                    "Host ext_idle_notifier_v1 is v1; falling back to get_idle_notification for input-idle subscription.",
                );
            }
            self.notifier
                .get_idle_notification(key.timeout_ms, seat, qh, data)
        };
        HostIdleNotification(proxy)
    }
}

impl Drop for HostIdleNotifier {
    fn drop(&mut self) {
        self.notifier.destroy();
    }
}

impl RegistryHandler<WprsClientState> for HostIdleNotifier {
    fn new_global(
        data: &mut WprsClientState,
        _conn: &Connection,
        qh: &QueueHandle<WprsClientState>,
        name: u32,
        interface: &str,
        _version: u32,
    ) {
        if interface == ExtIdleNotifierV1::interface().name {
            data.on_idle_notify_global_added(qh, name);
        }
    }

    fn remove_global(
        data: &mut WprsClientState,
        _conn: &Connection,
        _qh: &QueueHandle<WprsClientState>,
        name: u32,
        interface: &str,
    ) {
        if interface == ExtIdleNotifierV1::interface().name {
            data.on_idle_notify_global_removed(name);
        }
    }
}

impl Dispatch<ExtIdleNotificationV1, IdleNotificationProxyData> for WprsClientState {
    #[instrument(skip_all, level = "debug")]
    fn event(
        state: &mut Self,
        proxy: &ExtIdleNotificationV1,
        event: ext_idle_notification_v1::Event,
        data: &IdleNotificationProxyData,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        let idled = match event {
            ext_idle_notification_v1::Event::Idled => true,
            ext_idle_notification_v1::Event::Resumed => false,
            _ => return,
        };
        let changed = if idled {
            state
                .idle_notify
                .on_host_idled(data.key, &data.seat_id, |host| host.matches(proxy))
        } else {
            state
                .idle_notify
                .on_host_resumed(data.key, &data.seat_id, |host| host.matches(proxy))
        };
        if changed {
            state.send_idle_notify_event(data.key.event(idled));
        }
    }
}

#[cfg(test)]
#[path = "idle_notify_tests.rs"]
mod tests;

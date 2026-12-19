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

//! `ext_idle_notify_v1` (v1 & v2) global, per-key refcounted subscription
//! registry, `idled`/`resumed` relay, and detach/reconnect resync handlers for
//! `wprsd`.

use std::collections::HashMap;
use std::collections::hash_map::Entry;

use smithay::input::Seat;
use smithay::reexports::wayland_protocols::ext::idle_notify::v1::server::ext_idle_notification_v1;
use smithay::reexports::wayland_protocols::ext::idle_notify::v1::server::ext_idle_notification_v1::ExtIdleNotificationV1;
use smithay::reexports::wayland_protocols::ext::idle_notify::v1::server::ext_idle_notifier_v1;
use smithay::reexports::wayland_protocols::ext::idle_notify::v1::server::ext_idle_notifier_v1::ExtIdleNotifierV1;
use smithay::reexports::wayland_server::Client;
use smithay::reexports::wayland_server::DataInit;
use smithay::reexports::wayland_server::Dispatch;
use smithay::reexports::wayland_server::DisplayHandle;
use smithay::reexports::wayland_server::GlobalDispatch;
use smithay::reexports::wayland_server::New;
use smithay::reexports::wayland_server::Resource;
use smithay::reexports::wayland_server::backend::ClientId as BackendClientId;
use smithay::reexports::wayland_server::backend::GlobalId;
use smithay::reexports::wayland_server::protocol::wl_seat::WlSeat;
use wprs_protocol::prelude::*;
use wprs_protocol::serialization::Request;
use wprs_protocol::serialization::SendType;
use wprs_protocol::serialization::wayland::IdleNotifyEvent;
use wprs_protocol::serialization::wayland::IdleNotifyKey;
use wprs_protocol::serialization::wayland::IdleNotifyRequest;

use crate::server::WprsServerState;

/// Internal monotonic identifier for a live `ext_idle_notification_v1`
/// resource.
#[derive(Debug, Copy, Clone, Hash, Eq, PartialEq, Ord, PartialOrd)]
pub(crate) struct IdleNotificationHandle(u64);

/// Outcome of inserting an `ext_idle_notification_v1` into
/// [`IdleNotifyRegistry`].
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) struct InsertIdleNotificationOutcome {
    /// Whether this key transitioned `0 -> 1` and must emit
    /// `IdleNotifyRequest { active: true }` to `wprsc`.
    pub(crate) send_subscribe: bool,
    /// Whether the host already reports this key idle, so the newly created
    /// `ext_idle_notification_v1` must immediately receive `idled`.
    pub(crate) emit_idled_immediately: bool,
}

/// Actions emitted when preparing [`IdleNotifyRegistry`] for a newly connected
/// `wprsc` session.
#[derive(Debug, Clone, Eq, PartialEq)]
pub(crate) struct ReconnectResyncPlan<R> {
    /// Live resources still marked `notified_idled == true` from a prior host
    /// session that must receive `resumed` on reconnect so they do not stay
    /// permanently stuck idle if the new host is active.
    pub(crate) to_resume: Vec<R>,
    /// `IdleNotifyRequest { active: true }` subscriptions to send for every
    /// remaining live key in deterministic `(timeout_ms, ignore_inhibitors)`
    /// order.
    pub(crate) requests: Vec<IdleNotifyRequest>,
}

#[derive(Debug, Clone, Eq, PartialEq)]
struct NotificationEntry<R> {
    handle: IdleNotificationHandle,
    resource: R,
    notified_idled: bool,
}

#[derive(Debug, Clone, Eq, PartialEq)]
struct KeyEntry<R> {
    host_idled: bool,
    notifications: Vec<NotificationEntry<R>>,
}

/// Pure-Rust refcounting registry for `ext_idle_notify_v1` subscriptions on
/// `wprsd`.
///
/// Deduplicates subscriptions across remote clients by [`IdleNotifyKey`],
/// emitting wire `active = true` / `active = false` only on `0 -> 1` and
/// `1 -> 0` transitions, immediately delivering `idled` when joining an
/// already-idle key, deduplicating `idled`/`resumed` transitions per resource
/// (never emitting `resumed` prior to `idled`), preserving `notified_idled`
/// across `wprsc` detach so apps do not falsely wake up while detached, and
/// emitting `resumed` + pruning dead resources + re-subscribing live keys on
/// `wprsc` reconnect.
#[derive(Debug)]
pub(crate) struct IdleNotifyRegistry<R> {
    next_id: u64,
    by_handle: HashMap<IdleNotificationHandle, IdleNotifyKey>,
    by_key: HashMap<IdleNotifyKey, KeyEntry<R>>,
}

impl<R> Default for IdleNotifyRegistry<R> {
    fn default() -> Self {
        Self::new()
    }
}

impl<R> IdleNotifyRegistry<R> {
    pub(crate) fn new() -> Self {
        Self {
            next_id: 1,
            by_handle: HashMap::new(),
            by_key: HashMap::new(),
        }
    }

    pub(crate) fn subscribed_key_count(&self) -> usize {
        self.by_key.len()
    }

    pub(crate) fn notification_count(&self) -> usize {
        self.by_handle.len()
    }

    #[cfg(test)]
    pub(crate) fn key_refcount(&self, key: IdleNotifyKey) -> usize {
        self.by_key
            .get(&key)
            .map_or(0, |entry| entry.notifications.len())
    }

    #[cfg(test)]
    pub(crate) fn is_host_idled(&self, key: IdleNotifyKey) -> bool {
        self.by_key.get(&key).is_some_and(|entry| entry.host_idled)
    }

    fn allocate_handle(&mut self) -> IdleNotificationHandle {
        let id = self.next_id;
        self.next_id = self
            .next_id
            .checked_add(1)
            .expect("IdleNotificationHandle counter overflowed u64");
        IdleNotificationHandle(id)
    }

    fn insert_allocated(
        &mut self,
        handle: IdleNotificationHandle,
        key: IdleNotifyKey,
        resource: R,
    ) -> InsertIdleNotificationOutcome {
        let prev = self.by_handle.insert(handle, key);
        assert!(
            prev.is_none(),
            "Duplicate IdleNotificationHandle {handle:?}"
        );
        match self.by_key.entry(key) {
            Entry::Vacant(vacant) => {
                vacant.insert(KeyEntry {
                    host_idled: false,
                    notifications: vec![NotificationEntry {
                        handle,
                        resource,
                        notified_idled: false,
                    }],
                });
                InsertIdleNotificationOutcome {
                    send_subscribe: true,
                    emit_idled_immediately: false,
                }
            },
            Entry::Occupied(mut occupied) => {
                let entry = occupied.get_mut();
                let emit_idled_immediately = entry.host_idled;
                entry.notifications.push(NotificationEntry {
                    handle,
                    resource,
                    notified_idled: emit_idled_immediately,
                });
                InsertIdleNotificationOutcome {
                    send_subscribe: false,
                    emit_idled_immediately,
                }
            },
        }
    }

    #[cfg(test)]
    pub(crate) fn create(
        &mut self,
        key: IdleNotifyKey,
        resource: R,
    ) -> (IdleNotificationHandle, InsertIdleNotificationOutcome) {
        let handle = self.allocate_handle();
        let outcome = self.insert_allocated(handle, key, resource);
        (handle, outcome)
    }

    /// Removes a single notification by handle (idempotent), returning
    /// `Some(key)` iff this transitioned `key` from `1 -> 0`.
    pub(crate) fn destroy(&mut self, handle: IdleNotificationHandle) -> Option<IdleNotifyKey> {
        let key = self.by_handle.remove(&handle)?;
        let Entry::Occupied(mut occupied) = self.by_key.entry(key) else {
            return None;
        };
        let notifications = &mut occupied.get_mut().notifications;
        if let Some(pos) = notifications.iter().position(|n| n.handle == handle) {
            let _ = notifications.remove(pos);
        }
        if notifications.is_empty() {
            occupied.remove();
            Some(key)
        } else {
            None
        }
    }

    /// Applies a host `idled` / `resumed` event from `wprsc`, returning the
    /// resources that actually transitioned state in creation order.
    pub(crate) fn on_host_event(&mut self, event: IdleNotifyEvent) -> Vec<R>
    where
        R: Clone,
    {
        let Some(entry) = self.by_key.get_mut(&event.key()) else {
            return Vec::new();
        };
        entry.host_idled = event.idled;
        let mut transitioned = Vec::new();
        for notification in &mut entry.notifications {
            if notification.notified_idled != event.idled {
                notification.notified_idled = event.idled;
                transitioned.push(notification.resource.clone());
            }
        }
        transitioned
    }

    /// Clears cached `host_idled` state when `wprsc` disconnects while
    /// intentionally keeping per-resource `notified_idled` intact so remote
    /// apps do not receive a bogus `resumed` while the user is detached.
    ///
    /// Clearing `host_idled` ensures any new notification created while
    /// detached starts non-idle rather than inheriting stale state from the
    /// disconnected host; on reconnect, [`Self::prepare_reconnect_resync`]
    /// emits `resumed` only for resources still marked `notified_idled == true`
    /// and re-subscribes all live keys.
    pub(crate) fn on_wprsc_disconnected(&mut self) {
        for entry in self.by_key.values_mut() {
            entry.host_idled = false;
        }
    }

    /// Prunes dead notification resources, transitions any remaining live
    /// resources still marked `notified_idled == true` back to non-idle (so
    /// apps do not stay permanently stuck idle when reconnecting to an active
    /// host), resets `host_idled = false`, and returns `IdleNotifyRequest {
    /// active: true }` for every remaining live key in deterministic order.
    pub(crate) fn prepare_reconnect_resync(
        &mut self,
        mut is_live: impl FnMut(&R) -> bool,
    ) -> ReconnectResyncPlan<R>
    where
        R: Clone,
    {
        let dead_handles: Vec<IdleNotificationHandle> = self
            .by_key
            .values()
            .flat_map(|entry| entry.notifications.iter())
            .filter_map(|n| (!is_live(&n.resource)).then_some(n.handle))
            .collect();
        for handle in dead_handles {
            let _ = self.destroy(handle);
        }

        let mut live_keys: Vec<IdleNotifyKey> = self.by_key.keys().copied().collect();
        live_keys.sort_unstable();

        let mut to_resume = Vec::new();
        let mut requests = Vec::with_capacity(live_keys.len());
        for key in live_keys {
            if let Some(entry) = self.by_key.get_mut(&key) {
                entry.host_idled = false;
                for notification in &mut entry.notifications {
                    if notification.notified_idled {
                        notification.notified_idled = false;
                        to_resume.push(notification.resource.clone());
                    }
                }
                requests.push(key.request(true));
            }
        }
        ReconnectResyncPlan {
            to_resume,
            requests,
        }
    }
}

/// Per-resource user data for `ext_idle_notification_v1`.
///
/// Requests referencing a dead or foreign `wl_seat` initialize with
/// `handle: None` so their destruction never affects any live key refcount.
pub struct IdleNotificationResourceData {
    handle: Option<IdleNotificationHandle>,
}

impl IdleNotificationResourceData {
    const fn live(handle: IdleNotificationHandle) -> Self {
        Self {
            handle: Some(handle),
        }
    }

    const fn inert() -> Self {
        Self { handle: None }
    }
}

// TODO: Re-evaluate Smithay's `IdleNotifierState` if upstream adds a
// host-driven idle notification mode: Smithay's `IdleNotifierState` drives
// `idled`/`resumed` from local `calloop` timers and `notify_activity(&seat)`
// (which would falsely report remote apps idle while the user interacts with
// native host windows), keys notifications per `WlSeat` bind without
// validating `seat.is_alive()` or `Seat::from_resource(&seat)`, leaves its
// notification table private with no external `idled`/`resumed` or reconnect
// resync API, and leaks registered `calloop` timer tokens in
// `Dispatch2::destroyed()`.
/// Server-side `ext_idle_notifier_v1` (v1 & v2) global and per-key refcounted
/// notification registry.
pub struct IdleNotifyManagerState {
    _global: GlobalId,
    registry: IdleNotifyRegistry<ExtIdleNotificationV1>,
}

impl IdleNotifyManagerState {
    pub fn new(dh: &DisplayHandle) -> Self {
        let global = dh.create_global::<WprsServerState, ExtIdleNotifierV1, _>(2, ());
        Self {
            _global: global,
            registry: IdleNotifyRegistry::new(),
        }
    }

    pub fn subscribed_key_count(&self) -> usize {
        self.registry.subscribed_key_count()
    }

    pub fn live_notification_count(&self) -> usize {
        self.registry.notification_count()
    }
}

fn validate_seat(state: &WprsServerState, seat: &WlSeat) -> bool {
    if !seat.is_alive() {
        return false;
    }
    let valid = Seat::<WprsServerState>::from_resource(seat).is_some_and(|s| s == state.seat);
    if !valid {
        warn!("Ignoring ext_idle_notify_v1 request for unknown wl_seat.");
    }
    valid
}

impl WprsServerState {
    fn send_idle_notify(&self, key: IdleNotifyKey, active: bool) {
        if self.is_connected() {
            self.serializer
                .writer()
                .send(SendType::Object(Request::IdleNotify(key.request(active))));
        }
    }

    fn create_idle_notification(
        &mut self,
        id: New<ExtIdleNotificationV1>,
        key: IdleNotifyKey,
        seat: &WlSeat,
        data_init: &mut DataInit<'_, Self>,
    ) {
        if !validate_seat(self, seat) {
            data_init.init(id, IdleNotificationResourceData::inert());
            return;
        }
        let handle = self.idle_notify_manager_state.registry.allocate_handle();
        let resource = data_init.init(id, IdleNotificationResourceData::live(handle));
        let outcome =
            self.idle_notify_manager_state
                .registry
                .insert_allocated(handle, key, resource.clone());
        if outcome.send_subscribe {
            self.send_idle_notify(key, true);
        } else if outcome.emit_idled_immediately && resource.is_alive() {
            resource.idled();
        }
    }

    fn destroy_idle_notification(&mut self, handle: IdleNotificationHandle) {
        if let Some(key) = self.idle_notify_manager_state.registry.destroy(handle) {
            self.send_idle_notify(key, false);
        }
    }

    /// Relays a host `idled` / `resumed` transition from `wprsc` to every live
    /// remote `ext_idle_notification_v1` subscribed to `event.key()`.
    pub(crate) fn handle_idle_notify_event(&mut self, event: IdleNotifyEvent) {
        let resources = self.idle_notify_manager_state.registry.on_host_event(event);
        for resource in resources {
            if resource.is_alive() {
                if event.idled {
                    resource.idled();
                } else {
                    resource.resumed();
                }
            }
        }
    }

    /// Clears cached host idle state on `wprsc` disconnect without emitting a
    /// false `resumed` while detached.
    pub(crate) fn on_idle_notify_disconnected(&mut self) {
        self.idle_notify_manager_state
            .registry
            .on_wprsc_disconnected();
    }

    /// Emits `resumed` for live notifications still idle from a prior host
    /// session, prunes dead resources, and re-sends `IdleNotifyRequest {
    /// active: true }` for every remaining live key on `wprsc` reconnect.
    pub(crate) fn resync_idle_notifications(&mut self) {
        if !self.is_connected() {
            return;
        }
        let plan = self
            .idle_notify_manager_state
            .registry
            .prepare_reconnect_resync(Resource::is_alive);
        for resource in plan.to_resume {
            if resource.is_alive() {
                resource.resumed();
            }
        }
        let writer = self.serializer.writer();
        for req in plan.requests {
            writer.send(SendType::Object(Request::IdleNotify(req)));
        }
    }
}

impl GlobalDispatch<ExtIdleNotifierV1, ()> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &Client,
        resource: New<ExtIdleNotifierV1>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl Dispatch<ExtIdleNotifierV1, ()> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn request(
        state: &mut Self,
        _client: &Client,
        _notifier: &ExtIdleNotifierV1,
        request: ext_idle_notifier_v1::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            ext_idle_notifier_v1::Request::GetIdleNotification { id, timeout, seat } => {
                state.create_idle_notification(
                    id,
                    IdleNotifyKey {
                        timeout_ms: timeout,
                        ignore_inhibitors: false,
                    },
                    &seat,
                    data_init,
                );
            },
            ext_idle_notifier_v1::Request::GetInputIdleNotification { id, timeout, seat } => {
                state.create_idle_notification(
                    id,
                    IdleNotifyKey {
                        timeout_ms: timeout,
                        ignore_inhibitors: true,
                    },
                    &seat,
                    data_init,
                );
            },
            ext_idle_notifier_v1::Request::Destroy => {},
            _ => {},
        }
    }
}

impl Dispatch<ExtIdleNotificationV1, IdleNotificationResourceData> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &ExtIdleNotificationV1,
        request: ext_idle_notification_v1::Request,
        data: &IdleNotificationResourceData,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        if let ext_idle_notification_v1::Request::Destroy = request
            && let Some(handle) = data.handle
        {
            state.destroy_idle_notification(handle);
        }
    }

    #[instrument(skip_all, level = "debug")]
    fn destroyed(
        state: &mut Self,
        _client: BackendClientId,
        _resource: &ExtIdleNotificationV1,
        data: &IdleNotificationResourceData,
    ) {
        if let Some(handle) = data.handle {
            state.destroy_idle_notification(handle);
        }
    }
}

#[cfg(test)]
#[path = "idle_notify_tests.rs"]
mod tests;

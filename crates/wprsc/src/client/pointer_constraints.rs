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

//! Host `zwp_pointer_constraints_v1` client wrappers, desired-constraint state
//! tracker, and Wayland dispatch handlers for `wprsc`.

use std::collections::HashMap;

use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::Dispatch;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::QueueHandle;
use smithay_client_toolkit::reexports::client::backend::ObjectId as SctkObjectId;
use smithay_client_toolkit::reexports::client::globals::GlobalList;
use smithay_client_toolkit::reexports::client::protocol::wl_pointer::WlPointer;
use smithay_client_toolkit::reexports::client::protocol::wl_region::WlRegion;
use smithay_client_toolkit::reexports::client::protocol::wl_surface::WlSurface;
use smithay_client_toolkit::reexports::protocols::wp::pointer_constraints::zv1::client::zwp_confined_pointer_v1;
use smithay_client_toolkit::reexports::protocols::wp::pointer_constraints::zv1::client::zwp_confined_pointer_v1::ZwpConfinedPointerV1;
use smithay_client_toolkit::reexports::protocols::wp::pointer_constraints::zv1::client::zwp_locked_pointer_v1;
use smithay_client_toolkit::reexports::protocols::wp::pointer_constraints::zv1::client::zwp_locked_pointer_v1::ZwpLockedPointerV1;
use smithay_client_toolkit::reexports::protocols::wp::pointer_constraints::zv1::client::zwp_pointer_constraints_v1::ZwpPointerConstraintsV1;
use smithay_client_toolkit::registry::RegistryHandler;
use smithay_client_toolkit::registry::RegistryState;

use crate::client::WprsClientState;
use crate::proto_conv::IntoSctk;
use wprs_protocol::prelude::*;
use wprs_protocol::serialization::ClientId;
use wprs_protocol::serialization::wayland::ClientSurface;
use wprs_protocol::serialization::wayland::PointerConstraintEvent;
use wprs_protocol::serialization::wayland::PointerConstraintId;
use wprs_protocol::serialization::wayland::PointerConstraintKind;
use wprs_protocol::serialization::wayland::PointerConstraintLifetime;
use wprs_protocol::serialization::wayland::Region;

/// Live desired `zwp_pointer_constraints_v1` constraint tracked by `wprsc` so
/// dynamic global/pointer attach and lazy surface creation can materialize or
/// update host proxies cleanly.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct DesiredPointerConstraint<P> {
    pub(crate) id: PointerConstraintId,
    pub(crate) surface: ClientSurface,
    pub(crate) kind: PointerConstraintKind,
    pub(crate) lifetime: PointerConstraintLifetime,
    pub(crate) region: Option<Region>,
    pub(crate) cursor_position_hint: Option<(f64, f64)>,
    pub(crate) active_pointer: Option<P>,
}

/// Outcome of upserting a `PointerConstraintRequest::Create` in
/// [`ClientPointerConstraintState`].
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) enum UpsertCreateOutcome {
    /// Same `id` already existed with identical `(surface, kind, lifetime)`.
    Existing { region_changed: bool },
    /// Inserted as a new constraint; carries any displaced constraint ID on the
    /// same surface (and whether it was active) that must be torn down before
    /// creating the replacement host proxy.
    Inserted {
        replaced: Option<(PointerConstraintId, bool)>,
    },
}

/// Outcome of handling a host `unlocked` / `unconfined` event in
/// [`ClientPointerConstraintState`].
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) enum HostInactiveOutcome {
    Ignored,
    Deactivated,
    DeactivatedAndDefunct,
}

/// Outcome of removing a host `wl_pointer` from
/// [`ClientPointerConstraintState`].
#[derive(Debug, Default, Clone, Eq, PartialEq)]
pub(crate) struct PointerRemovedOutcome {
    pub(crate) deactivated_ids: Vec<PointerConstraintId>,
    pub(crate) defunct_ids: Vec<PointerConstraintId>,
}

/// Pure-Rust state tracker for desired and active host pointer constraints in
/// `wprsc`, enforcing monotonic-ID stale rejection, `Oneshot` defunct removal,
/// global-removal suppression/restore, and single-constraint-per-surface
/// replacement without triggering host `AlreadyConstrained`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ClientPointerConstraintState<P> {
    by_id: HashMap<PointerConstraintId, DesiredPointerConstraint<P>>,
    by_surface: HashMap<ClientSurface, PointerConstraintId>,
}

impl<P> Default for ClientPointerConstraintState<P> {
    fn default() -> Self {
        Self::new()
    }
}

impl<P> ClientPointerConstraintState<P> {
    pub(crate) fn new() -> Self {
        Self {
            by_id: HashMap::new(),
            by_surface: HashMap::new(),
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.by_id.is_empty()
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.by_id.len()
    }

    pub(crate) fn get(&self, id: PointerConstraintId) -> Option<&DesiredPointerConstraint<P>> {
        self.by_id.get(&id)
    }

    pub(crate) fn id_for_surface(&self, surface: ClientSurface) -> Option<PointerConstraintId> {
        self.by_surface.get(&surface).copied()
    }

    pub(crate) fn has_active_constraint(&self, surface: ClientSurface) -> bool {
        self.id_for_surface(surface)
            .and_then(|id| self.get(id))
            .is_some_and(|constraint| constraint.active_pointer.is_some())
    }

    pub(crate) fn live_ids_sorted(&self) -> Vec<PointerConstraintId> {
        let mut ids: Vec<PointerConstraintId> = self.by_id.keys().copied().collect();
        ids.sort_unstable();
        ids
    }

    /// Inserts or updates a desired constraint from `wprsd`.
    pub(crate) fn upsert_create(
        &mut self,
        id: PointerConstraintId,
        surface: ClientSurface,
        kind: PointerConstraintKind,
        lifetime: PointerConstraintLifetime,
        region: Option<Region>,
    ) -> UpsertCreateOutcome {
        if let Some(existing) = self.by_id.get_mut(&id) {
            if existing.surface == surface && existing.kind == kind && existing.lifetime == lifetime
            {
                let region_changed = existing.region != region;
                existing.region = region;
                return UpsertCreateOutcome::Existing { region_changed };
            }
            let old_surface = existing.surface;
            if self.by_surface.get(&old_surface) == Some(&id) {
                self.by_surface.remove(&old_surface);
            }
            self.by_id.remove(&id);
        }

        let replaced = self.by_surface.remove(&surface).and_then(|old_id| {
            self.by_id
                .remove(&old_id)
                .map(|old| (old_id, old.active_pointer.is_some()))
        });

        self.by_id.insert(
            id,
            DesiredPointerConstraint {
                id,
                surface,
                kind,
                lifetime,
                region,
                cursor_position_hint: None,
                active_pointer: None,
            },
        );
        self.by_surface.insert(surface, id);
        UpsertCreateOutcome::Inserted { replaced }
    }

    /// Updates a live constraint's committed region, returning its target
    /// surface if found.
    pub(crate) fn set_region(
        &mut self,
        id: PointerConstraintId,
        region: Option<Region>,
    ) -> Option<ClientSurface> {
        let entry = self.by_id.get_mut(&id)?;
        entry.region = region;
        Some(entry.surface)
    }

    /// Validates finite coordinates and updates a live locked pointer's
    /// cursor position hint, returning its target surface if updated.
    pub(crate) fn set_cursor_position_hint(
        &mut self,
        id: PointerConstraintId,
        x: f64,
        y: f64,
    ) -> Option<ClientSurface> {
        if !x.is_finite() || !y.is_finite() {
            warn!(
                constraint = id.0,
                x,
                y,
                "Ignoring PointerConstraintRequest::SetCursorPositionHint with non-finite coordinates.",
            );
            return None;
        }
        let entry = self.by_id.get_mut(&id)?;
        if entry.kind != PointerConstraintKind::Locked {
            return None;
        }
        entry.cursor_position_hint = Some((x, y));
        Some(entry.surface)
    }

    /// Removes a constraint by ID, returning whether it existed.
    pub(crate) fn destroy(&mut self, id: PointerConstraintId) -> bool {
        let Some(entry) = self.by_id.remove(&id) else {
            return false;
        };
        if self.by_surface.get(&entry.surface) == Some(&id) {
            self.by_surface.remove(&entry.surface);
        }
        true
    }

    /// Records a host `locked` or `confined` event on `pointer`, returning
    /// `true` if `Event::PointerConstraint(Active)` should be forwarded.
    pub(crate) fn on_host_active(
        &mut self,
        id: PointerConstraintId,
        pointer: P,
        session_locked: bool,
    ) -> bool {
        if session_locked {
            return false;
        }
        let Some(entry) = self.by_id.get_mut(&id) else {
            return false;
        };
        if entry.active_pointer.is_some() {
            return false;
        }
        entry.active_pointer = Some(pointer);
        true
    }

    /// Records a host `unlocked` or `unconfined` event on `pointer`, removing
    /// `Oneshot` constraints so they can never reactivate or re-materialize.
    pub(crate) fn on_host_inactive(
        &mut self,
        id: PointerConstraintId,
        pointer: &P,
    ) -> HostInactiveOutcome
    where
        P: Eq,
    {
        let lifetime = {
            let Some(entry) = self.by_id.get_mut(&id) else {
                return HostInactiveOutcome::Ignored;
            };
            if entry.active_pointer.as_ref() != Some(pointer) {
                return HostInactiveOutcome::Ignored;
            }
            entry.active_pointer = None;
            entry.lifetime
        };
        if lifetime == PointerConstraintLifetime::Oneshot {
            self.destroy(id);
            HostInactiveOutcome::DeactivatedAndDefunct
        } else {
            HostInactiveOutcome::Deactivated
        }
    }

    /// Deactivates all active constraints on host global removal, removing
    /// defunct `Oneshot` entries while preserving `Persistent` and
    /// never-activated `Oneshot` entries for later restore.
    pub(crate) fn deactivate_all_for_lock_or_global_removal(&mut self) -> Vec<PointerConstraintId> {
        let (_, deactivated) = self.deactivate_matching(|_| true);
        deactivated
    }

    /// Deactivates and collects all constraints whose target surface satisfies
    /// `predicate` (for example, surfaces belonging to an escaped toplevel),
    /// removing active `Oneshot` entries while preserving `Persistent` and
    /// never-activated `Oneshot` entries for later re-materialization.
    ///
    /// Returns `(all_matching_ids, deactivated_active_ids)` sorted by ID so
    /// callers tear down every matching host proxy while emitting `Inactive`
    /// only for constraints that were active.
    pub(crate) fn deactivate_matching(
        &mut self,
        mut predicate: impl FnMut(ClientSurface) -> bool,
    ) -> (Vec<PointerConstraintId>, Vec<PointerConstraintId>) {
        let mut matching: Vec<(PointerConstraintId, PointerConstraintLifetime, bool)> = self
            .by_id
            .values()
            .filter_map(|entry| {
                predicate(entry.surface).then_some((
                    entry.id,
                    entry.lifetime,
                    entry.active_pointer.is_some(),
                ))
            })
            .collect();
        matching.sort_unstable_by_key(|(id, _, _)| *id);

        let mut all_matching = Vec::with_capacity(matching.len());
        let mut deactivated = Vec::new();
        for (id, lifetime, was_active) in matching {
            all_matching.push(id);
            if was_active {
                if let Some(entry) = self.by_id.get_mut(&id) {
                    entry.active_pointer = None;
                }
                if lifetime == PointerConstraintLifetime::Oneshot {
                    self.destroy(id);
                }
                deactivated.push(id);
            }
        }
        (all_matching, deactivated)
    }

    /// Returns all live constraint IDs whose target surface satisfies
    /// `predicate`, sorted deterministically by ID.
    pub(crate) fn matching_ids_sorted(
        &self,
        mut predicate: impl FnMut(ClientSurface) -> bool,
    ) -> Vec<PointerConstraintId> {
        let mut ids: Vec<PointerConstraintId> = self
            .by_id
            .values()
            .filter_map(|entry| predicate(entry.surface).then_some(entry.id))
            .collect();
        ids.sort_unstable();
        ids
    }

    /// Deactivates constraints that were active on a removed host pointer,
    /// removing defunct `Oneshot` entries while preserving `Persistent` and
    /// never-activated `Oneshot` entries for future pointer attachment.
    pub(crate) fn on_pointer_removed(&mut self, pointer: &P) -> PointerRemovedOutcome
    where
        P: Eq,
    {
        let mut active: Vec<(PointerConstraintId, PointerConstraintLifetime)> = self
            .by_id
            .values()
            .filter_map(|entry| {
                (entry.active_pointer.as_ref() == Some(pointer))
                    .then_some((entry.id, entry.lifetime))
            })
            .collect();
        active.sort_unstable_by_key(|(id, _)| *id);

        let mut outcome = PointerRemovedOutcome::default();
        for (id, lifetime) in active {
            if let Some(entry) = self.by_id.get_mut(&id) {
                entry.active_pointer = None;
            }
            outcome.deactivated_ids.push(id);
            if lifetime == PointerConstraintLifetime::Oneshot {
                self.destroy(id);
                outcome.defunct_ids.push(id);
            }
        }
        outcome
    }

    /// Removes any constraint targeting `surface`, returning `(id, was_active)`.
    pub(crate) fn remove_for_surface(
        &mut self,
        surface: ClientSurface,
    ) -> Option<(PointerConstraintId, bool)> {
        let id = self.by_surface.remove(&surface)?;
        let entry = self.by_id.remove(&id)?;
        Some((id, entry.active_pointer.is_some()))
    }

    /// Removes all constraints belonging to `client_id` in deterministic ID
    /// order, returning `(id, was_active)` pairs.
    pub(crate) fn remove_for_client(
        &mut self,
        client_id: ClientId,
    ) -> Vec<(PointerConstraintId, bool)> {
        let mut ids: Vec<PointerConstraintId> = self
            .by_id
            .values()
            .filter_map(|entry| (entry.surface.client == client_id).then_some(entry.id))
            .collect();
        ids.sort_unstable();

        let mut removed = Vec::with_capacity(ids.len());
        for id in ids {
            if let Some(entry) = self.by_id.remove(&id) {
                if self.by_surface.get(&entry.surface) == Some(&id) {
                    self.by_surface.remove(&entry.surface);
                }
                removed.push((id, entry.active_pointer.is_some()));
            }
        }
        removed
    }
}

/// User data attached to host `zwp_locked_pointer_v1` and
/// `zwp_confined_pointer_v1` proxies, pairing each proxy with its monotonic
/// [`PointerConstraintId`] and owning host `wl_pointer`.
#[derive(Debug, Clone, Eq, PartialEq)]
pub(crate) struct PointerConstraintProxyData {
    pub(crate) id: PointerConstraintId,
    pub(crate) pointer_id: SctkObjectId,
}

/// RAII holder for a host `zwp_locked_pointer_v1` or `zwp_confined_pointer_v1`
/// proxy.
///
/// Stored ahead of the underlying `wl_pointer` inside [`crate::client::HostPointer`]
/// so `Drop` sends `destroy` strictly before `wl_pointer.release()`.
#[derive(Debug)]
pub(crate) enum HostPointerConstraint {
    Locked(ZwpLockedPointerV1),
    Confined(ZwpConfinedPointerV1),
}

impl HostPointerConstraint {
    pub(crate) fn matches_locked(&self, proxy: &ZwpLockedPointerV1) -> bool {
        matches!(self, Self::Locked(inner) if inner == proxy)
    }

    pub(crate) fn matches_confined(&self, proxy: &ZwpConfinedPointerV1) -> bool {
        matches!(self, Self::Confined(inner) if inner == proxy)
    }

    pub(crate) fn set_region(&self, region: Option<&WlRegion>) {
        match self {
            Self::Locked(inner) => inner.set_region(region),
            Self::Confined(inner) => inner.set_region(region),
        }
    }

    pub(crate) fn set_cursor_position_hint(&self, x: f64, y: f64) {
        if let Self::Locked(inner) = self {
            inner.set_cursor_position_hint(x, y);
        }
    }
}

impl Drop for HostPointerConstraint {
    fn drop(&mut self) {
        match self {
            Self::Locked(inner) => inner.destroy(),
            Self::Confined(inner) => inner.destroy(),
        }
    }
}

/// Bound host `zwp_pointer_constraints_v1` (v1) global with RAII `destroy()` on
/// drop and dynamic registry attach/remove support.
#[derive(Debug)]
pub(crate) struct HostPointerConstraintsManager {
    global_name: u32,
    manager: ZwpPointerConstraintsV1,
}

impl HostPointerConstraintsManager {
    pub(crate) fn bind(globals: &GlobalList, qh: &QueueHandle<WprsClientState>) -> Option<Self> {
        let global_name = globals.contents().with_list(|list| {
            list.iter()
                .find(|g| g.interface == ZwpPointerConstraintsV1::interface().name)
                .map(|g| g.name)
        });
        let Some(global_name) = global_name else {
            warn!("zwp_pointer_constraints_v1 is not available.");
            return None;
        };
        match globals.bind::<ZwpPointerConstraintsV1, _, _>(qh, 1..=1, ()) {
            Ok(manager) => Some(Self {
                global_name,
                manager,
            }),
            Err(err) => {
                warn!("zwp_pointer_constraints_v1 is not available: {err}");
                None
            },
        }
    }

    pub(crate) fn bind_runtime(
        registry: &RegistryState,
        qh: &QueueHandle<WprsClientState>,
        name: u32,
    ) -> Option<Self> {
        match registry.bind_specific::<ZwpPointerConstraintsV1, _, _>(qh, name, 1..=1, ()) {
            Ok(manager) => Some(Self {
                global_name: name,
                manager,
            }),
            Err(err) => {
                warn!(
                    name,
                    "Failed to bind runtime zwp_pointer_constraints_v1: {err}"
                );
                None
            },
        }
    }

    pub(crate) fn global_name(&self) -> u32 {
        self.global_name
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn create_constraint(
        &self,
        id: PointerConstraintId,
        surface: &WlSurface,
        pointer: &WlPointer,
        kind: PointerConstraintKind,
        lifetime: PointerConstraintLifetime,
        region: Option<&WlRegion>,
        qh: &QueueHandle<WprsClientState>,
    ) -> HostPointerConstraint {
        let data = PointerConstraintProxyData {
            id,
            pointer_id: pointer.id(),
        };
        match kind {
            PointerConstraintKind::Locked => HostPointerConstraint::Locked(
                self.manager
                    .lock_pointer(surface, pointer, region, lifetime.into_sctk(), qh, data),
            ),
            PointerConstraintKind::Confined => {
                HostPointerConstraint::Confined(self.manager.confine_pointer(
                    surface,
                    pointer,
                    region,
                    lifetime.into_sctk(),
                    qh,
                    data,
                ))
            },
        }
    }
}

impl Drop for HostPointerConstraintsManager {
    fn drop(&mut self) {
        self.manager.destroy();
    }
}

impl RegistryHandler<WprsClientState> for HostPointerConstraintsManager {
    fn new_global(
        data: &mut WprsClientState,
        _conn: &Connection,
        qh: &QueueHandle<WprsClientState>,
        name: u32,
        interface: &str,
        _version: u32,
    ) {
        if interface == ZwpPointerConstraintsV1::interface().name {
            data.on_pointer_constraints_global_added(qh, name);
        }
    }

    fn remove_global(
        data: &mut WprsClientState,
        _conn: &Connection,
        _qh: &QueueHandle<WprsClientState>,
        name: u32,
        interface: &str,
    ) {
        if interface == ZwpPointerConstraintsV1::interface().name {
            data.on_pointer_constraints_global_removed(name);
        }
    }
}

fn handle_host_constraint_event(
    state: &mut WprsClientState,
    data: &PointerConstraintProxyData,
    active: bool,
    matches_proxy: impl FnOnce(&HostPointerConstraint) -> bool,
) {
    let Some(enter_barrier_open) = state
        .input
        .host_pointer_for_mut(&data.pointer_id)
        .filter(|hp| hp.matches_constraint(data.id, matches_proxy))
        .map(|hp| hp.is_enter_barrier_open())
    else {
        return;
    };

    if active {
        if !state.input.pointer_constraints.on_host_active(
            data.id,
            data.pointer_id.clone(),
            state.is_session_locked(),
        ) {
            return;
        }
        let event = PointerConstraintEvent::Active { id: data.id };
        if enter_barrier_open {
            if let Some(hp) = state.input.host_pointer_for_mut(&data.pointer_id) {
                hp.push_pending_constraint_event(event);
            }
        } else {
            state.send_pointer_constraint_event(event);
        }
        return;
    }

    match state
        .input
        .pointer_constraints
        .on_host_inactive(data.id, &data.pointer_id)
    {
        HostInactiveOutcome::Ignored => {},
        HostInactiveOutcome::Deactivated => {
            let event = PointerConstraintEvent::Inactive { id: data.id };
            if enter_barrier_open {
                if let Some(hp) = state.input.host_pointer_for_mut(&data.pointer_id) {
                    hp.push_pending_constraint_event(event);
                }
            } else {
                state.send_pointer_constraint_event(event);
            }
        },
        HostInactiveOutcome::DeactivatedAndDefunct => {
            // Destroy the defunct host `Oneshot` proxy immediately so the host
            // surface slot is free for any subsequent constraint request.
            state.destroy_host_constraint_proxies(data.id);
            let event = PointerConstraintEvent::Inactive { id: data.id };
            if enter_barrier_open {
                if let Some(hp) = state.input.host_pointer_for_mut(&data.pointer_id) {
                    hp.push_pending_constraint_event(event);
                }
            } else {
                state.send_pointer_constraint_event(event);
            }
        },
    }
}

impl Dispatch<ZwpLockedPointerV1, PointerConstraintProxyData> for WprsClientState {
    #[instrument(skip_all, level = "debug")]
    fn event(
        state: &mut Self,
        proxy: &ZwpLockedPointerV1,
        event: zwp_locked_pointer_v1::Event,
        data: &PointerConstraintProxyData,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            zwp_locked_pointer_v1::Event::Locked => {
                handle_host_constraint_event(state, data, true, |c| c.matches_locked(proxy));
            },
            zwp_locked_pointer_v1::Event::Unlocked => {
                handle_host_constraint_event(state, data, false, |c| c.matches_locked(proxy));
            },
            _ => {},
        }
    }
}

impl Dispatch<ZwpConfinedPointerV1, PointerConstraintProxyData> for WprsClientState {
    #[instrument(skip_all, level = "debug")]
    fn event(
        state: &mut Self,
        proxy: &ZwpConfinedPointerV1,
        event: zwp_confined_pointer_v1::Event,
        data: &PointerConstraintProxyData,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            zwp_confined_pointer_v1::Event::Confined => {
                handle_host_constraint_event(state, data, true, |c| c.matches_confined(proxy));
            },
            zwp_confined_pointer_v1::Event::Unconfined => {
                handle_host_constraint_event(state, data, false, |c| c.matches_confined(proxy));
            },
            _ => {},
        }
    }
}

#[cfg(test)]
#[path = "pointer_constraints_tests.rs"]
mod tests;

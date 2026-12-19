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

//! Host `zwp_keyboard_shortcuts_inhibit_v1` client wrappers, desired-inhibitor
//! state tracker, `active`/`inactive` relay, and dynamic registry handlers for
//! `wprsc`.

use std::collections::HashMap;

use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::Dispatch;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::QueueHandle;
use smithay_client_toolkit::reexports::client::backend::ObjectId as SctkObjectId;
use smithay_client_toolkit::reexports::client::globals::GlobalList;
use smithay_client_toolkit::reexports::client::protocol::wl_seat::WlSeat;
use smithay_client_toolkit::reexports::client::protocol::wl_surface::WlSurface;
use smithay_client_toolkit::reexports::protocols::wp::keyboard_shortcuts_inhibit::zv1::client::zwp_keyboard_shortcuts_inhibit_manager_v1::ZwpKeyboardShortcutsInhibitManagerV1;
use smithay_client_toolkit::reexports::protocols::wp::keyboard_shortcuts_inhibit::zv1::client::zwp_keyboard_shortcuts_inhibitor_v1;
use smithay_client_toolkit::reexports::protocols::wp::keyboard_shortcuts_inhibit::zv1::client::zwp_keyboard_shortcuts_inhibitor_v1::ZwpKeyboardShortcutsInhibitorV1;
use smithay_client_toolkit::registry::RegistryHandler;
use smithay_client_toolkit::registry::RegistryState;

use crate::client::WprsClientState;
use wprs_protocol::prelude::*;
use wprs_protocol::serialization::ClientId;
use wprs_protocol::serialization::wayland::ClientSurface;
use wprs_protocol::serialization::wayland::KeyboardShortcutsInhibitEvent;

#[derive(Debug)]
struct HostInhibitorSlot<P> {
    proxy: P,
    active: bool,
}

#[derive(Debug)]
struct DesiredSurfaceInhibit<S, P> {
    remote_desired: bool,
    local_override: bool,
    proxies: Vec<(S, HostInhibitorSlot<P>)>,
}

impl<S, P> Default for DesiredSurfaceInhibit<S, P> {
    fn default() -> Self {
        Self {
            remote_desired: false,
            local_override: false,
            proxies: Vec::new(),
        }
    }
}

impl<S, P> DesiredSurfaceInhibit<S, P> {
    fn is_active(&self) -> bool {
        self.proxies.iter().any(|(_, slot)| slot.active)
    }
}

/// Outcome of updating remote `wprsd` keyboard-shortcuts inhibition intent for
/// a surface.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) enum SetInhibitedOutcome {
    /// Remote no longer desires inhibition on this surface (the entry is
    /// removed immediately unless a local override remains active).
    Cleared,
    /// Remote desires inhibition; callers should materialize any missing host
    /// proxies and, when `already_active` is `true`, immediately notify `wprsd`
    /// that an existing local-override host proxy is already active.
    Desired { already_active: bool },
}

/// Pure-Rust state tracker for desired and materialized
/// `zwp_keyboard_shortcuts_inhibit_v1` surface inhibitors on `wprsc`.
///
/// Key presence tracks whether `wprsd` currently marks a surface inhibited;
/// each entry stores one RAII host inhibitor proxy per live host `wl_seat`
/// together with that proxy's `active` state so multi-seat activation,
/// stale-proxy event rejection, lock/unlock teardown/restore, dynamic
/// seat/global churn, and strict Wayland destroy ordering are enforced
/// uniformly.
#[derive(Debug)]
pub(crate) struct ClientKeyboardShortcutsInhibitState<S, P> {
    surfaces: HashMap<ClientSurface, DesiredSurfaceInhibit<S, P>>,
}

impl<S, P> Default for ClientKeyboardShortcutsInhibitState<S, P> {
    fn default() -> Self {
        Self::new()
    }
}

impl<S, P> ClientKeyboardShortcutsInhibitState<S, P> {
    pub(crate) fn new() -> Self {
        Self {
            surfaces: HashMap::new(),
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.surfaces.is_empty()
    }

    #[cfg(test)]
    pub(crate) fn desired_count(&self) -> usize {
        self.surfaces.len()
    }

    pub(crate) fn materialized_count(&self) -> usize {
        self.surfaces
            .values()
            .map(|entry| entry.proxies.len())
            .sum()
    }

    pub(crate) fn is_desired(&self, surface: ClientSurface) -> bool {
        self.surfaces.contains_key(&surface)
    }

    #[cfg(test)]
    pub(crate) fn is_remote_desired(&self, surface: ClientSurface) -> bool {
        self.surfaces
            .get(&surface)
            .is_some_and(|entry| entry.remote_desired)
    }

    pub(crate) fn any_remote_desired_matching(
        &self,
        mut predicate: impl FnMut(ClientSurface) -> bool,
    ) -> bool {
        self.surfaces
            .iter()
            .any(|(&surface, entry)| entry.remote_desired && predicate(surface))
    }

    pub(crate) fn any_materialized_matching(
        &self,
        mut predicate: impl FnMut(ClientSurface) -> bool,
    ) -> bool {
        self.surfaces
            .iter()
            .any(|(&surface, entry)| !entry.proxies.is_empty() && predicate(surface))
    }

    pub(crate) fn materialized_surfaces(&self) -> Vec<ClientSurface> {
        let mut surfaces: Vec<ClientSurface> = self
            .surfaces
            .iter()
            .filter_map(|(&surface, entry)| (!entry.proxies.is_empty()).then_some(surface))
            .collect();
        surfaces.sort_unstable_by_key(|s| (s.client.0, s.surface.0));
        surfaces
    }

    #[cfg(test)]
    pub(crate) fn is_active(&self, surface: ClientSurface) -> bool {
        self.surfaces
            .get(&surface)
            .is_some_and(DesiredSurfaceInhibit::is_active)
    }

    pub(crate) fn has_proxy(&self, surface: ClientSurface, seat: &S) -> bool
    where
        S: PartialEq,
    {
        self.surfaces
            .get(&surface)
            .is_some_and(|entry| entry.proxies.iter().any(|(s, _)| s == seat))
    }

    /// Updates remote `wprsd` desired inhibition state for `surface`.
    ///
    /// Preserves any existing local-override host proxy so upgrading a locally
    /// forced-grabbed toplevel to remote-desired never sends duplicate
    /// `inhibit_shortcuts` requests to the host compositor.
    pub(crate) fn set_inhibited(
        &mut self,
        surface: ClientSurface,
        inhibit: bool,
    ) -> SetInhibitedOutcome {
        if inhibit {
            let entry = self.surfaces.entry(surface).or_default();
            let was_remote = entry.remote_desired;
            entry.remote_desired = true;
            SetInhibitedOutcome::Desired {
                already_active: !was_remote && entry.is_active(),
            }
        } else {
            let remove = if let Some(entry) = self.surfaces.get_mut(&surface) {
                entry.remote_desired = false;
                !entry.local_override
            } else {
                false
            };
            if remove {
                let _ = self.surfaces.remove(&surface);
            }
            SetInhibitedOutcome::Cleared
        }
    }

    /// Sets or clears the local escape-chord override (`ForcedGrabbed`) on
    /// `surface`, dropping host proxies when neither remote nor local
    /// inhibition remains desired.
    pub(crate) fn set_local_override(&mut self, surface: ClientSurface, enabled: bool) {
        if enabled {
            self.surfaces.entry(surface).or_default().local_override = true;
        } else {
            let remove = if let Some(entry) = self.surfaces.get_mut(&surface) {
                entry.local_override = false;
                !entry.remote_desired
            } else {
                false
            };
            if remove {
                let _ = self.surfaces.remove(&surface);
            }
        }
    }

    /// Stores a newly created host inhibitor proxy for `(surface, seat)`.
    pub(crate) fn insert_proxy(&mut self, surface: ClientSurface, seat: S, proxy: P)
    where
        S: PartialEq,
    {
        let entry = self
            .surfaces
            .get_mut(&surface)
            .expect("insert_proxy called for non-desired surface");
        assert!(
            !entry.proxies.iter().any(|(s, _)| s == &seat),
            "Duplicate host keyboard shortcuts inhibitor created for {surface:?}"
        );
        entry.proxies.push((
            seat,
            HostInhibitorSlot {
                proxy,
                active: false,
            },
        ));
    }

    /// Returns all desired surfaces sorted deterministically by
    /// `(client, surface)`.
    pub(crate) fn desired_surfaces_sorted(&self) -> Vec<ClientSurface> {
        let mut surfaces: Vec<ClientSurface> = self.surfaces.keys().copied().collect();
        surfaces.sort_unstable_by_key(|s| (s.client.0, s.surface.0));
        surfaces
    }

    /// Records a host `active` event on `(surface, seat)`, returning `true` iff
    /// the event matched a live proxy while unlocked, `wprsd` desires
    /// inhibition on `surface`, and `surface` transitioned from inactive to
    /// active.
    pub(crate) fn on_host_active(
        &mut self,
        surface: ClientSurface,
        seat: &S,
        session_locked: bool,
        matches_proxy: impl FnOnce(&P) -> bool,
    ) -> bool
    where
        S: PartialEq,
    {
        if session_locked {
            return false;
        }
        let Some(entry) = self.surfaces.get_mut(&surface) else {
            return false;
        };
        let was_any_active = entry.is_active();
        let Some((_, slot)) = entry.proxies.iter_mut().find(|(s, _)| s == seat) else {
            return false;
        };
        if !matches_proxy(&slot.proxy) || slot.active {
            return false;
        }
        slot.active = true;
        entry.remote_desired && !was_any_active
    }

    /// Records a host `inactive` event on `(surface, seat)`, returning `true`
    /// iff the event matched an active live proxy, `wprsd` desires inhibition
    /// on `surface`, and `surface` transitioned from active to inactive across
    /// all seats.
    pub(crate) fn on_host_inactive(
        &mut self,
        surface: ClientSurface,
        seat: &S,
        matches_proxy: impl FnOnce(&P) -> bool,
    ) -> bool
    where
        S: PartialEq,
    {
        let Some(entry) = self.surfaces.get_mut(&surface) else {
            return false;
        };
        let Some((_, slot)) = entry.proxies.iter_mut().find(|(s, _)| s == seat) else {
            return false;
        };
        if !matches_proxy(&slot.proxy) || !slot.active {
            return false;
        }
        slot.active = false;
        entry.remote_desired && !entry.is_active()
    }

    /// Tears down all materialized host proxies for surfaces matching
    /// `predicate` in deterministic `(client, surface)` order, clearing any
    /// local override on them while preserving `remote_desired` entries for
    /// re-materialization on re-grab.
    ///
    /// Returns the sorted list of remote-desired surfaces that transitioned
    /// from active to inactive so the caller notifies `wprsd` only for
    /// remote-requested inhibitors.
    pub(crate) fn escape_surfaces(
        &mut self,
        mut predicate: impl FnMut(ClientSurface) -> bool,
    ) -> Vec<ClientSurface> {
        let matching: Vec<ClientSurface> = self
            .desired_surfaces_sorted()
            .into_iter()
            .filter(|&surface| predicate(surface))
            .collect();
        let mut deactivated = Vec::new();
        for surface in matching {
            let remove = if let Some(entry) = self.surfaces.get_mut(&surface) {
                entry.local_override = false;
                if entry.remote_desired && entry.is_active() {
                    deactivated.push(surface);
                }
                entry.proxies.clear();
                !entry.remote_desired
            } else {
                false
            };
            if remove {
                let _ = self.surfaces.remove(&surface);
            }
        }
        deactivated
    }

    /// Drops every materialized host proxy in deterministic `(client, surface)`
    /// order while retaining desired surface keys for restore on unlock or
    /// dynamic global re-advertisement.
    ///
    /// Returns the sorted list of remote-desired surfaces that transitioned
    /// from active to inactive so the caller can notify `wprsd`.
    pub(crate) fn clear_all_proxies(&mut self) -> Vec<ClientSurface> {
        let surfaces = self.desired_surfaces_sorted();
        let mut deactivated = Vec::new();
        for surface in surfaces {
            if let Some(entry) = self.surfaces.get_mut(&surface) {
                if entry.remote_desired && entry.is_active() {
                    deactivated.push(surface);
                }
                entry.proxies.clear();
            }
        }
        deactivated
    }

    /// Drops every materialized host proxy in deterministic `(client, surface)`
    /// order and forgets all desired surfaces (used on transport disconnect).
    pub(crate) fn clear(&mut self) {
        let _ = self.clear_all_proxies();
        self.surfaces.clear();
    }

    /// Drops every materialized host proxy belonging to removed `seat` in
    /// deterministic `(client, surface)` order, returning remote-desired
    /// surfaces that transitioned from active to inactive.
    pub(crate) fn on_seat_removed(&mut self, seat: &S) -> Vec<ClientSurface>
    where
        S: PartialEq,
    {
        let surfaces = self.desired_surfaces_sorted();
        let mut deactivated = Vec::new();
        for surface in surfaces {
            if let Some(entry) = self.surfaces.get_mut(&surface) {
                let was_active = entry.is_active();
                if let Some(pos) = entry.proxies.iter().position(|(s, _)| s == seat) {
                    let _ = entry.proxies.remove(pos);
                    if entry.remote_desired && was_active && !entry.is_active() {
                        deactivated.push(surface);
                    }
                }
            }
        }
        deactivated
    }

    /// Removes `surface` from desired state and immediately drops all host
    /// proxies (used on surface destruction strictly before `wl_surface.destroy`).
    pub(crate) fn remove_surface(&mut self, surface: ClientSurface) -> bool {
        self.surfaces.remove(&surface).is_some()
    }

    /// Removes every surface belonging to `client` in deterministic surface ID
    /// order, dropping every host proxy strictly before any `wl_surface.destroy`.
    pub(crate) fn remove_client(&mut self, client: ClientId) -> usize {
        let mut matching: Vec<ClientSurface> = self
            .surfaces
            .keys()
            .copied()
            .filter(|s| s.client == client)
            .collect();
        matching.sort_unstable_by_key(|s| s.surface.0);
        let removed = matching.len();
        for surface in matching {
            let _ = self.surfaces.remove(&surface);
        }
        removed
    }
}

/// User data attached to a host `zwp_keyboard_shortcuts_inhibitor_v1` proxy,
/// pairing it with its remote [`ClientSurface`] and owning host `wl_seat`.
#[derive(Debug, Clone, Eq, PartialEq)]
pub(crate) struct KeyboardShortcutsInhibitorProxyData {
    pub(crate) surface: ClientSurface,
    pub(crate) seat_id: SctkObjectId,
}

/// RAII holder for a host `zwp_keyboard_shortcuts_inhibitor_v1` proxy, sending
/// `zwp_keyboard_shortcuts_inhibitor_v1.destroy` on drop.
#[derive(Debug)]
pub(crate) struct HostKeyboardShortcutsInhibitor(ZwpKeyboardShortcutsInhibitorV1);

impl HostKeyboardShortcutsInhibitor {
    pub(crate) fn matches(&self, proxy: &ZwpKeyboardShortcutsInhibitorV1) -> bool {
        &self.0 == proxy
    }
}

impl Drop for HostKeyboardShortcutsInhibitor {
    fn drop(&mut self) {
        self.0.destroy();
    }
}

// TODO: Replace this thin wrapper with an upstream `smithay-client-toolkit`
// `zwp_keyboard_shortcuts_inhibit_v1` helper if SCTK adds one (0.21.1 does not
// provide a client-side wrapper for `keyboard-shortcuts-inhibit-unstable-v1`).
/// Bound host `zwp_keyboard_shortcuts_inhibit_manager_v1` (v1) global with
/// RAII `destroy()` on drop and dynamic registry attach/remove support.
#[derive(Debug)]
pub(crate) struct HostKeyboardShortcutsInhibitManager {
    global_name: u32,
    manager: ZwpKeyboardShortcutsInhibitManagerV1,
}

impl HostKeyboardShortcutsInhibitManager {
    pub(crate) fn bind(globals: &GlobalList, qh: &QueueHandle<WprsClientState>) -> Option<Self> {
        let global_name = globals.contents().with_list(|list| {
            list.iter()
                .find(|g| g.interface == ZwpKeyboardShortcutsInhibitManagerV1::interface().name)
                .map(|g| g.name)
        });
        let Some(global_name) = global_name else {
            warn!("zwp_keyboard_shortcuts_inhibit_manager_v1 is not available.");
            return None;
        };
        match globals.bind::<ZwpKeyboardShortcutsInhibitManagerV1, _, _>(qh, 1..=1, ()) {
            Ok(manager) => Some(Self {
                global_name,
                manager,
            }),
            Err(err) => {
                warn!("zwp_keyboard_shortcuts_inhibit_manager_v1 is not available: {err}");
                None
            },
        }
    }

    pub(crate) fn bind_runtime(
        registry: &RegistryState,
        qh: &QueueHandle<WprsClientState>,
        name: u32,
    ) -> Option<Self> {
        match registry.bind_specific::<ZwpKeyboardShortcutsInhibitManagerV1, _, _>(
            qh,
            name,
            1..=1,
            (),
        ) {
            Ok(manager) => Some(Self {
                global_name: name,
                manager,
            }),
            Err(err) => {
                warn!(
                    name,
                    "Failed to bind runtime zwp_keyboard_shortcuts_inhibit_manager_v1: {err}"
                );
                None
            },
        }
    }

    pub(crate) fn global_name(&self) -> u32 {
        self.global_name
    }

    pub(crate) fn inhibit_shortcuts(
        &self,
        surface: &WlSurface,
        seat: &WlSeat,
        client_surface: ClientSurface,
        qh: &QueueHandle<WprsClientState>,
    ) -> HostKeyboardShortcutsInhibitor {
        let data = KeyboardShortcutsInhibitorProxyData {
            surface: client_surface,
            seat_id: seat.id(),
        };
        HostKeyboardShortcutsInhibitor(self.manager.inhibit_shortcuts(surface, seat, qh, data))
    }
}

impl Drop for HostKeyboardShortcutsInhibitManager {
    fn drop(&mut self) {
        self.manager.destroy();
    }
}

impl RegistryHandler<WprsClientState> for HostKeyboardShortcutsInhibitManager {
    fn new_global(
        data: &mut WprsClientState,
        _conn: &Connection,
        qh: &QueueHandle<WprsClientState>,
        name: u32,
        interface: &str,
        _version: u32,
    ) {
        if interface == ZwpKeyboardShortcutsInhibitManagerV1::interface().name {
            data.on_keyboard_shortcuts_inhibit_global_added(qh, name);
        }
    }

    fn remove_global(
        data: &mut WprsClientState,
        _conn: &Connection,
        _qh: &QueueHandle<WprsClientState>,
        name: u32,
        interface: &str,
    ) {
        if interface == ZwpKeyboardShortcutsInhibitManagerV1::interface().name {
            data.on_keyboard_shortcuts_inhibit_global_removed(name);
        }
    }
}

impl Dispatch<ZwpKeyboardShortcutsInhibitorV1, KeyboardShortcutsInhibitorProxyData>
    for WprsClientState
{
    #[instrument(skip_all, level = "debug")]
    fn event(
        state: &mut Self,
        proxy: &ZwpKeyboardShortcutsInhibitorV1,
        event: zwp_keyboard_shortcuts_inhibitor_v1::Event,
        data: &KeyboardShortcutsInhibitorProxyData,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        let active = match event {
            zwp_keyboard_shortcuts_inhibitor_v1::Event::Active => true,
            zwp_keyboard_shortcuts_inhibitor_v1::Event::Inactive => false,
            _ => return,
        };
        let changed = if active {
            let locked = state.is_session_locked();
            state.keyboard_shortcuts_inhibit.on_host_active(
                data.surface,
                &data.seat_id,
                locked,
                |host| host.matches(proxy),
            )
        } else {
            state
                .keyboard_shortcuts_inhibit
                .on_host_inactive(data.surface, &data.seat_id, |host| host.matches(proxy))
        };
        if changed {
            state.send_keyboard_shortcuts_inhibit_event(KeyboardShortcutsInhibitEvent {
                surface: data.surface,
                active,
            });
        }
    }
}

#[cfg(test)]
#[path = "keyboard_shortcuts_inhibit_tests.rs"]
mod tests;

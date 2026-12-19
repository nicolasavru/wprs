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

//! Host `zwp_idle_inhibit_v1` client wrappers, desired-inhibitor state
//! tracker, and dynamic registry handlers for `wprsc`.

use std::collections::HashMap;

use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::QueueHandle;
use smithay_client_toolkit::reexports::client::globals::GlobalList;
use smithay_client_toolkit::reexports::client::protocol::wl_surface::WlSurface;
use smithay_client_toolkit::reexports::protocols::wp::idle_inhibit::zv1::client::zwp_idle_inhibit_manager_v1::ZwpIdleInhibitManagerV1;
use smithay_client_toolkit::reexports::protocols::wp::idle_inhibit::zv1::client::zwp_idle_inhibitor_v1::ZwpIdleInhibitorV1;
use smithay_client_toolkit::registry::RegistryHandler;
use smithay_client_toolkit::registry::RegistryState;

use crate::client::WprsClientState;
use wprs_protocol::prelude::*;
use wprs_protocol::serialization::ClientId;
use wprs_protocol::serialization::wayland::ClientSurface;

/// Pure-Rust state tracker for desired and materialized `zwp_idle_inhibit_v1`
/// surface inhibitors on `wprsc`.
///
/// Key presence tracks whether `wprsd` currently marks the surface inhibited;
/// `Some(proxy)` holds the single live host `zwp_idle_inhibitor_v1` proxy and
/// `None` denotes an inhibited surface whose host proxy is deferred (host
/// lacks the global, session is locked, or the host `wl_surface` has not been
/// created yet).
#[derive(Debug)]
pub(crate) struct ClientIdleInhibitState<P> {
    surfaces: HashMap<ClientSurface, Option<P>>,
}

impl<P> Default for ClientIdleInhibitState<P> {
    fn default() -> Self {
        Self::new()
    }
}

impl<P> ClientIdleInhibitState<P> {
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
        self.surfaces.values().filter(|p| p.is_some()).count()
    }

    pub(crate) fn is_desired(&self, surface: ClientSurface) -> bool {
        self.surfaces.contains_key(&surface)
    }

    pub(crate) fn is_materialized(&self, surface: ClientSurface) -> bool {
        self.surfaces.get(&surface).is_some_and(Option::is_some)
    }

    /// Updates the desired inhibition state for `surface`.
    ///
    /// Returns `true` iff `inhibit == true` and `surface` does not yet have a
    /// materialized host proxy (so callers never create duplicate proxies when
    /// `inhibit == true` arrives for an already-materialized surface).
    /// Setting `inhibit == false` drops any active host proxy immediately and
    /// is idempotent when the surface is not inhibited.
    pub(crate) fn set_inhibited(&mut self, surface: ClientSurface, inhibit: bool) -> bool {
        if inhibit {
            let slot = self.surfaces.entry(surface).or_insert(None);
            slot.is_none()
        } else {
            let _ = self.surfaces.remove(&surface);
            false
        }
    }

    /// Stores a newly created host inhibitor proxy for an unmaterialized
    /// desired surface.
    pub(crate) fn set_proxy(&mut self, surface: ClientSurface, proxy: P) {
        let slot = self
            .surfaces
            .get_mut(&surface)
            .expect("set_proxy called for non-desired surface");
        assert!(
            slot.is_none(),
            "Duplicate host idle inhibitor created for {surface:?}"
        );
        *slot = Some(proxy);
    }

    /// Returns desired surfaces currently lacking a materialized host proxy,
    /// sorted deterministically by `(client, surface)`.
    pub(crate) fn unmaterialized_surfaces_sorted(&self) -> Vec<ClientSurface> {
        let mut surfaces: Vec<ClientSurface> = self
            .surfaces
            .iter()
            .filter_map(|(&surface, proxy)| proxy.is_none().then_some(surface))
            .collect();
        surfaces.sort_unstable_by_key(|s| (s.client.0, s.surface.0));
        surfaces
    }

    /// Drops every materialized host proxy in deterministic `(client, surface)`
    /// order while retaining desired surface keys for restore on unlock or
    /// dynamic global re-advertisement.
    pub(crate) fn clear_all_proxies(&mut self) {
        let mut materialized: Vec<ClientSurface> = self
            .surfaces
            .iter()
            .filter_map(|(&surface, proxy)| proxy.is_some().then_some(surface))
            .collect();
        materialized.sort_unstable_by_key(|s| (s.client.0, s.surface.0));
        for surface in materialized {
            if let Some(slot) = self.surfaces.get_mut(&surface) {
                *slot = None;
            }
        }
    }

    /// Drops every materialized host proxy in deterministic `(client, surface)`
    /// order and forgets all desired surfaces (used on transport disconnect).
    pub(crate) fn clear(&mut self) {
        self.clear_all_proxies();
        self.surfaces.clear();
    }

    /// Removes `surface` from desired state and immediately drops any host
    /// proxy (used on surface destruction before `wl_surface.destroy`).
    pub(crate) fn remove_surface(&mut self, surface: ClientSurface) -> bool {
        self.surfaces.remove(&surface).is_some()
    }

    /// Removes every surface belonging to `client` in deterministic surface ID
    /// order, dropping every host proxy before any `wl_surface.destroy`.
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

/// RAII holder for a host `zwp_idle_inhibitor_v1` proxy, sending
/// `zwp_idle_inhibitor_v1.destroy` on drop.
#[derive(Debug)]
pub(crate) struct HostIdleInhibitor(ZwpIdleInhibitorV1);

impl Drop for HostIdleInhibitor {
    fn drop(&mut self) {
        self.0.destroy();
    }
}

/// Bound host `zwp_idle_inhibit_manager_v1` (v1) global with RAII `destroy()`
/// on drop and dynamic registry attach/remove support.
#[derive(Debug)]
pub(crate) struct HostIdleInhibitManager {
    global_name: u32,
    manager: ZwpIdleInhibitManagerV1,
}

impl HostIdleInhibitManager {
    pub(crate) fn bind(globals: &GlobalList, qh: &QueueHandle<WprsClientState>) -> Option<Self> {
        let global_name = globals.contents().with_list(|list| {
            list.iter()
                .find(|g| g.interface == ZwpIdleInhibitManagerV1::interface().name)
                .map(|g| g.name)
        });
        let Some(global_name) = global_name else {
            warn!("zwp_idle_inhibit_manager_v1 is not available.");
            return None;
        };
        match globals.bind::<ZwpIdleInhibitManagerV1, _, _>(qh, 1..=1, ()) {
            Ok(manager) => Some(Self {
                global_name,
                manager,
            }),
            Err(err) => {
                warn!("zwp_idle_inhibit_manager_v1 is not available: {err}");
                None
            },
        }
    }

    pub(crate) fn bind_runtime(
        registry: &RegistryState,
        qh: &QueueHandle<WprsClientState>,
        name: u32,
    ) -> Option<Self> {
        match registry.bind_specific::<ZwpIdleInhibitManagerV1, _, _>(qh, name, 1..=1, ()) {
            Ok(manager) => Some(Self {
                global_name: name,
                manager,
            }),
            Err(err) => {
                warn!(
                    name,
                    "Failed to bind runtime zwp_idle_inhibit_manager_v1: {err}"
                );
                None
            },
        }
    }

    pub(crate) fn global_name(&self) -> u32 {
        self.global_name
    }

    pub(crate) fn create_inhibitor(
        &self,
        surface: &WlSurface,
        qh: &QueueHandle<WprsClientState>,
    ) -> HostIdleInhibitor {
        HostIdleInhibitor(self.manager.create_inhibitor(surface, qh, ()))
    }
}

impl Drop for HostIdleInhibitManager {
    fn drop(&mut self) {
        self.manager.destroy();
    }
}

impl RegistryHandler<WprsClientState> for HostIdleInhibitManager {
    fn new_global(
        data: &mut WprsClientState,
        _conn: &Connection,
        qh: &QueueHandle<WprsClientState>,
        name: u32,
        interface: &str,
        _version: u32,
    ) {
        if interface == ZwpIdleInhibitManagerV1::interface().name {
            data.on_idle_inhibit_global_added(qh, name);
        }
    }

    fn remove_global(
        data: &mut WprsClientState,
        _conn: &Connection,
        _qh: &QueueHandle<WprsClientState>,
        name: u32,
        interface: &str,
    ) {
        if interface == ZwpIdleInhibitManagerV1::interface().name {
            data.on_idle_inhibit_global_removed(name);
        }
    }
}

#[cfg(test)]
#[path = "idle_inhibit_tests.rs"]
mod tests;

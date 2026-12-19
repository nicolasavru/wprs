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

//! `zwp_idle_inhibit_v1` global, per-surface inhibitor refcounting, and
//! reconnect resync handlers for `wprsd`.

use std::collections::HashMap;
use std::collections::hash_map::Entry;

use smithay::reexports::wayland_protocols::wp::idle_inhibit::zv1::server::zwp_idle_inhibit_manager_v1;
use smithay::reexports::wayland_protocols::wp::idle_inhibit::zv1::server::zwp_idle_inhibit_manager_v1::ZwpIdleInhibitManagerV1;
use smithay::reexports::wayland_protocols::wp::idle_inhibit::zv1::server::zwp_idle_inhibitor_v1;
use smithay::reexports::wayland_protocols::wp::idle_inhibit::zv1::server::zwp_idle_inhibitor_v1::ZwpIdleInhibitorV1;
use smithay::reexports::wayland_server::Client;
use smithay::reexports::wayland_server::DataInit;
use smithay::reexports::wayland_server::Dispatch;
use smithay::reexports::wayland_server::DisplayHandle;
use smithay::reexports::wayland_server::GlobalDispatch;
use smithay::reexports::wayland_server::New;
use smithay::reexports::wayland_server::Resource;
use smithay::reexports::wayland_server::backend::ClientId as BackendClientId;
use smithay::reexports::wayland_server::backend::GlobalId;

use wprs_protocol::prelude::*;
use wprs_protocol::serialization::Request;
use wprs_protocol::serialization::SendType;
use wprs_protocol::serialization::wayland::ClientSurface;
use wprs_protocol::serialization::wayland::IdleInhibitRequest;
use wprs_protocol::serialization::wayland::WlSurfaceId;
use crate::server::WprsServerState;
use crate::proto_conv::ClientSurfaceExt;

/// Internal monotonic identifier for a live `zwp_idle_inhibitor_v1` resource.
#[derive(Debug, Copy, Clone, Hash, Eq, PartialEq, Ord, PartialOrd)]
pub(crate) struct IdleInhibitorHandle(u64);

#[derive(Debug, Clone, Eq, PartialEq)]
struct InhibitorEntry<R> {
    surface: ClientSurface,
    resource: R,
}

#[derive(Debug, Clone, Eq, PartialEq)]
struct SurfaceInhibitors {
    surface: ClientSurface,
    inhibitors: Vec<IdleInhibitorHandle>,
}

/// Pure-Rust refcounting registry for `zwp_idle_inhibit_v1` on `wprsd`.
///
/// Tracks multiple simultaneous inhibitors per `wl_surface`, emitting wire
/// transitions only on `0 -> 1` and `1 -> 0`, guaranteeing idempotent teardown
/// across explicit `Request::Destroy` and implicit `Dispatch::destroyed`,
/// clearing all surface inhibitors on `wl_surface` destruction, and pruning
/// dead resources/surfaces during `wprsc` reconnect resync.
#[derive(Debug)]
pub(crate) struct IdleInhibitRegistry<R> {
    next_id: u64,
    by_inhibitor: HashMap<IdleInhibitorHandle, InhibitorEntry<R>>,
    by_surface: HashMap<WlSurfaceId, SurfaceInhibitors>,
}

impl<R> IdleInhibitRegistry<R> {
    pub(crate) fn new() -> Self {
        Self {
            next_id: 1,
            by_inhibitor: HashMap::new(),
            by_surface: HashMap::new(),
        }
    }

    pub(crate) fn inhibited_surface_count(&self) -> usize {
        self.by_surface.len()
    }

    pub(crate) fn inhibitor_count(&self) -> usize {
        self.by_inhibitor.len()
    }

    #[cfg(test)]
    pub(crate) fn surface_inhibitor_count(&self, surface_id: WlSurfaceId) -> usize {
        self.by_surface
            .get(&surface_id)
            .map_or(0, |entry| entry.inhibitors.len())
    }

    #[cfg(test)]
    pub(crate) fn is_surface_inhibited(&self, surface_id: WlSurfaceId) -> bool {
        self.by_surface.contains_key(&surface_id)
    }

    fn allocate_handle(&mut self) -> IdleInhibitorHandle {
        let id = self.next_id;
        self.next_id = self
            .next_id
            .checked_add(1)
            .expect("IdleInhibitorHandle counter overflowed u64");
        IdleInhibitorHandle(id)
    }

    /// Registers a pre-allocated inhibitor handle on `surface`, returning
    /// `true` iff this transitioned `surface` from uninhibited to inhibited
    /// (`0 -> 1`).
    fn insert_allocated(
        &mut self,
        handle: IdleInhibitorHandle,
        surface: ClientSurface,
        resource: R,
    ) -> bool {
        let prev = self
            .by_inhibitor
            .insert(handle, InhibitorEntry { surface, resource });
        assert!(prev.is_none(), "Duplicate IdleInhibitorHandle {handle:?}");
        match self.by_surface.entry(surface.surface) {
            Entry::Vacant(vacant) => {
                vacant.insert(SurfaceInhibitors {
                    surface,
                    inhibitors: vec![handle],
                });
                true
            },
            Entry::Occupied(mut occupied) => {
                let entry = occupied.get_mut();
                assert_eq!(
                    entry.surface, surface,
                    "Mismatched ClientId for WlSurfaceId {:?}",
                    surface.surface
                );
                entry.inhibitors.push(handle);
                false
            },
        }
    }

    #[cfg(test)]
    pub(crate) fn create(
        &mut self,
        surface: ClientSurface,
        resource: R,
    ) -> (IdleInhibitorHandle, bool) {
        let handle = self.allocate_handle();
        let transitioned = self.insert_allocated(handle, surface, resource);
        (handle, transitioned)
    }

    /// Removes a single inhibitor by handle (idempotent), returning
    /// `Some(surface)` iff this transitioned `surface` from `1 -> 0`.
    pub(crate) fn destroy(&mut self, handle: IdleInhibitorHandle) -> Option<ClientSurface> {
        let entry = self.by_inhibitor.remove(&handle)?;
        let Entry::Occupied(mut occupied) = self.by_surface.entry(entry.surface.surface) else {
            return None;
        };
        let inhibitors = &mut occupied.get_mut().inhibitors;
        if let Some(pos) = inhibitors.iter().position(|h| *h == handle) {
            inhibitors.swap_remove(pos);
        }
        if inhibitors.is_empty() {
            occupied.remove();
            Some(entry.surface)
        } else {
            None
        }
    }

    /// Removes every inhibitor attached to a destroyed `wl_surface`, returning
    /// `Some(surface)` iff the surface was inhibited (`>=1 -> 0`).
    pub(crate) fn on_surface_destroyed(
        &mut self,
        surface_id: WlSurfaceId,
    ) -> Option<ClientSurface> {
        let removed = self.by_surface.remove(&surface_id)?;
        for handle in removed.inhibitors {
            let _ = self.by_inhibitor.remove(&handle);
        }
        Some(removed.surface)
    }

    /// Prunes dead surfaces and dead inhibitor resources, then returns
    /// `IdleInhibitRequest { surface, inhibit: true }` for every remaining
    /// live inhibited surface in deterministic `(client, surface)` order.
    pub(crate) fn resync_requests(
        &mut self,
        mut is_inhibitor_live: impl FnMut(&R) -> bool,
        mut is_surface_live: impl FnMut(WlSurfaceId) -> bool,
    ) -> Vec<IdleInhibitRequest> {
        let dead_surfaces: Vec<WlSurfaceId> = self
            .by_surface
            .keys()
            .copied()
            .filter(|&surface_id| !is_surface_live(surface_id))
            .collect();
        for surface_id in dead_surfaces {
            let _ = self.on_surface_destroyed(surface_id);
        }

        let dead_inhibitors: Vec<IdleInhibitorHandle> = self
            .by_inhibitor
            .iter()
            .filter_map(|(&handle, entry)| (!is_inhibitor_live(&entry.resource)).then_some(handle))
            .collect();
        for handle in dead_inhibitors {
            let _ = self.destroy(handle);
        }

        let mut live_surfaces: Vec<ClientSurface> = self
            .by_surface
            .values()
            .map(|entry| entry.surface)
            .collect();
        live_surfaces.sort_unstable_by_key(|s| (s.client.0, s.surface.0));
        live_surfaces
            .into_iter()
            .map(|surface| IdleInhibitRequest {
                surface,
                inhibit: true,
            })
            .collect()
    }
}

impl<R> Default for IdleInhibitRegistry<R> {
    fn default() -> Self {
        Self::new()
    }
}

/// Per-resource user data for `zwp_idle_inhibitor_v1`.
///
/// Rejected or dead-surface requests initialize with `handle: None` so their
/// destruction never affects any live inhibitor refcount.
pub struct IdleInhibitorResourceData {
    handle: Option<IdleInhibitorHandle>,
}

impl IdleInhibitorResourceData {
    const fn live(handle: IdleInhibitorHandle) -> Self {
        Self {
            handle: Some(handle),
        }
    }

    const fn inert() -> Self {
        Self { handle: None }
    }
}

// TODO: Switch to `smithay::wayland::idle_inhibit::IdleInhibitManagerState`
// once Smithay implements `Dispatch::destroyed()` for `ZwpIdleInhibitorV1` so
// abrupt client disconnects invoke `uninhibit` (currently Smithay only handles
// explicit `Request::Destroy` and leaks inhibition on disconnect).
/// Server-side `zwp_idle_inhibit_manager_v1` (v1) global and per-surface
/// refcounted inhibitor registry.
pub struct IdleInhibitManagerState {
    _global: GlobalId,
    registry: IdleInhibitRegistry<ZwpIdleInhibitorV1>,
}

impl IdleInhibitManagerState {
    pub fn new(dh: &DisplayHandle) -> Self {
        let global = dh.create_global::<WprsServerState, ZwpIdleInhibitManagerV1, _>(1, ());
        Self {
            _global: global,
            registry: IdleInhibitRegistry::new(),
        }
    }

    pub fn inhibited_surface_count(&self) -> usize {
        self.registry.inhibited_surface_count()
    }

    pub fn live_inhibitor_count(&self) -> usize {
        self.registry.inhibitor_count()
    }
}

impl WprsServerState {
    fn send_idle_inhibit(&self, surface: ClientSurface, inhibit: bool) {
        if self.is_connected() {
            self.serializer
                .writer()
                .send(SendType::Object(Request::IdleInhibit(IdleInhibitRequest {
                    surface,
                    inhibit,
                })));
        }
    }

    fn destroy_idle_inhibitor(&mut self, handle: IdleInhibitorHandle) {
        if let Some(surface) = self.idle_inhibit_manager_state.registry.destroy(handle) {
            self.send_idle_inhibit(surface, false);
        }
    }

    /// Clears all inhibitors bound to `surface_id` when its `wl_surface` is
    /// destroyed, emitting `inhibit = false` strictly before
    /// `SurfaceRequestPayload::Destroyed`.
    pub(crate) fn on_idle_inhibit_surface_destroyed(&mut self, surface_id: WlSurfaceId) {
        if let Some(surface) = self
            .idle_inhibit_manager_state
            .registry
            .on_surface_destroyed(surface_id)
        {
            self.send_idle_inhibit(surface, false);
        }
    }

    /// Re-sends `IdleInhibitRequest { surface, inhibit: true }` for every
    /// currently inhibited live surface when `wprsc` connects.
    pub(crate) fn resync_idle_inhibitors(&mut self) {
        if !self.is_connected() {
            return;
        }
        let object_map = &self.object_map;
        let requests = self
            .idle_inhibit_manager_state
            .registry
            .resync_requests(Resource::is_alive, |surface_id| {
                object_map.contains_key(&surface_id)
            });
        let writer = self.serializer.writer();
        for req in requests {
            writer.send(SendType::Object(Request::IdleInhibit(req)));
        }
    }
}

impl GlobalDispatch<ZwpIdleInhibitManagerV1, ()> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &Client,
        resource: New<ZwpIdleInhibitManagerV1>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl Dispatch<ZwpIdleInhibitManagerV1, ()> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn request(
        state: &mut Self,
        _client: &Client,
        _manager: &ZwpIdleInhibitManagerV1,
        request: zwp_idle_inhibit_manager_v1::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            zwp_idle_inhibit_manager_v1::Request::CreateInhibitor { id, surface } => {
                if !surface.is_alive() {
                    data_init.init(id, IdleInhibitorResourceData::inert());
                    return;
                }
                if let Err(err) = state.insert_surface(&surface) {
                    warn!("Ignoring zwp_idle_inhibit_v1 request for unindexed surface: {err:?}");
                    data_init.init(id, IdleInhibitorResourceData::inert());
                    return;
                }
                let Ok(client_surface) = ClientSurface::from_surface(&surface) else {
                    data_init.init(id, IdleInhibitorResourceData::inert());
                    return;
                };
                let handle = state.idle_inhibit_manager_state.registry.allocate_handle();
                let resource = data_init.init(id, IdleInhibitorResourceData::live(handle));
                if state.idle_inhibit_manager_state.registry.insert_allocated(
                    handle,
                    client_surface,
                    resource,
                ) {
                    state.send_idle_inhibit(client_surface, true);
                }
            },
            zwp_idle_inhibit_manager_v1::Request::Destroy => {},
            _ => {},
        }
    }
}

impl Dispatch<ZwpIdleInhibitorV1, IdleInhibitorResourceData> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &ZwpIdleInhibitorV1,
        request: zwp_idle_inhibitor_v1::Request,
        data: &IdleInhibitorResourceData,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        if let zwp_idle_inhibitor_v1::Request::Destroy = request
            && let Some(handle) = data.handle
        {
            state.destroy_idle_inhibitor(handle);
        }
    }

    #[instrument(skip_all, level = "debug")]
    fn destroyed(
        state: &mut Self,
        _client: BackendClientId,
        _resource: &ZwpIdleInhibitorV1,
        data: &IdleInhibitorResourceData,
    ) {
        if let Some(handle) = data.handle {
            state.destroy_idle_inhibitor(handle);
        }
    }
}

#[cfg(test)]
#[path = "idle_inhibit_tests.rs"]
mod tests;

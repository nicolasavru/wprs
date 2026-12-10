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

//! Bridges `zwp_xwayland_keyboard_grab_v1` requests from `Xwayland` onto outer
//! `zwp_keyboard_shortcuts_inhibit_v1` inhibitors in `xwayland-xdg-shell`.

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::hash::Hash;

use smithay::input::Seat;
use smithay::reexports::wayland_protocols::xwayland::keyboard_grab::zv1::server::zwp_xwayland_keyboard_grab_manager_v1;
use smithay::reexports::wayland_protocols::xwayland::keyboard_grab::zv1::server::zwp_xwayland_keyboard_grab_manager_v1::ZwpXwaylandKeyboardGrabManagerV1;
use smithay::reexports::wayland_protocols::xwayland::keyboard_grab::zv1::server::zwp_xwayland_keyboard_grab_v1;
use smithay::reexports::wayland_protocols::xwayland::keyboard_grab::zv1::server::zwp_xwayland_keyboard_grab_v1::ZwpXwaylandKeyboardGrabV1;
use smithay::reexports::wayland_server::Client;
use smithay::reexports::wayland_server::DataInit;
use smithay::reexports::wayland_server::Dispatch;
use smithay::reexports::wayland_server::DisplayHandle;
use smithay::reexports::wayland_server::GlobalDispatch;
use smithay::reexports::wayland_server::New;
use smithay::reexports::wayland_server::Resource;
use smithay::reexports::wayland_server::backend::ClientId as BackendClientId;
use smithay::reexports::wayland_server::backend::GlobalId;
use smithay::reexports::wayland_server::backend::ObjectId as CompositorObjectId;
use smithay::xwayland::XWaylandClientData;
use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::Dispatch as ClientDispatch;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::QueueHandle;
use smithay_client_toolkit::reexports::client::backend::ObjectId as ClientObjectId;
use smithay_client_toolkit::reexports::client::globals::GlobalList;
use smithay_client_toolkit::reexports::client::protocol::wl_seat::WlSeat as ClientWlSeat;
use smithay_client_toolkit::reexports::client::protocol::wl_surface::WlSurface as ClientWlSurface;
use smithay_client_toolkit::reexports::protocols::wp::keyboard_shortcuts_inhibit::zv1::client::zwp_keyboard_shortcuts_inhibit_manager_v1::ZwpKeyboardShortcutsInhibitManagerV1;
use smithay_client_toolkit::reexports::protocols::wp::keyboard_shortcuts_inhibit::zv1::client::zwp_keyboard_shortcuts_inhibitor_v1;
use smithay_client_toolkit::reexports::protocols::wp::keyboard_shortcuts_inhibit::zv1::client::zwp_keyboard_shortcuts_inhibitor_v1::ZwpKeyboardShortcutsInhibitorV1;
use smithay_client_toolkit::registry::RegistryHandler;
use smithay_client_toolkit::registry::RegistryState;
use smithay_client_toolkit::shell::WaylandSurface;

use crate::prelude::*;
use crate::xwayland_xdg_shell::WprsState;

/// Monotonic identifier for a live internal `zwp_xwayland_keyboard_grab_v1`.
#[derive(Debug, Copy, Clone, Hash, Eq, PartialEq, Ord, PartialOrd)]
pub(crate) struct XWaylandGrabHandle(u64);

#[derive(Debug)]
struct GrabbedSurface<S, P> {
    grabs: Vec<XWaylandGrabHandle>,
    outer_proxies: Vec<(S, P)>,
}

/// Pure-Rust bridge tracking per-surface refcounted
/// `zwp_xwayland_keyboard_grab_v1` objects from `Xwayland` and their
/// corresponding outer `zwp_keyboard_shortcuts_inhibitor_v1` proxies per outer
/// `wl_seat`.
#[derive(Debug)]
pub(crate) struct XWaylandKeyboardGrabBridge<K, S, P> {
    next_grab_id: u64,
    by_grab: HashMap<XWaylandGrabHandle, K>,
    by_surface: HashMap<K, GrabbedSurface<S, P>>,
}

impl<K, S, P> Default for XWaylandKeyboardGrabBridge<K, S, P> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K, S, P> XWaylandKeyboardGrabBridge<K, S, P> {
    pub(crate) fn new() -> Self {
        Self {
            next_grab_id: 1,
            by_grab: HashMap::new(),
            by_surface: HashMap::new(),
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.by_surface.is_empty()
    }

    #[cfg(test)]
    pub(crate) fn grabbed_surface_count(&self) -> usize {
        self.by_surface.len()
    }

    #[cfg(test)]
    pub(crate) fn live_grab_count(&self) -> usize {
        self.by_grab.len()
    }

    #[cfg(test)]
    pub(crate) fn outer_inhibitor_count(&self) -> usize {
        self.by_surface
            .values()
            .map(|entry| entry.outer_proxies.len())
            .sum()
    }

    fn allocate_handle(&mut self) -> XWaylandGrabHandle {
        let id = self.next_grab_id;
        self.next_grab_id = self
            .next_grab_id
            .checked_add(1)
            .expect("XWaylandGrabHandle counter overflowed u64");
        XWaylandGrabHandle(id)
    }

    pub(crate) fn is_surface_grabbed(&self, surface: &K) -> bool
    where
        K: Eq + Hash,
    {
        self.by_surface.contains_key(surface)
    }

    pub(crate) fn has_outer_proxy(&self, surface: &K, seat: &S) -> bool
    where
        K: Eq + Hash,
        S: PartialEq,
    {
        self.by_surface
            .get(surface)
            .is_some_and(|entry| entry.outer_proxies.iter().any(|(s, _)| s == seat))
    }

    pub(crate) fn insert_allocated_grab(&mut self, handle: XWaylandGrabHandle, surface: K) -> bool
    where
        K: Clone + Eq + Hash,
    {
        let prev = self.by_grab.insert(handle, surface.clone());
        assert!(prev.is_none(), "Duplicate XWaylandGrabHandle {handle:?}");
        match self.by_surface.entry(surface) {
            Entry::Vacant(vacant) => {
                vacant.insert(GrabbedSurface {
                    grabs: vec![handle],
                    outer_proxies: Vec::new(),
                });
                true
            },
            Entry::Occupied(mut occupied) => {
                occupied.get_mut().grabs.push(handle);
                false
            },
        }
    }

    #[cfg(test)]
    pub(crate) fn add_grab(&mut self, surface: K) -> (XWaylandGrabHandle, bool)
    where
        K: Clone + Eq + Hash,
    {
        let handle = self.allocate_handle();
        let transitioned = self.insert_allocated_grab(handle, surface);
        (handle, transitioned)
    }

    pub(crate) fn insert_outer_proxy(&mut self, surface: &K, seat: S, proxy: P)
    where
        K: Eq + Hash,
        S: PartialEq,
    {
        let entry = self
            .by_surface
            .get_mut(surface)
            .expect("insert_outer_proxy called for non-grabbed surface");
        assert!(
            !entry.outer_proxies.iter().any(|(s, _)| s == &seat),
            "Duplicate outer keyboard shortcuts inhibitor for grabbed surface"
        );
        entry.outer_proxies.push((seat, proxy));
    }

    /// Destroys a single internal grab handle (idempotent), dropping every
    /// outer inhibitor proxy when the surface's grab refcount hits `0`.
    pub(crate) fn destroy_grab(&mut self, handle: XWaylandGrabHandle) -> bool
    where
        K: Eq + Hash,
    {
        let Some(surface) = self.by_grab.remove(&handle) else {
            return false;
        };
        let Entry::Occupied(mut occupied) = self.by_surface.entry(surface) else {
            return false;
        };
        let grabs = &mut occupied.get_mut().grabs;
        if let Some(pos) = grabs.iter().position(|h| *h == handle) {
            grabs.swap_remove(pos);
        }
        if grabs.is_empty() {
            occupied.remove();
            true
        } else {
            false
        }
    }

    /// Drops outer inhibitor proxies for `surface` before its outer
    /// `wl_surface` is destroyed (e.g., on X11 unmap) while preserving live
    /// internal grab handles in case the surface is remapped.
    pub(crate) fn clear_outer_proxies_for_surface(&mut self, surface: &K)
    where
        K: Eq + Hash,
    {
        if let Some(entry) = self.by_surface.get_mut(surface) {
            entry.outer_proxies.clear();
        }
    }

    /// Removes all internal grabs and drops all outer inhibitor proxies when
    /// `Xwayland` destroys the internal `wl_surface`.
    pub(crate) fn on_compositor_surface_destroyed(&mut self, surface: &K)
    where
        K: Eq + Hash,
    {
        if let Some(removed) = self.by_surface.remove(surface) {
            for handle in removed.grabs {
                let _ = self.by_grab.remove(&handle);
            }
        }
    }

    /// Drops every outer inhibitor proxy bound to removed outer `seat`.
    pub(crate) fn on_outer_seat_removed(&mut self, seat: &S)
    where
        S: PartialEq,
    {
        for entry in self.by_surface.values_mut() {
            if let Some(pos) = entry.outer_proxies.iter().position(|(s, _)| s == seat) {
                let _ = entry.outer_proxies.remove(pos);
            }
        }
    }

    /// Drops every outer inhibitor proxy across all grabbed surfaces while
    /// retaining live grab handles for re-materialization if the outer global
    /// returns.
    pub(crate) fn clear_all_outer_proxies(&mut self) {
        for entry in self.by_surface.values_mut() {
            entry.outer_proxies.clear();
        }
    }

    pub(crate) fn grabbed_surfaces(&self) -> Vec<K>
    where
        K: Clone,
    {
        self.by_surface.keys().cloned().collect()
    }
}

/// RAII holder for an outer `zwp_keyboard_shortcuts_inhibitor_v1` proxy,
/// sending `destroy()` on drop.
#[derive(Debug)]
pub(crate) struct OuterKeyboardShortcutsInhibitor(ZwpKeyboardShortcutsInhibitorV1);

impl Drop for OuterKeyboardShortcutsInhibitor {
    fn drop(&mut self) {
        self.0.destroy();
    }
}

// TODO: Replace this thin wrapper with an upstream `smithay-client-toolkit`
// `zwp_keyboard_shortcuts_inhibit_v1` helper if SCTK adds one (0.21.1 does not
// provide a client-side wrapper for `keyboard-shortcuts-inhibit-unstable-v1`).
/// Bound outer `zwp_keyboard_shortcuts_inhibit_manager_v1` (v1) global with
/// RAII `destroy()` on drop and dynamic registry attach/remove support.
#[derive(Debug)]
pub(crate) struct OuterKeyboardShortcutsInhibitManager {
    global_name: u32,
    manager: ZwpKeyboardShortcutsInhibitManagerV1,
}

impl OuterKeyboardShortcutsInhibitManager {
    pub(crate) fn bind(globals: &GlobalList, qh: &QueueHandle<WprsState>) -> Option<Self> {
        let global_name = globals.contents().with_list(|list| {
            list.iter()
                .find(|g| g.interface == ZwpKeyboardShortcutsInhibitManagerV1::interface().name)
                .map(|g| g.name)
        });
        let Some(global_name) = global_name else {
            debug!("Outer zwp_keyboard_shortcuts_inhibit_manager_v1 is not available.");
            return None;
        };
        match globals.bind::<ZwpKeyboardShortcutsInhibitManagerV1, _, _>(qh, 1..=1, ()) {
            Ok(manager) => Some(Self {
                global_name,
                manager,
            }),
            Err(err) => {
                warn!("Outer zwp_keyboard_shortcuts_inhibit_manager_v1 is not available: {err}");
                None
            },
        }
    }

    pub(crate) fn bind_runtime(
        registry: &RegistryState,
        qh: &QueueHandle<WprsState>,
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
                    "Failed to bind runtime outer zwp_keyboard_shortcuts_inhibit_manager_v1: {err}"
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
        surface: &ClientWlSurface,
        seat: &ClientWlSeat,
        qh: &QueueHandle<WprsState>,
    ) -> OuterKeyboardShortcutsInhibitor {
        OuterKeyboardShortcutsInhibitor(self.manager.inhibit_shortcuts(surface, seat, qh, ()))
    }
}

impl Drop for OuterKeyboardShortcutsInhibitManager {
    fn drop(&mut self) {
        self.manager.destroy();
    }
}

impl RegistryHandler<WprsState> for OuterKeyboardShortcutsInhibitManager {
    fn new_global(
        data: &mut WprsState,
        _conn: &Connection,
        qh: &QueueHandle<WprsState>,
        name: u32,
        interface: &str,
        _version: u32,
    ) {
        if interface == ZwpKeyboardShortcutsInhibitManagerV1::interface().name {
            data.on_outer_keyboard_shortcuts_inhibit_global_added(qh, name);
        }
    }

    fn remove_global(
        data: &mut WprsState,
        _conn: &Connection,
        _qh: &QueueHandle<WprsState>,
        name: u32,
        interface: &str,
    ) {
        if interface == ZwpKeyboardShortcutsInhibitManagerV1::interface().name {
            data.on_outer_keyboard_shortcuts_inhibit_global_removed(name);
        }
    }
}

impl ClientDispatch<ZwpKeyboardShortcutsInhibitManagerV1, ()> for WprsState {
    fn event(
        _state: &mut Self,
        _proxy: &ZwpKeyboardShortcutsInhibitManagerV1,
        _event: <ZwpKeyboardShortcutsInhibitManagerV1 as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl ClientDispatch<ZwpKeyboardShortcutsInhibitorV1, ()> for WprsState {
    fn event(
        _state: &mut Self,
        _proxy: &ZwpKeyboardShortcutsInhibitorV1,
        event: zwp_keyboard_shortcuts_inhibitor_v1::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            zwp_keyboard_shortcuts_inhibitor_v1::Event::Active => {
                debug!("Outer keyboard shortcuts inhibitor activated for XWayland grab.");
            },
            zwp_keyboard_shortcuts_inhibitor_v1::Event::Inactive => {
                debug!("Outer keyboard shortcuts inhibitor deactivated for XWayland grab.");
            },
            _ => {},
        }
    }
}

/// Per-resource user data for internal `zwp_xwayland_keyboard_grab_v1`.
pub struct XWaylandGrabResourceData {
    handle: Option<XWaylandGrabHandle>,
}

impl XWaylandGrabResourceData {
    const fn live(handle: XWaylandGrabHandle) -> Self {
        Self {
            handle: Some(handle),
        }
    }

    const fn inert() -> Self {
        Self { handle: None }
    }
}

// TODO: Switch to `smithay::wayland::xwayland_keyboard_grab::XWaylandKeyboardGrabState`
// once Smithay implements `Dispatch2::destroyed()` / a grab-destroyed callback
// (currently Smithay only checks `!grab.is_alive()` lazily inside local
// `KeyboardGrab::input`/`set_focus` callbacks, which cannot promptly release
// bridged outer shortcut inhibitors on `grab.destroy()` or disconnect) and
// avoids panicking in `Seat::from_resource(&seat).unwrap()`.
/// Internal Wayland server `zwp_xwayland_keyboard_grab_manager_v1` (v1) global
/// advertised solely to `Xwayland`.
#[derive(Debug)]
pub struct XWaylandKeyboardGrabServerState {
    _global: GlobalId,
}

impl XWaylandKeyboardGrabServerState {
    pub fn new(dh: &DisplayHandle) -> Self {
        let global = dh.create_global::<WprsState, ZwpXwaylandKeyboardGrabManagerV1, _>(1, ());
        Self { _global: global }
    }
}

impl WprsState {
    pub(crate) fn materialize_keyboard_shortcuts_inhibitor_for_surface(
        &mut self,
        surface_id: &CompositorObjectId,
    ) {
        if !self
            .client_state
            .keyboard_shortcuts_inhibit_bridge
            .is_surface_grabbed(surface_id)
        {
            return;
        }
        let Some(manager) = self
            .client_state
            .keyboard_shortcuts_inhibit_manager
            .as_ref()
        else {
            return;
        };
        let Some(outer_surface) = self
            .surfaces
            .get(surface_id)
            .filter(|xws| xws.has_client_surface())
            .map(|xws| xws.wl_surface().clone())
            .filter(Proxy::is_alive)
        else {
            return;
        };
        let outer_seats: Vec<ClientWlSeat> = self
            .client_state
            .seat_state
            .seats()
            .filter(Proxy::is_alive)
            .collect();
        for seat in outer_seats {
            let seat_id = seat.id();
            if self
                .client_state
                .keyboard_shortcuts_inhibit_bridge
                .has_outer_proxy(surface_id, &seat_id)
            {
                continue;
            }
            let inhibitor = manager.inhibit_shortcuts(&outer_surface, &seat, &self.client_state.qh);
            self.client_state
                .keyboard_shortcuts_inhibit_bridge
                .insert_outer_proxy(surface_id, seat_id, inhibitor);
        }
    }

    pub(crate) fn materialize_all_outer_keyboard_shortcuts_inhibitors(&mut self) {
        if self
            .client_state
            .keyboard_shortcuts_inhibit_manager
            .is_none()
            || self
                .client_state
                .keyboard_shortcuts_inhibit_bridge
                .is_empty()
        {
            return;
        }
        for surface_id in self
            .client_state
            .keyboard_shortcuts_inhibit_bridge
            .grabbed_surfaces()
        {
            self.materialize_keyboard_shortcuts_inhibitor_for_surface(&surface_id);
        }
    }

    pub(crate) fn drop_outer_keyboard_shortcuts_inhibitors_for_surface(
        &mut self,
        surface_id: &CompositorObjectId,
    ) {
        self.client_state
            .keyboard_shortcuts_inhibit_bridge
            .clear_outer_proxies_for_surface(surface_id);
    }

    pub(crate) fn on_compositor_surface_destroyed_keyboard_grabs(
        &mut self,
        surface_id: &CompositorObjectId,
    ) {
        self.client_state
            .keyboard_shortcuts_inhibit_bridge
            .on_compositor_surface_destroyed(surface_id);
    }

    pub(crate) fn clear_all_outer_keyboard_shortcuts_inhibitors(&mut self) {
        self.client_state
            .keyboard_shortcuts_inhibit_bridge
            .clear_all_outer_proxies();
    }

    pub(crate) fn on_outer_seat_removed_keyboard_shortcuts_inhibit(
        &mut self,
        seat_id: &ClientObjectId,
    ) {
        self.client_state
            .keyboard_shortcuts_inhibit_bridge
            .on_outer_seat_removed(seat_id);
    }

    pub(crate) fn on_outer_keyboard_shortcuts_inhibit_global_added(
        &mut self,
        qh: &QueueHandle<Self>,
        name: u32,
    ) {
        if self
            .client_state
            .keyboard_shortcuts_inhibit_manager
            .is_some()
        {
            return;
        }
        let Some(manager) = OuterKeyboardShortcutsInhibitManager::bind_runtime(
            &self.client_state.registry_state,
            qh,
            name,
        ) else {
            return;
        };
        self.client_state.keyboard_shortcuts_inhibit_manager = Some(manager);
        self.materialize_all_outer_keyboard_shortcuts_inhibitors();
    }

    pub(crate) fn on_outer_keyboard_shortcuts_inhibit_global_removed(&mut self, name: u32) {
        if !self
            .client_state
            .keyboard_shortcuts_inhibit_manager
            .as_ref()
            .is_some_and(|mgr| mgr.global_name() == name)
        {
            return;
        }
        // Destroy every outer inhibitor strictly BEFORE dropping the outer
        // manager global while preserving desired grabs for re-advertisement.
        self.clear_all_outer_keyboard_shortcuts_inhibitors();
        self.client_state.keyboard_shortcuts_inhibit_manager = None;
    }
}

impl GlobalDispatch<ZwpXwaylandKeyboardGrabManagerV1, ()> for WprsState {
    #[instrument(skip_all, level = "debug")]
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &Client,
        resource: New<ZwpXwaylandKeyboardGrabManagerV1>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }

    fn can_view(client: Client, _global_data: &()) -> bool {
        #[cfg(all(test, not(miri)))]
        if client
            .get_data::<crate::xwayland_xdg_shell::compositor::TestXWaylandClientData>()
            .is_some()
        {
            return true;
        }
        client.get_data::<XWaylandClientData>().is_some()
    }
}

impl Dispatch<ZwpXwaylandKeyboardGrabManagerV1, ()> for WprsState {
    #[instrument(skip_all, level = "debug")]
    fn request(
        state: &mut Self,
        _client: &Client,
        _manager: &ZwpXwaylandKeyboardGrabManagerV1,
        request: zwp_xwayland_keyboard_grab_manager_v1::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            zwp_xwayland_keyboard_grab_manager_v1::Request::GrabKeyboard { id, surface, seat } => {
                if !surface.is_alive() || !seat.is_alive() {
                    data_init.init(id, XWaylandGrabResourceData::inert());
                    return;
                }
                let seat_valid = Seat::<Self>::from_resource(&seat)
                    .is_some_and(|s| s == state.compositor_state.seat);
                if !seat_valid {
                    warn!("Ignoring zwp_xwayland_keyboard_grab_v1 request for unknown wl_seat.");
                    data_init.init(id, XWaylandGrabResourceData::inert());
                    return;
                }
                let surface_id = surface.id();
                let handle = state
                    .client_state
                    .keyboard_shortcuts_inhibit_bridge
                    .allocate_handle();
                data_init.init(id, XWaylandGrabResourceData::live(handle));
                if state
                    .client_state
                    .keyboard_shortcuts_inhibit_bridge
                    .insert_allocated_grab(handle, surface_id.clone())
                {
                    state.materialize_keyboard_shortcuts_inhibitor_for_surface(&surface_id);
                }
            },
            zwp_xwayland_keyboard_grab_manager_v1::Request::Destroy => {},
            _ => {},
        }
    }
}

impl Dispatch<ZwpXwaylandKeyboardGrabV1, XWaylandGrabResourceData> for WprsState {
    #[instrument(skip_all, level = "debug")]
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &ZwpXwaylandKeyboardGrabV1,
        request: zwp_xwayland_keyboard_grab_v1::Request,
        data: &XWaylandGrabResourceData,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        if let zwp_xwayland_keyboard_grab_v1::Request::Destroy = request
            && let Some(handle) = data.handle
        {
            let _ = state
                .client_state
                .keyboard_shortcuts_inhibit_bridge
                .destroy_grab(handle);
        }
    }

    #[instrument(skip_all, level = "debug")]
    fn destroyed(
        state: &mut Self,
        _client: BackendClientId,
        _resource: &ZwpXwaylandKeyboardGrabV1,
        data: &XWaylandGrabResourceData,
    ) {
        if let Some(handle) = data.handle {
            let _ = state
                .client_state
                .keyboard_shortcuts_inhibit_bridge
                .destroy_grab(handle);
        }
    }
}

#[cfg(test)]
#[path = "keyboard_grab_tests.rs"]
mod tests;

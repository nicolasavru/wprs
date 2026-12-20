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

//! `zwp_keyboard_shortcuts_inhibit_v1` and `zwp_xwayland_keyboard_grab_v1`
//! globals, combined per-surface refcounting, `active`/`inactive` relay, and
//! reconnect resync handlers for `wprsd`.

use std::collections::HashMap;
use std::collections::hash_map::Entry;

use smithay::input::Seat;
use smithay::reexports::wayland_protocols::wp::keyboard_shortcuts_inhibit::zv1::server::zwp_keyboard_shortcuts_inhibit_manager_v1;
use smithay::reexports::wayland_protocols::wp::keyboard_shortcuts_inhibit::zv1::server::zwp_keyboard_shortcuts_inhibit_manager_v1::ZwpKeyboardShortcutsInhibitManagerV1;
use smithay::reexports::wayland_protocols::wp::keyboard_shortcuts_inhibit::zv1::server::zwp_keyboard_shortcuts_inhibitor_v1;
use smithay::reexports::wayland_protocols::wp::keyboard_shortcuts_inhibit::zv1::server::zwp_keyboard_shortcuts_inhibitor_v1::ZwpKeyboardShortcutsInhibitorV1;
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
use smithay::reexports::wayland_server::protocol::wl_seat::WlSeat;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;

use wprs_protocol::prelude::*;
use wprs_protocol::serialization::Request;
use wprs_protocol::serialization::SendType;
use wprs_protocol::serialization::wayland::ClientSurface;
use wprs_protocol::serialization::wayland::KeyboardShortcutsInhibitEvent;
use wprs_protocol::serialization::wayland::KeyboardShortcutsInhibitRequest;
use wprs_protocol::serialization::wayland::WlSurfaceId;
use crate::server::WprsServerState;
use crate::proto_conv::ClientSurfaceExt;

/// Internal monotonic identifier for a live
/// `zwp_keyboard_shortcuts_inhibitor_v1` resource.
#[derive(Debug, Copy, Clone, Hash, Eq, PartialEq, Ord, PartialOrd)]
pub struct KeyboardShortcutsInhibitorHandle(u64);

/// Internal monotonic identifier for a live `zwp_xwayland_keyboard_grab_v1`
/// resource bridged onto keyboard shortcut inhibition.
#[derive(Debug, Copy, Clone, Hash, Eq, PartialEq, Ord, PartialOrd)]
pub struct XWaylandKeyboardGrabHandle(u64);

/// Returned when a `wl_surface` already has a live
/// `zwp_keyboard_shortcuts_inhibitor_v1` on the seat.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub struct AlreadyInhibitedError;

/// Outcome of inserting a `zwp_keyboard_shortcuts_inhibitor_v1` into
/// [`KeyboardShortcutsInhibitRegistry`].
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub struct InsertInhibitorOutcome {
    /// Whether the surface transitioned from uninhibited (`0`) to inhibited
    /// (`1`) and must emit `KeyboardShortcutsInhibitRequest { inhibit: true }`.
    pub send_inhibit: bool,
    /// Whether the host compositor already activated shortcut inhibition on
    /// this surface (via a coexisting XWayland grab) while unlocked, so the
    /// newly created inhibitor must receive `active` immediately.
    pub activate_immediately: bool,
}

#[derive(Debug, Clone, Eq, PartialEq)]
struct InhibitorEntry<I> {
    handle: KeyboardShortcutsInhibitorHandle,
    resource: I,
    active: bool,
}

#[derive(Debug, Clone, Eq, PartialEq)]
struct SurfaceInhibitEntry<I, G> {
    surface: ClientSurface,
    host_active: bool,
    inhibitor: Option<InhibitorEntry<I>>,
    grabs: Vec<(XWaylandKeyboardGrabHandle, G)>,
}

/// Pure-Rust registry tracking `zwp_keyboard_shortcuts_inhibit_v1` inhibitors
/// and bridged `zwp_xwayland_keyboard_grab_v1` grabs on `wprsd`.
///
/// Enforces `already_inhibited` strictly across `zwp_keyboard_shortcuts_inhibit_v1`
/// (independent of coexisting XWayland grabs), refcounts wire inhibition across
/// both protocols (`0 -> 1` and `1 -> 0`), deduplicates `active`/`inactive`
/// events (never emitting `inactive` before `active`), suppresses activation
/// while session-locked, and prunes dead surfaces/resources on reconnect resync.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct KeyboardShortcutsInhibitRegistry<I, G> {
    next_inhibitor_id: u64,
    next_grab_id: u64,
    by_inhibitor: HashMap<KeyboardShortcutsInhibitorHandle, WlSurfaceId>,
    by_grab: HashMap<XWaylandKeyboardGrabHandle, WlSurfaceId>,
    by_surface: HashMap<WlSurfaceId, SurfaceInhibitEntry<I, G>>,
}

impl<I, G> Default for KeyboardShortcutsInhibitRegistry<I, G> {
    fn default() -> Self {
        Self::new()
    }
}

impl<I, G> KeyboardShortcutsInhibitRegistry<I, G> {
    pub fn new() -> Self {
        Self {
            next_inhibitor_id: 1,
            next_grab_id: 1,
            by_inhibitor: HashMap::new(),
            by_grab: HashMap::new(),
            by_surface: HashMap::new(),
        }
    }

    pub fn inhibited_surface_count(&self) -> usize {
        self.by_surface.len()
    }

    pub fn inhibitor_count(&self) -> usize {
        self.by_inhibitor.len()
    }

    pub fn grab_count(&self) -> usize {
        self.by_grab.len()
    }

    pub fn has_shortcut_inhibitor(&self, surface_id: WlSurfaceId) -> bool {
        self.by_surface
            .get(&surface_id)
            .is_some_and(|entry| entry.inhibitor.is_some())
    }

    pub fn is_surface_inhibited(&self, surface_id: WlSurfaceId) -> bool {
        self.by_surface.contains_key(&surface_id)
    }

    pub fn is_inhibitor_active(&self, surface_id: WlSurfaceId) -> bool {
        self.by_surface
            .get(&surface_id)
            .and_then(|entry| entry.inhibitor.as_ref())
            .is_some_and(|inh| inh.active)
    }

    pub fn active_inhibitor_surfaces_sorted(&self) -> Vec<WlSurfaceId> {
        let mut out: Vec<WlSurfaceId> = self
            .by_surface
            .iter()
            .filter_map(|(&id, entry)| {
                entry
                    .inhibitor
                    .as_ref()
                    .is_some_and(|inh| inh.active)
                    .then_some(id)
            })
            .collect();
        out.sort_unstable();
        out
    }

    fn allocate_inhibitor_handle(&mut self) -> KeyboardShortcutsInhibitorHandle {
        let id = self.next_inhibitor_id;
        self.next_inhibitor_id = self
            .next_inhibitor_id
            .checked_add(1)
            .expect("KeyboardShortcutsInhibitorHandle counter overflowed u64");
        KeyboardShortcutsInhibitorHandle(id)
    }

    fn allocate_grab_handle(&mut self) -> XWaylandKeyboardGrabHandle {
        let id = self.next_grab_id;
        self.next_grab_id = self
            .next_grab_id
            .checked_add(1)
            .expect("XWaylandKeyboardGrabHandle counter overflowed u64");
        XWaylandKeyboardGrabHandle(id)
    }

    fn insert_allocated_inhibitor(
        &mut self,
        handle: KeyboardShortcutsInhibitorHandle,
        surface: ClientSurface,
        resource: I,
        session_locked: bool,
    ) -> std::result::Result<InsertInhibitorOutcome, AlreadyInhibitedError> {
        if self.has_shortcut_inhibitor(surface.surface) {
            return Err(AlreadyInhibitedError);
        }
        let prev = self.by_inhibitor.insert(handle, surface.surface);
        assert!(
            prev.is_none(),
            "Duplicate KeyboardShortcutsInhibitorHandle {handle:?}"
        );
        match self.by_surface.entry(surface.surface) {
            Entry::Vacant(vacant) => {
                vacant.insert(SurfaceInhibitEntry {
                    surface,
                    host_active: false,
                    inhibitor: Some(InhibitorEntry {
                        handle,
                        resource,
                        active: false,
                    }),
                    grabs: Vec::new(),
                });
                Ok(InsertInhibitorOutcome {
                    send_inhibit: true,
                    activate_immediately: false,
                })
            },
            Entry::Occupied(mut occupied) => {
                let entry = occupied.get_mut();
                assert_eq!(
                    entry.surface, surface,
                    "Mismatched ClientId for WlSurfaceId {:?}",
                    surface.surface
                );
                let activate_immediately = entry.host_active && !session_locked;
                entry.inhibitor = Some(InhibitorEntry {
                    handle,
                    resource,
                    active: activate_immediately,
                });
                Ok(InsertInhibitorOutcome {
                    send_inhibit: false,
                    activate_immediately,
                })
            },
        }
    }

    pub fn create_inhibitor(
        &mut self,
        surface: ClientSurface,
        resource: I,
        session_locked: bool,
    ) -> std::result::Result<
        (KeyboardShortcutsInhibitorHandle, InsertInhibitorOutcome),
        AlreadyInhibitedError,
    > {
        if self.has_shortcut_inhibitor(surface.surface) {
            return Err(AlreadyInhibitedError);
        }
        let handle = self.allocate_inhibitor_handle();
        let outcome = self.insert_allocated_inhibitor(handle, surface, resource, session_locked)?;
        Ok((handle, outcome))
    }

    fn insert_allocated_grab(
        &mut self,
        handle: XWaylandKeyboardGrabHandle,
        surface: ClientSurface,
        resource: G,
    ) -> bool {
        let prev = self.by_grab.insert(handle, surface.surface);
        assert!(
            prev.is_none(),
            "Duplicate XWaylandKeyboardGrabHandle {handle:?}"
        );
        match self.by_surface.entry(surface.surface) {
            Entry::Vacant(vacant) => {
                vacant.insert(SurfaceInhibitEntry {
                    surface,
                    host_active: false,
                    inhibitor: None,
                    grabs: vec![(handle, resource)],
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
                entry.grabs.push((handle, resource));
                false
            },
        }
    }

    pub fn create_grab(
        &mut self,
        surface: ClientSurface,
        resource: G,
    ) -> (XWaylandKeyboardGrabHandle, bool) {
        let handle = self.allocate_grab_handle();
        let transitioned = self.insert_allocated_grab(handle, surface, resource);
        (handle, transitioned)
    }

    /// Removes a single `zwp_keyboard_shortcuts_inhibitor_v1` by handle
    /// (idempotent), returning `Some(surface)` iff this transitioned `surface`
    /// from inhibited (`1`) to uninhibited (`0`).
    pub fn destroy_inhibitor(
        &mut self,
        handle: KeyboardShortcutsInhibitorHandle,
    ) -> Option<ClientSurface> {
        let surface_id = self.by_inhibitor.remove(&handle)?;
        let Entry::Occupied(mut occupied) = self.by_surface.entry(surface_id) else {
            return None;
        };
        let entry = occupied.get_mut();
        if entry
            .inhibitor
            .as_ref()
            .is_some_and(|inh| inh.handle == handle)
        {
            entry.inhibitor = None;
        }
        if entry.inhibitor.is_none() && entry.grabs.is_empty() {
            let removed = occupied.remove();
            Some(removed.surface)
        } else {
            None
        }
    }

    /// Removes a single `zwp_xwayland_keyboard_grab_v1` by handle (idempotent),
    /// returning `Some(surface)` iff this transitioned `surface` from inhibited
    /// (`1`) to uninhibited (`0`).
    pub fn destroy_grab(&mut self, handle: XWaylandKeyboardGrabHandle) -> Option<ClientSurface> {
        let surface_id = self.by_grab.remove(&handle)?;
        let Entry::Occupied(mut occupied) = self.by_surface.entry(surface_id) else {
            return None;
        };
        let entry = occupied.get_mut();
        if let Some(pos) = entry.grabs.iter().position(|(h, _)| *h == handle) {
            entry.grabs.swap_remove(pos);
        }
        if entry.inhibitor.is_none() && entry.grabs.is_empty() {
            let removed = occupied.remove();
            Some(removed.surface)
        } else {
            None
        }
    }

    /// Removes every inhibitor and XWayland grab bound to a destroyed
    /// `wl_surface`, returning `Some(surface)` iff the surface was inhibited.
    ///
    /// Per `keyboard-shortcuts-inhibit-unstable-v1`, no `inactive` event is
    /// emitted when the surface is destroyed.
    pub fn on_surface_destroyed(&mut self, surface_id: WlSurfaceId) -> Option<ClientSurface> {
        let removed = self.by_surface.remove(&surface_id)?;
        if let Some(inh) = removed.inhibitor {
            let _ = self.by_inhibitor.remove(&inh.handle);
        }
        for (grab_handle, _) in removed.grabs {
            let _ = self.by_grab.remove(&grab_handle);
        }
        Some(removed.surface)
    }

    /// Processes a host `active` / `inactive` event from `wprsc`, returning
    /// `Some((resource, active))` iff a live `zwp_keyboard_shortcuts_inhibitor_v1`
    /// actually transitioned state.
    pub fn on_host_event(
        &mut self,
        event: KeyboardShortcutsInhibitEvent,
        session_locked: bool,
    ) -> Option<(I, bool)>
    where
        I: Clone,
    {
        let entry = self.by_surface.get_mut(&event.surface.surface)?;
        if entry.surface != event.surface {
            return None;
        }
        if event.active {
            if session_locked {
                return None;
            }
            entry.host_active = true;
            let inh = entry.inhibitor.as_mut()?;
            if inh.active {
                return None;
            }
            inh.active = true;
            Some((inh.resource.clone(), true))
        } else {
            entry.host_active = false;
            let inh = entry.inhibitor.as_mut()?;
            if !inh.active {
                return None;
            }
            inh.active = false;
            Some((inh.resource.clone(), false))
        }
    }

    /// Transitions all currently active inhibitors back to inactive (and clears
    /// cached `host_active` across all surfaces, including grab-only ones) in
    /// deterministic `(client, surface)` order.
    pub fn deactivate_all(&mut self) -> Vec<I>
    where
        I: Clone,
    {
        let mut keys: Vec<(ClientSurface, WlSurfaceId)> = self
            .by_surface
            .iter()
            .map(|(&surface_id, entry)| (entry.surface, surface_id))
            .collect();
        keys.sort_unstable_by_key(|(s, _)| (s.client.0, s.surface.0));

        let mut deactivated = Vec::new();
        for (_, surface_id) in keys {
            if let Some(entry) = self.by_surface.get_mut(&surface_id) {
                entry.host_active = false;
                if let Some(inh) = entry.inhibitor.as_mut()
                    && inh.active
                {
                    inh.active = false;
                    deactivated.push(inh.resource.clone());
                }
            }
        }
        deactivated
    }

    /// Prunes dead surfaces, dead inhibitors, and dead XWayland grabs, then
    /// returns `KeyboardShortcutsInhibitRequest { surface, inhibit: true }`
    /// for every remaining live inhibited surface in deterministic
    /// `(client, surface)` order.
    pub fn resync_requests(
        &mut self,
        mut is_inhibitor_live: impl FnMut(&I) -> bool,
        mut is_grab_live: impl FnMut(&G) -> bool,
        mut is_surface_live: impl FnMut(WlSurfaceId) -> bool,
    ) -> Vec<KeyboardShortcutsInhibitRequest> {
        let dead_surfaces: Vec<WlSurfaceId> = self
            .by_surface
            .keys()
            .copied()
            .filter(|&surface_id| !is_surface_live(surface_id))
            .collect();
        for surface_id in dead_surfaces {
            let _ = self.on_surface_destroyed(surface_id);
        }

        let dead_inhibitors: Vec<KeyboardShortcutsInhibitorHandle> = self
            .by_surface
            .values()
            .filter_map(|entry| {
                let inh = entry.inhibitor.as_ref()?;
                (!is_inhibitor_live(&inh.resource)).then_some(inh.handle)
            })
            .collect();
        for handle in dead_inhibitors {
            let _ = self.destroy_inhibitor(handle);
        }

        let dead_grabs: Vec<XWaylandKeyboardGrabHandle> = self
            .by_surface
            .values()
            .flat_map(|entry| entry.grabs.iter())
            .filter_map(|(handle, resource)| (!is_grab_live(resource)).then_some(*handle))
            .collect();
        for handle in dead_grabs {
            let _ = self.destroy_grab(handle);
        }

        let mut live_surfaces: Vec<ClientSurface> = self
            .by_surface
            .values()
            .map(|entry| entry.surface)
            .collect();
        live_surfaces.sort_unstable_by_key(|s| (s.client.0, s.surface.0));
        live_surfaces
            .into_iter()
            .map(|surface| KeyboardShortcutsInhibitRequest {
                surface,
                inhibit: true,
            })
            .collect()
    }
}

/// Per-resource user data for `zwp_keyboard_shortcuts_inhibitor_v1`.
///
/// Rejected (`already_inhibited`) or dead-surface/invalid-seat requests
/// initialize with `handle: None` so their destruction never affects any live
/// inhibitor on the same surface.
pub struct KeyboardShortcutsInhibitorResourceData {
    handle: Option<KeyboardShortcutsInhibitorHandle>,
}

impl KeyboardShortcutsInhibitorResourceData {
    const fn live(handle: KeyboardShortcutsInhibitorHandle) -> Self {
        Self {
            handle: Some(handle),
        }
    }

    const fn inert() -> Self {
        Self { handle: None }
    }
}

/// Per-resource user data for `zwp_xwayland_keyboard_grab_v1`.
pub struct XWaylandKeyboardGrabResourceData {
    handle: Option<XWaylandKeyboardGrabHandle>,
}

impl XWaylandKeyboardGrabResourceData {
    const fn live(handle: XWaylandKeyboardGrabHandle) -> Self {
        Self {
            handle: Some(handle),
        }
    }

    const fn inert() -> Self {
        Self { handle: None }
    }
}

// TODO: Re-evaluate Smithay's `KeyboardShortcutsInhibitState` and
// `XWaylandKeyboardGrabState` once upstream fixes:
// 1. `KeyboardShortcutsInhibitState` keys inhibitors by per-bind `WlSeat`
//    `ObjectId` (allowing duplicate `wl_seat` binds to bypass
//    `already_inhibited`), unwraps `Seat::from_resource(&seat)`, and hides its
//    inhibitor table so lock/disconnect/reconnect iteration is impossible.
// 2. `XWaylandKeyboardGrabState` does not implement `Dispatch2::destroyed()`
//    (or any grab-destroyed callback), unwraps `Seat::from_resource(&seat)`,
//    and restricts `can_view` strictly to `XWaylandClientData` (whereas `wprsd`
//    clients attach `ClientState`).
/// Server-side `zwp_keyboard_shortcuts_inhibit_manager_v1` (v1) and
/// `zwp_xwayland_keyboard_grab_manager_v1` (v1) globals backed by a shared
/// refcounted registry.
pub struct KeyboardShortcutsInhibitManagerState {
    _inhibit_global: GlobalId,
    _xwayland_grab_global: GlobalId,
    registry: KeyboardShortcutsInhibitRegistry<
        ZwpKeyboardShortcutsInhibitorV1,
        ZwpXwaylandKeyboardGrabV1,
    >,
}

impl KeyboardShortcutsInhibitManagerState {
    pub fn new(dh: &DisplayHandle) -> Self {
        let inhibit_global =
            dh.create_global::<WprsServerState, ZwpKeyboardShortcutsInhibitManagerV1, _>(1, ());
        let xwayland_grab_global =
            dh.create_global::<WprsServerState, ZwpXwaylandKeyboardGrabManagerV1, _>(1, ());
        Self {
            _inhibit_global: inhibit_global,
            _xwayland_grab_global: xwayland_grab_global,
            registry: KeyboardShortcutsInhibitRegistry::new(),
        }
    }

    pub fn inhibited_surface_count(&self) -> usize {
        self.registry.inhibited_surface_count()
    }

    pub fn live_inhibitor_count(&self) -> usize {
        self.registry.inhibitor_count()
    }

    pub fn live_xwayland_grab_count(&self) -> usize {
        self.registry.grab_count()
    }
}

fn validate_surface_and_seat(
    state: &WprsServerState,
    surface: &WlSurface,
    seat: &WlSeat,
) -> Option<ClientSurface> {
    if !surface.is_alive() || !seat.is_alive() {
        return None;
    }
    let seat_valid = Seat::<WprsServerState>::from_resource(seat).is_some_and(|s| s == state.seat);
    if !seat_valid {
        warn!("Ignoring keyboard shortcuts inhibit/grab request for unknown wl_seat.");
        return None;
    }
    ClientSurface::from_surface(surface).ok()
}

impl WprsServerState {
    fn send_keyboard_shortcuts_inhibit(&self, surface: ClientSurface, inhibit: bool) {
        if self.is_connected() {
            self.serializer
                .writer()
                .send(SendType::Object(Request::KeyboardShortcutsInhibit(
                    KeyboardShortcutsInhibitRequest { surface, inhibit },
                )));
        }
    }

    fn destroy_keyboard_shortcuts_inhibitor(&mut self, handle: KeyboardShortcutsInhibitorHandle) {
        if let Some(surface) = self
            .keyboard_shortcuts_inhibit_state
            .registry
            .destroy_inhibitor(handle)
        {
            self.send_keyboard_shortcuts_inhibit(surface, false);
        }
    }

    fn destroy_xwayland_keyboard_grab(&mut self, handle: XWaylandKeyboardGrabHandle) {
        if let Some(surface) = self
            .keyboard_shortcuts_inhibit_state
            .registry
            .destroy_grab(handle)
        {
            self.send_keyboard_shortcuts_inhibit(surface, false);
        }
    }

    /// Clears all inhibitors and XWayland grabs bound to `surface_id` when its
    /// `wl_surface` is destroyed, emitting `inhibit = false` strictly before
    /// `SurfaceRequestPayload::Destroyed`.
    pub(crate) fn on_keyboard_shortcuts_inhibit_surface_destroyed(
        &mut self,
        surface_id: WlSurfaceId,
    ) {
        if let Some(surface) = self
            .keyboard_shortcuts_inhibit_state
            .registry
            .on_surface_destroyed(surface_id)
        {
            self.send_keyboard_shortcuts_inhibit(surface, false);
        }
    }

    /// Relays a host `active` / `inactive` transition from `wprsc` to the
    /// remote client's live `zwp_keyboard_shortcuts_inhibitor_v1`, if any.
    pub(crate) fn handle_keyboard_shortcuts_inhibit_event(
        &mut self,
        event: KeyboardShortcutsInhibitEvent,
    ) {
        let session_locked = self.is_session_locked();
        if let Some((resource, active)) = self
            .keyboard_shortcuts_inhibit_state
            .registry
            .on_host_event(event, session_locked)
            && resource.is_alive()
        {
            if active {
                resource.active();
            } else {
                resource.inactive();
            }
        }
    }

    /// Transitions all currently active `zwp_keyboard_shortcuts_inhibitor_v1`
    /// resources back to `inactive` (called on `wprsc` disconnect and
    /// `SessionLocked(true)`).
    pub(crate) fn deactivate_all_keyboard_shortcuts_inhibitors(&mut self) {
        for resource in self
            .keyboard_shortcuts_inhibit_state
            .registry
            .deactivate_all()
        {
            if resource.is_alive() {
                resource.inactive();
            }
        }
    }

    /// Re-sends `KeyboardShortcutsInhibitRequest { surface, inhibit: true }`
    /// for every currently inhibited live surface when `wprsc` connects.
    pub(crate) fn resync_keyboard_shortcuts_inhibitors(&mut self) {
        if !self.is_connected() {
            return;
        }
        let object_map = &self.object_map;
        let requests = self
            .keyboard_shortcuts_inhibit_state
            .registry
            .resync_requests(Resource::is_alive, Resource::is_alive, |surface_id| {
                object_map.contains_key(&surface_id)
            });
        let writer = self.serializer.writer();
        for req in requests {
            writer.send(SendType::Object(Request::KeyboardShortcutsInhibit(req)));
        }
    }
}

impl GlobalDispatch<ZwpKeyboardShortcutsInhibitManagerV1, ()> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &Client,
        resource: New<ZwpKeyboardShortcutsInhibitManagerV1>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl Dispatch<ZwpKeyboardShortcutsInhibitManagerV1, ()> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn request(
        state: &mut Self,
        _client: &Client,
        manager: &ZwpKeyboardShortcutsInhibitManagerV1,
        request: zwp_keyboard_shortcuts_inhibit_manager_v1::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            zwp_keyboard_shortcuts_inhibit_manager_v1::Request::InhibitShortcuts {
                id,
                surface,
                seat,
            } => {
                let Some(client_surface) = validate_surface_and_seat(state, &surface, &seat) else {
                    data_init.init(id, KeyboardShortcutsInhibitorResourceData::inert());
                    return;
                };
                if state
                    .keyboard_shortcuts_inhibit_state
                    .registry
                    .has_shortcut_inhibitor(client_surface.surface)
                {
                    manager.post_error(
                        zwp_keyboard_shortcuts_inhibit_manager_v1::Error::AlreadyInhibited,
                        "Keyboard shortcuts are already inhibited for this surface and seat.",
                    );
                    data_init.init(id, KeyboardShortcutsInhibitorResourceData::inert());
                    return;
                }
                if let Err(err) = state.insert_surface(&surface) {
                    warn!(
                        "Ignoring zwp_keyboard_shortcuts_inhibit_v1 request for unindexed surface: {err:?}"
                    );
                    data_init.init(id, KeyboardShortcutsInhibitorResourceData::inert());
                    return;
                }
                let handle = state
                    .keyboard_shortcuts_inhibit_state
                    .registry
                    .allocate_inhibitor_handle();
                let resource =
                    data_init.init(id, KeyboardShortcutsInhibitorResourceData::live(handle));
                let session_locked = state.is_session_locked();
                let outcome = state
                    .keyboard_shortcuts_inhibit_state
                    .registry
                    .insert_allocated_inhibitor(
                        handle,
                        client_surface,
                        resource.clone(),
                        session_locked,
                    )
                    .expect("Surface shortcut inhibitor availability was just verified.");
                if outcome.send_inhibit {
                    state.send_keyboard_shortcuts_inhibit(client_surface, true);
                } else if outcome.activate_immediately && resource.is_alive() {
                    resource.active();
                }
            },
            zwp_keyboard_shortcuts_inhibit_manager_v1::Request::Destroy => {},
            _ => {},
        }
    }
}

impl Dispatch<ZwpKeyboardShortcutsInhibitorV1, KeyboardShortcutsInhibitorResourceData>
    for WprsServerState
{
    #[instrument(skip_all, level = "debug")]
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &ZwpKeyboardShortcutsInhibitorV1,
        request: zwp_keyboard_shortcuts_inhibitor_v1::Request,
        data: &KeyboardShortcutsInhibitorResourceData,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        if let zwp_keyboard_shortcuts_inhibitor_v1::Request::Destroy = request
            && let Some(handle) = data.handle
        {
            state.destroy_keyboard_shortcuts_inhibitor(handle);
        }
    }

    #[instrument(skip_all, level = "debug")]
    fn destroyed(
        state: &mut Self,
        _client: BackendClientId,
        _resource: &ZwpKeyboardShortcutsInhibitorV1,
        data: &KeyboardShortcutsInhibitorResourceData,
    ) {
        if let Some(handle) = data.handle {
            state.destroy_keyboard_shortcuts_inhibitor(handle);
        }
    }
}

impl GlobalDispatch<ZwpXwaylandKeyboardGrabManagerV1, ()> for WprsServerState {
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
}

impl Dispatch<ZwpXwaylandKeyboardGrabManagerV1, ()> for WprsServerState {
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
                let Some(client_surface) = validate_surface_and_seat(state, &surface, &seat) else {
                    data_init.init(id, XWaylandKeyboardGrabResourceData::inert());
                    return;
                };
                if let Err(err) = state.insert_surface(&surface) {
                    warn!(
                        "Ignoring zwp_xwayland_keyboard_grab_v1 request for unindexed surface: {err:?}"
                    );
                    data_init.init(id, XWaylandKeyboardGrabResourceData::inert());
                    return;
                }
                let handle = state
                    .keyboard_shortcuts_inhibit_state
                    .registry
                    .allocate_grab_handle();
                let resource = data_init.init(id, XWaylandKeyboardGrabResourceData::live(handle));
                if state
                    .keyboard_shortcuts_inhibit_state
                    .registry
                    .insert_allocated_grab(handle, client_surface, resource)
                {
                    state.send_keyboard_shortcuts_inhibit(client_surface, true);
                }
            },
            zwp_xwayland_keyboard_grab_manager_v1::Request::Destroy => {},
            _ => {},
        }
    }
}

impl Dispatch<ZwpXwaylandKeyboardGrabV1, XWaylandKeyboardGrabResourceData> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &ZwpXwaylandKeyboardGrabV1,
        request: zwp_xwayland_keyboard_grab_v1::Request,
        data: &XWaylandKeyboardGrabResourceData,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        if let zwp_xwayland_keyboard_grab_v1::Request::Destroy = request
            && let Some(handle) = data.handle
        {
            state.destroy_xwayland_keyboard_grab(handle);
        }
    }

    #[instrument(skip_all, level = "debug")]
    fn destroyed(
        state: &mut Self,
        _client: BackendClientId,
        _resource: &ZwpXwaylandKeyboardGrabV1,
        data: &XWaylandKeyboardGrabResourceData,
    ) {
        if let Some(handle) = data.handle {
            state.destroy_xwayland_keyboard_grab(handle);
        }
    }
}

#[cfg(test)]
#[path = "keyboard_shortcuts_inhibit_tests.rs"]
mod tests;

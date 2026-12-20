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

//! `zwp_pointer_constraints_v1` global, lock/confine lifecycle, and
//! double-buffered state handlers for `wprsd`.
//
// TODO(smithay): Consider switching to upstream Smithay's
// `PointerConstraintsState` once `PointerConstraintsHandler` exposes a commit
// hook for double-buffered `set_region` updates (Smithay already matches
// `ObjectId` on `AlreadyConstrained` and defunct `Oneshot` resources and emits
// `cursor_position_hint` on commit) and supports stable IDs for proxy
// forwarding and reconnect resync.

use std::collections::HashMap;

use smithay::input::pointer::PointerHandle;
use smithay::reexports::wayland_protocols::wp::pointer_constraints::zv1::server::zwp_confined_pointer_v1;
use smithay::reexports::wayland_protocols::wp::pointer_constraints::zv1::server::zwp_confined_pointer_v1::ZwpConfinedPointerV1;
use smithay::reexports::wayland_protocols::wp::pointer_constraints::zv1::server::zwp_locked_pointer_v1;
use smithay::reexports::wayland_protocols::wp::pointer_constraints::zv1::server::zwp_locked_pointer_v1::ZwpLockedPointerV1;
use smithay::reexports::wayland_protocols::wp::pointer_constraints::zv1::server::zwp_pointer_constraints_v1;
use smithay::reexports::wayland_protocols::wp::pointer_constraints::zv1::server::zwp_pointer_constraints_v1::Lifetime;
use smithay::reexports::wayland_protocols::wp::pointer_constraints::zv1::server::zwp_pointer_constraints_v1::ZwpPointerConstraintsV1;
use smithay::reexports::wayland_server::Client;
use smithay::reexports::wayland_server::DataInit;
use smithay::reexports::wayland_server::Dispatch;
use smithay::reexports::wayland_server::DisplayHandle;
use smithay::reexports::wayland_server::GlobalDispatch;
use smithay::reexports::wayland_server::New;
use smithay::reexports::wayland_server::Resource;
use smithay::reexports::wayland_server::WEnum;
use smithay::reexports::wayland_server::backend::ClientId as BackendClientId;
use smithay::reexports::wayland_server::backend::GlobalId;
use smithay::reexports::wayland_server::protocol::wl_pointer::WlPointer;
use smithay::reexports::wayland_server::protocol::wl_region::WlRegion;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
use smithay::wayland::compositor;

use wprs_protocol::prelude::*;
use wprs_protocol::serialization::Request;
use wprs_protocol::serialization::SendType;
use wprs_protocol::serialization::wayland::ClientSurface;
use wprs_protocol::serialization::wayland::PointerConstraintEvent;
use wprs_protocol::serialization::wayland::PointerConstraintId;
use wprs_protocol::serialization::wayland::PointerConstraintKind;
use wprs_protocol::serialization::wayland::PointerConstraintLifetime;
use wprs_protocol::serialization::wayland::PointerConstraintRequest;
use wprs_protocol::serialization::wayland::Region;
use wprs_protocol::serialization::wayland::WlSurfaceId;
use crate::server::WprsServerState;
use crate::proto_conv::ClientSurfaceExt;
use crate::proto_conv::FromSmithay;
use crate::proto_conv::TryFromSmithay;

/// Returned when a surface already has a live pointer constraint on the seat.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub struct AlreadyConstrainedError;

/// Tracked live `zwp_pointer_constraints_v1` entry with double-buffered
/// `set_region` and `set_cursor_position_hint` state.
#[derive(Debug, Clone, PartialEq)]
pub struct PointerConstraintEntry<R> {
    pub id: PointerConstraintId,
    pub surface: ClientSurface,
    pub kind: PointerConstraintKind,
    pub lifetime: PointerConstraintLifetime,
    pub resource: R,
    pub active: bool,
    pub committed_region: Option<Region>,
    pending_region: Option<Option<Region>>,
    pub committed_cursor_position_hint: Option<(f64, f64)>,
    pending_cursor_position_hint: Option<(f64, f64)>,
}

/// Pure-Rust registry enforcing `zwp_pointer_constraints_v1` invariants on
/// `wprsd`: single live constraint per surface, double-buffered region and
/// cursor position hint commits, `Oneshot` defunct transitions, deduplicated
/// active/inactive events, and reconnect resync.
#[derive(Debug, Clone, PartialEq)]
pub struct PointerConstraintRegistry<R> {
    next_id: u64,
    by_id: HashMap<PointerConstraintId, PointerConstraintEntry<R>>,
    by_surface: HashMap<WlSurfaceId, PointerConstraintId>,
}

impl<R> PointerConstraintRegistry<R> {
    pub fn new() -> Self {
        Self {
            next_id: 1,
            by_id: HashMap::new(),
            by_surface: HashMap::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.by_id.len()
    }

    pub fn is_empty(&self) -> bool {
        self.by_id.is_empty()
    }

    pub fn is_surface_constrained(&self, surface_id: WlSurfaceId) -> bool {
        self.by_surface.contains_key(&surface_id)
    }

    pub fn has_active_constraint(&self, surface_id: WlSurfaceId) -> bool {
        self.by_surface
            .get(&surface_id)
            .and_then(|id| self.by_id.get(id))
            .is_some_and(|entry| entry.active)
    }

    pub fn active_ids_sorted(&self) -> Vec<PointerConstraintId> {
        let mut ids: Vec<PointerConstraintId> = self
            .by_id
            .values()
            .filter_map(|entry| entry.active.then_some(entry.id))
            .collect();
        ids.sort_unstable();
        ids
    }

    pub fn live_entries_sorted(&self) -> Vec<(PointerConstraintId, ClientSurface, bool)> {
        let mut out: Vec<_> = self
            .by_id
            .values()
            .map(|entry| (entry.id, entry.surface, entry.active))
            .collect();
        out.sort_unstable_by_key(|(id, _, _)| *id);
        out
    }

    fn allocate_id(&mut self) -> PointerConstraintId {
        let id = self.next_id;
        self.next_id = self
            .next_id
            .checked_add(1)
            .expect("PointerConstraintId counter overflowed u64");
        PointerConstraintId(id)
    }

    /// Inserts a constraint using a pre-allocated ID (used when the Wayland
    /// resource must be initialized with its ID before registration).
    fn insert_allocated(
        &mut self,
        id: PointerConstraintId,
        surface: ClientSurface,
        kind: PointerConstraintKind,
        lifetime: PointerConstraintLifetime,
        region: Option<Region>,
        resource: R,
    ) -> std::result::Result<(), AlreadyConstrainedError> {
        if self.by_surface.contains_key(&surface.surface) {
            return Err(AlreadyConstrainedError);
        }
        let prev = self.by_id.insert(
            id,
            PointerConstraintEntry {
                id,
                surface,
                kind,
                lifetime,
                resource,
                active: false,
                committed_region: region,
                pending_region: None,
                committed_cursor_position_hint: None,
                pending_cursor_position_hint: None,
            },
        );
        assert!(prev.is_none(), "Duplicate PointerConstraintId {id:?}");
        self.by_surface.insert(surface.surface, id);
        Ok(())
    }

    pub fn create(
        &mut self,
        surface: ClientSurface,
        kind: PointerConstraintKind,
        lifetime: PointerConstraintLifetime,
        region: Option<Region>,
        resource: R,
    ) -> std::result::Result<PointerConstraintId, AlreadyConstrainedError> {
        if self.is_surface_constrained(surface.surface) {
            return Err(AlreadyConstrainedError);
        }
        let id = self.allocate_id();
        self.insert_allocated(id, surface, kind, lifetime, region, resource)?;
        Ok(id)
    }

    /// Stages a double-buffered `set_region` update until the next
    /// `wl_surface.commit`.
    pub fn set_pending_region(&mut self, id: PointerConstraintId, region: Option<Region>) -> bool {
        let Some(entry) = self.by_id.get_mut(&id) else {
            return false;
        };
        entry.pending_region = Some(region);
        true
    }

    /// Stages a double-buffered `set_cursor_position_hint` update on a locked
    /// pointer until the next `wl_surface.commit`, rejecting non-finite floats.
    pub fn set_pending_cursor_position_hint(
        &mut self,
        id: PointerConstraintId,
        x: f64,
        y: f64,
    ) -> bool {
        if !x.is_finite() || !y.is_finite() {
            warn!(
                constraint = id.0,
                x,
                y,
                "Ignoring zwp_locked_pointer_v1.set_cursor_position_hint with non-finite coordinates.",
            );
            return false;
        }
        let Some(entry) = self.by_id.get_mut(&id) else {
            return false;
        };
        if entry.kind != PointerConstraintKind::Locked {
            return false;
        }
        entry.pending_cursor_position_hint = Some((x, y));
        true
    }

    /// Applies any staged double-buffered region or cursor position hint on
    /// `surface_id`, returning the wire requests to forward to `wprsc`.
    pub fn commit_surface(&mut self, surface_id: WlSurfaceId) -> Vec<PointerConstraintRequest> {
        let Some(&id) = self.by_surface.get(&surface_id) else {
            return Vec::new();
        };
        let Some(entry) = self.by_id.get_mut(&id) else {
            return Vec::new();
        };
        let mut requests = Vec::new();
        if let Some(next_region) = entry.pending_region.take() {
            entry.committed_region = next_region;
            requests.push(PointerConstraintRequest::SetRegion {
                id,
                region: entry.committed_region.clone(),
            });
        }
        if let Some((x, y)) = entry.pending_cursor_position_hint.take() {
            entry.committed_cursor_position_hint = Some((x, y));
            requests.push(PointerConstraintRequest::SetCursorPositionHint { id, x, y });
        }
        requests
    }

    /// Removes a constraint by ID (idempotent).
    pub fn destroy(&mut self, id: PointerConstraintId) -> Option<PointerConstraintEntry<R>> {
        let entry = self.by_id.remove(&id)?;
        if self.by_surface.get(&entry.surface.surface) == Some(&id) {
            self.by_surface.remove(&entry.surface.surface);
        }
        Some(entry)
    }

    /// Removes any constraint attached to a destroyed `wl_surface`.
    pub fn on_surface_destroyed(
        &mut self,
        surface_id: WlSurfaceId,
    ) -> Option<PointerConstraintEntry<R>> {
        let id = self.by_surface.remove(&surface_id)?;
        self.by_id.remove(&id)
    }

    fn deactivate_id(&mut self, id: PointerConstraintId) -> Option<(PointerConstraintLifetime, R)>
    where
        R: Clone,
    {
        let (lifetime, surface_id, resource) = {
            let entry = self.by_id.get_mut(&id)?;
            if !entry.active {
                return None;
            }
            entry.active = false;
            (
                entry.lifetime,
                entry.surface.surface,
                entry.resource.clone(),
            )
        };
        if lifetime == PointerConstraintLifetime::Oneshot {
            self.by_id.remove(&id);
            if self.by_surface.get(&surface_id) == Some(&id) {
                self.by_surface.remove(&surface_id);
            }
        }
        Some((lifetime, resource))
    }

    /// Processes a host `Active`/`Inactive` transition, deduplicating repeated
    /// states, ignoring activations while suppressed, and marking `Oneshot`
    /// constraints defunct upon deactivation.
    pub fn on_host_event(
        &mut self,
        event: PointerConstraintEvent,
        session_locked: bool,
    ) -> Option<(R, bool)>
    where
        R: Clone,
    {
        match event {
            PointerConstraintEvent::Active { id } => {
                if session_locked {
                    return None;
                }
                let entry = self.by_id.get_mut(&id)?;
                if entry.active {
                    return None;
                }
                entry.active = true;
                Some((entry.resource.clone(), true))
            },
            PointerConstraintEvent::Inactive { id } => {
                let (_, resource) = self.deactivate_id(id)?;
                Some((resource, false))
            },
        }
    }

    /// Deactivates every currently active constraint in deterministic ID order
    /// (called on `wprsc` disconnect).
    pub fn deactivate_all(&mut self) -> Vec<R>
    where
        R: Clone,
    {
        let mut active_ids: Vec<PointerConstraintId> = self
            .by_id
            .values()
            .filter_map(|entry| entry.active.then_some(entry.id))
            .collect();
        active_ids.sort_unstable();
        active_ids
            .into_iter()
            .filter_map(|id| self.deactivate_id(id).map(|(_, resource)| resource))
            .collect()
    }

    /// Deactivates any active constraint on `surface_id` (e.g. on
    /// `wl_pointer.leave`).
    pub fn deactivate_for_surface(
        &mut self,
        surface_id: WlSurfaceId,
    ) -> Option<(PointerConstraintId, PointerConstraintLifetime, R)>
    where
        R: Clone,
    {
        let id = *self.by_surface.get(&surface_id)?;
        let (lifetime, resource) = self.deactivate_id(id)?;
        Some((id, lifetime, resource))
    }

    /// Deactivates any active constraints on surfaces other than `surface_id`
    /// when pointer focus switches without an intervening `leave`.
    pub fn deactivate_other_than(
        &mut self,
        surface_id: WlSurfaceId,
    ) -> Vec<(PointerConstraintId, PointerConstraintLifetime, R)>
    where
        R: Clone,
    {
        let mut other_ids: Vec<PointerConstraintId> = self
            .by_id
            .values()
            .filter_map(|entry| {
                (entry.active && entry.surface.surface != surface_id).then_some(entry.id)
            })
            .collect();
        other_ids.sort_unstable();
        other_ids
            .into_iter()
            .filter_map(|id| {
                self.deactivate_id(id)
                    .map(|(lifetime, resource)| (id, lifetime, resource))
            })
            .collect()
    }

    /// Prunes entries failing `is_live` and returns `Create` (plus
    /// `SetCursorPositionHint` when committed) requests for all remaining live
    /// non-defunct constraints in deterministic ID order.
    pub fn resync_requests(
        &mut self,
        mut is_live: impl FnMut(&PointerConstraintEntry<R>) -> bool,
    ) -> Vec<PointerConstraintRequest> {
        let dead_ids: Vec<PointerConstraintId> = self
            .by_id
            .values()
            .filter_map(|entry| (!is_live(entry)).then_some(entry.id))
            .collect();
        for id in dead_ids {
            self.destroy(id);
        }

        let mut live_ids: Vec<PointerConstraintId> = self.by_id.keys().copied().collect();
        live_ids.sort_unstable();

        let mut requests = Vec::with_capacity(live_ids.len());
        for id in live_ids {
            let entry = &self.by_id[&id];
            requests.push(PointerConstraintRequest::Create {
                id: entry.id,
                surface: entry.surface,
                kind: entry.kind,
                lifetime: entry.lifetime,
                region: entry.committed_region.clone(),
            });
            if entry.kind == PointerConstraintKind::Locked
                && let Some((x, y)) = entry.committed_cursor_position_hint
            {
                requests.push(PointerConstraintRequest::SetCursorPositionHint {
                    id: entry.id,
                    x,
                    y,
                });
            }
        }
        requests
    }
}

impl<R> Default for PointerConstraintRegistry<R> {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Clone)]
enum PointerConstraintResource {
    Locked(ZwpLockedPointerV1),
    Confined(ZwpConfinedPointerV1),
}

impl PointerConstraintResource {
    fn is_alive(&self) -> bool {
        match self {
            Self::Locked(res) => res.is_alive(),
            Self::Confined(res) => res.is_alive(),
        }
    }

    fn send_active(&self) {
        if !self.is_alive() {
            return;
        }
        match self {
            Self::Locked(res) => res.locked(),
            Self::Confined(res) => res.confined(),
        }
    }

    fn send_inactive(&self) {
        if !self.is_alive() {
            return;
        }
        match self {
            Self::Locked(res) => res.unlocked(),
            Self::Confined(res) => res.unconfined(),
        }
    }
}

/// Per-resource user data for `zwp_locked_pointer_v1` and
/// `zwp_confined_pointer_v1`.
///
/// Rejected (`AlreadyConstrained` or invalid-argument) resources store `None`
/// so their destruction never disturbs any existing valid constraint on the
/// same surface.
pub struct PointerConstraintResourceData {
    id: Option<PointerConstraintId>,
}

impl PointerConstraintResourceData {
    const fn live(id: PointerConstraintId) -> Self {
        Self { id: Some(id) }
    }

    const fn inert() -> Self {
        Self { id: None }
    }
}

/// Server-side `zwp_pointer_constraints_v1` global and tracked constraint
/// registry.
pub struct PointerConstraintsManagerState {
    _global: GlobalId,
    registry: PointerConstraintRegistry<PointerConstraintResource>,
}

impl PointerConstraintsManagerState {
    pub fn new(dh: &DisplayHandle) -> Self {
        let global = dh.create_global::<WprsServerState, ZwpPointerConstraintsV1, _>(1, ());
        Self {
            _global: global,
            registry: PointerConstraintRegistry::new(),
        }
    }

    pub fn live_count(&self) -> usize {
        self.registry.len()
    }

    pub(crate) fn has_active_constraint(&self, surface_id: WlSurfaceId) -> bool {
        self.registry.has_active_constraint(surface_id)
    }
}

fn validate_constraint_args(
    state: &mut WprsServerState,
    surface: &WlSurface,
    pointer: &WlPointer,
    lifetime: WEnum<Lifetime>,
) -> Option<(ClientSurface, PointerConstraintLifetime)> {
    let lifetime = match lifetime {
        WEnum::Value(value) => match PointerConstraintLifetime::try_from_smithay(value) {
            Ok(lifetime) => lifetime,
            Err(err) => {
                warn!("Ignoring zwp_pointer_constraints_v1 request: {err}");
                return None;
            },
        },
        WEnum::Unknown(raw) => {
            warn!(
                raw,
                "Ignoring zwp_pointer_constraints_v1 request with unknown lifetime enum."
            );
            return None;
        },
    };
    if !surface.is_alive() || !pointer.is_alive() {
        return None;
    }
    let pointer_valid = PointerHandle::<WprsServerState>::from_resource(pointer)
        .is_some_and(|handle| state.seat.get_pointer().as_ref() == Some(&handle));
    if !pointer_valid {
        warn!("Ignoring zwp_pointer_constraints_v1 request for unknown wl_pointer.");
        return None;
    }
    if let Err(err) = state.insert_surface(surface) {
        warn!("Ignoring zwp_pointer_constraints_v1 request for unindexed surface: {err:?}");
        return None;
    }
    let Ok(client_surface) = ClientSurface::from_surface(surface) else {
        return None;
    };
    Some((client_surface, lifetime))
}

fn prepare_create_constraint(
    state: &mut WprsServerState,
    pointer_constraints: &ZwpPointerConstraintsV1,
    surface: &WlSurface,
    pointer: &WlPointer,
    region: Option<WlRegion>,
    lifetime: WEnum<Lifetime>,
) -> Option<(
    PointerConstraintId,
    ClientSurface,
    PointerConstraintLifetime,
    Option<Region>,
)> {
    let (client_surface, lifetime) = validate_constraint_args(state, surface, pointer, lifetime)?;
    if state
        .pointer_constraints_state
        .registry
        .is_surface_constrained(client_surface.surface)
    {
        pointer_constraints.post_error(
            zwp_pointer_constraints_v1::Error::AlreadyConstrained,
            "Pointer constraint already exists for surface and seat.",
        );
        return None;
    }
    let region = region
        .as_ref()
        .map(|r| Region::from_smithay(&compositor::get_region_attributes(r)));
    let constraint_id = state.pointer_constraints_state.registry.allocate_id();
    Some((constraint_id, client_surface, lifetime, region))
}

impl WprsServerState {
    fn register_created_constraint(
        &mut self,
        id: PointerConstraintId,
        surface: ClientSurface,
        kind: PointerConstraintKind,
        lifetime: PointerConstraintLifetime,
        region: Option<Region>,
        resource: PointerConstraintResource,
    ) {
        self.pointer_constraints_state
            .registry
            .insert_allocated(id, surface, kind, lifetime, region.clone(), resource)
            .expect("Surface constraint availability was just verified.");
        self.send_pointer_constraint_request(PointerConstraintRequest::Create {
            id,
            surface,
            kind,
            lifetime,
            region,
        });
    }

    fn send_pointer_constraint_request(&self, request: PointerConstraintRequest) {
        if self
            .active_session()
            .is_some_and(|session| !session.session_locked)
        {
            self.serializer
                .writer()
                .send(SendType::Object(Request::PointerConstraint(request)));
        }
    }

    fn destroy_pointer_constraint(&mut self, id: PointerConstraintId) {
        if self
            .pointer_constraints_state
            .registry
            .destroy(id)
            .is_some()
            && self.is_connected()
        {
            self.serializer
                .writer()
                .send(SendType::Object(Request::PointerConstraint(
                    PointerConstraintRequest::Destroy { id },
                )));
        }
    }

    /// Applies any pending double-buffered `set_region` /
    /// `set_cursor_position_hint` state for `surface_id` upon `wl_surface.commit`.
    pub(crate) fn commit_pointer_constraints(&mut self, surface_id: WlSurfaceId) {
        let requests = self
            .pointer_constraints_state
            .registry
            .commit_surface(surface_id);
        for req in requests {
            self.send_pointer_constraint_request(req);
        }
    }

    /// Cleans up any live pointer constraint on `surface_id` when its
    /// `wl_surface` is destroyed, sending `Destroy` before
    /// `SurfaceRequestPayload::Destroyed`.
    pub(crate) fn on_pointer_constraint_surface_destroyed(&mut self, surface_id: WlSurfaceId) {
        if let Some(entry) = self
            .pointer_constraints_state
            .registry
            .on_surface_destroyed(surface_id)
        {
            if entry.active {
                entry.resource.send_inactive();
            }
            if self.is_connected() {
                self.serializer
                    .writer()
                    .send(SendType::Object(Request::PointerConstraint(
                        PointerConstraintRequest::Destroy { id: entry.id },
                    )));
            }
        }
    }

    /// Handles a host `Active`/`Inactive` transition received from `wprsc`.
    pub(crate) fn handle_pointer_constraint_event(&mut self, event: PointerConstraintEvent) {
        let session_locked = self.is_session_locked();
        if let Some((resource, active)) = self
            .pointer_constraints_state
            .registry
            .on_host_event(event, session_locked)
        {
            if active {
                resource.send_active();
            } else {
                resource.send_inactive();
            }
        }
    }

    /// Deactivates all currently active constraints (called on `wprsc`
    /// disconnect).
    pub(crate) fn deactivate_all_pointer_constraints(&mut self) {
        for resource in self.pointer_constraints_state.registry.deactivate_all() {
            resource.send_inactive();
        }
    }

    /// Deactivates any active constraint on `surface_id` (e.g. on
    /// `wl_pointer.leave`).
    pub(crate) fn deactivate_pointer_constraint_for_surface(&mut self, surface_id: WlSurfaceId) {
        if let Some((id, lifetime, resource)) = self
            .pointer_constraints_state
            .registry
            .deactivate_for_surface(surface_id)
        {
            resource.send_inactive();
            if lifetime == PointerConstraintLifetime::Oneshot && self.is_connected() {
                self.serializer
                    .writer()
                    .send(SendType::Object(Request::PointerConstraint(
                        PointerConstraintRequest::Destroy { id },
                    )));
            }
        }
    }

    /// Deactivates any active constraints on surfaces other than `surface_id`
    /// when pointer focus switches without an intervening `leave`.
    pub(crate) fn deactivate_pointer_constraints_other_than(&mut self, surface_id: WlSurfaceId) {
        let deactivated = self
            .pointer_constraints_state
            .registry
            .deactivate_other_than(surface_id);
        for (id, lifetime, resource) in deactivated {
            resource.send_inactive();
            if lifetime == PointerConstraintLifetime::Oneshot && self.is_connected() {
                self.serializer
                    .writer()
                    .send(SendType::Object(Request::PointerConstraint(
                        PointerConstraintRequest::Destroy { id },
                    )));
            }
        }
    }

    /// Re-sends all live non-defunct constraints (`Persistent` or
    /// never-activated `Oneshot`) to `wprsc` on reconnect.
    pub(crate) fn resync_pointer_constraints(&mut self) {
        let object_map = &self.object_map;
        let requests = self
            .pointer_constraints_state
            .registry
            .resync_requests(|entry| {
                entry.resource.is_alive() && object_map.contains_key(&entry.surface.surface)
            });
        for req in requests {
            self.send_pointer_constraint_request(req);
        }
    }
}

impl GlobalDispatch<ZwpPointerConstraintsV1, ()> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &Client,
        resource: New<ZwpPointerConstraintsV1>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl Dispatch<ZwpPointerConstraintsV1, ()> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn request(
        state: &mut Self,
        _client: &Client,
        pointer_constraints: &ZwpPointerConstraintsV1,
        request: zwp_pointer_constraints_v1::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            zwp_pointer_constraints_v1::Request::LockPointer {
                id,
                surface,
                pointer,
                region,
                lifetime,
            } => {
                let Some((constraint_id, client_surface, lifetime, region)) =
                    prepare_create_constraint(
                        state,
                        pointer_constraints,
                        &surface,
                        &pointer,
                        region,
                        lifetime,
                    )
                else {
                    data_init.init(id, PointerConstraintResourceData::inert());
                    return;
                };
                let resource =
                    data_init.init(id, PointerConstraintResourceData::live(constraint_id));
                state.register_created_constraint(
                    constraint_id,
                    client_surface,
                    PointerConstraintKind::Locked,
                    lifetime,
                    region,
                    PointerConstraintResource::Locked(resource),
                );
            },
            zwp_pointer_constraints_v1::Request::ConfinePointer {
                id,
                surface,
                pointer,
                region,
                lifetime,
            } => {
                let Some((constraint_id, client_surface, lifetime, region)) =
                    prepare_create_constraint(
                        state,
                        pointer_constraints,
                        &surface,
                        &pointer,
                        region,
                        lifetime,
                    )
                else {
                    data_init.init(id, PointerConstraintResourceData::inert());
                    return;
                };
                let resource =
                    data_init.init(id, PointerConstraintResourceData::live(constraint_id));
                state.register_created_constraint(
                    constraint_id,
                    client_surface,
                    PointerConstraintKind::Confined,
                    lifetime,
                    region,
                    PointerConstraintResource::Confined(resource),
                );
            },
            zwp_pointer_constraints_v1::Request::Destroy => {},
            _ => {},
        }
    }
}

impl Dispatch<ZwpLockedPointerV1, PointerConstraintResourceData> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &ZwpLockedPointerV1,
        request: zwp_locked_pointer_v1::Request,
        data: &PointerConstraintResourceData,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        let Some(id) = data.id else {
            return;
        };
        match request {
            zwp_locked_pointer_v1::Request::SetCursorPositionHint {
                surface_x,
                surface_y,
            } => {
                state
                    .pointer_constraints_state
                    .registry
                    .set_pending_cursor_position_hint(id, surface_x, surface_y);
            },
            zwp_locked_pointer_v1::Request::SetRegion { region } => {
                let region = region
                    .as_ref()
                    .map(|r| Region::from_smithay(&compositor::get_region_attributes(r)));
                state
                    .pointer_constraints_state
                    .registry
                    .set_pending_region(id, region);
            },
            zwp_locked_pointer_v1::Request::Destroy => {
                state.destroy_pointer_constraint(id);
            },
            _ => {},
        }
    }

    #[instrument(skip_all, level = "debug")]
    fn destroyed(
        state: &mut Self,
        _client: BackendClientId,
        _resource: &ZwpLockedPointerV1,
        data: &PointerConstraintResourceData,
    ) {
        if let Some(id) = data.id {
            state.destroy_pointer_constraint(id);
        }
    }
}

impl Dispatch<ZwpConfinedPointerV1, PointerConstraintResourceData> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &ZwpConfinedPointerV1,
        request: zwp_confined_pointer_v1::Request,
        data: &PointerConstraintResourceData,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        let Some(id) = data.id else {
            return;
        };
        match request {
            zwp_confined_pointer_v1::Request::SetRegion { region } => {
                let region = region
                    .as_ref()
                    .map(|r| Region::from_smithay(&compositor::get_region_attributes(r)));
                state
                    .pointer_constraints_state
                    .registry
                    .set_pending_region(id, region);
            },
            zwp_confined_pointer_v1::Request::Destroy => {
                state.destroy_pointer_constraint(id);
            },
            _ => {},
        }
    }

    #[instrument(skip_all, level = "debug")]
    fn destroyed(
        state: &mut Self,
        _client: BackendClientId,
        _resource: &ZwpConfinedPointerV1,
        data: &PointerConstraintResourceData,
    ) {
        if let Some(id) = data.id {
            state.destroy_pointer_constraint(id);
        }
    }
}

#[cfg(test)]
#[path = "pointer_constraints_tests.rs"]
mod tests;

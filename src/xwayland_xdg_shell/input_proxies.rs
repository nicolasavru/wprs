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

//! Thin 1:1 protocol proxies for `zwp_pointer_constraints_v1`,
//! `zwp_relative_pointer_manager_v1`, `wp_pointer_warp_v1`, and `wl_touch`
//! between inner `Xwayland` and the outer Wayland compositor, plus shared
//! dynamic inner-global gating helpers.

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::collections::HashSet;
use std::collections::VecDeque;

use smithay::backend::input::InputTime;
use smithay::backend::input::TouchSlot;
use smithay::input::pointer::PointerHandle;
use smithay::input::touch::DownEvent as TouchDownEvent;
use smithay::input::touch::MotionEvent as TouchMotionEvent;
use smithay::input::touch::OrientationEvent as TouchOrientationEvent;
use smithay::input::touch::ShapeEvent as TouchShapeEvent;
use smithay::input::touch::UpEvent as TouchUpEvent;
use smithay::reexports::wayland_protocols::wp::pointer_constraints::zv1::server::zwp_confined_pointer_v1 as srv_confined;
use smithay::reexports::wayland_protocols::wp::pointer_constraints::zv1::server::zwp_confined_pointer_v1::ZwpConfinedPointerV1 as SrvConfinedPointer;
use smithay::reexports::wayland_protocols::wp::pointer_constraints::zv1::server::zwp_locked_pointer_v1 as srv_locked;
use smithay::reexports::wayland_protocols::wp::pointer_constraints::zv1::server::zwp_locked_pointer_v1::ZwpLockedPointerV1 as SrvLockedPointer;
use smithay::reexports::wayland_protocols::wp::pointer_constraints::zv1::server::zwp_pointer_constraints_v1 as srv_constraints;
use smithay::reexports::wayland_protocols::wp::pointer_constraints::zv1::server::zwp_pointer_constraints_v1::ZwpPointerConstraintsV1 as SrvPointerConstraints;
use smithay::reexports::wayland_protocols::wp::pointer_warp::v1::server::wp_pointer_warp_v1 as srv_warp;
use smithay::reexports::wayland_protocols::wp::pointer_warp::v1::server::wp_pointer_warp_v1::WpPointerWarpV1 as SrvPointerWarp;
use smithay::reexports::wayland_protocols::wp::relative_pointer::zv1::server::zwp_relative_pointer_manager_v1 as srv_rel_mgr;
use smithay::reexports::wayland_protocols::wp::relative_pointer::zv1::server::zwp_relative_pointer_manager_v1::ZwpRelativePointerManagerV1 as SrvRelativePointerManager;
use smithay::reexports::wayland_protocols::wp::relative_pointer::zv1::server::zwp_relative_pointer_v1 as srv_rel_ptr;
use smithay::reexports::wayland_protocols::wp::relative_pointer::zv1::server::zwp_relative_pointer_v1::ZwpRelativePointerV1 as SrvRelativePointer;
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
use smithay::reexports::wayland_server::backend::ObjectId as CompositorObjectId;
use smithay::reexports::wayland_server::protocol::wl_region::WlRegion as SrvWlRegion;
use smithay::utils::SERIAL_COUNTER;
use smithay::wayland::compositor;
use smithay::xwayland::XWaylandClientData;
use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::Dispatch as ClientDispatch;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::QueueHandle;
use smithay_client_toolkit::reexports::client::backend::ObjectId as ClientObjectId;
use smithay_client_toolkit::reexports::client::globals::GlobalList;
use smithay_client_toolkit::reexports::client::protocol::wl_pointer::WlPointer as ClientWlPointer;
use smithay_client_toolkit::reexports::client::protocol::wl_region::WlRegion as ClientWlRegion;
use smithay_client_toolkit::reexports::client::protocol::wl_seat::WlSeat as ClientWlSeat;
use smithay_client_toolkit::reexports::client::protocol::wl_surface::WlSurface as ClientWlSurface;
use smithay_client_toolkit::reexports::client::protocol::wl_touch;
use smithay_client_toolkit::reexports::client::protocol::wl_touch::WlTouch as ClientWlTouch;
use smithay_client_toolkit::reexports::protocols::wp::pointer_constraints::zv1::client::zwp_confined_pointer_v1 as cli_confined;
use smithay_client_toolkit::reexports::protocols::wp::pointer_constraints::zv1::client::zwp_confined_pointer_v1::ZwpConfinedPointerV1 as CliConfinedPointer;
use smithay_client_toolkit::reexports::protocols::wp::pointer_constraints::zv1::client::zwp_locked_pointer_v1 as cli_locked;
use smithay_client_toolkit::reexports::protocols::wp::pointer_constraints::zv1::client::zwp_locked_pointer_v1::ZwpLockedPointerV1 as CliLockedPointer;
use smithay_client_toolkit::reexports::protocols::wp::pointer_constraints::zv1::client::zwp_pointer_constraints_v1::Lifetime as CliLifetime;
use smithay_client_toolkit::reexports::protocols::wp::pointer_constraints::zv1::client::zwp_pointer_constraints_v1::ZwpPointerConstraintsV1 as CliPointerConstraints;
use smithay_client_toolkit::reexports::protocols::wp::pointer_warp::v1::client::wp_pointer_warp_v1::WpPointerWarpV1 as CliPointerWarp;
use smithay_client_toolkit::reexports::protocols::wp::relative_pointer::zv1::client::zwp_relative_pointer_manager_v1::ZwpRelativePointerManagerV1 as CliRelativePointerManager;
use smithay_client_toolkit::reexports::protocols::wp::relative_pointer::zv1::client::zwp_relative_pointer_v1 as cli_rel_ptr;
use smithay_client_toolkit::reexports::protocols::wp::relative_pointer::zv1::client::zwp_relative_pointer_v1::ZwpRelativePointerV1 as CliRelativePointer;
use smithay_client_toolkit::registry::RegistryHandler;
use smithay_client_toolkit::registry::RegistryState;
use smithay_client_toolkit::shell::WaylandSurface;

use crate::client::proto_conv::RegionExt;
use crate::prelude::*;
use crate::serialization::wayland::Region;
use crate::server::proto_conv::FromSmithay;
use crate::xwayland_xdg_shell::WprsState;
use crate::xwayland_xdg_shell::client::pointer_global_location;
use crate::xwayland_xdg_shell::dnd::XWaylandPointerFocus;
use crate::xwayland_xdg_shell::x11_root_geometry;

const MAX_SERIAL_MAP_ENTRIES: usize = 32;

/// Returns whether `client` is permitted to see `Xwayland`-only inner globals.
pub(crate) fn can_view_xwayland_client(client: &Client) -> bool {
    #[cfg(all(test, not(miri)))]
    if client
        .get_data::<crate::xwayland_xdg_shell::compositor::TestXWaylandClientData>()
        .is_some()
    {
        return true;
    }
    client.get_data::<XWaylandClientData>().is_some()
}

/// Looks up the first advertised global `name` matching `interface` in
/// `globals`.
pub(crate) fn find_global_name(globals: &GlobalList, interface: &str) -> Option<u32> {
    globals.contents().with_list(|list| {
        list.iter()
            .find(|g| g.interface == interface)
            .map(|g| g.name)
    })
}

/// Tracks an inner Wayland global dynamically advertised only while a matching
/// outer global is bound, disabling it (rather than removing it immediately) to
/// avoid invalid-global races on in-flight `wl_registry.bind` requests.
#[derive(Debug, Default)]
pub(crate) struct DynamicInnerGlobal {
    active: Option<(GlobalId, u32)>,
}

impl DynamicInnerGlobal {
    pub(crate) fn sync<I, U>(
        &mut self,
        dh: &DisplayHandle,
        desired_version: Option<u32>,
        global_data: U,
    ) -> Option<GlobalId>
    where
        WprsState: GlobalDispatch<I, U>,
        I: Resource + 'static,
        U: Send + Sync + 'static,
    {
        match (self.active.as_ref(), desired_version) {
            (Some((_, cur)), Some(want)) if *cur == want => None,
            (_, Some(want)) => {
                let retired = self.active.take().map(|(id, _)| id);
                let id = dh.create_global::<WprsState, I, U>(want, global_data);
                self.active = Some((id, want));
                retired
            },
            (Some(_), None) => self.active.take().map(|(id, _)| id),
            (None, None) => None,
        }
    }
}

/// Bounded FIFO mapping from inner Wayland serials to their originating outer
/// serial and target object tag (such as an outer `wl_pointer` `ObjectId`).
#[derive(Debug)]
pub(crate) struct BoundedSerialMap<T> {
    entries: VecDeque<(u32, u32, T)>,
}

impl<T> Default for BoundedSerialMap<T> {
    fn default() -> Self {
        Self {
            entries: VecDeque::new(),
        }
    }
}

impl<T: Clone> BoundedSerialMap<T> {
    pub(crate) fn record(&mut self, inner_serial: u32, outer_serial: u32, target: T) {
        if inner_serial == 0 || outer_serial == 0 {
            return;
        }
        if let Some(pos) = self.entries.iter().position(|(s, _, _)| *s == inner_serial) {
            let _ = self.entries.remove(pos);
        }
        while self.entries.len() >= MAX_SERIAL_MAP_ENTRIES {
            let _ = self.entries.pop_front();
        }
        self.entries.push_back((inner_serial, outer_serial, target));
    }

    pub(crate) fn lookup(&self, inner_serial: u32) -> Option<(u32, T)> {
        if inner_serial == 0 {
            return None;
        }
        self.entries
            .iter()
            .rev()
            .find(|(s, _, _)| *s == inner_serial)
            .map(|(_, outer, target)| (*outer, target.clone()))
    }

    pub(crate) fn clear(&mut self) {
        self.entries.clear();
    }
}

/// Scales accelerated relative pointer motion `(dx, dy)` by `client_scale`
/// while leaving unaccelerated deltas `(dx_unaccel, dy_unaccel)` raw (matching
/// KWin, Smithay, and `xwayland-satellite`).
pub(crate) fn scale_relative_motion_delta(
    dx: f64,
    dy: f64,
    dx_unaccel: f64,
    dy_unaccel: f64,
    client_scale: f64,
) -> (f64, f64, f64, f64) {
    let scale = if client_scale.is_finite() && client_scale > 0.0 {
        client_scale
    } else {
        1.0
    };
    (dx * scale, dy * scale, dx_unaccel, dy_unaccel)
}

/// Scales a surface-local coordinate from inner `Xwayland` client space back to
/// outer Wayland logical space.
pub(crate) fn client_coord_to_logical(value: f64, client_scale: f64) -> f64 {
    let scale = if client_scale.is_finite() && client_scale > 0.0 {
        client_scale
    } else {
        1.0
    };
    value / scale
}

/// Scales a coordinate or touch ellipse axis from outer Wayland logical space
/// into inner `Xwayland` client space.
pub(crate) fn logical_coord_to_client(value: f64, client_scale: f64) -> f64 {
    let scale = if client_scale.is_finite() && client_scale > 0.0 {
        client_scale
    } else {
        1.0
    };
    value * scale
}

// ---------------------------------------------------------------------------
// zwp_pointer_constraints_v1
// ---------------------------------------------------------------------------

/// Marker global data avoiding conflict with Smithay's `GlobalData` dispatch.
#[derive(Debug, Default, Copy, Clone)]
pub(crate) struct PointerConstraintsGlobalData;

#[derive(Debug, Copy, Clone, Hash, Eq, PartialEq)]
pub(crate) struct ConstraintHandle(u64);

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) enum ConstraintLifetime {
    Oneshot,
    Persistent,
}

impl ConstraintLifetime {
    fn from_server(raw: WEnum<srv_constraints::Lifetime>) -> Option<Self> {
        match raw {
            WEnum::Value(srv_constraints::Lifetime::Oneshot) => Some(Self::Oneshot),
            WEnum::Value(srv_constraints::Lifetime::Persistent) => Some(Self::Persistent),
            _ => None,
        }
    }

    const fn to_client(self) -> CliLifetime {
        match self {
            Self::Oneshot => CliLifetime::Oneshot,
            Self::Persistent => CliLifetime::Persistent,
        }
    }
}

#[derive(Debug)]
enum InnerConstraintResource {
    Locked(SrvLockedPointer),
    Confined(SrvConfinedPointer),
}

impl InnerConstraintResource {
    fn is_alive(&self) -> bool {
        match self {
            Self::Locked(r) => r.is_alive(),
            Self::Confined(r) => r.is_alive(),
        }
    }

    fn send_activated(&self) {
        if !self.is_alive() {
            return;
        }
        match self {
            Self::Locked(r) => r.locked(),
            Self::Confined(r) => r.confined(),
        }
    }

    fn send_deactivated(&self) {
        if !self.is_alive() {
            return;
        }
        match self {
            Self::Locked(r) => r.unlocked(),
            Self::Confined(r) => r.unconfined(),
        }
    }
}

#[derive(Debug)]
enum OuterConstraintProxy {
    Locked(CliLockedPointer),
    Confined(CliConfinedPointer),
}

impl OuterConstraintProxy {
    fn set_region(&self, region: Option<&ClientWlRegion>) {
        match self {
            Self::Locked(p) => p.set_region(region),
            Self::Confined(p) => p.set_region(region),
        }
    }

    fn set_cursor_position_hint(&self, x: f64, y: f64) {
        if let Self::Locked(p) = self {
            p.set_cursor_position_hint(x, y);
        }
    }
}

impl Drop for OuterConstraintProxy {
    fn drop(&mut self) {
        match self {
            Self::Locked(p) => p.destroy(),
            Self::Confined(p) => p.destroy(),
        }
    }
}

#[derive(Debug)]
struct TrackedConstraint {
    surface_id: CompositorObjectId,
    inner: InnerConstraintResource,
    lifetime: ConstraintLifetime,
    region: Option<Region>,
    cursor_hint: Option<(f64, f64)>,
    pending_hint_commit: bool,
    active_on_outer: bool,
    oneshot_spent: bool,
    outer_pointer_id: Option<ClientObjectId>,
    outer: Option<OuterConstraintProxy>,
}

/// Tracks inner `zwp_locked_pointer_v1` / `zwp_confined_pointer_v1` resources
/// and their matching outer proxies with strict drop-order safety.
#[derive(Debug, Default)]
pub(crate) struct PointerConstraintsBridge {
    next_id: u64,
    by_handle: HashMap<ConstraintHandle, TrackedConstraint>,
    by_surface: HashMap<CompositorObjectId, ConstraintHandle>,
}

impl PointerConstraintsBridge {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    fn allocate_handle(&mut self) -> ConstraintHandle {
        self.next_id = self
            .next_id
            .checked_add(1)
            .expect("ConstraintHandle counter overflowed u64");
        ConstraintHandle(self.next_id)
    }

    pub(crate) fn has_active_constraint(&self) -> bool {
        self.by_handle.values().any(|c| c.active_on_outer)
    }

    pub(crate) fn is_surface_constrained(&self, surface_id: &CompositorObjectId) -> bool {
        self.by_surface.contains_key(surface_id)
    }

    pub(crate) fn surface_ids(&self) -> Vec<CompositorObjectId> {
        self.by_surface.keys().cloned().collect()
    }

    fn clear_outer_entry(entry: &mut TrackedConstraint) {
        if entry.active_on_outer {
            entry.active_on_outer = false;
            if entry.lifetime == ConstraintLifetime::Oneshot {
                entry.oneshot_spent = true;
            }
            entry.inner.send_deactivated();
        }
        entry.outer = None;
        entry.outer_pointer_id = None;
        entry.pending_hint_commit = false;
    }

    pub(crate) fn clear_outer_for_surface(&mut self, surface_id: &CompositorObjectId) {
        if let Some(&handle) = self.by_surface.get(surface_id)
            && let Some(entry) = self.by_handle.get_mut(&handle)
        {
            Self::clear_outer_entry(entry);
        }
    }

    pub(crate) fn on_compositor_surface_destroyed(&mut self, surface_id: &CompositorObjectId) {
        if let Some(handle) = self.by_surface.remove(surface_id)
            && let Some(mut entry) = self.by_handle.remove(&handle)
        {
            entry.active_on_outer = false;
            entry.outer = None;
        }
    }

    pub(crate) fn clear_outer_for_pointer(&mut self, pointer_id: &ClientObjectId) {
        for entry in self.by_handle.values_mut() {
            if entry.outer_pointer_id.as_ref() == Some(pointer_id) {
                Self::clear_outer_entry(entry);
            }
        }
    }

    pub(crate) fn clear_all_outer(&mut self) {
        for entry in self.by_handle.values_mut() {
            Self::clear_outer_entry(entry);
        }
    }

    pub(crate) fn mark_surface_committed(&mut self, surface_id: &CompositorObjectId) {
        if let Some(&handle) = self.by_surface.get(surface_id)
            && let Some(entry) = self.by_handle.get_mut(&handle)
        {
            entry.pending_hint_commit = false;
        }
    }

    fn destroy_handle(&mut self, handle: ConstraintHandle) -> Option<TrackedConstraint> {
        let mut entry = self.by_handle.remove(&handle)?;
        if self.by_surface.get(&entry.surface_id) == Some(&handle) {
            let _ = self.by_surface.remove(&entry.surface_id);
        }
        entry.active_on_outer = false;
        Some(entry)
    }
}

/// Bound outer `zwp_pointer_constraints_v1` (v1) global.
#[derive(Debug)]
pub(crate) struct OuterPointerConstraintsManager {
    global_name: u32,
    manager: CliPointerConstraints,
}

impl OuterPointerConstraintsManager {
    pub(crate) fn bind(globals: &GlobalList, qh: &QueueHandle<WprsState>) -> Option<Self> {
        let global_name = find_global_name(globals, CliPointerConstraints::interface().name)?;
        match globals.bind::<CliPointerConstraints, _, _>(qh, 1..=1, ()) {
            Ok(manager) => Some(Self {
                global_name,
                manager,
            }),
            Err(err) => {
                warn!("Outer zwp_pointer_constraints_v1 is not available: {err}");
                None
            },
        }
    }

    pub(crate) fn bind_runtime(
        registry: &RegistryState,
        qh: &QueueHandle<WprsState>,
        name: u32,
    ) -> Option<Self> {
        match registry.bind_specific::<CliPointerConstraints, _, _>(qh, name, 1..=1, ()) {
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

    pub(crate) const fn global_name(&self) -> u32 {
        self.global_name
    }
}

impl Drop for OuterPointerConstraintsManager {
    fn drop(&mut self) {
        self.manager.destroy();
    }
}

impl RegistryHandler<WprsState> for OuterPointerConstraintsManager {
    fn new_global(
        data: &mut WprsState,
        _conn: &Connection,
        qh: &QueueHandle<WprsState>,
        name: u32,
        interface: &str,
        _version: u32,
    ) {
        if interface == CliPointerConstraints::interface().name {
            data.on_outer_pointer_constraints_added(qh, name);
        }
    }

    fn remove_global(
        data: &mut WprsState,
        _conn: &Connection,
        _qh: &QueueHandle<WprsState>,
        name: u32,
        interface: &str,
    ) {
        if interface == CliPointerConstraints::interface().name {
            data.on_outer_pointer_constraints_removed(name);
        }
    }
}

/// Per-resource user data for inner locked/confined pointers.
#[derive(Debug, Copy, Clone)]
pub(crate) struct InnerConstraintResourceData {
    handle: Option<ConstraintHandle>,
}

impl InnerConstraintResourceData {
    const fn live(handle: ConstraintHandle) -> Self {
        Self {
            handle: Some(handle),
        }
    }

    const fn inert() -> Self {
        Self { handle: None }
    }
}

/// Per-proxy user data for outer locked/confined pointers.
#[derive(Debug, Copy, Clone)]
pub(crate) struct OuterConstraintProxyData {
    handle: ConstraintHandle,
}

fn read_server_region(region: Option<&SrvWlRegion>) -> Option<Region> {
    let region = region?;
    if !region.is_alive() {
        return None;
    }
    Some(Region::from_smithay(&compositor::get_region_attributes(
        region,
    )))
}

// ---------------------------------------------------------------------------
// zwp_relative_pointer_manager_v1
// ---------------------------------------------------------------------------

/// Marker global data avoiding conflict with Smithay's `GlobalData` dispatch.
#[derive(Debug, Default, Copy, Clone)]
pub(crate) struct RelativePointerGlobalData;

/// Per-proxy user data tagging an outer `zwp_relative_pointer_v1` with the
/// owning outer `wl_pointer` `ObjectId`.
#[derive(Debug, Clone)]
pub(crate) struct OuterRelativePointerData {
    pointer_id: ClientObjectId,
}

/// RAII wrapper around an outer `zwp_relative_pointer_v1` proxy.
#[derive(Debug)]
pub(crate) struct OuterRelativePointer(CliRelativePointer);

impl Drop for OuterRelativePointer {
    fn drop(&mut self) {
        self.0.destroy();
    }
}

/// Bound outer `zwp_relative_pointer_manager_v1` (v1) global.
#[derive(Debug)]
pub(crate) struct OuterRelativePointerManager {
    global_name: u32,
    manager: CliRelativePointerManager,
}

impl OuterRelativePointerManager {
    pub(crate) fn bind(globals: &GlobalList, qh: &QueueHandle<WprsState>) -> Option<Self> {
        let global_name = find_global_name(globals, CliRelativePointerManager::interface().name)?;
        match globals.bind::<CliRelativePointerManager, _, _>(qh, 1..=1, ()) {
            Ok(manager) => Some(Self {
                global_name,
                manager,
            }),
            Err(err) => {
                warn!("Outer zwp_relative_pointer_manager_v1 is not available: {err}");
                None
            },
        }
    }

    pub(crate) fn bind_runtime(
        registry: &RegistryState,
        qh: &QueueHandle<WprsState>,
        name: u32,
    ) -> Option<Self> {
        match registry.bind_specific::<CliRelativePointerManager, _, _>(qh, name, 1..=1, ()) {
            Ok(manager) => Some(Self {
                global_name: name,
                manager,
            }),
            Err(err) => {
                warn!(
                    name,
                    "Failed to bind runtime zwp_relative_pointer_manager_v1: {err}"
                );
                None
            },
        }
    }

    pub(crate) const fn global_name(&self) -> u32 {
        self.global_name
    }

    pub(crate) fn get_relative_pointer(
        &self,
        pointer: &ClientWlPointer,
        qh: &QueueHandle<WprsState>,
    ) -> OuterRelativePointer {
        OuterRelativePointer(self.manager.get_relative_pointer(
            pointer,
            qh,
            OuterRelativePointerData {
                pointer_id: pointer.id(),
            },
        ))
    }
}

impl Drop for OuterRelativePointerManager {
    fn drop(&mut self) {
        self.manager.destroy();
    }
}

impl RegistryHandler<WprsState> for OuterRelativePointerManager {
    fn new_global(
        data: &mut WprsState,
        _conn: &Connection,
        qh: &QueueHandle<WprsState>,
        name: u32,
        interface: &str,
        _version: u32,
    ) {
        if interface == CliRelativePointerManager::interface().name {
            data.on_outer_relative_pointer_added(qh, name);
        }
    }

    fn remove_global(
        data: &mut WprsState,
        _conn: &Connection,
        _qh: &QueueHandle<WprsState>,
        name: u32,
        interface: &str,
    ) {
        if interface == CliRelativePointerManager::interface().name {
            data.on_outer_relative_pointer_removed(name);
        }
    }
}

/// Tracks live inner `zwp_relative_pointer_v1` resources bound by `Xwayland`.
#[derive(Debug, Default)]
pub(crate) struct RelativePointerBridge {
    next_id: u64,
    inner_pointers: HashMap<u64, SrvRelativePointer>,
}

impl RelativePointerBridge {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    fn insert(&mut self, resource: SrvRelativePointer) -> u64 {
        self.next_id = self
            .next_id
            .checked_add(1)
            .expect("RelativePointerBridge counter overflowed u64");
        let id = self.next_id;
        self.inner_pointers.insert(id, resource);
        id
    }

    fn remove(&mut self, id: u64) {
        let _ = self.inner_pointers.remove(&id);
    }
}

#[derive(Debug, Copy, Clone)]
pub(crate) struct InnerRelativePointerData {
    id: u64,
}

// ---------------------------------------------------------------------------
// wp_pointer_warp_v1
// ---------------------------------------------------------------------------

/// Marker global data avoiding conflict with Smithay's `GlobalData` dispatch.
#[derive(Debug, Default, Copy, Clone)]
pub(crate) struct PointerWarpGlobalData;

/// Bound outer `wp_pointer_warp_v1` (v1) global.
#[derive(Debug)]
pub(crate) struct OuterPointerWarpManager {
    global_name: u32,
    manager: CliPointerWarp,
}

impl OuterPointerWarpManager {
    pub(crate) fn bind(globals: &GlobalList, qh: &QueueHandle<WprsState>) -> Option<Self> {
        let global_name = find_global_name(globals, CliPointerWarp::interface().name)?;
        match globals.bind::<CliPointerWarp, _, _>(qh, 1..=1, ()) {
            Ok(manager) => Some(Self {
                global_name,
                manager,
            }),
            Err(err) => {
                warn!("Outer wp_pointer_warp_v1 is not available: {err}");
                None
            },
        }
    }

    pub(crate) fn bind_runtime(
        registry: &RegistryState,
        qh: &QueueHandle<WprsState>,
        name: u32,
    ) -> Option<Self> {
        match registry.bind_specific::<CliPointerWarp, _, _>(qh, name, 1..=1, ()) {
            Ok(manager) => Some(Self {
                global_name: name,
                manager,
            }),
            Err(err) => {
                warn!(name, "Failed to bind runtime wp_pointer_warp_v1: {err}");
                None
            },
        }
    }

    pub(crate) const fn global_name(&self) -> u32 {
        self.global_name
    }

    pub(crate) fn warp_pointer(
        &self,
        surface: &ClientWlSurface,
        pointer: &ClientWlPointer,
        x: f64,
        y: f64,
        serial: u32,
    ) {
        self.manager.warp_pointer(surface, pointer, x, y, serial);
    }
}

impl Drop for OuterPointerWarpManager {
    fn drop(&mut self) {
        self.manager.destroy();
    }
}

impl RegistryHandler<WprsState> for OuterPointerWarpManager {
    fn new_global(
        data: &mut WprsState,
        _conn: &Connection,
        qh: &QueueHandle<WprsState>,
        name: u32,
        interface: &str,
        _version: u32,
    ) {
        if interface == CliPointerWarp::interface().name {
            data.on_outer_pointer_warp_added(qh, name);
        }
    }

    fn remove_global(
        data: &mut WprsState,
        _conn: &Connection,
        _qh: &QueueHandle<WprsState>,
        name: u32,
        interface: &str,
    ) {
        if interface == CliPointerWarp::interface().name {
            data.on_outer_pointer_warp_removed(name);
        }
    }
}

// ---------------------------------------------------------------------------
// wl_touch
// ---------------------------------------------------------------------------

/// Per-proxy user data for a raw outer `wl_touch` created from `wl_seat`.
#[derive(Debug, Default, Copy, Clone)]
pub(crate) struct OuterTouchData;

// Uses a direct `wl_touch` proxy rather than SCTK's `TouchHandler` because SCTK
// 0.21.1 does not expose `wl_touch.frame` and drains events early on last-point
// `up` before `frame`.
/// Bound outer `wl_touch` proxy with RAII `release()` on drop (v3+).
#[derive(Debug)]
pub(crate) struct OuterTouch {
    touch: ClientWlTouch,
}

impl OuterTouch {
    pub(crate) fn new(seat: &ClientWlSeat, qh: &QueueHandle<WprsState>) -> Self {
        Self {
            touch: seat.get_touch(qh, OuterTouchData),
        }
    }

    pub(crate) fn id(&self) -> ClientObjectId {
        self.touch.id()
    }
}

impl Drop for OuterTouch {
    fn drop(&mut self) {
        if self.touch.version() >= wl_touch::REQ_RELEASE_SINCE && self.touch.is_alive() {
            self.touch.release();
        }
    }
}

/// Pure-Rust multi-seat touch slot mapper assigning collision-free inner touch
/// slot IDs and tracking whether an unframed touch update is pending.
#[derive(Debug, Clone, Eq, PartialEq)]
pub(crate) struct TouchSlotMapper<K: Eq + std::hash::Hash, S> {
    by_proxy: HashMap<K, HashMap<i32, (i32, S)>>,
    used_inner_ids: HashSet<i32>,
    frame_dirty: bool,
}

impl<K: Eq + std::hash::Hash, S> Default for TouchSlotMapper<K, S> {
    fn default() -> Self {
        Self {
            by_proxy: HashMap::new(),
            used_inner_ids: HashSet::new(),
            frame_dirty: false,
        }
    }
}

impl<K: Eq + std::hash::Hash, S: Clone> TouchSlotMapper<K, S> {
    fn allocate_inner_id(&mut self, outer_id: i32) -> i32 {
        if self.used_inner_ids.insert(outer_id) {
            return outer_id;
        }
        let mut candidate = 0i32;
        loop {
            if self.used_inner_ids.insert(candidate) {
                return candidate;
            }
            candidate = candidate.wrapping_add(1);
        }
    }

    pub(crate) fn has_active(&self) -> bool {
        !self.used_inner_ids.is_empty() || self.frame_dirty
    }

    pub(crate) fn on_down(&mut self, proxy: K, outer_id: i32, surface: S) -> (bool, i32) {
        let collision = self
            .by_proxy
            .get(&proxy)
            .is_some_and(|slots| slots.contains_key(&outer_id));
        if collision {
            self.cancel_all();
        }
        let inner_id = self.allocate_inner_id(outer_id);
        self.by_proxy
            .entry(proxy)
            .or_default()
            .insert(outer_id, (inner_id, surface));
        self.frame_dirty = true;
        (collision, inner_id)
    }

    pub(crate) fn get(&self, proxy: &K, outer_id: i32) -> Option<(i32, S)> {
        self.by_proxy.get(proxy)?.get(&outer_id).cloned()
    }

    pub(crate) fn mark_dirty(&mut self) {
        self.frame_dirty = true;
    }

    pub(crate) fn on_up(&mut self, proxy: &K, outer_id: i32) -> Option<i32> {
        let (inner_id, _) = self.by_proxy.get_mut(proxy)?.remove(&outer_id)?;
        let _ = self.used_inner_ids.remove(&inner_id);
        self.frame_dirty = true;
        Some(inner_id)
    }

    pub(crate) fn take_frame_dirty(&mut self) -> bool {
        std::mem::replace(&mut self.frame_dirty, false)
    }

    pub(crate) fn remove_proxy(&mut self, proxy: &K) -> bool {
        let Some(removed) = self.by_proxy.remove(proxy) else {
            return false;
        };
        if removed.is_empty() {
            return false;
        }
        self.cancel_all()
    }

    pub(crate) fn cancel_all(&mut self) -> bool {
        let had = self.has_active();
        self.by_proxy.clear();
        self.used_inner_ids.clear();
        self.frame_dirty = false;
        had
    }
}

// ---------------------------------------------------------------------------
// WprsState integration
// ---------------------------------------------------------------------------

impl WprsState {
    fn select_outer_pointer(&self, preferred: Option<&ClientObjectId>) -> Option<ClientWlPointer> {
        let cs = self.client_state()?;
        if let Some(id) = preferred
            && let Some(ptr) = cs
                .seat_objects
                .iter()
                .filter_map(|s| {
                    s.pointer
                        .as_ref()
                        .map(smithay_client_toolkit::seat::pointer::ThemedPointer::pointer)
                })
                .find(|p| &p.id() == id && p.is_alive())
        {
            return Some(ptr.clone());
        }
        cs.seat_objects
            .iter()
            .filter_map(|s| {
                s.pointer
                    .as_ref()
                    .map(smithay_client_toolkit::seat::pointer::ThemedPointer::pointer)
            })
            .find(|p| p.is_alive())
            .cloned()
    }

    pub(crate) fn materialize_pointer_constraint_for_surface(
        &mut self,
        surface_id: &CompositorObjectId,
    ) {
        let Some(&handle) = self.pointer_constraints_bridge.by_surface.get(surface_id) else {
            return;
        };
        let needs_materialize = self
            .pointer_constraints_bridge
            .by_handle
            .get(&handle)
            .is_some_and(|e| e.outer.is_none() && !e.oneshot_spent && e.inner.is_alive());
        if !needs_materialize {
            return;
        }
        let Some(outer_pointer) = self.select_outer_pointer(None) else {
            return;
        };
        let Some(outer_surface) = self
            .surfaces
            .get(surface_id)
            .filter(|s| s.has_client_surface())
            .map(|s| s.wl_surface().clone())
            .filter(Proxy::is_alive)
        else {
            return;
        };
        let Some(outer) = self.outer.as_ref() else {
            return;
        };
        let cs = &outer.client_state;
        let Some(manager) = cs.pointer_constraints_manager.as_ref() else {
            return;
        };
        let Some(entry) = self.pointer_constraints_bridge.by_handle.get_mut(&handle) else {
            return;
        };
        let outer_region = entry
            .region
            .as_ref()
            .and_then(|r| r.create_compositor_region(&cs.compositor_state).ok());
        let data = OuterConstraintProxyData { handle };
        let proxy = match &entry.inner {
            InnerConstraintResource::Locked(_) => {
                let locked = manager.manager.lock_pointer(
                    &outer_surface,
                    &outer_pointer,
                    outer_region
                        .as_ref()
                        .map(smithay_client_toolkit::compositor::Region::wl_region),
                    entry.lifetime.to_client(),
                    &cs.qh,
                    data,
                );
                if let Some((x, y)) = entry.cursor_hint {
                    locked.set_cursor_position_hint(x, y);
                }
                OuterConstraintProxy::Locked(locked)
            },
            InnerConstraintResource::Confined(_) => {
                let confined = manager.manager.confine_pointer(
                    &outer_surface,
                    &outer_pointer,
                    outer_region
                        .as_ref()
                        .map(smithay_client_toolkit::compositor::Region::wl_region),
                    entry.lifetime.to_client(),
                    &cs.qh,
                    data,
                );
                OuterConstraintProxy::Confined(confined)
            },
        };
        entry.outer = Some(proxy);
        entry.outer_pointer_id = Some(outer_pointer.id());
        // Best-effort flush; outer socket errors are handled on the event source.
        let _ = cs.conn.flush();
    }

    pub(crate) fn materialize_all_outer_pointer_constraints(&mut self) {
        if self
            .client_state()
            .is_none_or(|cs| cs.pointer_constraints_manager.is_none())
        {
            return;
        }
        for surface_id in self.pointer_constraints_bridge.surface_ids() {
            self.materialize_pointer_constraint_for_surface(&surface_id);
        }
    }

    pub(crate) fn drop_outer_pointer_constraints_for_surface(
        &mut self,
        surface_id: &CompositorObjectId,
    ) {
        self.pointer_constraints_bridge
            .clear_outer_for_surface(surface_id);
    }

    pub(crate) fn on_compositor_surface_destroyed_pointer_constraints(
        &mut self,
        surface_id: &CompositorObjectId,
    ) {
        self.pointer_constraints_bridge
            .on_compositor_surface_destroyed(surface_id);
    }

    pub(crate) fn on_compositor_surface_committed_pointer_constraints(
        &mut self,
        surface_id: &CompositorObjectId,
    ) {
        self.pointer_constraints_bridge
            .mark_surface_committed(surface_id);
    }

    pub(crate) fn clear_all_outer_pointer_constraints(&mut self) {
        self.pointer_constraints_bridge.clear_all_outer();
    }

    pub(crate) fn on_outer_pointer_added(&mut self, pointer: &ClientWlPointer) {
        let pointer_id = pointer.id();
        if let Some(cs) = self.client_state_mut() {
            if let Some(manager) = cs.relative_pointer_manager.as_ref() {
                let rel = manager.get_relative_pointer(pointer, &cs.qh);
                cs.relative_pointer_proxies.insert(pointer_id.clone(), rel);
            }
            if let Some(manager) = cs.cursor_shape_manager.as_ref() {
                let dev = manager.get_pointer(pointer, &cs.qh);
                cs.cursor_shape_devices.insert(pointer_id, dev);
            }
        }
        self.materialize_all_outer_pointer_constraints();
    }

    pub(crate) fn on_outer_pointer_removed(&mut self, pointer_id: &ClientObjectId) {
        self.pointer_constraints_bridge
            .clear_outer_for_pointer(pointer_id);
        if let Some(cs) = self.client_state_mut() {
            let _ = cs.relative_pointer_proxies.remove(pointer_id);
            let _ = cs.cursor_shape_devices.remove(pointer_id);
            if cs.entered_outer_pointer.as_ref().map(|(id, _)| id) == Some(pointer_id) {
                cs.entered_outer_pointer = None;
            }
        }
        self.materialize_all_outer_pointer_constraints();
    }

    pub(crate) fn sync_dynamic_input_inner_globals(&mut self) {
        let (has_constraints, has_relative, has_warp) =
            self.client_state().map_or((false, false, false), |cs| {
                (
                    cs.pointer_constraints_manager.is_some(),
                    cs.relative_pointer_manager.is_some(),
                    cs.pointer_warp_manager.is_some(),
                )
            });
        let dh = self.compositor_state.dh.clone();
        let retired = [
            self.compositor_state
                .pointer_constraints_global
                .sync::<SrvPointerConstraints, _>(
                    &dh,
                    has_constraints.then_some(1),
                    PointerConstraintsGlobalData,
                ),
            self.compositor_state
                .relative_pointer_global
                .sync::<SrvRelativePointerManager, _>(
                    &dh,
                    has_relative.then_some(1),
                    RelativePointerGlobalData,
                ),
            self.compositor_state
                .pointer_warp_global
                .sync::<SrvPointerWarp, _>(&dh, has_warp.then_some(1), PointerWarpGlobalData),
        ];
        for id in retired.into_iter().flatten() {
            self.retire_inner_global(id);
        }
    }

    pub(crate) fn on_outer_pointer_constraints_added(&mut self, qh: &QueueHandle<Self>, name: u32) {
        let Some(cs) = self.client_state_mut() else {
            return;
        };
        if cs.pointer_constraints_manager.is_some() {
            return;
        }
        let Some(manager) =
            OuterPointerConstraintsManager::bind_runtime(&cs.registry_state, qh, name)
        else {
            return;
        };
        cs.pointer_constraints_manager = Some(manager);
        self.sync_dynamic_input_inner_globals();
        self.materialize_all_outer_pointer_constraints();
    }

    pub(crate) fn on_outer_pointer_constraints_removed(&mut self, name: u32) {
        let matches = self
            .client_state()
            .and_then(|cs| cs.pointer_constraints_manager.as_ref())
            .is_some_and(|mgr| mgr.global_name() == name);
        if !matches {
            return;
        }
        self.clear_all_outer_pointer_constraints();
        if let Some(cs) = self.client_state_mut() {
            cs.pointer_constraints_manager = None;
        }
        self.sync_dynamic_input_inner_globals();
    }

    pub(crate) fn on_outer_relative_pointer_added(&mut self, qh: &QueueHandle<Self>, name: u32) {
        let Some(cs) = self.client_state_mut() else {
            return;
        };
        if cs.relative_pointer_manager.is_some() {
            return;
        }
        let Some(manager) = OuterRelativePointerManager::bind_runtime(&cs.registry_state, qh, name)
        else {
            return;
        };
        for seat_obj in &cs.seat_objects {
            if let Some(themed) = seat_obj.pointer.as_ref() {
                let ptr = themed.pointer();
                if ptr.is_alive() {
                    let rel = manager.get_relative_pointer(ptr, qh);
                    cs.relative_pointer_proxies.insert(ptr.id(), rel);
                }
            }
        }
        cs.relative_pointer_manager = Some(manager);
        self.sync_dynamic_input_inner_globals();
    }

    pub(crate) fn on_outer_relative_pointer_removed(&mut self, name: u32) {
        let matches = self
            .client_state()
            .and_then(|cs| cs.relative_pointer_manager.as_ref())
            .is_some_and(|mgr| mgr.global_name() == name);
        if !matches {
            return;
        }
        if let Some(cs) = self.client_state_mut() {
            cs.relative_pointer_proxies.clear();
            cs.relative_pointer_manager = None;
        }
        self.sync_dynamic_input_inner_globals();
    }

    pub(crate) fn on_outer_pointer_warp_added(&mut self, qh: &QueueHandle<Self>, name: u32) {
        let Some(cs) = self.client_state_mut() else {
            return;
        };
        if cs.pointer_warp_manager.is_some() {
            return;
        }
        let Some(manager) = OuterPointerWarpManager::bind_runtime(&cs.registry_state, qh, name)
        else {
            return;
        };
        cs.pointer_warp_manager = Some(manager);
        self.sync_dynamic_input_inner_globals();
    }

    pub(crate) fn on_outer_pointer_warp_removed(&mut self, name: u32) {
        let matches = self
            .client_state()
            .and_then(|cs| cs.pointer_warp_manager.as_ref())
            .is_some_and(|mgr| mgr.global_name() == name);
        if !matches {
            return;
        }
        if let Some(cs) = self.client_state_mut() {
            cs.pointer_warp_manager = None;
        }
        self.sync_dynamic_input_inner_globals();
    }

    fn destroy_inner_constraint(&mut self, handle: ConstraintHandle) {
        let Some(entry) = self.pointer_constraints_bridge.destroy_handle(handle) else {
            return;
        };
        // If a locked pointer had a cursor position hint whose commit was
        // deferred behind an in-flight frame callback, flush a bufferless commit
        // on the outer surface before destroying the locked pointer so the host
        // latches the hint instead of discarding it.
        if entry.pending_hint_commit
            && entry.outer.is_some()
            && let Some(xws) = self.surfaces.get(&entry.surface_id)
            && xws.ready()
            && xws.pending_frame_commit
        {
            xws.commit();
        }
        drop(entry);
        if let Some(cs) = self.client_state() {
            let _ = cs.conn.flush();
        }
    }

    pub(crate) fn sync_inner_touch_capability(&mut self) {
        let has_touch = self
            .client_state()
            .is_some_and(|cs| cs.seat_objects.iter().any(|s| s.touch.is_some()));
        let seat = &mut self.compositor_state.seat;
        if has_touch && seat.get_touch().is_none() {
            let _ = seat.add_touch();
        } else if !has_touch && seat.get_touch().is_some() {
            seat.remove_touch();
        }
    }

    pub(crate) fn on_outer_touch_removed(&mut self, touch_id: &ClientObjectId) {
        let should_cancel = self
            .client_state_mut()
            .is_some_and(|cs| cs.touch_slots.remove_proxy(touch_id));
        if should_cancel && let Some(touch) = self.compositor_state.seat.get_touch() {
            touch.cancel(self);
        }
    }

    pub(crate) fn cancel_all_outer_touches(&mut self) {
        let should_cancel = self
            .client_state_mut()
            .is_some_and(|cs| cs.touch_slots.cancel_all());
        if should_cancel && let Some(touch) = self.compositor_state.seat.get_touch() {
            touch.cancel(self);
        }
    }

    fn handle_outer_touch_event(&mut self, proxy: &ClientWlTouch, event: wl_touch::Event) {
        let Some(touch) = self.compositor_state.seat.get_touch() else {
            return;
        };
        let proxy_id = proxy.id();
        match event {
            wl_touch::Event::Down {
                serial,
                time,
                surface,
                id,
                x,
                y,
            } => {
                if !x.is_finite() || !y.is_finite() {
                    warn!(
                        x,
                        y, "Ignoring outer wl_touch.down with non-finite coordinates."
                    );
                    return;
                }
                let Some(compositor_surface_id) =
                    self.surface_bimap.get_by_right(&surface.id()).cloned()
                else {
                    return;
                };
                let Some(x11_surface) = self
                    .surfaces
                    .get(&compositor_surface_id)
                    .and_then(|s| s.x11_surface.clone())
                else {
                    return;
                };
                let (collision, inner_id) = {
                    let cs = self.expect_client_state_mut();
                    cs.last_implicit_grab_serial = serial;
                    if let Some(seat) = cs
                        .seat_objects
                        .iter()
                        .find(|s| s.touch.as_ref().is_some_and(|t| t.id() == proxy_id))
                        .map(|s| s.seat.clone())
                    {
                        cs.last_implicit_grab_seat = Some(seat);
                    }
                    cs.touch_slots
                        .on_down(proxy_id, id, compositor_surface_id.clone())
                };
                if collision {
                    touch.cancel(self);
                }
                let seq = self.next_focus_seq();
                if let Some(xws) = self.surfaces.get_mut(&compositor_surface_id) {
                    xws.last_focused_seq = seq;
                }
                let surface_loc = x11_root_geometry(&x11_surface).loc;
                let global_loc = pointer_global_location(surface_loc, (x, y));
                touch.down(
                    self,
                    Some((XWaylandPointerFocus::X11(x11_surface), surface_loc.to_f64())),
                    &TouchDownEvent {
                        slot: TouchSlot::from(Some(inner_id as u32)),
                        location: global_loc,
                        serial: SERIAL_COUNTER.next_serial(),
                        time: InputTime::from_millis(time),
                    },
                );
            },
            wl_touch::Event::Up {
                serial: _,
                time,
                id,
            } => {
                let Some(inner_id) = self
                    .expect_client_state_mut()
                    .touch_slots
                    .on_up(&proxy_id, id)
                else {
                    return;
                };
                touch.up(
                    self,
                    &TouchUpEvent {
                        slot: TouchSlot::from(Some(inner_id as u32)),
                        serial: SERIAL_COUNTER.next_serial(),
                        time: InputTime::from_millis(time),
                    },
                );
            },
            wl_touch::Event::Motion { time, id, x, y } => {
                if !x.is_finite() || !y.is_finite() {
                    warn!(
                        x,
                        y, "Ignoring outer wl_touch.motion with non-finite coordinates."
                    );
                    return;
                }
                let Some((inner_id, surface_id)) =
                    self.expect_client_state().touch_slots.get(&proxy_id, id)
                else {
                    return;
                };
                let focus = self
                    .surfaces
                    .get(&surface_id)
                    .and_then(|s| s.x11_surface.clone())
                    .map(|x11| {
                        let loc = x11_root_geometry(&x11).loc;
                        (x11, loc)
                    });
                let Some((x11_surface, surface_loc)) = focus else {
                    return;
                };
                self.expect_client_state_mut().touch_slots.mark_dirty();
                let global_loc = pointer_global_location(surface_loc, (x, y));
                touch.motion(
                    self,
                    Some((XWaylandPointerFocus::X11(x11_surface), surface_loc.to_f64())),
                    &TouchMotionEvent {
                        slot: TouchSlot::from(Some(inner_id as u32)),
                        location: global_loc,
                        time: InputTime::from_millis(time),
                    },
                );
            },
            wl_touch::Event::Frame => {
                if self
                    .expect_client_state_mut()
                    .touch_slots
                    .take_frame_dirty()
                {
                    touch.frame(self);
                }
            },
            wl_touch::Event::Cancel => {
                if self.expect_client_state_mut().touch_slots.cancel_all() {
                    touch.cancel(self);
                }
            },
            wl_touch::Event::Shape { id, major, minor } => {
                if !major.is_finite() || !minor.is_finite() {
                    return;
                }
                let Some((inner_id, _)) = self.expect_client_state().touch_slots.get(&proxy_id, id)
                else {
                    return;
                };
                self.expect_client_state_mut().touch_slots.mark_dirty();
                let scale = self.compositor_state.xwayland_client_scale();
                touch.shape(
                    self,
                    &TouchShapeEvent {
                        slot: TouchSlot::from(Some(inner_id as u32)),
                        major: logical_coord_to_client(major, scale),
                        minor: logical_coord_to_client(minor, scale),
                    },
                );
            },
            wl_touch::Event::Orientation { id, orientation } => {
                if !orientation.is_finite() {
                    return;
                }
                let Some((inner_id, _)) = self.expect_client_state().touch_slots.get(&proxy_id, id)
                else {
                    return;
                };
                self.expect_client_state_mut().touch_slots.mark_dirty();
                touch.orientation(
                    self,
                    &TouchOrientationEvent {
                        slot: TouchSlot::from(Some(inner_id as u32)),
                        orientation,
                    },
                );
            },
            _ => {},
        }
    }
}

// ---------------------------------------------------------------------------
// Dispatch implementations
// ---------------------------------------------------------------------------

impl GlobalDispatch<SrvPointerConstraints, PointerConstraintsGlobalData> for WprsState {
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &Client,
        resource: New<SrvPointerConstraints>,
        _global_data: &PointerConstraintsGlobalData,
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, PointerConstraintsGlobalData);
    }

    fn can_view(client: Client, _global_data: &PointerConstraintsGlobalData) -> bool {
        can_view_xwayland_client(&client)
    }
}

impl Dispatch<SrvPointerConstraints, PointerConstraintsGlobalData> for WprsState {
    fn request(
        state: &mut Self,
        _client: &Client,
        manager: &SrvPointerConstraints,
        request: srv_constraints::Request,
        _data: &PointerConstraintsGlobalData,
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            srv_constraints::Request::LockPointer {
                id,
                surface,
                pointer,
                region,
                lifetime,
            } => {
                let Some(lifetime) = ConstraintLifetime::from_server(lifetime) else {
                    warn!("Ignoring lock_pointer with unknown lifetime enum.");
                    data_init.init(id, InnerConstraintResourceData::inert());
                    return;
                };
                let valid_pointer = pointer.is_alive()
                    && PointerHandle::<Self>::from_resource(&pointer).is_some_and(|h| {
                        state.compositor_state.seat.get_pointer().as_ref() == Some(&h)
                    });
                if !surface.is_alive() || !valid_pointer {
                    data_init.init(id, InnerConstraintResourceData::inert());
                    return;
                }
                let surface_id = surface.id();
                if state
                    .pointer_constraints_bridge
                    .is_surface_constrained(&surface_id)
                {
                    manager.post_error(
                        srv_constraints::Error::AlreadyConstrained,
                        "Pointer constraint already active on this surface.",
                    );
                    data_init.init(id, InnerConstraintResourceData::inert());
                    return;
                }
                let handle = state.pointer_constraints_bridge.allocate_handle();
                let resource = data_init.init(id, InnerConstraintResourceData::live(handle));
                state.pointer_constraints_bridge.by_handle.insert(
                    handle,
                    TrackedConstraint {
                        surface_id: surface_id.clone(),
                        inner: InnerConstraintResource::Locked(resource),
                        lifetime,
                        region: read_server_region(region.as_ref()),
                        cursor_hint: None,
                        pending_hint_commit: false,
                        active_on_outer: false,
                        oneshot_spent: false,
                        outer_pointer_id: None,
                        outer: None,
                    },
                );
                state
                    .pointer_constraints_bridge
                    .by_surface
                    .insert(surface_id.clone(), handle);
                state.materialize_pointer_constraint_for_surface(&surface_id);
            },
            srv_constraints::Request::ConfinePointer {
                id,
                surface,
                pointer,
                region,
                lifetime,
            } => {
                let Some(lifetime) = ConstraintLifetime::from_server(lifetime) else {
                    warn!("Ignoring confine_pointer with unknown lifetime enum.");
                    data_init.init(id, InnerConstraintResourceData::inert());
                    return;
                };
                let valid_pointer = pointer.is_alive()
                    && PointerHandle::<Self>::from_resource(&pointer).is_some_and(|h| {
                        state.compositor_state.seat.get_pointer().as_ref() == Some(&h)
                    });
                if !surface.is_alive() || !valid_pointer {
                    data_init.init(id, InnerConstraintResourceData::inert());
                    return;
                }
                let surface_id = surface.id();
                if state
                    .pointer_constraints_bridge
                    .is_surface_constrained(&surface_id)
                {
                    manager.post_error(
                        srv_constraints::Error::AlreadyConstrained,
                        "Pointer constraint already active on this surface.",
                    );
                    data_init.init(id, InnerConstraintResourceData::inert());
                    return;
                }
                let handle = state.pointer_constraints_bridge.allocate_handle();
                let resource = data_init.init(id, InnerConstraintResourceData::live(handle));
                state.pointer_constraints_bridge.by_handle.insert(
                    handle,
                    TrackedConstraint {
                        surface_id: surface_id.clone(),
                        inner: InnerConstraintResource::Confined(resource),
                        lifetime,
                        region: read_server_region(region.as_ref()),
                        cursor_hint: None,
                        pending_hint_commit: false,
                        active_on_outer: false,
                        oneshot_spent: false,
                        outer_pointer_id: None,
                        outer: None,
                    },
                );
                state
                    .pointer_constraints_bridge
                    .by_surface
                    .insert(surface_id.clone(), handle);
                state.materialize_pointer_constraint_for_surface(&surface_id);
            },
            srv_constraints::Request::Destroy => {},
            _ => {},
        }
    }
}

fn update_constraint_region(
    state: &mut WprsState,
    handle: ConstraintHandle,
    region: Option<&SrvWlRegion>,
) {
    let parsed = read_server_region(region);
    let Some(entry) = state.pointer_constraints_bridge.by_handle.get_mut(&handle) else {
        return;
    };
    entry.region = parsed.clone();
    if let Some(outer_proxy) = entry.outer.as_ref()
        && let Some(cs) = state.outer.as_ref().map(|o| &o.client_state)
    {
        let wl_reg = parsed
            .as_ref()
            .and_then(|r| r.create_compositor_region(&cs.compositor_state).ok());
        outer_proxy.set_region(
            wl_reg
                .as_ref()
                .map(smithay_client_toolkit::compositor::Region::wl_region),
        );
    }
}

impl Dispatch<SrvLockedPointer, InnerConstraintResourceData> for WprsState {
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &SrvLockedPointer,
        request: srv_locked::Request,
        data: &InnerConstraintResourceData,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        let Some(handle) = data.handle else {
            return;
        };
        match request {
            srv_locked::Request::Destroy => state.destroy_inner_constraint(handle),
            srv_locked::Request::SetCursorPositionHint {
                surface_x,
                surface_y,
            } => {
                if !surface_x.is_finite() || !surface_y.is_finite() {
                    warn!(
                        surface_x,
                        surface_y, "Ignoring set_cursor_position_hint with non-finite coordinates."
                    );
                    return;
                }
                let scale = state.compositor_state.xwayland_client_scale();
                let lx = client_coord_to_logical(surface_x, scale);
                let ly = client_coord_to_logical(surface_y, scale);
                if let Some(entry) = state.pointer_constraints_bridge.by_handle.get_mut(&handle) {
                    entry.cursor_hint = Some((lx, ly));
                    entry.pending_hint_commit = true;
                    if let Some(outer_proxy) = entry.outer.as_ref() {
                        outer_proxy.set_cursor_position_hint(lx, ly);
                    }
                }
            },
            srv_locked::Request::SetRegion { region } => {
                update_constraint_region(state, handle, region.as_ref());
            },
            _ => {},
        }
    }

    fn destroyed(
        state: &mut Self,
        _client: BackendClientId,
        _resource: &SrvLockedPointer,
        data: &InnerConstraintResourceData,
    ) {
        if let Some(handle) = data.handle {
            state.destroy_inner_constraint(handle);
        }
    }
}

impl Dispatch<SrvConfinedPointer, InnerConstraintResourceData> for WprsState {
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &SrvConfinedPointer,
        request: srv_confined::Request,
        data: &InnerConstraintResourceData,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        let Some(handle) = data.handle else {
            return;
        };
        match request {
            srv_confined::Request::Destroy => state.destroy_inner_constraint(handle),
            srv_confined::Request::SetRegion { region } => {
                update_constraint_region(state, handle, region.as_ref());
            },
            _ => {},
        }
    }

    fn destroyed(
        state: &mut Self,
        _client: BackendClientId,
        _resource: &SrvConfinedPointer,
        data: &InnerConstraintResourceData,
    ) {
        if let Some(handle) = data.handle {
            state.destroy_inner_constraint(handle);
        }
    }
}

impl ClientDispatch<CliPointerConstraints, ()> for WprsState {
    fn event(
        _state: &mut Self,
        _proxy: &CliPointerConstraints,
        _event: <CliPointerConstraints as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl ClientDispatch<CliLockedPointer, OuterConstraintProxyData> for WprsState {
    fn event(
        state: &mut Self,
        proxy: &CliLockedPointer,
        event: cli_locked::Event,
        data: &OuterConstraintProxyData,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        let Some(entry) = state
            .pointer_constraints_bridge
            .by_handle
            .get_mut(&data.handle)
        else {
            return;
        };
        let is_current =
            matches!(&entry.outer, Some(OuterConstraintProxy::Locked(p)) if p == proxy);
        if !is_current {
            return;
        }
        match event {
            cli_locked::Event::Locked => {
                entry.active_on_outer = true;
                entry.inner.send_activated();
            },
            cli_locked::Event::Unlocked => {
                entry.active_on_outer = false;
                if entry.lifetime == ConstraintLifetime::Oneshot {
                    entry.oneshot_spent = true;
                }
                entry.inner.send_deactivated();
            },
            _ => {},
        }
    }
}

impl ClientDispatch<CliConfinedPointer, OuterConstraintProxyData> for WprsState {
    fn event(
        state: &mut Self,
        proxy: &CliConfinedPointer,
        event: cli_confined::Event,
        data: &OuterConstraintProxyData,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        let Some(entry) = state
            .pointer_constraints_bridge
            .by_handle
            .get_mut(&data.handle)
        else {
            return;
        };
        let is_current =
            matches!(&entry.outer, Some(OuterConstraintProxy::Confined(p)) if p == proxy);
        if !is_current {
            return;
        }
        match event {
            cli_confined::Event::Confined => {
                entry.active_on_outer = true;
                entry.inner.send_activated();
            },
            cli_confined::Event::Unconfined => {
                entry.active_on_outer = false;
                if entry.lifetime == ConstraintLifetime::Oneshot {
                    entry.oneshot_spent = true;
                }
                entry.inner.send_deactivated();
            },
            _ => {},
        }
    }
}

impl GlobalDispatch<SrvRelativePointerManager, RelativePointerGlobalData> for WprsState {
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &Client,
        resource: New<SrvRelativePointerManager>,
        _global_data: &RelativePointerGlobalData,
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, RelativePointerGlobalData);
    }

    fn can_view(client: Client, _global_data: &RelativePointerGlobalData) -> bool {
        can_view_xwayland_client(&client)
    }
}

impl Dispatch<SrvRelativePointerManager, RelativePointerGlobalData> for WprsState {
    fn request(
        state: &mut Self,
        _client: &Client,
        _manager: &SrvRelativePointerManager,
        request: srv_rel_mgr::Request,
        _data: &RelativePointerGlobalData,
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            srv_rel_mgr::Request::GetRelativePointer { id, pointer } => {
                let valid = pointer.is_alive()
                    && PointerHandle::<Self>::from_resource(&pointer).is_some_and(|h| {
                        state.compositor_state.seat.get_pointer().as_ref() == Some(&h)
                    });
                if !valid {
                    warn!("Ignoring get_relative_pointer for unknown wl_pointer.");
                    data_init.init(id, InnerRelativePointerData { id: 0 });
                    return;
                }
                let next_id = state.relative_pointer_bridge.next_id + 1;
                let resource = data_init.init(id, InnerRelativePointerData { id: next_id });
                let assigned = state.relative_pointer_bridge.insert(resource);
                assert_eq!(assigned, next_id);
            },
            srv_rel_mgr::Request::Destroy => {},
            _ => {},
        }
    }
}

impl Dispatch<SrvRelativePointer, InnerRelativePointerData> for WprsState {
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &SrvRelativePointer,
        request: srv_rel_ptr::Request,
        data: &InnerRelativePointerData,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        if matches!(request, srv_rel_ptr::Request::Destroy) && data.id != 0 {
            state.relative_pointer_bridge.remove(data.id);
        }
    }

    fn destroyed(
        state: &mut Self,
        _client: BackendClientId,
        _resource: &SrvRelativePointer,
        data: &InnerRelativePointerData,
    ) {
        if data.id != 0 {
            state.relative_pointer_bridge.remove(data.id);
        }
    }
}

impl ClientDispatch<CliRelativePointerManager, ()> for WprsState {
    fn event(
        _state: &mut Self,
        _proxy: &CliRelativePointerManager,
        _event: <CliRelativePointerManager as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl ClientDispatch<CliRelativePointer, OuterRelativePointerData> for WprsState {
    fn event(
        state: &mut Self,
        _proxy: &CliRelativePointer,
        event: cli_rel_ptr::Event,
        data: &OuterRelativePointerData,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        let cli_rel_ptr::Event::RelativeMotion {
            utime_hi,
            utime_lo,
            dx,
            dy,
            dx_unaccel,
            dy_unaccel,
        } = event
        else {
            return;
        };
        if !dx.is_finite() || !dy.is_finite() || !dx_unaccel.is_finite() || !dy_unaccel.is_finite()
        {
            return;
        }
        let on_xwayland_surface = state
            .client_state()
            .and_then(|cs| cs.entered_outer_pointer.as_ref())
            .is_some_and(|(id, is_xwayland)| id == &data.pointer_id && *is_xwayland)
            || state.pointer_constraints_bridge.has_active_constraint();
        if !on_xwayland_surface {
            return;
        }
        let scale = state.compositor_state.xwayland_client_scale();
        let (sx, sy, ux, uy) = scale_relative_motion_delta(dx, dy, dx_unaccel, dy_unaccel, scale);
        for inner in state.relative_pointer_bridge.inner_pointers.values() {
            if inner.is_alive() {
                inner.relative_motion(utime_hi, utime_lo, sx, sy, ux, uy);
            }
        }
    }
}

impl GlobalDispatch<SrvPointerWarp, PointerWarpGlobalData> for WprsState {
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &Client,
        resource: New<SrvPointerWarp>,
        _global_data: &PointerWarpGlobalData,
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, PointerWarpGlobalData);
    }

    fn can_view(client: Client, _global_data: &PointerWarpGlobalData) -> bool {
        can_view_xwayland_client(&client)
    }
}

impl Dispatch<SrvPointerWarp, PointerWarpGlobalData> for WprsState {
    fn request(
        state: &mut Self,
        _client: &Client,
        _manager: &SrvPointerWarp,
        request: srv_warp::Request,
        _data: &PointerWarpGlobalData,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        let srv_warp::Request::WarpPointer {
            surface,
            pointer,
            x,
            y,
            serial,
        } = request
        else {
            return;
        };
        if !surface.is_alive() || !pointer.is_alive() || !x.is_finite() || !y.is_finite() {
            return;
        }
        let valid_pointer = PointerHandle::<Self>::from_resource(&pointer)
            .is_some_and(|h| state.compositor_state.seat.get_pointer().as_ref() == Some(&h));
        if !valid_pointer {
            warn!("Ignoring wp_pointer_warp_v1.warp_pointer for unknown wl_pointer.");
            return;
        }
        let Some((outer_serial, preferred_pointer_id)) = state
            .client_state()
            .and_then(|cs| cs.pointer_enter_serials.lookup(serial))
        else {
            debug!(
                serial,
                "Ignoring wp_pointer_warp_v1.warp_pointer with unknown enter serial."
            );
            return;
        };
        let Some(outer_pointer) = state.select_outer_pointer(Some(&preferred_pointer_id)) else {
            return;
        };
        let Some(outer_surface) = state
            .surfaces
            .get(&surface.id())
            .filter(|s| s.has_client_surface())
            .map(|s| s.wl_surface().clone())
            .filter(Proxy::is_alive)
        else {
            return;
        };
        let scale = state.compositor_state.xwayland_client_scale();
        let lx = client_coord_to_logical(x, scale);
        let ly = client_coord_to_logical(y, scale);
        if let Some(cs) = state.client_state()
            && let Some(manager) = cs.pointer_warp_manager.as_ref()
        {
            manager.warp_pointer(&outer_surface, &outer_pointer, lx, ly, outer_serial);
            let _ = cs.conn.flush();
        }
    }
}

impl ClientDispatch<CliPointerWarp, ()> for WprsState {
    fn event(
        _state: &mut Self,
        _proxy: &CliPointerWarp,
        _event: <CliPointerWarp as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl ClientDispatch<ClientWlTouch, OuterTouchData> for WprsState {
    fn event(
        state: &mut Self,
        proxy: &ClientWlTouch,
        event: wl_touch::Event,
        _data: &OuterTouchData,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        state.handle_outer_touch_event(proxy, event);
    }
}

#[cfg(test)]
#[path = "input_proxies_tests.rs"]
mod tests;

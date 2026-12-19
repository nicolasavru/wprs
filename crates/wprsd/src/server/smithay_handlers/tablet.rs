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

//! Server-side `zwp_tablet_v2` (v1 & v2) global, pure-Rust device/focus
//! registry, `SerialMap`-integrated event dispatch, and request handlers for
//! `wprsd`.

use std::collections::HashMap;

use smithay::input::Seat;
use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_manager_v2;
use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_manager_v2::ZwpTabletManagerV2;
use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_pad_dial_v2;
use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_pad_dial_v2::ZwpTabletPadDialV2;
use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_pad_group_v2;
use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_pad_group_v2::ZwpTabletPadGroupV2;
use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_pad_ring_v2;
use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_pad_ring_v2::ZwpTabletPadRingV2;
use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_pad_strip_v2;
use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_pad_strip_v2::ZwpTabletPadStripV2;
use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_pad_v2;
use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_pad_v2::ZwpTabletPadV2;
use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_seat_v2;
use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_seat_v2::ZwpTabletSeatV2;
use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_tool_v2;
use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_tool_v2::ZwpTabletToolV2;
use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_v2;
use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_v2::ZwpTabletV2;
use smithay::reexports::wayland_server::Client;
use smithay::reexports::wayland_server::DataInit;
use smithay::reexports::wayland_server::Dispatch;
use smithay::reexports::wayland_server::DisplayHandle;
use smithay::reexports::wayland_server::GlobalDispatch;
use smithay::reexports::wayland_server::New;
use smithay::reexports::wayland_server::Resource;
use smithay::reexports::wayland_server::backend::ClientId as BackendClientId;
use smithay::reexports::wayland_server::backend::GlobalId;
use smithay::reexports::wayland_server::backend::ObjectId;
use smithay::reexports::wayland_server::protocol::wl_seat::WlSeat;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
use smithay::utils::SERIAL_COUNTER;
use smithay::utils::Serial;
use smithay::wayland::compositor;
use wprs_protocol::prelude::*;
use wprs_protocol::serialization::ClientId;
use wprs_protocol::serialization::Request;
use wprs_protocol::serialization::SendType;
use wprs_protocol::serialization::geometry::Point;
use wprs_protocol::serialization::tablet::TabletButtonState;
use wprs_protocol::serialization::tablet::TabletCursorSurface;
use wprs_protocol::serialization::tablet::TabletDescriptor;
use wprs_protocol::serialization::tablet::TabletEvent;
use wprs_protocol::serialization::tablet::TabletFeedbackTarget;
use wprs_protocol::serialization::tablet::TabletId;
use wprs_protocol::serialization::tablet::TabletPadDescriptor;
use wprs_protocol::serialization::tablet::TabletPadId;
use wprs_protocol::serialization::tablet::TabletPadSource;
use wprs_protocol::serialization::tablet::TabletRequest;
use wprs_protocol::serialization::tablet::TabletToolDescriptor;
use wprs_protocol::serialization::tablet::TabletToolId;
use wprs_protocol::serialization::tablet::is_valid_wayland_string;
use wprs_protocol::serialization::wayland::ClientSurface;
use wprs_protocol::serialization::wayland::CursorShape;
use wprs_protocol::serialization::wayland::Role;
use wprs_protocol::serialization::wayland::WlSurfaceId;

use crate::proto_conv::ClientIdExt;
use crate::proto_conv::ClientSurfaceExt;
use crate::proto_conv::IntoSmithay;
use crate::serial_map::SerialKind;
use crate::server::LockedSurfaceState;
use crate::server::WprsServerState;

/// Surface role assigned by `zwp_tablet_tool_v2.set_cursor`.
pub(crate) const TABLET_TOOL_CURSOR_ROLE: &str = "zwp_tablet_tool_v2_cursor";

/// Maximum `zwp_tablet_manager_v2` protocol version advertised by `wprsd`.
pub(crate) const MAX_TABLET_MANAGER_VERSION: u32 = 2;

/// Returns whether a `zwp_tablet_v2` resource at `version` supports the v2
/// `bustype` event.
#[inline]
pub(crate) const fn supports_tablet_bustype(version: u32) -> bool {
    version >= zwp_tablet_v2::EVT_BUSTYPE_SINCE
}

/// Returns whether a `zwp_tablet_pad_group_v2` resource at `version` supports
/// the v2 `dial` event.
#[inline]
pub(crate) const fn supports_pad_group_dial(version: u32) -> bool {
    version >= zwp_tablet_pad_group_v2::EVT_DIAL_SINCE
}

/// Encodes `values` into Wayland's native-endian `u32` `wl_array` byte payload.
pub(crate) fn encode_u32_array(values: &[u32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(values.len().saturating_mul(4));
    for &value in values {
        bytes.extend_from_slice(&value.to_ne_bytes());
    }
    bytes
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub(crate) struct TabletSeatHandle(u64);

#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub(crate) struct TabletResourceHandle(u64);

#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub(crate) struct ToolResourceHandle(u64);

#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub(crate) struct PadResourceHandle(u64);

#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub(crate) struct GroupResourceHandle(u64);

#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub(crate) struct RingResourceHandle(u64);

#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub(crate) struct StripResourceHandle(u64);

#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub(crate) struct DialResourceHandle(u64);

/// Abstraction over Wayland client/resource types so [`ServerTabletRegistry`]
/// stays pure Rust and Miri-testable without FFI.
pub(crate) trait TabletResources: Clone {
    type Client: PartialEq + Clone;
    type Surface: PartialEq + Clone;
    type Seat: PartialEq + Clone;
    type Tablet: PartialEq + Clone;
    type Tool: PartialEq + Clone;
    type Pad: PartialEq + Clone;
    type Group: PartialEq + Clone;
    type Ring: PartialEq + Clone;
    type Strip: PartialEq + Clone;
    type Dial: PartialEq + Clone;
}

/// Protocol emitter invoked by [`ServerTabletRegistry`] to create Wayland
/// resources and transmit `zwp_tablet_v2` events.
pub(crate) trait TabletEmitter<R: TabletResources> {
    fn create_tablet(
        &mut self,
        client: &R::Client,
        id: TabletId,
        handle: TabletResourceHandle,
        version: u32,
    ) -> Option<R::Tablet>;
    fn emit_tablet_descriptor(
        &mut self,
        seat: &R::Seat,
        tablet: &R::Tablet,
        version: u32,
        desc: &TabletDescriptor,
    );
    fn emit_tablet_removed(&mut self, tablet: &R::Tablet);

    fn create_tool(
        &mut self,
        client: &R::Client,
        id: TabletToolId,
        handle: ToolResourceHandle,
        version: u32,
    ) -> Option<R::Tool>;
    fn emit_tool_descriptor(&mut self, seat: &R::Seat, tool: &R::Tool, desc: &TabletToolDescriptor);
    fn emit_tool_removed(&mut self, tool: &R::Tool);
    fn emit_tool_proximity_in(
        &mut self,
        tool: &R::Tool,
        serial: u32,
        tablet: &R::Tablet,
        surface: &R::Surface,
    );
    fn emit_tool_proximity_out(&mut self, tool: &R::Tool);
    fn emit_tool_down(&mut self, tool: &R::Tool, serial: u32);
    fn emit_tool_up(&mut self, tool: &R::Tool);
    fn emit_tool_motion(&mut self, tool: &R::Tool, x: f64, y: f64);
    fn emit_tool_pressure(&mut self, tool: &R::Tool, pressure: u32);
    fn emit_tool_distance(&mut self, tool: &R::Tool, distance: u32);
    fn emit_tool_tilt(&mut self, tool: &R::Tool, tilt_x: f64, tilt_y: f64);
    fn emit_tool_rotation(&mut self, tool: &R::Tool, degrees: f64);
    fn emit_tool_slider(&mut self, tool: &R::Tool, position: i32);
    fn emit_tool_wheel(&mut self, tool: &R::Tool, degrees: f64, clicks: i32);
    fn emit_tool_button(
        &mut self,
        tool: &R::Tool,
        serial: u32,
        button: u32,
        state: TabletButtonState,
    );
    fn emit_tool_frame(&mut self, tool: &R::Tool, time: u32);

    fn create_pad(
        &mut self,
        client: &R::Client,
        id: TabletPadId,
        handle: PadResourceHandle,
        version: u32,
    ) -> Option<R::Pad>;
    fn create_pad_group(
        &mut self,
        client: &R::Client,
        pad_id: TabletPadId,
        pad_handle: PadResourceHandle,
        group_idx: u32,
        handle: GroupResourceHandle,
        version: u32,
    ) -> Option<R::Group>;
    fn create_pad_ring(
        &mut self,
        client: &R::Client,
        pad_id: TabletPadId,
        pad_handle: PadResourceHandle,
        group_idx: u32,
        ring_idx: u32,
        handle: RingResourceHandle,
        version: u32,
    ) -> Option<R::Ring>;
    fn create_pad_strip(
        &mut self,
        client: &R::Client,
        pad_id: TabletPadId,
        pad_handle: PadResourceHandle,
        group_idx: u32,
        strip_idx: u32,
        handle: StripResourceHandle,
        version: u32,
    ) -> Option<R::Strip>;
    fn create_pad_dial(
        &mut self,
        client: &R::Client,
        pad_id: TabletPadId,
        pad_handle: PadResourceHandle,
        group_idx: u32,
        dial_idx: u32,
        handle: DialResourceHandle,
        version: u32,
    ) -> Option<R::Dial>;
    fn emit_pad_added(&mut self, seat: &R::Seat, pad: &R::Pad);
    fn emit_pad_group_added(&mut self, pad: &R::Pad, group: &R::Group);
    fn emit_pad_group_buttons(&mut self, group: &R::Group, buttons: &[u32]);
    fn emit_pad_group_ring(&mut self, group: &R::Group, ring: &R::Ring);
    fn emit_pad_group_strip(&mut self, group: &R::Group, strip: &R::Strip);
    fn emit_pad_group_dial(&mut self, group: &R::Group, dial: &R::Dial);
    fn emit_pad_group_modes(&mut self, group: &R::Group, modes: u32);
    fn emit_pad_group_done(&mut self, group: &R::Group);
    fn emit_pad_path(&mut self, pad: &R::Pad, path: &str);
    fn emit_pad_buttons(&mut self, pad: &R::Pad, buttons: u32);
    fn emit_pad_done(&mut self, pad: &R::Pad);
    fn emit_pad_removed(&mut self, pad: &R::Pad);
    fn emit_pad_enter(
        &mut self,
        pad: &R::Pad,
        serial: u32,
        tablet: &R::Tablet,
        surface: &R::Surface,
    );
    fn emit_pad_leave(&mut self, pad: &R::Pad, serial: u32, surface: &R::Surface);
    fn emit_pad_button(&mut self, pad: &R::Pad, time: u32, button: u32, state: TabletButtonState);
    fn emit_pad_group_mode_switch(&mut self, group: &R::Group, time: u32, serial: u32, mode: u32);
    fn emit_pad_ring_source(&mut self, ring: &R::Ring, source: TabletPadSource);
    fn emit_pad_ring_angle(&mut self, ring: &R::Ring, degrees: f64);
    fn emit_pad_ring_stop(&mut self, ring: &R::Ring);
    fn emit_pad_ring_frame(&mut self, ring: &R::Ring, time: u32);
    fn emit_pad_strip_source(&mut self, strip: &R::Strip, source: TabletPadSource);
    fn emit_pad_strip_position(&mut self, strip: &R::Strip, position: u32);
    fn emit_pad_strip_stop(&mut self, strip: &R::Strip);
    fn emit_pad_strip_frame(&mut self, strip: &R::Strip, time: u32);
    fn emit_pad_dial_delta(&mut self, dial: &R::Dial, value120: i32);
    fn emit_pad_dial_frame(&mut self, dial: &R::Dial, time: u32);

    fn next_synthetic_serial(&mut self) -> u32;
}

#[derive(Clone)]
struct TrackedSeat<R: TabletResources> {
    client: R::Client,
    seat: R::Seat,
    version: u32,
}

#[derive(Clone)]
struct TabletInstance<R: TabletResources> {
    handle: TabletResourceHandle,
    seat_handle: TabletSeatHandle,
    client: R::Client,
    resource: R::Tablet,
}

#[derive(Clone)]
struct TrackedServerTablet<R: TabletResources> {
    descriptor: TabletDescriptor,
    instances: Vec<TabletInstance<R>>,
}

#[derive(Clone)]
struct ToolInstance<R: TabletResources> {
    handle: ToolResourceHandle,
    seat_handle: TabletSeatHandle,
    client: R::Client,
    resource: R::Tool,
    in_proximity: bool,
    frame_dirty: bool,
}

#[derive(Clone)]
struct ServerToolFocus<R: TabletResources> {
    tablet: TabletId,
    client: R::Client,
    surface_id: WlSurfaceId,
    surface: R::Surface,
    proximity_in_serial: u32,
    down_serial: Option<u32>,
    last_location: Option<(f64, f64)>,
    /// Pressed tool buttons in press order: `(button, press_server_serial)`.
    pressed_buttons: Vec<(u32, u32)>,
    last_time: u32,
}

#[derive(Clone)]
struct TrackedServerTool<R: TabletResources> {
    descriptor: TabletToolDescriptor,
    instances: Vec<ToolInstance<R>>,
    focus: Option<ServerToolFocus<R>>,
}

#[derive(Debug, Copy, Clone, Default)]
struct PadAxisState {
    active: bool,
    frame_dirty: bool,
    last_time: u32,
}

#[derive(Clone)]
struct PadGroupInstance<R: TabletResources> {
    handle: GroupResourceHandle,
    resource: Option<R::Group>,
    rings: Vec<Option<(RingResourceHandle, R::Ring)>>,
    strips: Vec<Option<(StripResourceHandle, R::Strip)>>,
    dials: Vec<Option<(DialResourceHandle, R::Dial)>>,
}

#[derive(Clone)]
struct PadInstance<R: TabletResources> {
    handle: PadResourceHandle,
    seat_handle: TabletSeatHandle,
    client: R::Client,
    resource: Option<R::Pad>,
    groups: Vec<PadGroupInstance<R>>,
    entered: bool,
}

impl<R: TabletResources> PadInstance<R> {
    fn is_empty(&self) -> bool {
        self.resource.is_none()
            && self.groups.iter().all(|g| {
                g.resource.is_none()
                    && g.rings.iter().all(Option::is_none)
                    && g.strips.iter().all(Option::is_none)
                    && g.dials.iter().all(Option::is_none)
            })
    }
}

#[derive(Clone)]
struct ServerPadFocus<R: TabletResources> {
    tablet: TabletId,
    client: R::Client,
    surface_id: WlSurfaceId,
    surface: R::Surface,
    enter_serial: u32,
    pressed_buttons: Vec<u32>,
    ring_states: HashMap<(u32, u32), PadAxisState>,
    strip_states: HashMap<(u32, u32), PadAxisState>,
    dial_dirty: HashMap<(u32, u32), u32>,
}

#[derive(Clone)]
struct TrackedServerPad<R: TabletResources> {
    descriptor: TabletPadDescriptor,
    /// Latest `(mode, server_serial)` per group index while focused.
    group_modes: Vec<Option<(u32, u32)>>,
    instances: Vec<PadInstance<R>>,
    focus: Option<ServerPadFocus<R>>,
}

/// Pure-Rust `zwp_tablet_v2` seat/device/focus registry for `wprsd`.
///
/// Tracks bound `zwp_tablet_seat_v2` seats, connected host tablets/tools/pads
/// with full descriptors (for immediate late-bind replay), per-client
/// proximity/enter isolation, `set_cursor`/`set_feedback` focus & serial
/// validation, and clean teardown on surface destruction, `SessionLocked`,
/// device removal, and `wprsc` disconnect.
pub(crate) struct ServerTabletRegistry<R: TabletResources> {
    next_handle: u64,
    seats: HashMap<TabletSeatHandle, TrackedSeat<R>>,
    tablets: HashMap<TabletId, TrackedServerTablet<R>>,
    tools: HashMap<TabletToolId, TrackedServerTool<R>>,
    pads: HashMap<TabletPadId, TrackedServerPad<R>>,
}

impl<R: TabletResources> Default for ServerTabletRegistry<R> {
    fn default() -> Self {
        Self::new()
    }
}

impl<R: TabletResources> ServerTabletRegistry<R> {
    pub(crate) fn new() -> Self {
        Self {
            next_handle: 1,
            seats: HashMap::new(),
            tablets: HashMap::new(),
            tools: HashMap::new(),
            pads: HashMap::new(),
        }
    }

    fn alloc_raw_handle(&mut self) -> u64 {
        let id = self.next_handle;
        self.next_handle = self
            .next_handle
            .checked_add(1)
            .expect("ServerTabletRegistry handle counter overflowed u64");
        id
    }

    pub(crate) fn allocate_seat_handle(&mut self) -> TabletSeatHandle {
        TabletSeatHandle(self.alloc_raw_handle())
    }

    pub(crate) fn seat_count(&self) -> usize {
        self.seats.len()
    }

    pub(crate) fn tablet_count(&self) -> usize {
        self.tablets.len()
    }

    pub(crate) fn tool_count(&self) -> usize {
        self.tools.len()
    }

    pub(crate) fn pad_count(&self) -> usize {
        self.pads.len()
    }

    fn sorted_seat_handles(&self) -> Vec<TabletSeatHandle> {
        let mut handles: Vec<TabletSeatHandle> = self.seats.keys().copied().collect();
        handles.sort_unstable();
        handles
    }

    fn sorted_tablet_ids(&self) -> Vec<TabletId> {
        let mut ids: Vec<TabletId> = self.tablets.keys().copied().collect();
        ids.sort_unstable();
        ids
    }

    fn sorted_tool_ids(&self) -> Vec<TabletToolId> {
        let mut ids: Vec<TabletToolId> = self.tools.keys().copied().collect();
        ids.sort_unstable();
        ids
    }

    fn sorted_pad_ids(&self) -> Vec<TabletPadId> {
        let mut ids: Vec<TabletPadId> = self.pads.keys().copied().collect();
        ids.sort_unstable();
        ids
    }

    fn tablet_resource_for_seat(
        tablets: &HashMap<TabletId, TrackedServerTablet<R>>,
        tablet_id: TabletId,
        seat_handle: TabletSeatHandle,
        client: &R::Client,
    ) -> Option<R::Tablet> {
        tablets.get(&tablet_id).and_then(|tablet| {
            tablet.instances.iter().find_map(|inst| {
                (inst.seat_handle == seat_handle && inst.client == *client)
                    .then(|| inst.resource.clone())
            })
        })
    }

    fn advertise_tablet_to_seat(
        &mut self,
        tablet_id: TabletId,
        seat_handle: TabletSeatHandle,
        emitter: &mut impl TabletEmitter<R>,
    ) {
        let Some(seat_entry) = self.seats.get(&seat_handle).cloned() else {
            return;
        };
        let Some(desc) = self.tablets.get(&tablet_id).map(|t| t.descriptor.clone()) else {
            return;
        };
        let res_handle = TabletResourceHandle(self.alloc_raw_handle());
        let Some(resource) = emitter.create_tablet(
            &seat_entry.client,
            tablet_id,
            res_handle,
            seat_entry.version,
        ) else {
            return;
        };
        emitter.emit_tablet_descriptor(&seat_entry.seat, &resource, seat_entry.version, &desc);
        if let Some(tablet) = self.tablets.get_mut(&tablet_id) {
            tablet.instances.push(TabletInstance {
                handle: res_handle,
                seat_handle,
                client: seat_entry.client,
                resource,
            });
        }
    }

    fn advertise_tool_to_seat(
        &mut self,
        tool_id: TabletToolId,
        seat_handle: TabletSeatHandle,
        emitter: &mut impl TabletEmitter<R>,
    ) {
        let Some(seat_entry) = self.seats.get(&seat_handle).cloned() else {
            return;
        };
        let Some((desc, active_focus)) = self
            .tools
            .get(&tool_id)
            .map(|t| (t.descriptor.clone(), t.focus.clone()))
        else {
            return;
        };
        let res_handle = ToolResourceHandle(self.alloc_raw_handle());
        let Some(resource) =
            emitter.create_tool(&seat_entry.client, tool_id, res_handle, seat_entry.version)
        else {
            return;
        };
        emitter.emit_tool_descriptor(&seat_entry.seat, &resource, &desc);

        // If the tool is already in proximity on a surface belonging to this
        // client, replay proximity/down/motion/buttons/frame so subsequent live
        // events stay protocol-valid for the late-bound seat.
        let mut in_proximity = false;
        if let Some(focus) = active_focus
            && focus.client == seat_entry.client
            && let Some(tablet_res) = Self::tablet_resource_for_seat(
                &self.tablets,
                focus.tablet,
                seat_handle,
                &seat_entry.client,
            )
        {
            emitter.emit_tool_proximity_in(
                &resource,
                focus.proximity_in_serial,
                &tablet_res,
                &focus.surface,
            );
            if let Some((x, y)) = focus.last_location {
                emitter.emit_tool_motion(&resource, x, y);
            }
            if let Some(down_serial) = focus.down_serial {
                emitter.emit_tool_down(&resource, down_serial);
            }
            for &(button, btn_serial) in &focus.pressed_buttons {
                emitter.emit_tool_button(&resource, btn_serial, button, TabletButtonState::Pressed);
            }
            emitter.emit_tool_frame(&resource, focus.last_time);
            in_proximity = true;
        }

        if let Some(tool) = self.tools.get_mut(&tool_id) {
            tool.instances.push(ToolInstance {
                handle: res_handle,
                seat_handle,
                client: seat_entry.client,
                resource,
                in_proximity,
                frame_dirty: false,
            });
        }
    }

    fn advertise_pad_to_seat(
        &mut self,
        pad_id: TabletPadId,
        seat_handle: TabletSeatHandle,
        emitter: &mut impl TabletEmitter<R>,
    ) {
        let Some(seat_entry) = self.seats.get(&seat_handle).cloned() else {
            return;
        };
        let Some((desc, active_focus, group_modes)) = self
            .pads
            .get(&pad_id)
            .map(|p| (p.descriptor.clone(), p.focus.clone(), p.group_modes.clone()))
        else {
            return;
        };
        let pad_handle = PadResourceHandle(self.alloc_raw_handle());
        let Some(pad_res) =
            emitter.create_pad(&seat_entry.client, pad_id, pad_handle, seat_entry.version)
        else {
            return;
        };
        emitter.emit_pad_added(&seat_entry.seat, &pad_res);

        let mut group_instances = Vec::with_capacity(desc.groups.len());
        for (g_idx, group_desc) in desc.groups.iter().enumerate() {
            let group_idx = g_idx as u32;
            let group_handle = GroupResourceHandle(self.alloc_raw_handle());
            let Some(group_res) = emitter.create_pad_group(
                &seat_entry.client,
                pad_id,
                pad_handle,
                group_idx,
                group_handle,
                seat_entry.version,
            ) else {
                continue;
            };
            emitter.emit_pad_group_added(&pad_res, &group_res);
            emitter.emit_pad_group_buttons(&group_res, &group_desc.buttons);

            let mut rings = Vec::with_capacity(group_desc.rings as usize);
            for ring_idx in 0..group_desc.rings {
                let ring_handle = RingResourceHandle(self.alloc_raw_handle());
                if let Some(ring_res) = emitter.create_pad_ring(
                    &seat_entry.client,
                    pad_id,
                    pad_handle,
                    group_idx,
                    ring_idx,
                    ring_handle,
                    seat_entry.version,
                ) {
                    emitter.emit_pad_group_ring(&group_res, &ring_res);
                    rings.push(Some((ring_handle, ring_res)));
                } else {
                    rings.push(None);
                }
            }

            let mut strips = Vec::with_capacity(group_desc.strips as usize);
            for strip_idx in 0..group_desc.strips {
                let strip_handle = StripResourceHandle(self.alloc_raw_handle());
                if let Some(strip_res) = emitter.create_pad_strip(
                    &seat_entry.client,
                    pad_id,
                    pad_handle,
                    group_idx,
                    strip_idx,
                    strip_handle,
                    seat_entry.version,
                ) {
                    emitter.emit_pad_group_strip(&group_res, &strip_res);
                    strips.push(Some((strip_handle, strip_res)));
                } else {
                    strips.push(None);
                }
            }

            let mut dials = Vec::new();
            if supports_pad_group_dial(seat_entry.version) {
                dials.reserve(group_desc.dials as usize);
                for dial_idx in 0..group_desc.dials {
                    let dial_handle = DialResourceHandle(self.alloc_raw_handle());
                    if let Some(dial_res) = emitter.create_pad_dial(
                        &seat_entry.client,
                        pad_id,
                        pad_handle,
                        group_idx,
                        dial_idx,
                        dial_handle,
                        seat_entry.version,
                    ) {
                        emitter.emit_pad_group_dial(&group_res, &dial_res);
                        dials.push(Some((dial_handle, dial_res)));
                    } else {
                        dials.push(None);
                    }
                }
            }

            if let Some(modes) = group_desc.modes {
                emitter.emit_pad_group_modes(&group_res, modes);
            }
            emitter.emit_pad_group_done(&group_res);
            group_instances.push(PadGroupInstance {
                handle: group_handle,
                resource: Some(group_res),
                rings,
                strips,
                dials,
            });
        }

        for path in &desc.paths {
            emitter.emit_pad_path(&pad_res, path);
        }
        if let Some(buttons) = desc.buttons {
            emitter.emit_pad_buttons(&pad_res, buttons);
        }
        emitter.emit_pad_done(&pad_res);

        let mut entered = false;
        if let Some(focus) = active_focus
            && focus.client == seat_entry.client
            && let Some(tablet_res) = Self::tablet_resource_for_seat(
                &self.tablets,
                focus.tablet,
                seat_handle,
                &seat_entry.client,
            )
        {
            emitter.emit_pad_enter(&pad_res, focus.enter_serial, &tablet_res, &focus.surface);
            for (g_idx, mode_entry) in group_modes.iter().enumerate() {
                if let Some(&(mode, serial)) = mode_entry.as_ref()
                    && let Some(group_res) =
                        group_instances.get(g_idx).and_then(|g| g.resource.as_ref())
                {
                    emitter.emit_pad_group_mode_switch(group_res, 0, serial, mode);
                }
            }
            entered = true;
        }

        if let Some(pad) = self.pads.get_mut(&pad_id) {
            pad.instances.push(PadInstance {
                handle: pad_handle,
                seat_handle,
                client: seat_entry.client,
                resource: Some(pad_res),
                groups: group_instances,
                entered,
            });
        }
    }

    /// Registers a newly bound `zwp_tablet_seat_v2` and immediately replays all
    /// currently connected tablets, tools, and pads in deterministic order.
    pub(crate) fn add_seat(
        &mut self,
        handle: TabletSeatHandle,
        client: R::Client,
        seat: R::Seat,
        version: u32,
        emitter: &mut impl TabletEmitter<R>,
    ) {
        self.seats.insert(
            handle,
            TrackedSeat {
                client,
                seat,
                version,
            },
        );
        for tablet_id in self.sorted_tablet_ids() {
            self.advertise_tablet_to_seat(tablet_id, handle, emitter);
        }
        for tool_id in self.sorted_tool_ids() {
            self.advertise_tool_to_seat(tool_id, handle, emitter);
        }
        for pad_id in self.sorted_pad_ids() {
            self.advertise_pad_to_seat(pad_id, handle, emitter);
        }
    }

    /// Removes a destroyed `zwp_tablet_seat_v2`. Existing child tablet, tool,
    /// and pad resources created from it remain unaffected per protocol spec.
    pub(crate) fn remove_seat(&mut self, handle: TabletSeatHandle) {
        let _ = self.seats.remove(&handle);
    }

    pub(crate) fn remove_tablet_instance(&mut self, id: TabletId, handle: TabletResourceHandle) {
        if let Some(tablet) = self.tablets.get_mut(&id) {
            tablet.instances.retain(|inst| inst.handle != handle);
        }
    }

    pub(crate) fn remove_tool_instance(&mut self, id: TabletToolId, handle: ToolResourceHandle) {
        if let Some(tool) = self.tools.get_mut(&id) {
            tool.instances.retain(|inst| inst.handle != handle);
        }
    }

    pub(crate) fn remove_pad_instance(&mut self, id: TabletPadId, handle: PadResourceHandle) {
        if let Some(pad) = self.pads.get_mut(&id) {
            if let Some(inst) = pad.instances.iter_mut().find(|i| i.handle == handle) {
                inst.resource = None;
                inst.entered = false;
            }
            pad.instances.retain(|inst| !inst.is_empty());
        }
    }

    pub(crate) fn remove_group_instance(
        &mut self,
        pad_id: TabletPadId,
        pad_handle: PadResourceHandle,
        group_idx: u32,
        handle: GroupResourceHandle,
    ) {
        if let Some(pad) = self.pads.get_mut(&pad_id) {
            if let Some(inst) = pad.instances.iter_mut().find(|i| i.handle == pad_handle)
                && let Some(group) = inst.groups.get_mut(group_idx as usize)
                && group.handle == handle
            {
                group.resource = None;
            }
            pad.instances.retain(|inst| !inst.is_empty());
        }
    }

    pub(crate) fn remove_ring_instance(
        &mut self,
        pad_id: TabletPadId,
        pad_handle: PadResourceHandle,
        group_idx: u32,
        ring_idx: u32,
        handle: RingResourceHandle,
    ) {
        if let Some(pad) = self.pads.get_mut(&pad_id) {
            if let Some(inst) = pad.instances.iter_mut().find(|i| i.handle == pad_handle)
                && let Some(group) = inst.groups.get_mut(group_idx as usize)
                && let Some(slot) = group.rings.get_mut(ring_idx as usize)
                && slot.as_ref().is_some_and(|(h, _)| *h == handle)
            {
                *slot = None;
            }
            pad.instances.retain(|inst| !inst.is_empty());
        }
    }

    pub(crate) fn remove_strip_instance(
        &mut self,
        pad_id: TabletPadId,
        pad_handle: PadResourceHandle,
        group_idx: u32,
        strip_idx: u32,
        handle: StripResourceHandle,
    ) {
        if let Some(pad) = self.pads.get_mut(&pad_id) {
            if let Some(inst) = pad.instances.iter_mut().find(|i| i.handle == pad_handle)
                && let Some(group) = inst.groups.get_mut(group_idx as usize)
                && let Some(slot) = group.strips.get_mut(strip_idx as usize)
                && slot.as_ref().is_some_and(|(h, _)| *h == handle)
            {
                *slot = None;
            }
            pad.instances.retain(|inst| !inst.is_empty());
        }
    }

    pub(crate) fn remove_dial_instance(
        &mut self,
        pad_id: TabletPadId,
        pad_handle: PadResourceHandle,
        group_idx: u32,
        dial_idx: u32,
        handle: DialResourceHandle,
    ) {
        if let Some(pad) = self.pads.get_mut(&pad_id) {
            if let Some(inst) = pad.instances.iter_mut().find(|i| i.handle == pad_handle)
                && let Some(group) = inst.groups.get_mut(group_idx as usize)
                && let Some(slot) = group.dials.get_mut(dial_idx as usize)
                && slot.as_ref().is_some_and(|(h, _)| *h == handle)
            {
                *slot = None;
            }
            pad.instances.retain(|inst| !inst.is_empty());
        }
    }

    pub(crate) fn on_tablet_added(
        &mut self,
        id: TabletId,
        descriptor: TabletDescriptor,
        emitter: &mut impl TabletEmitter<R>,
    ) {
        if self.tablets.contains_key(&id) {
            self.on_tablet_removed(id, emitter);
        }
        self.tablets.insert(
            id,
            TrackedServerTablet {
                descriptor,
                instances: Vec::new(),
            },
        );
        for seat_handle in self.sorted_seat_handles() {
            self.advertise_tablet_to_seat(id, seat_handle, emitter);
        }
    }

    pub(crate) fn on_tablet_removed(&mut self, id: TabletId, emitter: &mut impl TabletEmitter<R>) {
        for tool_id in self.sorted_tool_ids() {
            if self
                .tools
                .get(&tool_id)
                .and_then(|t| t.focus.as_ref())
                .is_some_and(|f| f.tablet == id)
            {
                self.end_tool_focus(tool_id, emitter);
            }
        }
        for pad_id in self.sorted_pad_ids() {
            if self
                .pads
                .get(&pad_id)
                .and_then(|p| p.focus.as_ref())
                .is_some_and(|f| f.tablet == id)
            {
                self.end_pad_focus(pad_id, None, None, emitter);
            }
        }
        if let Some(tablet) = self.tablets.remove(&id) {
            for inst in tablet.instances {
                emitter.emit_tablet_removed(&inst.resource);
            }
        }
    }

    pub(crate) fn on_tool_added(
        &mut self,
        id: TabletToolId,
        descriptor: TabletToolDescriptor,
        emitter: &mut impl TabletEmitter<R>,
    ) {
        if self.tools.contains_key(&id) {
            self.on_tool_removed(id, emitter);
        }
        self.tools.insert(
            id,
            TrackedServerTool {
                descriptor,
                instances: Vec::new(),
                focus: None,
            },
        );
        for seat_handle in self.sorted_seat_handles() {
            self.advertise_tool_to_seat(id, seat_handle, emitter);
        }
    }

    fn end_tool_focus(&mut self, tool_id: TabletToolId, emitter: &mut impl TabletEmitter<R>) {
        let Some(tool) = self.tools.get_mut(&tool_id) else {
            return;
        };
        let Some(focus) = tool.focus.take() else {
            for inst in &mut tool.instances {
                if inst.frame_dirty {
                    emitter.emit_tool_frame(&inst.resource, 0);
                    inst.frame_dirty = false;
                }
                inst.in_proximity = false;
            }
            return;
        };

        let mut release_serials: Vec<(u32, u32)> = Vec::with_capacity(focus.pressed_buttons.len());
        for &(button, _) in &focus.pressed_buttons {
            release_serials.push((button, emitter.next_synthetic_serial()));
        }
        for inst in &mut tool.instances {
            if inst.in_proximity {
                if focus.down_serial.is_some() {
                    emitter.emit_tool_up(&inst.resource);
                }
                for &(button, serial) in &release_serials {
                    emitter.emit_tool_button(
                        &inst.resource,
                        serial,
                        button,
                        TabletButtonState::Released,
                    );
                }
                emitter.emit_tool_proximity_out(&inst.resource);
                emitter.emit_tool_frame(&inst.resource, focus.last_time);
                inst.in_proximity = false;
                inst.frame_dirty = false;
            } else if inst.frame_dirty {
                emitter.emit_tool_frame(&inst.resource, focus.last_time);
                inst.frame_dirty = false;
            }
        }
    }

    pub(crate) fn on_tool_removed(
        &mut self,
        id: TabletToolId,
        emitter: &mut impl TabletEmitter<R>,
    ) {
        self.end_tool_focus(id, emitter);
        if let Some(tool) = self.tools.remove(&id) {
            for inst in tool.instances {
                emitter.emit_tool_removed(&inst.resource);
            }
        }
    }

    pub(crate) fn on_pad_added(
        &mut self,
        id: TabletPadId,
        descriptor: TabletPadDescriptor,
        emitter: &mut impl TabletEmitter<R>,
    ) {
        if self.pads.contains_key(&id) {
            self.on_pad_removed(id, emitter);
        }
        let group_count = descriptor.groups.len();
        self.pads.insert(
            id,
            TrackedServerPad {
                descriptor,
                group_modes: vec![None; group_count],
                instances: Vec::new(),
                focus: None,
            },
        );
        for seat_handle in self.sorted_seat_handles() {
            self.advertise_pad_to_seat(id, seat_handle, emitter);
        }
    }

    fn end_pad_focus(
        &mut self,
        pad_id: TabletPadId,
        leave_serial: Option<u32>,
        surface_override: Option<&R::Surface>,
        emitter: &mut impl TabletEmitter<R>,
    ) {
        let Some(pad) = self.pads.get_mut(&pad_id) else {
            return;
        };
        let Some(focus) = pad.focus.take() else {
            return;
        };
        pad.group_modes.fill(None);
        let leave_surface = surface_override.unwrap_or(&focus.surface);
        let serial = leave_serial.unwrap_or_else(|| emitter.next_synthetic_serial());

        let mut rings: Vec<((u32, u32), PadAxisState)> = focus.ring_states.into_iter().collect();
        rings.sort_unstable_by_key(|&(key, _)| key);
        let mut strips: Vec<((u32, u32), PadAxisState)> = focus.strip_states.into_iter().collect();
        strips.sort_unstable_by_key(|&(key, _)| key);
        let mut dials: Vec<((u32, u32), u32)> = focus.dial_dirty.into_iter().collect();
        dials.sort_unstable_by_key(|&(key, _)| key);

        for inst in &mut pad.instances {
            if !inst.entered {
                continue;
            }
            for &((group_idx, ring_idx), axis) in &rings {
                if !axis.active && !axis.frame_dirty {
                    continue;
                }
                if let Some(ring_res) = inst
                    .groups
                    .get(group_idx as usize)
                    .and_then(|g| g.rings.get(ring_idx as usize))
                    .and_then(|slot| slot.as_ref())
                    .map(|(_, r)| r)
                {
                    if axis.active {
                        emitter.emit_pad_ring_stop(ring_res);
                    }
                    emitter.emit_pad_ring_frame(ring_res, axis.last_time);
                }
            }
            for &((group_idx, strip_idx), axis) in &strips {
                if !axis.active && !axis.frame_dirty {
                    continue;
                }
                if let Some(strip_res) = inst
                    .groups
                    .get(group_idx as usize)
                    .and_then(|g| g.strips.get(strip_idx as usize))
                    .and_then(|slot| slot.as_ref())
                    .map(|(_, s)| s)
                {
                    if axis.active {
                        emitter.emit_pad_strip_stop(strip_res);
                    }
                    emitter.emit_pad_strip_frame(strip_res, axis.last_time);
                }
            }
            for &((group_idx, dial_idx), last_time) in &dials {
                if let Some(dial_res) = inst
                    .groups
                    .get(group_idx as usize)
                    .and_then(|g| g.dials.get(dial_idx as usize))
                    .and_then(|slot| slot.as_ref())
                    .map(|(_, d)| d)
                {
                    emitter.emit_pad_dial_frame(dial_res, last_time);
                }
            }
            if let Some(pad_res) = inst.resource.as_ref() {
                for &button in &focus.pressed_buttons {
                    emitter.emit_pad_button(pad_res, 0, button, TabletButtonState::Released);
                }
                emitter.emit_pad_leave(pad_res, serial, leave_surface);
            }
            inst.entered = false;
        }
    }

    pub(crate) fn on_pad_removed(&mut self, id: TabletPadId, emitter: &mut impl TabletEmitter<R>) {
        self.end_pad_focus(id, None, None, emitter);
        if let Some(pad) = self.pads.remove(&id) {
            for inst in pad.instances {
                if let Some(pad_res) = inst.resource.as_ref() {
                    emitter.emit_pad_removed(pad_res);
                }
            }
        }
    }

    pub(crate) fn on_tool_proximity_in(
        &mut self,
        tool_id: TabletToolId,
        tablet_id: TabletId,
        client: R::Client,
        surface_id: WlSurfaceId,
        surface: R::Surface,
        server_serial: u32,
        emitter: &mut impl TabletEmitter<R>,
    ) {
        if !self.tablets.contains_key(&tablet_id) || !self.tools.contains_key(&tool_id) {
            return;
        }
        if self
            .tools
            .get(&tool_id)
            .and_then(|t| t.focus.as_ref())
            .is_some()
        {
            self.end_tool_focus(tool_id, emitter);
        }
        let Some(tool) = self.tools.get_mut(&tool_id) else {
            return;
        };
        for inst in &mut tool.instances {
            if inst.client != client {
                continue;
            }
            let Some(tablet_res) =
                Self::tablet_resource_for_seat(&self.tablets, tablet_id, inst.seat_handle, &client)
            else {
                continue;
            };
            emitter.emit_tool_proximity_in(&inst.resource, server_serial, &tablet_res, &surface);
            inst.in_proximity = true;
            inst.frame_dirty = true;
        }
        tool.focus = Some(ServerToolFocus {
            tablet: tablet_id,
            client,
            surface_id,
            surface,
            proximity_in_serial: server_serial,
            down_serial: None,
            last_location: None,
            pressed_buttons: Vec::new(),
            last_time: 0,
        });
    }

    pub(crate) fn on_tool_proximity_out(
        &mut self,
        tool_id: TabletToolId,
        emitter: &mut impl TabletEmitter<R>,
    ) {
        let Some(tool) = self.tools.get_mut(&tool_id) else {
            return;
        };
        let Some(focus) = tool.focus.take() else {
            return;
        };
        let mut release_serials: Vec<(u32, u32)> = Vec::with_capacity(focus.pressed_buttons.len());
        for &(button, _) in &focus.pressed_buttons {
            release_serials.push((button, emitter.next_synthetic_serial()));
        }
        for inst in &mut tool.instances {
            if !inst.in_proximity {
                continue;
            }
            if focus.down_serial.is_some() {
                emitter.emit_tool_up(&inst.resource);
            }
            for &(button, serial) in &release_serials {
                emitter.emit_tool_button(
                    &inst.resource,
                    serial,
                    button,
                    TabletButtonState::Released,
                );
            }
            emitter.emit_tool_proximity_out(&inst.resource);
            inst.in_proximity = false;
            inst.frame_dirty = true;
        }
    }

    pub(crate) fn on_tool_down(
        &mut self,
        tool_id: TabletToolId,
        server_serial: u32,
        emitter: &mut impl TabletEmitter<R>,
    ) {
        let Some(tool) = self.tools.get_mut(&tool_id) else {
            return;
        };
        let Some(focus) = tool.focus.as_mut() else {
            return;
        };
        if focus.down_serial.is_some() {
            return;
        }
        focus.down_serial = Some(server_serial);
        for inst in &mut tool.instances {
            if inst.in_proximity {
                emitter.emit_tool_down(&inst.resource, server_serial);
                inst.frame_dirty = true;
            }
        }
    }

    pub(crate) fn on_tool_up(
        &mut self,
        tool_id: TabletToolId,
        emitter: &mut impl TabletEmitter<R>,
    ) {
        let Some(tool) = self.tools.get_mut(&tool_id) else {
            return;
        };
        let Some(focus) = tool.focus.as_mut() else {
            return;
        };
        if focus.down_serial.take().is_none() {
            return;
        }
        for inst in &mut tool.instances {
            if inst.in_proximity {
                emitter.emit_tool_up(&inst.resource);
                inst.frame_dirty = true;
            }
        }
    }

    pub(crate) fn on_tool_motion(
        &mut self,
        tool_id: TabletToolId,
        x: f64,
        y: f64,
        emitter: &mut impl TabletEmitter<R>,
    ) {
        let Some(tool) = self.tools.get_mut(&tool_id) else {
            return;
        };
        let Some(focus) = tool.focus.as_mut() else {
            return;
        };
        focus.last_location = Some((x, y));
        for inst in &mut tool.instances {
            if inst.in_proximity {
                emitter.emit_tool_motion(&inst.resource, x, y);
                inst.frame_dirty = true;
            }
        }
    }

    pub(crate) fn on_tool_pressure(
        &mut self,
        tool_id: TabletToolId,
        pressure: u32,
        emitter: &mut impl TabletEmitter<R>,
    ) {
        let Some(tool) = self.tools.get_mut(&tool_id) else {
            return;
        };
        if tool.focus.is_none() {
            return;
        }
        for inst in &mut tool.instances {
            if inst.in_proximity {
                emitter.emit_tool_pressure(&inst.resource, pressure);
                inst.frame_dirty = true;
            }
        }
    }

    pub(crate) fn on_tool_distance(
        &mut self,
        tool_id: TabletToolId,
        distance: u32,
        emitter: &mut impl TabletEmitter<R>,
    ) {
        let Some(tool) = self.tools.get_mut(&tool_id) else {
            return;
        };
        if tool.focus.is_none() {
            return;
        }
        for inst in &mut tool.instances {
            if inst.in_proximity {
                emitter.emit_tool_distance(&inst.resource, distance);
                inst.frame_dirty = true;
            }
        }
    }

    pub(crate) fn on_tool_tilt(
        &mut self,
        tool_id: TabletToolId,
        tilt_x: f64,
        tilt_y: f64,
        emitter: &mut impl TabletEmitter<R>,
    ) {
        let Some(tool) = self.tools.get_mut(&tool_id) else {
            return;
        };
        if tool.focus.is_none() {
            return;
        }
        for inst in &mut tool.instances {
            if inst.in_proximity {
                emitter.emit_tool_tilt(&inst.resource, tilt_x, tilt_y);
                inst.frame_dirty = true;
            }
        }
    }

    pub(crate) fn on_tool_rotation(
        &mut self,
        tool_id: TabletToolId,
        degrees: f64,
        emitter: &mut impl TabletEmitter<R>,
    ) {
        let Some(tool) = self.tools.get_mut(&tool_id) else {
            return;
        };
        if tool.focus.is_none() {
            return;
        }
        for inst in &mut tool.instances {
            if inst.in_proximity {
                emitter.emit_tool_rotation(&inst.resource, degrees);
                inst.frame_dirty = true;
            }
        }
    }

    pub(crate) fn on_tool_slider(
        &mut self,
        tool_id: TabletToolId,
        position: i32,
        emitter: &mut impl TabletEmitter<R>,
    ) {
        let Some(tool) = self.tools.get_mut(&tool_id) else {
            return;
        };
        if tool.focus.is_none() {
            return;
        }
        for inst in &mut tool.instances {
            if inst.in_proximity {
                emitter.emit_tool_slider(&inst.resource, position);
                inst.frame_dirty = true;
            }
        }
    }

    pub(crate) fn on_tool_wheel(
        &mut self,
        tool_id: TabletToolId,
        degrees: f64,
        clicks: i32,
        emitter: &mut impl TabletEmitter<R>,
    ) {
        let Some(tool) = self.tools.get_mut(&tool_id) else {
            return;
        };
        if tool.focus.is_none() {
            return;
        }
        for inst in &mut tool.instances {
            if inst.in_proximity {
                emitter.emit_tool_wheel(&inst.resource, degrees, clicks);
                inst.frame_dirty = true;
            }
        }
    }

    pub(crate) fn on_tool_button(
        &mut self,
        tool_id: TabletToolId,
        server_serial: u32,
        button: u32,
        state: TabletButtonState,
        emitter: &mut impl TabletEmitter<R>,
    ) {
        let Some(tool) = self.tools.get_mut(&tool_id) else {
            return;
        };
        let Some(focus) = tool.focus.as_mut() else {
            return;
        };
        match state {
            TabletButtonState::Pressed => {
                if let Some(existing) = focus.pressed_buttons.iter_mut().find(|(b, _)| *b == button)
                {
                    existing.1 = server_serial;
                } else {
                    focus.pressed_buttons.push((button, server_serial));
                }
            },
            TabletButtonState::Released => {
                focus.pressed_buttons.retain(|(b, _)| *b != button);
            },
        }
        for inst in &mut tool.instances {
            if inst.in_proximity {
                emitter.emit_tool_button(&inst.resource, server_serial, button, state);
                inst.frame_dirty = true;
            }
        }
    }

    pub(crate) fn on_tool_frame(
        &mut self,
        tool_id: TabletToolId,
        time: u32,
        emitter: &mut impl TabletEmitter<R>,
    ) {
        let Some(tool) = self.tools.get_mut(&tool_id) else {
            return;
        };
        if let Some(focus) = tool.focus.as_mut() {
            focus.last_time = time;
        }
        for inst in &mut tool.instances {
            if inst.frame_dirty {
                emitter.emit_tool_frame(&inst.resource, time);
                inst.frame_dirty = false;
            }
        }
    }

    pub(crate) fn on_pad_enter(
        &mut self,
        pad_id: TabletPadId,
        tablet_id: TabletId,
        client: R::Client,
        surface_id: WlSurfaceId,
        surface: R::Surface,
        server_serial: u32,
        emitter: &mut impl TabletEmitter<R>,
    ) {
        if !self.tablets.contains_key(&tablet_id) || !self.pads.contains_key(&pad_id) {
            return;
        }
        if self
            .pads
            .get(&pad_id)
            .and_then(|p| p.focus.as_ref())
            .is_some()
        {
            self.end_pad_focus(pad_id, None, None, emitter);
        }
        let Some(pad) = self.pads.get_mut(&pad_id) else {
            return;
        };
        pad.group_modes.fill(None);
        for inst in &mut pad.instances {
            if inst.client != client {
                continue;
            }
            let Some(pad_res) = inst.resource.as_ref() else {
                continue;
            };
            let Some(tablet_res) =
                Self::tablet_resource_for_seat(&self.tablets, tablet_id, inst.seat_handle, &client)
            else {
                continue;
            };
            emitter.emit_pad_enter(pad_res, server_serial, &tablet_res, &surface);
            inst.entered = true;
        }
        pad.focus = Some(ServerPadFocus {
            tablet: tablet_id,
            client,
            surface_id,
            surface,
            enter_serial: server_serial,
            pressed_buttons: Vec::new(),
            ring_states: HashMap::new(),
            strip_states: HashMap::new(),
            dial_dirty: HashMap::new(),
        });
    }

    pub(crate) fn on_pad_leave(
        &mut self,
        pad_id: TabletPadId,
        server_serial: Option<u32>,
        emitter: &mut impl TabletEmitter<R>,
    ) {
        self.end_pad_focus(pad_id, server_serial, None, emitter);
    }

    pub(crate) fn on_pad_button(
        &mut self,
        pad_id: TabletPadId,
        time: u32,
        button: u32,
        state: TabletButtonState,
        emitter: &mut impl TabletEmitter<R>,
    ) {
        let Some(pad) = self.pads.get_mut(&pad_id) else {
            return;
        };
        let Some(focus) = pad.focus.as_mut() else {
            return;
        };
        match state {
            TabletButtonState::Pressed => {
                if !focus.pressed_buttons.contains(&button) {
                    focus.pressed_buttons.push(button);
                }
            },
            TabletButtonState::Released => {
                focus.pressed_buttons.retain(|&b| b != button);
            },
        }
        for inst in &pad.instances {
            if inst.entered
                && let Some(pad_res) = inst.resource.as_ref()
            {
                emitter.emit_pad_button(pad_res, time, button, state);
            }
        }
    }

    pub(crate) fn on_pad_group_buttons(
        &mut self,
        pad_id: TabletPadId,
        group_idx: u32,
        buttons: Vec<u32>,
        emitter: &mut impl TabletEmitter<R>,
    ) {
        let Some(pad) = self.pads.get_mut(&pad_id) else {
            return;
        };
        let Some(group_desc) = pad.descriptor.groups.get_mut(group_idx as usize) else {
            return;
        };
        group_desc.buttons = buttons;
        for inst in &pad.instances {
            if let Some(group_res) = inst
                .groups
                .get(group_idx as usize)
                .and_then(|g| g.resource.as_ref())
            {
                emitter.emit_pad_group_buttons(group_res, &group_desc.buttons);
            }
        }
    }

    pub(crate) fn on_pad_group_mode_switch(
        &mut self,
        pad_id: TabletPadId,
        group_idx: u32,
        time: u32,
        server_serial: u32,
        mode: u32,
        emitter: &mut impl TabletEmitter<R>,
    ) {
        let Some(pad) = self.pads.get_mut(&pad_id) else {
            return;
        };
        if pad.focus.is_none() {
            return;
        }
        let Some(mode_slot) = pad.group_modes.get_mut(group_idx as usize) else {
            return;
        };
        *mode_slot = Some((mode, server_serial));
        for inst in &pad.instances {
            if inst.entered
                && let Some(group_res) = inst
                    .groups
                    .get(group_idx as usize)
                    .and_then(|g| g.resource.as_ref())
            {
                emitter.emit_pad_group_mode_switch(group_res, time, server_serial, mode);
            }
        }
    }

    pub(crate) fn on_pad_ring_source(
        &mut self,
        pad_id: TabletPadId,
        group_idx: u32,
        ring_idx: u32,
        source: TabletPadSource,
        emitter: &mut impl TabletEmitter<R>,
    ) {
        let Some(pad) = self.pads.get_mut(&pad_id) else {
            return;
        };
        let Some(focus) = pad.focus.as_mut() else {
            return;
        };
        let state = focus.ring_states.entry((group_idx, ring_idx)).or_default();
        state.active = true;
        state.frame_dirty = true;
        for inst in &pad.instances {
            if inst.entered
                && let Some(ring_res) = inst
                    .groups
                    .get(group_idx as usize)
                    .and_then(|g| g.rings.get(ring_idx as usize))
                    .and_then(|s| s.as_ref())
                    .map(|(_, r)| r)
            {
                emitter.emit_pad_ring_source(ring_res, source);
            }
        }
    }

    pub(crate) fn on_pad_ring_angle(
        &mut self,
        pad_id: TabletPadId,
        group_idx: u32,
        ring_idx: u32,
        degrees: f64,
        emitter: &mut impl TabletEmitter<R>,
    ) {
        let Some(pad) = self.pads.get_mut(&pad_id) else {
            return;
        };
        let Some(focus) = pad.focus.as_mut() else {
            return;
        };
        let state = focus.ring_states.entry((group_idx, ring_idx)).or_default();
        state.active = true;
        state.frame_dirty = true;
        for inst in &pad.instances {
            if inst.entered
                && let Some(ring_res) = inst
                    .groups
                    .get(group_idx as usize)
                    .and_then(|g| g.rings.get(ring_idx as usize))
                    .and_then(|s| s.as_ref())
                    .map(|(_, r)| r)
            {
                emitter.emit_pad_ring_angle(ring_res, degrees);
            }
        }
    }

    pub(crate) fn on_pad_ring_stop(
        &mut self,
        pad_id: TabletPadId,
        group_idx: u32,
        ring_idx: u32,
        emitter: &mut impl TabletEmitter<R>,
    ) {
        let Some(pad) = self.pads.get_mut(&pad_id) else {
            return;
        };
        let Some(focus) = pad.focus.as_mut() else {
            return;
        };
        let state = focus.ring_states.entry((group_idx, ring_idx)).or_default();
        state.active = false;
        state.frame_dirty = true;
        for inst in &pad.instances {
            if inst.entered
                && let Some(ring_res) = inst
                    .groups
                    .get(group_idx as usize)
                    .and_then(|g| g.rings.get(ring_idx as usize))
                    .and_then(|s| s.as_ref())
                    .map(|(_, r)| r)
            {
                emitter.emit_pad_ring_stop(ring_res);
            }
        }
    }

    pub(crate) fn on_pad_ring_frame(
        &mut self,
        pad_id: TabletPadId,
        group_idx: u32,
        ring_idx: u32,
        time: u32,
        emitter: &mut impl TabletEmitter<R>,
    ) {
        let Some(pad) = self.pads.get_mut(&pad_id) else {
            return;
        };
        let Some(focus) = pad.focus.as_mut() else {
            return;
        };
        let Some(state) = focus.ring_states.get_mut(&(group_idx, ring_idx)) else {
            return;
        };
        state.last_time = time;
        if !state.frame_dirty {
            return;
        }
        state.frame_dirty = false;
        for inst in &pad.instances {
            if inst.entered
                && let Some(ring_res) = inst
                    .groups
                    .get(group_idx as usize)
                    .and_then(|g| g.rings.get(ring_idx as usize))
                    .and_then(|s| s.as_ref())
                    .map(|(_, r)| r)
            {
                emitter.emit_pad_ring_frame(ring_res, time);
            }
        }
    }

    pub(crate) fn on_pad_strip_source(
        &mut self,
        pad_id: TabletPadId,
        group_idx: u32,
        strip_idx: u32,
        source: TabletPadSource,
        emitter: &mut impl TabletEmitter<R>,
    ) {
        let Some(pad) = self.pads.get_mut(&pad_id) else {
            return;
        };
        let Some(focus) = pad.focus.as_mut() else {
            return;
        };
        let state = focus
            .strip_states
            .entry((group_idx, strip_idx))
            .or_default();
        state.active = true;
        state.frame_dirty = true;
        for inst in &pad.instances {
            if inst.entered
                && let Some(strip_res) = inst
                    .groups
                    .get(group_idx as usize)
                    .and_then(|g| g.strips.get(strip_idx as usize))
                    .and_then(|s| s.as_ref())
                    .map(|(_, s)| s)
            {
                emitter.emit_pad_strip_source(strip_res, source);
            }
        }
    }

    pub(crate) fn on_pad_strip_position(
        &mut self,
        pad_id: TabletPadId,
        group_idx: u32,
        strip_idx: u32,
        position: u32,
        emitter: &mut impl TabletEmitter<R>,
    ) {
        let Some(pad) = self.pads.get_mut(&pad_id) else {
            return;
        };
        let Some(focus) = pad.focus.as_mut() else {
            return;
        };
        let state = focus
            .strip_states
            .entry((group_idx, strip_idx))
            .or_default();
        state.active = true;
        state.frame_dirty = true;
        for inst in &pad.instances {
            if inst.entered
                && let Some(strip_res) = inst
                    .groups
                    .get(group_idx as usize)
                    .and_then(|g| g.strips.get(strip_idx as usize))
                    .and_then(|s| s.as_ref())
                    .map(|(_, s)| s)
            {
                emitter.emit_pad_strip_position(strip_res, position);
            }
        }
    }

    pub(crate) fn on_pad_strip_stop(
        &mut self,
        pad_id: TabletPadId,
        group_idx: u32,
        strip_idx: u32,
        emitter: &mut impl TabletEmitter<R>,
    ) {
        let Some(pad) = self.pads.get_mut(&pad_id) else {
            return;
        };
        let Some(focus) = pad.focus.as_mut() else {
            return;
        };
        let state = focus
            .strip_states
            .entry((group_idx, strip_idx))
            .or_default();
        state.active = false;
        state.frame_dirty = true;
        for inst in &pad.instances {
            if inst.entered
                && let Some(strip_res) = inst
                    .groups
                    .get(group_idx as usize)
                    .and_then(|g| g.strips.get(strip_idx as usize))
                    .and_then(|s| s.as_ref())
                    .map(|(_, s)| s)
            {
                emitter.emit_pad_strip_stop(strip_res);
            }
        }
    }

    pub(crate) fn on_pad_strip_frame(
        &mut self,
        pad_id: TabletPadId,
        group_idx: u32,
        strip_idx: u32,
        time: u32,
        emitter: &mut impl TabletEmitter<R>,
    ) {
        let Some(pad) = self.pads.get_mut(&pad_id) else {
            return;
        };
        let Some(focus) = pad.focus.as_mut() else {
            return;
        };
        let Some(state) = focus.strip_states.get_mut(&(group_idx, strip_idx)) else {
            return;
        };
        state.last_time = time;
        if !state.frame_dirty {
            return;
        }
        state.frame_dirty = false;
        for inst in &pad.instances {
            if inst.entered
                && let Some(strip_res) = inst
                    .groups
                    .get(group_idx as usize)
                    .and_then(|g| g.strips.get(strip_idx as usize))
                    .and_then(|s| s.as_ref())
                    .map(|(_, s)| s)
            {
                emitter.emit_pad_strip_frame(strip_res, time);
            }
        }
    }

    pub(crate) fn on_pad_dial_delta(
        &mut self,
        pad_id: TabletPadId,
        group_idx: u32,
        dial_idx: u32,
        value120: i32,
        emitter: &mut impl TabletEmitter<R>,
    ) {
        if value120 == 0 {
            return;
        }
        let Some(pad) = self.pads.get_mut(&pad_id) else {
            return;
        };
        let Some(focus) = pad.focus.as_mut() else {
            return;
        };
        let _ = focus.dial_dirty.entry((group_idx, dial_idx)).or_insert(0);
        for inst in &pad.instances {
            if inst.entered
                && let Some(dial_res) = inst
                    .groups
                    .get(group_idx as usize)
                    .and_then(|g| g.dials.get(dial_idx as usize))
                    .and_then(|s| s.as_ref())
                    .map(|(_, d)| d)
            {
                emitter.emit_pad_dial_delta(dial_res, value120);
            }
        }
    }

    pub(crate) fn on_pad_dial_frame(
        &mut self,
        pad_id: TabletPadId,
        group_idx: u32,
        dial_idx: u32,
        time: u32,
        emitter: &mut impl TabletEmitter<R>,
    ) {
        let Some(pad) = self.pads.get_mut(&pad_id) else {
            return;
        };
        let Some(focus) = pad.focus.as_mut() else {
            return;
        };
        if focus.dial_dirty.remove(&(group_idx, dial_idx)).is_none() {
            return;
        }
        for inst in &pad.instances {
            if inst.entered
                && let Some(dial_res) = inst
                    .groups
                    .get(group_idx as usize)
                    .and_then(|g| g.dials.get(dial_idx as usize))
                    .and_then(|s| s.as_ref())
                    .map(|(_, d)| d)
            {
                emitter.emit_pad_dial_frame(dial_res, time);
            }
        }
    }

    /// Validates that `client` currently holds proximity focus on `tool_id`
    /// with `server_serial` matching its latest `proximity_in` serial.
    pub(crate) fn validate_set_cursor(
        &self,
        tool_id: TabletToolId,
        client: &R::Client,
        server_serial: u32,
    ) -> bool {
        self.tools
            .get(&tool_id)
            .and_then(|t| t.focus.as_ref())
            .is_some_and(|f| f.client == *client && f.proximity_in_serial == server_serial)
    }

    /// Validates that `client` currently holds focus on `pad_id` and that
    /// `server_serial` matches the latest `mode_switch` serial for the group
    /// owning `target`.
    pub(crate) fn validate_set_feedback(
        &self,
        pad_id: TabletPadId,
        client: &R::Client,
        target: TabletFeedbackTarget,
        server_serial: u32,
    ) -> bool {
        let Some(pad) = self.pads.get(&pad_id) else {
            return false;
        };
        let Some(focus) = pad.focus.as_ref() else {
            return false;
        };
        if focus.client != *client {
            return false;
        }
        let group_idx = match target {
            TabletFeedbackTarget::Button { button } => {
                let Some(idx) = pad
                    .descriptor
                    .groups
                    .iter()
                    .position(|g| g.buttons.contains(&button))
                else {
                    return false;
                };
                idx
            },
            TabletFeedbackTarget::Ring { group, ring } => {
                let Some(g) = pad.descriptor.groups.get(group as usize) else {
                    return false;
                };
                if ring >= g.rings {
                    return false;
                }
                group as usize
            },
            TabletFeedbackTarget::Strip { group, strip } => {
                let Some(g) = pad.descriptor.groups.get(group as usize) else {
                    return false;
                };
                if strip >= g.strips {
                    return false;
                }
                group as usize
            },
            TabletFeedbackTarget::Dial { group, dial } => {
                let Some(g) = pad.descriptor.groups.get(group as usize) else {
                    return false;
                };
                if dial >= g.dials {
                    return false;
                }
                group as usize
            },
        };
        pad.group_modes
            .get(group_idx)
            .and_then(|slot| *slot)
            .is_some_and(|(_, last_serial)| last_serial == server_serial)
    }

    pub(crate) fn tool_focused_client(&self, tool_id: TabletToolId) -> Option<&R::Client> {
        self.tools
            .get(&tool_id)
            .and_then(|tool| tool.focus.as_ref())
            .map(|focus| &focus.client)
    }

    pub(crate) fn pad_focused_client(&self, pad_id: TabletPadId) -> Option<&R::Client> {
        self.pads
            .get(&pad_id)
            .and_then(|pad| pad.focus.as_ref())
            .map(|focus| &focus.client)
    }

    pub(crate) fn client_has_tool_focus(
        &self,
        client: &R::Client,
        is_alive: impl Fn(&R::Surface) -> bool,
    ) -> bool {
        self.tools.values().any(|tool| {
            tool.focus
                .as_ref()
                .is_some_and(|focus| focus.client == *client && is_alive(&focus.surface))
        })
    }

    pub(crate) fn client_has_pad_focus(
        &self,
        client: &R::Client,
        is_alive: impl Fn(&R::Surface) -> bool,
    ) -> bool {
        self.pads.values().any(|pad| {
            pad.focus
                .as_ref()
                .is_some_and(|focus| focus.client == *client && is_alive(&focus.surface))
        })
    }

    /// Returns the last surface-local coordinates of an active stylus tip-down
    /// or stylus button press on `matches_surface` whose server serial matches
    /// `serial` (for stylus-initiated `wl_data_device.start_drag`).
    pub(crate) fn grab_location_for_serial(
        &self,
        serial: u32,
        matches_surface: impl Fn(&R::Surface) -> bool,
    ) -> Option<(f64, f64)> {
        self.tools.values().find_map(|tool| {
            let focus = tool.focus.as_ref()?;
            let matches_serial = focus.down_serial == Some(serial)
                || focus.pressed_buttons.iter().any(|&(_, s)| s == serial);
            (matches_serial && matches_surface(&focus.surface))
                .then(|| focus.last_location.unwrap_or((0.0, 0.0)))
        })
    }

    /// Ends active proximity/pad focus on `surface_id` (used from
    /// `surface_destruction_callback`).
    pub(crate) fn on_surface_destroyed(
        &mut self,
        surface_id: WlSurfaceId,
        surface: &R::Surface,
        emitter: &mut impl TabletEmitter<R>,
    ) {
        for tool_id in self.sorted_tool_ids() {
            if self
                .tools
                .get(&tool_id)
                .and_then(|t| t.focus.as_ref())
                .is_some_and(|f| f.surface_id == surface_id)
            {
                self.end_tool_focus(tool_id, emitter);
            }
        }
        for pad_id in self.sorted_pad_ids() {
            if self
                .pads
                .get(&pad_id)
                .and_then(|p| p.focus.as_ref())
                .is_some_and(|f| f.surface_id == surface_id)
            {
                self.end_pad_focus(pad_id, None, Some(surface), emitter);
            }
        }
    }

    /// Ends all active tool strokes/proximity and pad focus while keeping
    /// paired devices alive (used on `SessionLocked(true)`).
    pub(crate) fn on_session_locked(&mut self, emitter: &mut impl TabletEmitter<R>) {
        for tool_id in self.sorted_tool_ids() {
            self.end_tool_focus(tool_id, emitter);
        }
        for pad_id in self.sorted_pad_ids() {
            self.end_pad_focus(pad_id, None, None, emitter);
        }
    }

    /// Ends all active strokes/focus, emits `removed` for every connected
    /// host pad, tool, and tablet, and clears device tables while keeping
    /// bound remote `zwp_tablet_seat_v2` seats alive for future `wprsc`
    /// reconnects.
    pub(crate) fn on_wprsc_disconnected(&mut self, emitter: &mut impl TabletEmitter<R>) {
        self.on_session_locked(emitter);
        for pad_id in self.sorted_pad_ids() {
            self.on_pad_removed(pad_id, emitter);
        }
        for tool_id in self.sorted_tool_ids() {
            self.on_tool_removed(tool_id, emitter);
        }
        for tablet_id in self.sorted_tablet_ids() {
            self.on_tablet_removed(tablet_id, emitter);
        }
    }
}

/// Wayland resource bindings for [`ServerTabletRegistry`].
#[derive(Clone)]
pub(crate) struct ServerWaylandTabletResources;

impl TabletResources for ServerWaylandTabletResources {
    type Client = Client;
    type Surface = WlSurface;
    type Seat = ZwpTabletSeatV2;
    type Tablet = ZwpTabletV2;
    type Tool = ZwpTabletToolV2;
    type Pad = ZwpTabletPadV2;
    type Group = ZwpTabletPadGroupV2;
    type Ring = ZwpTabletPadRingV2;
    type Strip = ZwpTabletPadStripV2;
    type Dial = ZwpTabletPadDialV2;
}

/// Surface `data_map` marker enforcing that a cursor `wl_surface` may only
/// ever be bound to a single `zwp_tablet_tool_v2` resource.
struct TabletToolCursorOwner(ObjectId);

/// Per-resource user data for `zwp_tablet_seat_v2` (`None` when initialized
/// inert on a dead or foreign `wl_seat`).
pub struct TabletSeatResourceData {
    handle: Option<TabletSeatHandle>,
}

impl TabletSeatResourceData {
    const fn live(handle: TabletSeatHandle) -> Self {
        Self {
            handle: Some(handle),
        }
    }

    const fn inert() -> Self {
        Self { handle: None }
    }
}

/// Per-resource user data for `zwp_tablet_v2`.
pub struct TabletResourceData {
    id: TabletId,
    handle: TabletResourceHandle,
}

/// Per-resource user data for `zwp_tablet_tool_v2`.
pub struct TabletToolResourceData {
    pub(crate) id: TabletToolId,
    handle: ToolResourceHandle,
}

/// Per-resource user data for `zwp_tablet_pad_v2`.
pub struct TabletPadResourceData {
    id: TabletPadId,
    handle: PadResourceHandle,
}

/// Per-resource user data for `zwp_tablet_pad_group_v2`.
pub struct TabletPadGroupResourceData {
    pad_id: TabletPadId,
    pad_handle: PadResourceHandle,
    group_idx: u32,
    handle: GroupResourceHandle,
}

/// Per-resource user data for `zwp_tablet_pad_ring_v2`.
pub struct TabletPadRingResourceData {
    pad_id: TabletPadId,
    pad_handle: PadResourceHandle,
    group_idx: u32,
    ring_idx: u32,
    handle: RingResourceHandle,
}

/// Per-resource user data for `zwp_tablet_pad_strip_v2`.
pub struct TabletPadStripResourceData {
    pad_id: TabletPadId,
    pad_handle: PadResourceHandle,
    group_idx: u32,
    strip_idx: u32,
    handle: StripResourceHandle,
}

/// Per-resource user data for `zwp_tablet_pad_dial_v2`.
pub struct TabletPadDialResourceData {
    pad_id: TabletPadId,
    pad_handle: PadResourceHandle,
    group_idx: u32,
    dial_idx: u32,
    handle: DialResourceHandle,
}

struct WaylandTabletEmitter<'a> {
    dh: &'a DisplayHandle,
}

impl<'a> WaylandTabletEmitter<'a> {
    const fn new(dh: &'a DisplayHandle) -> Self {
        Self { dh }
    }
}

impl TabletEmitter<ServerWaylandTabletResources> for WaylandTabletEmitter<'_> {
    fn create_tablet(
        &mut self,
        client: &Client,
        id: TabletId,
        handle: TabletResourceHandle,
        version: u32,
    ) -> Option<ZwpTabletV2> {
        client
            .create_resource::<ZwpTabletV2, _, WprsServerState>(
                self.dh,
                version,
                TabletResourceData { id, handle },
            )
            .ok()
    }

    fn emit_tablet_descriptor(
        &mut self,
        seat: &ZwpTabletSeatV2,
        tablet: &ZwpTabletV2,
        version: u32,
        desc: &TabletDescriptor,
    ) {
        if !seat.is_alive() || !tablet.is_alive() {
            return;
        }
        seat.tablet_added(tablet);
        if let Some(name) = &desc.name {
            tablet.name(name.clone());
        }
        if let Some((vid, pid)) = desc.vid_pid {
            tablet.id(vid, pid);
        }
        for path in &desc.paths {
            tablet.path(path.clone());
        }
        if supports_tablet_bustype(version)
            && let Some(bustype) = desc.bustype
        {
            tablet.bustype(bustype.into_smithay());
        }
        tablet.done();
    }

    fn emit_tablet_removed(&mut self, tablet: &ZwpTabletV2) {
        if tablet.is_alive() {
            tablet.removed();
        }
    }

    fn create_tool(
        &mut self,
        client: &Client,
        id: TabletToolId,
        handle: ToolResourceHandle,
        version: u32,
    ) -> Option<ZwpTabletToolV2> {
        client
            .create_resource::<ZwpTabletToolV2, _, WprsServerState>(
                self.dh,
                version,
                TabletToolResourceData { id, handle },
            )
            .ok()
    }

    fn emit_tool_descriptor(
        &mut self,
        seat: &ZwpTabletSeatV2,
        tool: &ZwpTabletToolV2,
        desc: &TabletToolDescriptor,
    ) {
        if !seat.is_alive() || !tool.is_alive() {
            return;
        }
        seat.tool_added(tool);
        if let Some(tool_type) = desc.tool_type {
            tool._type(tool_type.into_smithay());
        }
        if let Some(serial) = desc.hardware_serial {
            tool.hardware_serial((serial >> 32) as u32, serial as u32);
        }
        if let Some(hw_id) = desc.hardware_id_wacom {
            tool.hardware_id_wacom((hw_id >> 32) as u32, hw_id as u32);
        }
        for &cap in &desc.capabilities {
            tool.capability(cap.into_smithay());
        }
        tool.done();
    }

    fn emit_tool_removed(&mut self, tool: &ZwpTabletToolV2) {
        if tool.is_alive() {
            tool.removed();
        }
    }

    fn emit_tool_proximity_in(
        &mut self,
        tool: &ZwpTabletToolV2,
        serial: u32,
        tablet: &ZwpTabletV2,
        surface: &WlSurface,
    ) {
        if tool.is_alive() && tablet.is_alive() && surface.is_alive() {
            tool.proximity_in(serial, tablet, surface);
        }
    }

    fn emit_tool_proximity_out(&mut self, tool: &ZwpTabletToolV2) {
        if tool.is_alive() {
            tool.proximity_out();
        }
    }

    fn emit_tool_down(&mut self, tool: &ZwpTabletToolV2, serial: u32) {
        if tool.is_alive() {
            tool.down(serial);
        }
    }

    fn emit_tool_up(&mut self, tool: &ZwpTabletToolV2) {
        if tool.is_alive() {
            tool.up();
        }
    }

    fn emit_tool_motion(&mut self, tool: &ZwpTabletToolV2, x: f64, y: f64) {
        if tool.is_alive() {
            tool.motion(x, y);
        }
    }

    fn emit_tool_pressure(&mut self, tool: &ZwpTabletToolV2, pressure: u32) {
        if tool.is_alive() {
            tool.pressure(pressure);
        }
    }

    fn emit_tool_distance(&mut self, tool: &ZwpTabletToolV2, distance: u32) {
        if tool.is_alive() {
            tool.distance(distance);
        }
    }

    fn emit_tool_tilt(&mut self, tool: &ZwpTabletToolV2, tilt_x: f64, tilt_y: f64) {
        if tool.is_alive() {
            tool.tilt(tilt_x, tilt_y);
        }
    }

    fn emit_tool_rotation(&mut self, tool: &ZwpTabletToolV2, degrees: f64) {
        if tool.is_alive() {
            tool.rotation(degrees);
        }
    }

    fn emit_tool_slider(&mut self, tool: &ZwpTabletToolV2, position: i32) {
        if tool.is_alive() {
            tool.slider(position);
        }
    }

    fn emit_tool_wheel(&mut self, tool: &ZwpTabletToolV2, degrees: f64, clicks: i32) {
        if tool.is_alive() {
            tool.wheel(degrees, clicks);
        }
    }

    fn emit_tool_button(
        &mut self,
        tool: &ZwpTabletToolV2,
        serial: u32,
        button: u32,
        state: TabletButtonState,
    ) {
        if tool.is_alive() {
            tool.button(serial, button, state.into_smithay());
        }
    }

    fn emit_tool_frame(&mut self, tool: &ZwpTabletToolV2, time: u32) {
        if tool.is_alive() {
            tool.frame(time);
        }
    }

    fn create_pad(
        &mut self,
        client: &Client,
        id: TabletPadId,
        handle: PadResourceHandle,
        version: u32,
    ) -> Option<ZwpTabletPadV2> {
        client
            .create_resource::<ZwpTabletPadV2, _, WprsServerState>(
                self.dh,
                version,
                TabletPadResourceData { id, handle },
            )
            .ok()
    }

    fn create_pad_group(
        &mut self,
        client: &Client,
        pad_id: TabletPadId,
        pad_handle: PadResourceHandle,
        group_idx: u32,
        handle: GroupResourceHandle,
        version: u32,
    ) -> Option<ZwpTabletPadGroupV2> {
        client
            .create_resource::<ZwpTabletPadGroupV2, _, WprsServerState>(
                self.dh,
                version,
                TabletPadGroupResourceData {
                    pad_id,
                    pad_handle,
                    group_idx,
                    handle,
                },
            )
            .ok()
    }

    fn create_pad_ring(
        &mut self,
        client: &Client,
        pad_id: TabletPadId,
        pad_handle: PadResourceHandle,
        group_idx: u32,
        ring_idx: u32,
        handle: RingResourceHandle,
        version: u32,
    ) -> Option<ZwpTabletPadRingV2> {
        client
            .create_resource::<ZwpTabletPadRingV2, _, WprsServerState>(
                self.dh,
                version,
                TabletPadRingResourceData {
                    pad_id,
                    pad_handle,
                    group_idx,
                    ring_idx,
                    handle,
                },
            )
            .ok()
    }

    fn create_pad_strip(
        &mut self,
        client: &Client,
        pad_id: TabletPadId,
        pad_handle: PadResourceHandle,
        group_idx: u32,
        strip_idx: u32,
        handle: StripResourceHandle,
        version: u32,
    ) -> Option<ZwpTabletPadStripV2> {
        client
            .create_resource::<ZwpTabletPadStripV2, _, WprsServerState>(
                self.dh,
                version,
                TabletPadStripResourceData {
                    pad_id,
                    pad_handle,
                    group_idx,
                    strip_idx,
                    handle,
                },
            )
            .ok()
    }

    fn create_pad_dial(
        &mut self,
        client: &Client,
        pad_id: TabletPadId,
        pad_handle: PadResourceHandle,
        group_idx: u32,
        dial_idx: u32,
        handle: DialResourceHandle,
        version: u32,
    ) -> Option<ZwpTabletPadDialV2> {
        client
            .create_resource::<ZwpTabletPadDialV2, _, WprsServerState>(
                self.dh,
                version,
                TabletPadDialResourceData {
                    pad_id,
                    pad_handle,
                    group_idx,
                    dial_idx,
                    handle,
                },
            )
            .ok()
    }

    fn emit_pad_added(&mut self, seat: &ZwpTabletSeatV2, pad: &ZwpTabletPadV2) {
        if seat.is_alive() && pad.is_alive() {
            seat.pad_added(pad);
        }
    }

    fn emit_pad_group_added(&mut self, pad: &ZwpTabletPadV2, group: &ZwpTabletPadGroupV2) {
        if pad.is_alive() && group.is_alive() {
            pad.group(group);
        }
    }

    fn emit_pad_group_buttons(&mut self, group: &ZwpTabletPadGroupV2, buttons: &[u32]) {
        if group.is_alive() {
            group.buttons(encode_u32_array(buttons));
        }
    }

    fn emit_pad_group_ring(&mut self, group: &ZwpTabletPadGroupV2, ring: &ZwpTabletPadRingV2) {
        if group.is_alive() && ring.is_alive() {
            group.ring(ring);
        }
    }

    fn emit_pad_group_strip(&mut self, group: &ZwpTabletPadGroupV2, strip: &ZwpTabletPadStripV2) {
        if group.is_alive() && strip.is_alive() {
            group.strip(strip);
        }
    }

    fn emit_pad_group_dial(&mut self, group: &ZwpTabletPadGroupV2, dial: &ZwpTabletPadDialV2) {
        if group.is_alive() && dial.is_alive() {
            group.dial(dial);
        }
    }

    fn emit_pad_group_modes(&mut self, group: &ZwpTabletPadGroupV2, modes: u32) {
        if group.is_alive() {
            group.modes(modes);
        }
    }

    fn emit_pad_group_done(&mut self, group: &ZwpTabletPadGroupV2) {
        if group.is_alive() {
            group.done();
        }
    }

    fn emit_pad_path(&mut self, pad: &ZwpTabletPadV2, path: &str) {
        if pad.is_alive() {
            pad.path(path.to_owned());
        }
    }

    fn emit_pad_buttons(&mut self, pad: &ZwpTabletPadV2, buttons: u32) {
        if pad.is_alive() {
            pad.buttons(buttons);
        }
    }

    fn emit_pad_done(&mut self, pad: &ZwpTabletPadV2) {
        if pad.is_alive() {
            pad.done();
        }
    }

    fn emit_pad_removed(&mut self, pad: &ZwpTabletPadV2) {
        if pad.is_alive() {
            pad.removed();
        }
    }

    fn emit_pad_enter(
        &mut self,
        pad: &ZwpTabletPadV2,
        serial: u32,
        tablet: &ZwpTabletV2,
        surface: &WlSurface,
    ) {
        if pad.is_alive() && tablet.is_alive() && surface.is_alive() {
            pad.enter(serial, tablet, surface);
        }
    }

    fn emit_pad_leave(&mut self, pad: &ZwpTabletPadV2, serial: u32, surface: &WlSurface) {
        if pad.is_alive() {
            pad.leave(serial, surface);
        }
    }

    fn emit_pad_button(
        &mut self,
        pad: &ZwpTabletPadV2,
        time: u32,
        button: u32,
        state: TabletButtonState,
    ) {
        if pad.is_alive() {
            pad.button(time, button, state.into_smithay());
        }
    }

    fn emit_pad_group_mode_switch(
        &mut self,
        group: &ZwpTabletPadGroupV2,
        time: u32,
        serial: u32,
        mode: u32,
    ) {
        if group.is_alive() {
            group.mode_switch(time, serial, mode);
        }
    }

    fn emit_pad_ring_source(&mut self, ring: &ZwpTabletPadRingV2, source: TabletPadSource) {
        if ring.is_alive() {
            ring.source(source.into_smithay());
        }
    }

    fn emit_pad_ring_angle(&mut self, ring: &ZwpTabletPadRingV2, degrees: f64) {
        if ring.is_alive() {
            ring.angle(degrees);
        }
    }

    fn emit_pad_ring_stop(&mut self, ring: &ZwpTabletPadRingV2) {
        if ring.is_alive() {
            ring.stop();
        }
    }

    fn emit_pad_ring_frame(&mut self, ring: &ZwpTabletPadRingV2, time: u32) {
        if ring.is_alive() {
            ring.frame(time);
        }
    }

    fn emit_pad_strip_source(&mut self, strip: &ZwpTabletPadStripV2, source: TabletPadSource) {
        if strip.is_alive() {
            strip.source(source.into_smithay());
        }
    }

    fn emit_pad_strip_position(&mut self, strip: &ZwpTabletPadStripV2, position: u32) {
        if strip.is_alive() {
            strip.position(position);
        }
    }

    fn emit_pad_strip_stop(&mut self, strip: &ZwpTabletPadStripV2) {
        if strip.is_alive() {
            strip.stop();
        }
    }

    fn emit_pad_strip_frame(&mut self, strip: &ZwpTabletPadStripV2, time: u32) {
        if strip.is_alive() {
            strip.frame(time);
        }
    }

    fn emit_pad_dial_delta(&mut self, dial: &ZwpTabletPadDialV2, value120: i32) {
        if dial.is_alive() {
            dial.delta(value120);
        }
    }

    fn emit_pad_dial_frame(&mut self, dial: &ZwpTabletPadDialV2, time: u32) {
        if dial.is_alive() {
            dial.frame(time);
        }
    }

    fn next_synthetic_serial(&mut self) -> u32 {
        SERIAL_COUNTER.next_serial().into()
    }
}

// TODO: Re-evaluate Smithay's `TabletManagerState` / `TabletSeat` once upstream
// Smithay adds:
// 1. `zwp_tablet_pad_v2`, `group`, `ring`, `strip`, and v2 `dial` + `bustype`
//    support (`MANAGER_VERSION` is pinned to v1 and pads are unsupported),
// 2. Non-panicking dead/foreign `wl_seat` handling in `get_tablet_seat` (currently
//    unwraps `Seat::from_resource(&seat)` and `create_resource`),
// 3. Lossless descriptors (fixing swapped `id(pid, vid)`, multi-path tablets,
//    optional `hardware_serial`/`hardware_id_wacom`, `Type::Finger`, and ID-keyed
//    device tables instead of descriptor-equality maps),
// 4. Exact raw axis forwarding (`u32`/`i32` without `f64 * 65535.0` truncation),
//    per-tool cursor role exclusivity, explicit `removed` ordering before drop,
//    and `SerialMap`-compatible `set_cursor`/`set_feedback` hooks (note:
//    `WprsCursorShapeManagerState` currently serves `wp_cursor_shape_v1` so
//    `get_tablet_tool_v2` works with `TabletToolResourceData` instead of
//    Smithay's `TabletToolUserData`).
/// Server-side `zwp_tablet_manager_v2` (v1 & v2) global and device registry.
pub struct TabletManagerState {
    _global: GlobalId,
    registry: ServerTabletRegistry<ServerWaylandTabletResources>,
}

impl TabletManagerState {
    pub fn new(dh: &DisplayHandle) -> Self {
        let global = dh.create_global::<WprsServerState, ZwpTabletManagerV2, _>(
            MAX_TABLET_MANAGER_VERSION,
            (),
        );
        Self {
            _global: global,
            registry: ServerTabletRegistry::new(),
        }
    }

    pub fn seat_count(&self) -> usize {
        self.registry.seat_count()
    }

    pub fn tablet_count(&self) -> usize {
        self.registry.tablet_count()
    }

    pub fn tool_count(&self) -> usize {
        self.registry.tool_count()
    }

    pub fn pad_count(&self) -> usize {
        self.registry.pad_count()
    }

    pub(crate) fn client_has_tool_focus(&self, client: &Client) -> bool {
        self.registry
            .client_has_tool_focus(client, Resource::is_alive)
    }

    pub(crate) fn client_has_pad_focus(&self, client: &Client) -> bool {
        self.registry
            .client_has_pad_focus(client, Resource::is_alive)
    }

    pub(crate) fn grab_location_for_serial(
        &self,
        serial: u32,
        matches_surface: impl Fn(&WlSurface) -> bool,
    ) -> Option<(f64, f64)> {
        self.registry
            .grab_location_for_serial(serial, matches_surface)
    }
}

fn validate_seat(state: &WprsServerState, seat: &WlSeat) -> bool {
    if !seat.is_alive() {
        return false;
    }
    let valid = Seat::<WprsServerState>::from_resource(seat).is_some_and(|s| s == state.seat);
    if !valid {
        warn!("Ignoring zwp_tablet_manager_v2.get_tablet_seat for unknown wl_seat.");
    }
    valid
}

impl WprsServerState {
    fn handle_tablet_tool_set_cursor(
        &mut self,
        client: &Client,
        tool: &ZwpTabletToolV2,
        tool_id: TabletToolId,
        serial: u32,
        surface: Option<WlSurface>,
        hotspot_x: i32,
        hotspot_y: i32,
    ) {
        if !self
            .tablet_manager_state
            .registry
            .validate_set_cursor(tool_id, client, serial)
        {
            return;
        }
        let cursor = match surface {
            Some(surface) => {
                if !surface.is_alive() {
                    return;
                }
                if compositor::give_role(&surface, TABLET_TOOL_CURSOR_ROLE).is_err()
                    && compositor::get_role(&surface) != Some(TABLET_TOOL_CURSOR_ROLE)
                {
                    tool.post_error(
                        zwp_tablet_tool_v2::Error::Role,
                        "Given wl_surface has another role.",
                    );
                    return;
                }
                let tool_obj_id = tool.id();
                let owned_by_other = compositor::with_states(&surface, |states| {
                    let owner = states.data_map.insert_if_missing_threadsafe(|| {
                        TabletToolCursorOwner(tool_obj_id.clone())
                    });
                    if !owner {
                        states
                            .data_map
                            .get::<TabletToolCursorOwner>()
                            .is_some_and(|existing| existing.0 != tool_obj_id)
                    } else {
                        false
                    }
                });
                if owned_by_other {
                    tool.post_error(
                        zwp_tablet_tool_v2::Error::Role,
                        "Given wl_surface was already used as cursor for another tablet tool.",
                    );
                    return;
                }

                let Ok(client_surface) = ClientSurface::from_surface(&surface).log(loc!()) else {
                    return;
                };
                if self.insert_surface(&surface).log(loc!()).is_err() {
                    return;
                }
                compositor::with_states(&surface, |surface_data| {
                    let mut tracked = surface_data
                        .data_map
                        .get::<LockedSurfaceState>()
                        .expect("surfaces in object_map have LockedSurfaceState")
                        .0
                        .lock()
                        .unwrap();
                    tracked.state.role = Some(Role::Cursor(Point {
                        x: hotspot_x,
                        y: hotspot_y,
                    }));
                    tracked.dirty = true;
                });
                self.sync_surface_if_unsynced(&surface);

                Some(TabletCursorSurface {
                    surface: client_surface,
                    hotspot: Point {
                        x: hotspot_x,
                        y: hotspot_y,
                    },
                })
            },
            None => None,
        };

        let client_id = ClientId::from_client(client);
        let Some(host_serial) = self
            .active_session()
            .and_then(|session| {
                session
                    .serial_map
                    .get_for_client(Serial::from(serial), client_id)
            })
            .filter(|entry| entry.kind == SerialKind::TabletToolProximity)
            .map(|entry| entry.host_serial)
        else {
            debug!(
                serial,
                tool = tool_id.0,
                "Ignoring tablet tool set_cursor with unknown host serial.",
            );
            return;
        };
        if self.is_connected() {
            self.serializer
                .writer()
                .send(SendType::Object(Request::Tablet(
                    TabletRequest::SetCursor {
                        tool: tool_id,
                        serial: host_serial,
                        cursor,
                    },
                )));
        }
    }

    pub(crate) fn handle_tablet_tool_set_cursor_shape(
        &mut self,
        client: &Client,
        tool_id: TabletToolId,
        serial: u32,
        shape: CursorShape,
    ) {
        if !self
            .tablet_manager_state
            .registry
            .validate_set_cursor(tool_id, client, serial)
        {
            return;
        }
        let client_id = ClientId::from_client(client);
        let Some(host_serial) = self
            .active_session()
            .and_then(|session| {
                session
                    .serial_map
                    .get_for_client(Serial::from(serial), client_id)
            })
            .filter(|entry| entry.kind == SerialKind::TabletToolProximity)
            .map(|entry| entry.host_serial)
        else {
            debug!(
                serial,
                tool = tool_id.0,
                "Ignoring tablet tool set_cursor_shape with unknown host serial.",
            );
            return;
        };
        if self.is_connected() {
            self.serializer
                .writer()
                .send(SendType::Object(Request::Tablet(
                    TabletRequest::SetCursorShape {
                        tool: tool_id,
                        serial: host_serial,
                        shape,
                    },
                )));
        }
    }

    fn handle_tablet_set_feedback(
        &mut self,
        client: &Client,
        pad_id: TabletPadId,
        target: TabletFeedbackTarget,
        description: String,
        serial: u32,
    ) {
        if !is_valid_wayland_string(&description) {
            warn!(
                pad = pad_id.0,
                "Ignoring tablet set_feedback containing interior NUL byte.",
            );
            return;
        }
        if !self
            .tablet_manager_state
            .registry
            .validate_set_feedback(pad_id, client, target, serial)
        {
            return;
        }
        let client_id = ClientId::from_client(client);
        let Some(host_serial) = self
            .active_session()
            .and_then(|session| {
                session
                    .serial_map
                    .get_for_client(Serial::from(serial), client_id)
            })
            .filter(|entry| {
                matches!(
                    entry.kind,
                    SerialKind::TabletPadEnter | SerialKind::TabletPadModeSwitch
                )
            })
            .map(|entry| entry.host_serial)
        else {
            debug!(
                serial,
                pad = pad_id.0,
                "Ignoring tablet set_feedback with unknown host serial.",
            );
            return;
        };
        if self.is_connected() {
            self.serializer
                .writer()
                .send(SendType::Object(Request::Tablet(
                    TabletRequest::SetFeedback {
                        pad: pad_id,
                        target,
                        description,
                        serial: host_serial,
                    },
                )));
        }
    }

    pub(crate) fn on_tablet_surface_destroyed(
        &mut self,
        surface: &WlSurface,
        surface_id: WlSurfaceId,
    ) {
        let mut emitter = WaylandTabletEmitter::new(&self.dh);
        self.tablet_manager_state
            .registry
            .on_surface_destroyed(surface_id, surface, &mut emitter);
    }

    pub(crate) fn on_tablet_session_locked(&mut self) {
        let mut emitter = WaylandTabletEmitter::new(&self.dh);
        self.tablet_manager_state
            .registry
            .on_session_locked(&mut emitter);
    }

    pub(crate) fn on_tablet_disconnected(&mut self) {
        let mut emitter = WaylandTabletEmitter::new(&self.dh);
        self.tablet_manager_state
            .registry
            .on_wprsc_disconnected(&mut emitter);
    }

    #[instrument(skip_all, level = "debug")]
    pub(crate) fn handle_tablet_event(&mut self, event: TabletEvent) -> Result<()> {
        if !event.is_valid() {
            warn!("Ignoring invalid tablet event from wprsc.");
            return Ok(());
        }
        let session_locked = self.session_ref().session_locked;
        match event {
            TabletEvent::TabletAdded { id, descriptor } => {
                let mut emitter = WaylandTabletEmitter::new(&self.dh);
                self.tablet_manager_state
                    .registry
                    .on_tablet_added(id, descriptor, &mut emitter);
            },
            TabletEvent::TabletRemoved(id) => {
                let mut emitter = WaylandTabletEmitter::new(&self.dh);
                self.tablet_manager_state
                    .registry
                    .on_tablet_removed(id, &mut emitter);
            },
            TabletEvent::ToolAdded { id, descriptor } => {
                let mut emitter = WaylandTabletEmitter::new(&self.dh);
                self.tablet_manager_state
                    .registry
                    .on_tool_added(id, descriptor, &mut emitter);
            },
            TabletEvent::ToolRemoved(id) => {
                let mut emitter = WaylandTabletEmitter::new(&self.dh);
                self.tablet_manager_state
                    .registry
                    .on_tool_removed(id, &mut emitter);
            },
            TabletEvent::PadAdded { id, descriptor } => {
                let mut emitter = WaylandTabletEmitter::new(&self.dh);
                self.tablet_manager_state
                    .registry
                    .on_pad_added(id, descriptor, &mut emitter);
            },
            TabletEvent::PadRemoved(id) => {
                let mut emitter = WaylandTabletEmitter::new(&self.dh);
                self.tablet_manager_state
                    .registry
                    .on_pad_removed(id, &mut emitter);
            },
            TabletEvent::PadGroupButtons {
                pad,
                group,
                buttons,
            } => {
                let mut emitter = WaylandTabletEmitter::new(&self.dh);
                self.tablet_manager_state.registry.on_pad_group_buttons(
                    pad,
                    group,
                    buttons,
                    &mut emitter,
                );
            },
            TabletEvent::ToolProximityIn {
                tool,
                tablet,
                surface_id,
                serial,
            } => {
                if session_locked {
                    return Ok(());
                }
                let Ok((_, client, surface)) = self.object_client_surface_from_id(&surface_id)
                else {
                    debug!(
                        surface = surface_id.0,
                        "Ignoring tablet tool proximity_in for unknown surface.",
                    );
                    return Ok(());
                };
                if !surface.is_alive() {
                    return Ok(());
                }
                let server_serial: u32 = self
                    .session_mut()
                    .serial_map
                    .insert(
                        ClientId::from_client(&client),
                        SerialKind::TabletToolProximity,
                        serial,
                    )
                    .into();
                let mut emitter = WaylandTabletEmitter::new(&self.dh);
                self.tablet_manager_state.registry.on_tool_proximity_in(
                    tool,
                    tablet,
                    client,
                    surface_id,
                    surface,
                    server_serial,
                    &mut emitter,
                );
            },
            TabletEvent::ToolProximityOut { tool } => {
                let mut emitter = WaylandTabletEmitter::new(&self.dh);
                self.tablet_manager_state
                    .registry
                    .on_tool_proximity_out(tool, &mut emitter);
            },
            TabletEvent::ToolDown { tool, serial } => {
                if session_locked {
                    return Ok(());
                }
                let focused_client_id = self
                    .tablet_manager_state
                    .registry
                    .tool_focused_client(tool)
                    .map(ClientId::from_client);
                let server_serial: u32 = match focused_client_id {
                    Some(cid) => self
                        .session_mut()
                        .serial_map
                        .insert(cid, SerialKind::TabletToolDown, serial)
                        .into(),
                    None => SERIAL_COUNTER.next_serial().into(),
                };
                let mut emitter = WaylandTabletEmitter::new(&self.dh);
                self.tablet_manager_state
                    .registry
                    .on_tool_down(tool, server_serial, &mut emitter);
            },
            TabletEvent::ToolUp { tool } => {
                let mut emitter = WaylandTabletEmitter::new(&self.dh);
                self.tablet_manager_state
                    .registry
                    .on_tool_up(tool, &mut emitter);
            },
            TabletEvent::ToolMotion { tool, position } => {
                if session_locked {
                    return Ok(());
                }
                let mut emitter = WaylandTabletEmitter::new(&self.dh);
                self.tablet_manager_state.registry.on_tool_motion(
                    tool,
                    position.x,
                    position.y,
                    &mut emitter,
                );
            },
            TabletEvent::ToolPressure { tool, pressure } => {
                if session_locked {
                    return Ok(());
                }
                let mut emitter = WaylandTabletEmitter::new(&self.dh);
                self.tablet_manager_state
                    .registry
                    .on_tool_pressure(tool, pressure, &mut emitter);
            },
            TabletEvent::ToolDistance { tool, distance } => {
                if session_locked {
                    return Ok(());
                }
                let mut emitter = WaylandTabletEmitter::new(&self.dh);
                self.tablet_manager_state
                    .registry
                    .on_tool_distance(tool, distance, &mut emitter);
            },
            TabletEvent::ToolTilt {
                tool,
                tilt_x,
                tilt_y,
            } => {
                if session_locked {
                    return Ok(());
                }
                let mut emitter = WaylandTabletEmitter::new(&self.dh);
                self.tablet_manager_state
                    .registry
                    .on_tool_tilt(tool, tilt_x, tilt_y, &mut emitter);
            },
            TabletEvent::ToolRotation { tool, degrees } => {
                if session_locked {
                    return Ok(());
                }
                let mut emitter = WaylandTabletEmitter::new(&self.dh);
                self.tablet_manager_state
                    .registry
                    .on_tool_rotation(tool, degrees, &mut emitter);
            },
            TabletEvent::ToolSlider { tool, position } => {
                if session_locked {
                    return Ok(());
                }
                let mut emitter = WaylandTabletEmitter::new(&self.dh);
                self.tablet_manager_state
                    .registry
                    .on_tool_slider(tool, position, &mut emitter);
            },
            TabletEvent::ToolWheel {
                tool,
                degrees,
                clicks,
            } => {
                if session_locked {
                    return Ok(());
                }
                let mut emitter = WaylandTabletEmitter::new(&self.dh);
                self.tablet_manager_state.registry.on_tool_wheel(
                    tool,
                    degrees,
                    clicks,
                    &mut emitter,
                );
            },
            TabletEvent::ToolButton {
                tool,
                serial,
                button,
                state,
            } => {
                if session_locked && state == TabletButtonState::Pressed {
                    return Ok(());
                }
                let focused_client_id = self
                    .tablet_manager_state
                    .registry
                    .tool_focused_client(tool)
                    .map(ClientId::from_client);
                let server_serial: u32 = match (serial, focused_client_id) {
                    (Some(host_serial), Some(cid)) => self
                        .session_mut()
                        .serial_map
                        .insert(cid, SerialKind::TabletToolButton, host_serial)
                        .into(),
                    _ => SERIAL_COUNTER.next_serial().into(),
                };
                let mut emitter = WaylandTabletEmitter::new(&self.dh);
                self.tablet_manager_state.registry.on_tool_button(
                    tool,
                    server_serial,
                    button,
                    state,
                    &mut emitter,
                );
            },
            TabletEvent::ToolFrame { tool, time } => {
                let mut emitter = WaylandTabletEmitter::new(&self.dh);
                self.tablet_manager_state
                    .registry
                    .on_tool_frame(tool, time, &mut emitter);
            },
            TabletEvent::PadEnter {
                pad,
                tablet,
                surface_id,
                serial,
            } => {
                if session_locked {
                    return Ok(());
                }
                let Ok((_, client, surface)) = self.object_client_surface_from_id(&surface_id)
                else {
                    debug!(
                        surface = surface_id.0,
                        "Ignoring tablet pad enter for unknown surface.",
                    );
                    return Ok(());
                };
                if !surface.is_alive() {
                    return Ok(());
                }
                let server_serial: u32 = self
                    .session_mut()
                    .serial_map
                    .insert(
                        ClientId::from_client(&client),
                        SerialKind::TabletPadEnter,
                        serial,
                    )
                    .into();
                let mut emitter = WaylandTabletEmitter::new(&self.dh);
                self.tablet_manager_state.registry.on_pad_enter(
                    pad,
                    tablet,
                    client,
                    surface_id,
                    surface,
                    server_serial,
                    &mut emitter,
                );
            },
            TabletEvent::PadLeave { pad, serial } => {
                let focused_client_id = self
                    .tablet_manager_state
                    .registry
                    .pad_focused_client(pad)
                    .map(ClientId::from_client);
                let server_serial: Option<u32> = serial.map(|s| match focused_client_id {
                    Some(cid) => self
                        .session_mut()
                        .serial_map
                        .insert(cid, SerialKind::TabletPadLeave, s)
                        .into(),
                    None => SERIAL_COUNTER.next_serial().into(),
                });
                let mut emitter = WaylandTabletEmitter::new(&self.dh);
                self.tablet_manager_state
                    .registry
                    .on_pad_leave(pad, server_serial, &mut emitter);
            },
            TabletEvent::PadButton {
                pad,
                time,
                button,
                state,
            } => {
                if session_locked && state == TabletButtonState::Pressed {
                    return Ok(());
                }
                let mut emitter = WaylandTabletEmitter::new(&self.dh);
                self.tablet_manager_state.registry.on_pad_button(
                    pad,
                    time,
                    button,
                    state,
                    &mut emitter,
                );
            },
            TabletEvent::PadGroupModeSwitch {
                pad,
                group,
                time,
                serial,
                mode,
            } => {
                if session_locked {
                    return Ok(());
                }
                let focused_client_id = self
                    .tablet_manager_state
                    .registry
                    .pad_focused_client(pad)
                    .map(ClientId::from_client);
                let server_serial: u32 = match focused_client_id {
                    Some(cid) => self
                        .session_mut()
                        .serial_map
                        .insert(cid, SerialKind::TabletPadModeSwitch, serial)
                        .into(),
                    None => SERIAL_COUNTER.next_serial().into(),
                };
                let mut emitter = WaylandTabletEmitter::new(&self.dh);
                self.tablet_manager_state.registry.on_pad_group_mode_switch(
                    pad,
                    group,
                    time,
                    server_serial,
                    mode,
                    &mut emitter,
                );
            },
            TabletEvent::PadRingSource {
                pad,
                group,
                ring,
                source,
            } => {
                if session_locked {
                    return Ok(());
                }
                let mut emitter = WaylandTabletEmitter::new(&self.dh);
                self.tablet_manager_state.registry.on_pad_ring_source(
                    pad,
                    group,
                    ring,
                    source,
                    &mut emitter,
                );
            },
            TabletEvent::PadRingAngle {
                pad,
                group,
                ring,
                degrees,
            } => {
                if session_locked {
                    return Ok(());
                }
                let mut emitter = WaylandTabletEmitter::new(&self.dh);
                self.tablet_manager_state.registry.on_pad_ring_angle(
                    pad,
                    group,
                    ring,
                    degrees,
                    &mut emitter,
                );
            },
            TabletEvent::PadRingStop { pad, group, ring } => {
                let mut emitter = WaylandTabletEmitter::new(&self.dh);
                self.tablet_manager_state
                    .registry
                    .on_pad_ring_stop(pad, group, ring, &mut emitter);
            },
            TabletEvent::PadRingFrame {
                pad,
                group,
                ring,
                time,
            } => {
                let mut emitter = WaylandTabletEmitter::new(&self.dh);
                self.tablet_manager_state.registry.on_pad_ring_frame(
                    pad,
                    group,
                    ring,
                    time,
                    &mut emitter,
                );
            },
            TabletEvent::PadStripSource {
                pad,
                group,
                strip,
                source,
            } => {
                if session_locked {
                    return Ok(());
                }
                let mut emitter = WaylandTabletEmitter::new(&self.dh);
                self.tablet_manager_state.registry.on_pad_strip_source(
                    pad,
                    group,
                    strip,
                    source,
                    &mut emitter,
                );
            },
            TabletEvent::PadStripPosition {
                pad,
                group,
                strip,
                position,
            } => {
                if session_locked {
                    return Ok(());
                }
                let mut emitter = WaylandTabletEmitter::new(&self.dh);
                self.tablet_manager_state.registry.on_pad_strip_position(
                    pad,
                    group,
                    strip,
                    position,
                    &mut emitter,
                );
            },
            TabletEvent::PadStripStop { pad, group, strip } => {
                let mut emitter = WaylandTabletEmitter::new(&self.dh);
                self.tablet_manager_state.registry.on_pad_strip_stop(
                    pad,
                    group,
                    strip,
                    &mut emitter,
                );
            },
            TabletEvent::PadStripFrame {
                pad,
                group,
                strip,
                time,
            } => {
                let mut emitter = WaylandTabletEmitter::new(&self.dh);
                self.tablet_manager_state.registry.on_pad_strip_frame(
                    pad,
                    group,
                    strip,
                    time,
                    &mut emitter,
                );
            },
            TabletEvent::PadDialDelta {
                pad,
                group,
                dial,
                value120,
            } => {
                if session_locked {
                    return Ok(());
                }
                let mut emitter = WaylandTabletEmitter::new(&self.dh);
                self.tablet_manager_state.registry.on_pad_dial_delta(
                    pad,
                    group,
                    dial,
                    value120,
                    &mut emitter,
                );
            },
            TabletEvent::PadDialFrame {
                pad,
                group,
                dial,
                time,
            } => {
                let mut emitter = WaylandTabletEmitter::new(&self.dh);
                self.tablet_manager_state.registry.on_pad_dial_frame(
                    pad,
                    group,
                    dial,
                    time,
                    &mut emitter,
                );
            },
        }
        Ok(())
    }
}

impl GlobalDispatch<ZwpTabletManagerV2, ()> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &Client,
        resource: New<ZwpTabletManagerV2>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl Dispatch<ZwpTabletManagerV2, ()> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn request(
        state: &mut Self,
        client: &Client,
        _manager: &ZwpTabletManagerV2,
        request: zwp_tablet_manager_v2::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            zwp_tablet_manager_v2::Request::GetTabletSeat { tablet_seat, seat } => {
                if !validate_seat(state, &seat) {
                    data_init.init(tablet_seat, TabletSeatResourceData::inert());
                    return;
                }
                let handle = state.tablet_manager_state.registry.allocate_seat_handle();
                let resource = data_init.init(tablet_seat, TabletSeatResourceData::live(handle));
                let version = resource.version();
                let mut emitter = WaylandTabletEmitter::new(&state.dh);
                state.tablet_manager_state.registry.add_seat(
                    handle,
                    client.clone(),
                    resource,
                    version,
                    &mut emitter,
                );
            },
            zwp_tablet_manager_v2::Request::Destroy => {},
            _ => {},
        }
    }
}

impl Dispatch<ZwpTabletSeatV2, TabletSeatResourceData> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &ZwpTabletSeatV2,
        request: zwp_tablet_seat_v2::Request,
        data: &TabletSeatResourceData,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        if let zwp_tablet_seat_v2::Request::Destroy = request
            && let Some(handle) = data.handle
        {
            state.tablet_manager_state.registry.remove_seat(handle);
        }
    }

    #[instrument(skip_all, level = "debug")]
    fn destroyed(
        state: &mut Self,
        _client: BackendClientId,
        _resource: &ZwpTabletSeatV2,
        data: &TabletSeatResourceData,
    ) {
        if let Some(handle) = data.handle {
            state.tablet_manager_state.registry.remove_seat(handle);
        }
    }
}

impl Dispatch<ZwpTabletV2, TabletResourceData> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &ZwpTabletV2,
        request: zwp_tablet_v2::Request,
        data: &TabletResourceData,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        if let zwp_tablet_v2::Request::Destroy = request {
            state
                .tablet_manager_state
                .registry
                .remove_tablet_instance(data.id, data.handle);
        }
    }

    #[instrument(skip_all, level = "debug")]
    fn destroyed(
        state: &mut Self,
        _client: BackendClientId,
        _resource: &ZwpTabletV2,
        data: &TabletResourceData,
    ) {
        state
            .tablet_manager_state
            .registry
            .remove_tablet_instance(data.id, data.handle);
    }
}

impl Dispatch<ZwpTabletToolV2, TabletToolResourceData> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn request(
        state: &mut Self,
        client: &Client,
        resource: &ZwpTabletToolV2,
        request: zwp_tablet_tool_v2::Request,
        data: &TabletToolResourceData,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            zwp_tablet_tool_v2::Request::SetCursor {
                serial,
                surface,
                hotspot_x,
                hotspot_y,
            } => {
                state.handle_tablet_tool_set_cursor(
                    client, resource, data.id, serial, surface, hotspot_x, hotspot_y,
                );
            },
            zwp_tablet_tool_v2::Request::Destroy => {
                state
                    .tablet_manager_state
                    .registry
                    .remove_tool_instance(data.id, data.handle);
            },
            _ => {},
        }
    }

    #[instrument(skip_all, level = "debug")]
    fn destroyed(
        state: &mut Self,
        _client: BackendClientId,
        _resource: &ZwpTabletToolV2,
        data: &TabletToolResourceData,
    ) {
        state
            .tablet_manager_state
            .registry
            .remove_tool_instance(data.id, data.handle);
    }
}

impl Dispatch<ZwpTabletPadV2, TabletPadResourceData> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn request(
        state: &mut Self,
        client: &Client,
        _resource: &ZwpTabletPadV2,
        request: zwp_tablet_pad_v2::Request,
        data: &TabletPadResourceData,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            zwp_tablet_pad_v2::Request::SetFeedback {
                button,
                description,
                serial,
            } => {
                state.handle_tablet_set_feedback(
                    client,
                    data.id,
                    TabletFeedbackTarget::Button { button },
                    description,
                    serial,
                );
            },
            zwp_tablet_pad_v2::Request::Destroy => {
                state
                    .tablet_manager_state
                    .registry
                    .remove_pad_instance(data.id, data.handle);
            },
            _ => {},
        }
    }

    #[instrument(skip_all, level = "debug")]
    fn destroyed(
        state: &mut Self,
        _client: BackendClientId,
        _resource: &ZwpTabletPadV2,
        data: &TabletPadResourceData,
    ) {
        state
            .tablet_manager_state
            .registry
            .remove_pad_instance(data.id, data.handle);
    }
}

impl Dispatch<ZwpTabletPadGroupV2, TabletPadGroupResourceData> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &ZwpTabletPadGroupV2,
        request: zwp_tablet_pad_group_v2::Request,
        data: &TabletPadGroupResourceData,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        if let zwp_tablet_pad_group_v2::Request::Destroy = request {
            state.tablet_manager_state.registry.remove_group_instance(
                data.pad_id,
                data.pad_handle,
                data.group_idx,
                data.handle,
            );
        }
    }

    #[instrument(skip_all, level = "debug")]
    fn destroyed(
        state: &mut Self,
        _client: BackendClientId,
        _resource: &ZwpTabletPadGroupV2,
        data: &TabletPadGroupResourceData,
    ) {
        state.tablet_manager_state.registry.remove_group_instance(
            data.pad_id,
            data.pad_handle,
            data.group_idx,
            data.handle,
        );
    }
}

impl Dispatch<ZwpTabletPadRingV2, TabletPadRingResourceData> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn request(
        state: &mut Self,
        client: &Client,
        _resource: &ZwpTabletPadRingV2,
        request: zwp_tablet_pad_ring_v2::Request,
        data: &TabletPadRingResourceData,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            zwp_tablet_pad_ring_v2::Request::SetFeedback {
                description,
                serial,
            } => {
                state.handle_tablet_set_feedback(
                    client,
                    data.pad_id,
                    TabletFeedbackTarget::Ring {
                        group: data.group_idx,
                        ring: data.ring_idx,
                    },
                    description,
                    serial,
                );
            },
            zwp_tablet_pad_ring_v2::Request::Destroy => {
                state.tablet_manager_state.registry.remove_ring_instance(
                    data.pad_id,
                    data.pad_handle,
                    data.group_idx,
                    data.ring_idx,
                    data.handle,
                );
            },
            _ => {},
        }
    }

    #[instrument(skip_all, level = "debug")]
    fn destroyed(
        state: &mut Self,
        _client: BackendClientId,
        _resource: &ZwpTabletPadRingV2,
        data: &TabletPadRingResourceData,
    ) {
        state.tablet_manager_state.registry.remove_ring_instance(
            data.pad_id,
            data.pad_handle,
            data.group_idx,
            data.ring_idx,
            data.handle,
        );
    }
}

impl Dispatch<ZwpTabletPadStripV2, TabletPadStripResourceData> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn request(
        state: &mut Self,
        client: &Client,
        _resource: &ZwpTabletPadStripV2,
        request: zwp_tablet_pad_strip_v2::Request,
        data: &TabletPadStripResourceData,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            zwp_tablet_pad_strip_v2::Request::SetFeedback {
                description,
                serial,
            } => {
                state.handle_tablet_set_feedback(
                    client,
                    data.pad_id,
                    TabletFeedbackTarget::Strip {
                        group: data.group_idx,
                        strip: data.strip_idx,
                    },
                    description,
                    serial,
                );
            },
            zwp_tablet_pad_strip_v2::Request::Destroy => {
                state.tablet_manager_state.registry.remove_strip_instance(
                    data.pad_id,
                    data.pad_handle,
                    data.group_idx,
                    data.strip_idx,
                    data.handle,
                );
            },
            _ => {},
        }
    }

    #[instrument(skip_all, level = "debug")]
    fn destroyed(
        state: &mut Self,
        _client: BackendClientId,
        _resource: &ZwpTabletPadStripV2,
        data: &TabletPadStripResourceData,
    ) {
        state.tablet_manager_state.registry.remove_strip_instance(
            data.pad_id,
            data.pad_handle,
            data.group_idx,
            data.strip_idx,
            data.handle,
        );
    }
}

impl Dispatch<ZwpTabletPadDialV2, TabletPadDialResourceData> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn request(
        state: &mut Self,
        client: &Client,
        _resource: &ZwpTabletPadDialV2,
        request: zwp_tablet_pad_dial_v2::Request,
        data: &TabletPadDialResourceData,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            zwp_tablet_pad_dial_v2::Request::SetFeedback {
                description,
                serial,
            } => {
                state.handle_tablet_set_feedback(
                    client,
                    data.pad_id,
                    TabletFeedbackTarget::Dial {
                        group: data.group_idx,
                        dial: data.dial_idx,
                    },
                    description,
                    serial,
                );
            },
            zwp_tablet_pad_dial_v2::Request::Destroy => {
                state.tablet_manager_state.registry.remove_dial_instance(
                    data.pad_id,
                    data.pad_handle,
                    data.group_idx,
                    data.dial_idx,
                    data.handle,
                );
            },
            _ => {},
        }
    }

    #[instrument(skip_all, level = "debug")]
    fn destroyed(
        state: &mut Self,
        _client: BackendClientId,
        _resource: &ZwpTabletPadDialV2,
        data: &TabletPadDialResourceData,
    ) {
        state.tablet_manager_state.registry.remove_dial_instance(
            data.pad_id,
            data.pad_handle,
            data.group_idx,
            data.dial_idx,
            data.handle,
        );
    }
}

#[cfg(test)]
#[path = "tablet_tests.rs"]
mod tests;

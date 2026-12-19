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

//! Host `zwp_tablet_v2` (v1 & v2) RAII wrappers, pure-Rust descriptor/focus
//! tracker, dynamic registry handlers, and Wayland dispatch for `wprsc`.

use std::collections::BTreeMap;
use std::collections::HashMap;
use std::hash::Hash;

use smithay_client_toolkit::globals::GlobalData;
use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::Dispatch;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::QueueHandle;
use smithay_client_toolkit::reexports::client::WEnum;
use smithay_client_toolkit::reexports::client::backend::ObjectId as SctkObjectId;
use smithay_client_toolkit::reexports::client::event_created_child;
use smithay_client_toolkit::reexports::client::globals::GlobalList;
use smithay_client_toolkit::reexports::client::protocol::wl_seat::WlSeat;
use smithay_client_toolkit::reexports::client::protocol::wl_surface::WlSurface;
use smithay_client_toolkit::reexports::protocols::wp::cursor_shape::v1::client::wp_cursor_shape_device_v1::WpCursorShapeDeviceV1;
use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_manager_v2::ZwpTabletManagerV2;
use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_pad_dial_v2;
use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_pad_dial_v2::ZwpTabletPadDialV2;
use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_pad_group_v2;
use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_pad_group_v2::ZwpTabletPadGroupV2;
use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_pad_ring_v2;
use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_pad_ring_v2::ZwpTabletPadRingV2;
use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_pad_strip_v2;
use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_pad_strip_v2::ZwpTabletPadStripV2;
use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_pad_v2;
use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_pad_v2::ZwpTabletPadV2;
use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_seat_v2;
use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_seat_v2::ZwpTabletSeatV2;
use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_tool_v2;
use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_tool_v2::ZwpTabletToolV2;
use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_v2;
use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_v2::ZwpTabletV2;
use smithay_client_toolkit::registry::RegistryHandler;
use smithay_client_toolkit::registry::RegistryState;
use smithay_client_toolkit::seat::pointer::cursor_shape::CursorShapeManager;

use crate::client::WprsClientState;
use crate::proto_conv::tablet_bus_type_from_client;
use crate::proto_conv::tablet_button_state_from_client_pad;
use crate::proto_conv::tablet_button_state_from_client_tool;
use crate::proto_conv::tablet_pad_source_from_client_ring;
use crate::proto_conv::tablet_pad_source_from_client_strip;
use crate::proto_conv::tablet_tool_capability_from_client;
use crate::proto_conv::tablet_tool_type_from_client;
use wprs_protocol::prelude::*;
use wprs_protocol::serialization::ClientId;
use wprs_protocol::serialization::Event;
use wprs_protocol::serialization::SendType;
use wprs_protocol::serialization::geometry::Point;
use wprs_protocol::serialization::tablet::MAX_TABLET_DEVICE_PATHS;
use wprs_protocol::serialization::tablet::MAX_TABLET_PAD_CONTROLS_PER_GROUP;
use wprs_protocol::serialization::tablet::MAX_TABLET_PAD_GROUPS;
use wprs_protocol::serialization::tablet::TabletBusType;
use wprs_protocol::serialization::tablet::TabletButtonState;
use wprs_protocol::serialization::tablet::TabletDescriptor;
use wprs_protocol::serialization::tablet::TabletEvent;
use wprs_protocol::serialization::tablet::TabletFeedbackTarget;
use wprs_protocol::serialization::tablet::TabletId;
use wprs_protocol::serialization::tablet::TabletPadDescriptor;
use wprs_protocol::serialization::tablet::TabletPadGroupDescriptor;
use wprs_protocol::serialization::tablet::TabletPadId;
use wprs_protocol::serialization::tablet::TabletPadSource;
use wprs_protocol::serialization::tablet::TabletToolCapability;
use wprs_protocol::serialization::tablet::TabletToolDescriptor;
use wprs_protocol::serialization::tablet::TabletToolId;
use wprs_protocol::serialization::tablet::TabletToolType;
use wprs_protocol::serialization::tablet::is_valid_wayland_string;
use wprs_protocol::serialization::wayland::ClientSurface;
use wprs_protocol::serialization::wayland::DataEvent;
use wprs_protocol::serialization::wayland::DataSourceEvent;
use wprs_protocol::serialization::wayland::WlSurfaceId;
use wprs_protocol::time::BootTime;
use crate::proto_conv::CursorShapeExt;
use wprs_protocol::serialization::wayland::CursorShape;

/// Maximum `zwp_tablet_manager_v2` protocol version bound by `wprsc`.
const MAX_HOST_TABLET_MANAGER_VERSION: u32 = 2;

/// Decodes Wayland's native-endian `u32` `wl_array` byte payload into button
/// indices, ignoring any malformed trailing bytes.
pub(crate) fn decode_u32_array(bytes: &[u8]) -> Vec<u32> {
    let (chunks, remainder) = bytes.as_chunks::<4>();
    if !remainder.is_empty() {
        warn!(
            len = bytes.len(),
            "Host zwp_tablet_pad_group_v2.buttons array length is not a multiple of 4; ignoring trailing bytes.",
        );
    }
    chunks.iter().copied().map(u32::from_ne_bytes).collect()
}

#[derive(Debug, Clone, Eq, PartialEq)]
struct TrackedClientTablet<S> {
    seat: S,
    descriptor: TabletDescriptor,
    announced: bool,
}

#[derive(Debug, Clone, Eq, PartialEq)]
struct ToolFocusState {
    tablet: TabletId,
    client_id: ClientId,
    surface_id: WlSurfaceId,
    is_down: bool,
    pressed_buttons: Vec<u32>,
}

#[derive(Debug, Clone, Eq, PartialEq)]
struct TrackedClientTool<S> {
    seat: S,
    descriptor: TabletToolDescriptor,
    announced: bool,
    focus: Option<ToolFocusState>,
    frame_dirty: bool,
    last_time: u32,
}

#[derive(Debug, Copy, Clone, Default, Eq, PartialEq)]
struct ClientPadAxisState {
    active: bool,
    frame_dirty: bool,
    last_time: u32,
}

#[derive(Debug, Clone, Eq, PartialEq)]
struct PadFocusState {
    tablet: TabletId,
    client_id: ClientId,
    surface_id: WlSurfaceId,
    pressed_buttons: Vec<u32>,
    ring_states: HashMap<(u32, u32), ClientPadAxisState>,
    strip_states: HashMap<(u32, u32), ClientPadAxisState>,
    dial_dirty: HashMap<(u32, u32), u32>,
}

#[derive(Debug, Clone, Eq, PartialEq)]
struct TrackedClientPad<S> {
    seat: S,
    descriptor: TabletPadDescriptor,
    pad_done: bool,
    groups_done: Vec<bool>,
    announced: bool,
    focus: Option<PadFocusState>,
}

impl<S> TrackedClientPad<S> {
    fn ready_to_announce(&self) -> bool {
        !self.announced && self.pad_done && self.groups_done.iter().all(|&done| done)
    }
}

/// Pure-Rust tracker for host `zwp_tablet_v2` devices, descriptors, focus,
/// non-remote surface filtering, and suppression/teardown on `wprsc`.
#[derive(Debug)]
pub(crate) struct ClientTabletTracker<S: Eq + Hash> {
    next_tablet_id: u64,
    next_tool_id: u64,
    next_pad_id: u64,
    tablets: HashMap<TabletId, TrackedClientTablet<S>>,
    tools: HashMap<TabletToolId, TrackedClientTool<S>>,
    pads: HashMap<TabletPadId, TrackedClientPad<S>>,
}

impl<S: Eq + Hash> Default for ClientTabletTracker<S> {
    fn default() -> Self {
        Self::new()
    }
}

impl<S: Eq + Hash> ClientTabletTracker<S> {
    pub(crate) fn new() -> Self {
        Self {
            next_tablet_id: 1,
            next_tool_id: 1,
            next_pad_id: 1,
            tablets: HashMap::new(),
            tools: HashMap::new(),
            pads: HashMap::new(),
        }
    }
}

impl<S: Eq + Hash + Clone> ClientTabletTracker<S> {
    #[cfg(test)]
    pub(crate) fn is_empty(&self) -> bool {
        self.tablets.is_empty() && self.tools.is_empty() && self.pads.is_empty()
    }

    pub(crate) fn has_active_tool_grab(&self) -> bool {
        self.tools.values().any(|tool| {
            tool.focus
                .as_ref()
                .is_some_and(|f| f.is_down || !f.pressed_buttons.is_empty())
        })
    }

    fn alloc_tablet_id(&mut self) -> TabletId {
        let id = self.next_tablet_id;
        self.next_tablet_id = self
            .next_tablet_id
            .checked_add(1)
            .expect("TabletId counter overflowed u64");
        TabletId(id)
    }

    fn alloc_tool_id(&mut self) -> TabletToolId {
        let id = self.next_tool_id;
        self.next_tool_id = self
            .next_tool_id
            .checked_add(1)
            .expect("TabletToolId counter overflowed u64");
        TabletToolId(id)
    }

    fn alloc_pad_id(&mut self) -> TabletPadId {
        let id = self.next_pad_id;
        self.next_pad_id = self
            .next_pad_id
            .checked_add(1)
            .expect("TabletPadId counter overflowed u64");
        TabletPadId(id)
    }

    pub(crate) fn register_tablet(&mut self, seat: S) -> TabletId {
        let id = self.alloc_tablet_id();
        self.tablets.insert(
            id,
            TrackedClientTablet {
                seat,
                descriptor: TabletDescriptor::default(),
                announced: false,
            },
        );
        id
    }

    pub(crate) fn on_tablet_name(&mut self, id: TabletId, name: String) {
        if !is_valid_wayland_string(&name) {
            warn!(tablet = id.0, "Ignoring host tablet name with NUL byte.");
            return;
        }
        if let Some(tablet) = self.tablets.get_mut(&id)
            && !tablet.announced
        {
            tablet.descriptor.name = Some(name);
        }
    }

    pub(crate) fn on_tablet_id(&mut self, id: TabletId, vid: u32, pid: u32) {
        if let Some(tablet) = self.tablets.get_mut(&id)
            && !tablet.announced
        {
            tablet.descriptor.vid_pid = Some((vid, pid));
        }
    }

    pub(crate) fn on_tablet_path(&mut self, id: TabletId, path: String) {
        if !is_valid_wayland_string(&path) {
            warn!(tablet = id.0, "Ignoring host tablet path with NUL byte.");
            return;
        }
        if let Some(tablet) = self.tablets.get_mut(&id)
            && !tablet.announced
            && tablet.descriptor.paths.len() < MAX_TABLET_DEVICE_PATHS
        {
            tablet.descriptor.paths.push(path);
        }
    }

    pub(crate) fn on_tablet_bustype(&mut self, id: TabletId, bustype: TabletBusType) {
        if let Some(tablet) = self.tablets.get_mut(&id)
            && !tablet.announced
        {
            tablet.descriptor.bustype = Some(bustype);
        }
    }

    pub(crate) fn on_tablet_done(&mut self, id: TabletId) -> Option<TabletEvent> {
        let tablet = self.tablets.get_mut(&id)?;
        if tablet.announced {
            return None;
        }
        tablet.announced = true;
        Some(TabletEvent::TabletAdded {
            id,
            descriptor: tablet.descriptor.clone(),
        })
    }

    pub(crate) fn register_tool(&mut self, seat: S) -> TabletToolId {
        let id = self.alloc_tool_id();
        self.tools.insert(
            id,
            TrackedClientTool {
                seat,
                descriptor: TabletToolDescriptor::default(),
                announced: false,
                focus: None,
                frame_dirty: false,
                last_time: 0,
            },
        );
        id
    }

    pub(crate) fn on_tool_type(&mut self, id: TabletToolId, tool_type: TabletToolType) {
        if let Some(tool) = self.tools.get_mut(&id)
            && !tool.announced
        {
            tool.descriptor.tool_type = Some(tool_type);
        }
    }

    pub(crate) fn on_tool_hardware_serial(&mut self, id: TabletToolId, hi: u32, lo: u32) {
        if let Some(tool) = self.tools.get_mut(&id)
            && !tool.announced
        {
            tool.descriptor.hardware_serial = Some((u64::from(hi) << 32) | u64::from(lo));
        }
    }

    pub(crate) fn on_tool_hardware_id_wacom(&mut self, id: TabletToolId, hi: u32, lo: u32) {
        if let Some(tool) = self.tools.get_mut(&id)
            && !tool.announced
        {
            tool.descriptor.hardware_id_wacom = Some((u64::from(hi) << 32) | u64::from(lo));
        }
    }

    pub(crate) fn on_tool_capability(&mut self, id: TabletToolId, cap: TabletToolCapability) {
        if let Some(tool) = self.tools.get_mut(&id)
            && !tool.announced
            && !tool.descriptor.capabilities.contains(&cap)
        {
            tool.descriptor.capabilities.push(cap);
        }
    }

    pub(crate) fn on_tool_done(&mut self, id: TabletToolId) -> Option<TabletEvent> {
        let tool = self.tools.get_mut(&id)?;
        if tool.announced {
            return None;
        }
        tool.announced = true;
        Some(TabletEvent::ToolAdded {
            id,
            descriptor: tool.descriptor.clone(),
        })
    }

    pub(crate) fn register_pad(&mut self, seat: S) -> TabletPadId {
        let id = self.alloc_pad_id();
        self.pads.insert(
            id,
            TrackedClientPad {
                seat,
                descriptor: TabletPadDescriptor::default(),
                pad_done: false,
                groups_done: Vec::new(),
                announced: false,
                focus: None,
            },
        );
        id
    }

    pub(crate) fn on_pad_path(&mut self, id: TabletPadId, path: String) {
        if !is_valid_wayland_string(&path) {
            warn!(pad = id.0, "Ignoring host tablet pad path with NUL byte.");
            return;
        }
        if let Some(pad) = self.pads.get_mut(&id)
            && !pad.announced
            && pad.descriptor.paths.len() < MAX_TABLET_DEVICE_PATHS
        {
            pad.descriptor.paths.push(path);
        }
    }

    pub(crate) fn on_pad_buttons(&mut self, id: TabletPadId, buttons: u32) {
        if let Some(pad) = self.pads.get_mut(&id)
            && !pad.announced
        {
            pad.descriptor.buttons = Some(buttons);
        }
    }

    /// Registers a newly announced group on `pad_id`, returning its 0-based
    /// group index (or `None` if the pad is unknown, already announced, or at
    /// [`MAX_TABLET_PAD_GROUPS`]).
    pub(crate) fn on_pad_group_added(&mut self, id: TabletPadId) -> Option<u32> {
        let pad = self.pads.get_mut(&id)?;
        if pad.announced || pad.descriptor.groups.len() >= MAX_TABLET_PAD_GROUPS {
            return None;
        }
        let idx = pad.descriptor.groups.len() as u32;
        pad.descriptor
            .groups
            .push(TabletPadGroupDescriptor::default());
        pad.groups_done.push(false);
        Some(idx)
    }

    pub(crate) fn on_pad_group_ring_added(
        &mut self,
        pad_id: TabletPadId,
        group_idx: u32,
    ) -> Option<u32> {
        let pad = self.pads.get_mut(&pad_id)?;
        if pad.announced {
            return None;
        }
        let group = pad.descriptor.groups.get_mut(group_idx as usize)?;
        if group.rings >= MAX_TABLET_PAD_CONTROLS_PER_GROUP {
            return None;
        }
        let idx = group.rings;
        group.rings += 1;
        Some(idx)
    }

    pub(crate) fn on_pad_group_strip_added(
        &mut self,
        pad_id: TabletPadId,
        group_idx: u32,
    ) -> Option<u32> {
        let pad = self.pads.get_mut(&pad_id)?;
        if pad.announced {
            return None;
        }
        let group = pad.descriptor.groups.get_mut(group_idx as usize)?;
        if group.strips >= MAX_TABLET_PAD_CONTROLS_PER_GROUP {
            return None;
        }
        let idx = group.strips;
        group.strips += 1;
        Some(idx)
    }

    pub(crate) fn on_pad_group_dial_added(
        &mut self,
        pad_id: TabletPadId,
        group_idx: u32,
    ) -> Option<u32> {
        let pad = self.pads.get_mut(&pad_id)?;
        if pad.announced {
            return None;
        }
        let group = pad.descriptor.groups.get_mut(group_idx as usize)?;
        if group.dials >= MAX_TABLET_PAD_CONTROLS_PER_GROUP {
            return None;
        }
        let idx = group.dials;
        group.dials += 1;
        Some(idx)
    }

    pub(crate) fn on_pad_group_buttons(
        &mut self,
        pad_id: TabletPadId,
        group_idx: u32,
        buttons: Vec<u32>,
    ) -> Option<TabletEvent> {
        let pad = self.pads.get_mut(&pad_id)?;
        let group = pad.descriptor.groups.get_mut(group_idx as usize)?;
        group.buttons = buttons.clone();
        if pad.announced {
            Some(TabletEvent::PadGroupButtons {
                pad: pad_id,
                group: group_idx,
                buttons,
            })
        } else {
            None
        }
    }

    pub(crate) fn on_pad_group_modes(&mut self, pad_id: TabletPadId, group_idx: u32, modes: u32) {
        if let Some(pad) = self.pads.get_mut(&pad_id)
            && !pad.announced
            && let Some(group) = pad.descriptor.groups.get_mut(group_idx as usize)
        {
            group.modes = Some(modes);
        }
    }

    pub(crate) fn on_pad_group_done(
        &mut self,
        pad_id: TabletPadId,
        group_idx: u32,
    ) -> Option<TabletEvent> {
        let pad = self.pads.get_mut(&pad_id)?;
        if let Some(done) = pad.groups_done.get_mut(group_idx as usize) {
            *done = true;
        }
        if pad.ready_to_announce() {
            pad.announced = true;
            Some(TabletEvent::PadAdded {
                id: pad_id,
                descriptor: pad.descriptor.clone(),
            })
        } else {
            None
        }
    }

    pub(crate) fn on_pad_done(&mut self, pad_id: TabletPadId) -> Option<TabletEvent> {
        let pad = self.pads.get_mut(&pad_id)?;
        pad.pad_done = true;
        if pad.ready_to_announce() {
            pad.announced = true;
            Some(TabletEvent::PadAdded {
                id: pad_id,
                descriptor: pad.descriptor.clone(),
            })
        } else {
            None
        }
    }

    fn end_tool_focus_into(&mut self, tool_id: TabletToolId, out: &mut Vec<TabletEvent>) {
        let Some(tool) = self.tools.get_mut(&tool_id) else {
            return;
        };
        if let Some(focus) = tool.focus.take() {
            if focus.is_down {
                out.push(TabletEvent::ToolUp { tool: tool_id });
            }
            for button in focus.pressed_buttons {
                out.push(TabletEvent::ToolButton {
                    tool: tool_id,
                    serial: None,
                    button,
                    state: TabletButtonState::Released,
                });
            }
            out.push(TabletEvent::ToolProximityOut { tool: tool_id });
            out.push(TabletEvent::ToolFrame {
                tool: tool_id,
                time: tool.last_time,
            });
            tool.frame_dirty = false;
        } else if tool.frame_dirty {
            out.push(TabletEvent::ToolFrame {
                tool: tool_id,
                time: tool.last_time,
            });
            tool.frame_dirty = false;
        }
    }

    fn end_pad_focus_into(
        &mut self,
        pad_id: TabletPadId,
        leave_serial: Option<u32>,
        out: &mut Vec<TabletEvent>,
    ) {
        let Some(pad) = self.pads.get_mut(&pad_id) else {
            return;
        };
        let Some(focus) = pad.focus.take() else {
            return;
        };
        let mut rings: Vec<((u32, u32), ClientPadAxisState)> =
            focus.ring_states.into_iter().collect();
        rings.sort_unstable_by_key(|&(k, _)| k);
        for ((group, ring), axis) in rings {
            if !axis.active && !axis.frame_dirty {
                continue;
            }
            if axis.active {
                out.push(TabletEvent::PadRingStop {
                    pad: pad_id,
                    group,
                    ring,
                });
            }
            out.push(TabletEvent::PadRingFrame {
                pad: pad_id,
                group,
                ring,
                time: axis.last_time,
            });
        }

        let mut strips: Vec<((u32, u32), ClientPadAxisState)> =
            focus.strip_states.into_iter().collect();
        strips.sort_unstable_by_key(|&(k, _)| k);
        for ((group, strip), axis) in strips {
            if !axis.active && !axis.frame_dirty {
                continue;
            }
            if axis.active {
                out.push(TabletEvent::PadStripStop {
                    pad: pad_id,
                    group,
                    strip,
                });
            }
            out.push(TabletEvent::PadStripFrame {
                pad: pad_id,
                group,
                strip,
                time: axis.last_time,
            });
        }

        let mut dials: Vec<((u32, u32), u32)> = focus.dial_dirty.into_iter().collect();
        dials.sort_unstable_by_key(|&(k, _)| k);
        for ((group, dial), last_time) in dials {
            out.push(TabletEvent::PadDialFrame {
                pad: pad_id,
                group,
                dial,
                time: last_time,
            });
        }

        for button in focus.pressed_buttons {
            out.push(TabletEvent::PadButton {
                pad: pad_id,
                time: 0,
                button,
                state: TabletButtonState::Released,
            });
        }
        out.push(TabletEvent::PadLeave {
            pad: pad_id,
            serial: leave_serial,
        });
    }

    /// Tears down active tool strokes/proximity and pad focus across all
    /// devices while preserving paired devices.
    pub(crate) fn cancel_all_active_focus(&mut self) -> Vec<TabletEvent> {
        let mut out = Vec::new();
        let mut tool_ids: Vec<TabletToolId> = self.tools.keys().copied().collect();
        tool_ids.sort_unstable();
        for tool_id in tool_ids {
            self.end_tool_focus_into(tool_id, &mut out);
        }
        let mut pad_ids: Vec<TabletPadId> = self.pads.keys().copied().collect();
        pad_ids.sort_unstable();
        for pad_id in pad_ids {
            self.end_pad_focus_into(pad_id, None, &mut out);
        }
        out
    }

    pub(crate) fn on_tool_proximity_in(
        &mut self,
        tool_id: TabletToolId,
        tablet_id: TabletId,
        target: Option<ClientSurface>,
        serial: u32,
        suppressed: bool,
    ) -> Vec<TabletEvent> {
        let mut out = Vec::new();
        if suppressed {
            self.end_tool_focus_into(tool_id, &mut out);
            return out;
        }
        let tablet_announced = self.tablets.get(&tablet_id).is_some_and(|t| t.announced);
        let tool_announced = self.tools.get(&tool_id).is_some_and(|t| t.announced);
        if !tablet_announced || !tool_announced {
            return out;
        }
        if self
            .tools
            .get(&tool_id)
            .and_then(|t| t.focus.as_ref())
            .is_some()
        {
            self.end_tool_focus_into(tool_id, &mut out);
        }
        let Some(ClientSurface {
            client: client_id,
            surface: surface_id,
        }) = target
        else {
            return out;
        };
        if let Some(tool) = self.tools.get_mut(&tool_id) {
            tool.focus = Some(ToolFocusState {
                tablet: tablet_id,
                client_id,
                surface_id,
                is_down: false,
                pressed_buttons: Vec::new(),
            });
            tool.frame_dirty = true;
            out.push(TabletEvent::ToolProximityIn {
                tool: tool_id,
                tablet: tablet_id,
                surface_id,
                serial,
            });
        }
        out
    }

    pub(crate) fn on_tool_proximity_out(&mut self, tool_id: TabletToolId) -> Vec<TabletEvent> {
        let mut out = Vec::new();
        let Some(tool) = self.tools.get_mut(&tool_id) else {
            return out;
        };
        let Some(focus) = tool.focus.take() else {
            return out;
        };
        if focus.is_down {
            out.push(TabletEvent::ToolUp { tool: tool_id });
        }
        for button in focus.pressed_buttons {
            out.push(TabletEvent::ToolButton {
                tool: tool_id,
                serial: None,
                button,
                state: TabletButtonState::Released,
            });
        }
        out.push(TabletEvent::ToolProximityOut { tool: tool_id });
        tool.frame_dirty = true;
        out
    }

    /// Processes host `zwp_tablet_tool_v2.down`, returning `(events,
    /// forwarded_grab_serial)`.
    pub(crate) fn on_tool_down(
        &mut self,
        tool_id: TabletToolId,
        serial: u32,
        suppressed: bool,
    ) -> (Vec<TabletEvent>, Option<u32>) {
        let mut out = Vec::new();
        if suppressed {
            self.end_tool_focus_into(tool_id, &mut out);
            return (out, None);
        }
        let Some(tool) = self.tools.get_mut(&tool_id) else {
            return (out, None);
        };
        let Some(focus) = tool.focus.as_mut() else {
            return (out, None);
        };
        if focus.is_down {
            return (out, None);
        }
        focus.is_down = true;
        tool.frame_dirty = true;
        out.push(TabletEvent::ToolDown {
            tool: tool_id,
            serial,
        });
        (out, Some(serial))
    }

    pub(crate) fn on_tool_up(
        &mut self,
        tool_id: TabletToolId,
        suppressed: bool,
    ) -> Vec<TabletEvent> {
        let mut out = Vec::new();
        if suppressed {
            self.end_tool_focus_into(tool_id, &mut out);
            return out;
        }
        let Some(tool) = self.tools.get_mut(&tool_id) else {
            return out;
        };
        let Some(focus) = tool.focus.as_mut() else {
            return out;
        };
        if !focus.is_down {
            return out;
        }
        focus.is_down = false;
        tool.frame_dirty = true;
        out.push(TabletEvent::ToolUp { tool: tool_id });
        out
    }

    pub(crate) fn on_tool_motion(
        &mut self,
        tool_id: TabletToolId,
        position: Point<f64>,
        suppressed: bool,
    ) -> Vec<TabletEvent> {
        let mut out = Vec::new();
        if suppressed {
            self.end_tool_focus_into(tool_id, &mut out);
            return out;
        }
        if !position.x.is_finite() || !position.y.is_finite() {
            warn!(
                tool = tool_id.0,
                x = position.x,
                y = position.y,
                "Ignoring host zwp_tablet_tool_v2.motion with non-finite coordinates.",
            );
            return out;
        }
        let Some(tool) = self.tools.get_mut(&tool_id) else {
            return out;
        };
        if tool.focus.is_none() {
            return out;
        }
        tool.frame_dirty = true;
        out.push(TabletEvent::ToolMotion {
            tool: tool_id,
            position,
        });
        out
    }

    pub(crate) fn on_tool_pressure(
        &mut self,
        tool_id: TabletToolId,
        pressure: u32,
        suppressed: bool,
    ) -> Vec<TabletEvent> {
        let mut out = Vec::new();
        if suppressed {
            self.end_tool_focus_into(tool_id, &mut out);
            return out;
        }
        if let Some(tool) = self.tools.get_mut(&tool_id)
            && tool.focus.is_some()
        {
            tool.frame_dirty = true;
            out.push(TabletEvent::ToolPressure {
                tool: tool_id,
                pressure,
            });
        }
        out
    }

    pub(crate) fn on_tool_distance(
        &mut self,
        tool_id: TabletToolId,
        distance: u32,
        suppressed: bool,
    ) -> Vec<TabletEvent> {
        let mut out = Vec::new();
        if suppressed {
            self.end_tool_focus_into(tool_id, &mut out);
            return out;
        }
        if let Some(tool) = self.tools.get_mut(&tool_id)
            && tool.focus.is_some()
        {
            tool.frame_dirty = true;
            out.push(TabletEvent::ToolDistance {
                tool: tool_id,
                distance,
            });
        }
        out
    }

    pub(crate) fn on_tool_tilt(
        &mut self,
        tool_id: TabletToolId,
        tilt_x: f64,
        tilt_y: f64,
        suppressed: bool,
    ) -> Vec<TabletEvent> {
        let mut out = Vec::new();
        if suppressed {
            self.end_tool_focus_into(tool_id, &mut out);
            return out;
        }
        if !tilt_x.is_finite() || !tilt_y.is_finite() {
            warn!(
                tool = tool_id.0,
                tilt_x, tilt_y, "Ignoring host zwp_tablet_tool_v2.tilt with non-finite values.",
            );
            return out;
        }
        if let Some(tool) = self.tools.get_mut(&tool_id)
            && tool.focus.is_some()
        {
            tool.frame_dirty = true;
            out.push(TabletEvent::ToolTilt {
                tool: tool_id,
                tilt_x,
                tilt_y,
            });
        }
        out
    }

    pub(crate) fn on_tool_rotation(
        &mut self,
        tool_id: TabletToolId,
        degrees: f64,
        suppressed: bool,
    ) -> Vec<TabletEvent> {
        let mut out = Vec::new();
        if suppressed {
            self.end_tool_focus_into(tool_id, &mut out);
            return out;
        }
        if !degrees.is_finite() {
            warn!(
                tool = tool_id.0,
                degrees, "Ignoring host zwp_tablet_tool_v2.rotation with non-finite angle.",
            );
            return out;
        }
        if let Some(tool) = self.tools.get_mut(&tool_id)
            && tool.focus.is_some()
        {
            tool.frame_dirty = true;
            out.push(TabletEvent::ToolRotation {
                tool: tool_id,
                degrees,
            });
        }
        out
    }

    pub(crate) fn on_tool_slider(
        &mut self,
        tool_id: TabletToolId,
        position: i32,
        suppressed: bool,
    ) -> Vec<TabletEvent> {
        let mut out = Vec::new();
        if suppressed {
            self.end_tool_focus_into(tool_id, &mut out);
            return out;
        }
        if let Some(tool) = self.tools.get_mut(&tool_id)
            && tool.focus.is_some()
        {
            tool.frame_dirty = true;
            out.push(TabletEvent::ToolSlider {
                tool: tool_id,
                position,
            });
        }
        out
    }

    pub(crate) fn on_tool_wheel(
        &mut self,
        tool_id: TabletToolId,
        degrees: f64,
        clicks: i32,
        suppressed: bool,
    ) -> Vec<TabletEvent> {
        let mut out = Vec::new();
        if suppressed {
            self.end_tool_focus_into(tool_id, &mut out);
            return out;
        }
        if !degrees.is_finite() {
            warn!(
                tool = tool_id.0,
                degrees, "Ignoring host zwp_tablet_tool_v2.wheel with non-finite angle.",
            );
            return out;
        }
        if let Some(tool) = self.tools.get_mut(&tool_id)
            && tool.focus.is_some()
        {
            tool.frame_dirty = true;
            out.push(TabletEvent::ToolWheel {
                tool: tool_id,
                degrees,
                clicks,
            });
        }
        out
    }

    /// Processes host `zwp_tablet_tool_v2.button`, returning `(events,
    /// forwarded_press_serial)`.
    pub(crate) fn on_tool_button(
        &mut self,
        tool_id: TabletToolId,
        serial: u32,
        button: u32,
        state: TabletButtonState,
        suppressed: bool,
    ) -> (Vec<TabletEvent>, Option<u32>) {
        let mut out = Vec::new();
        if suppressed {
            self.end_tool_focus_into(tool_id, &mut out);
            return (out, None);
        }
        let Some(tool) = self.tools.get_mut(&tool_id) else {
            return (out, None);
        };
        let Some(focus) = tool.focus.as_mut() else {
            return (out, None);
        };
        let grab_serial = match state {
            TabletButtonState::Pressed => {
                if !focus.pressed_buttons.contains(&button) {
                    focus.pressed_buttons.push(button);
                }
                Some(serial)
            },
            TabletButtonState::Released => {
                focus.pressed_buttons.retain(|&b| b != button);
                None
            },
        };
        tool.frame_dirty = true;
        out.push(TabletEvent::ToolButton {
            tool: tool_id,
            serial: Some(serial),
            button,
            state,
        });
        (out, grab_serial)
    }

    pub(crate) fn on_tool_frame(
        &mut self,
        tool_id: TabletToolId,
        time: u32,
        suppressed: bool,
    ) -> Vec<TabletEvent> {
        let mut out = Vec::new();
        if let Some(tool) = self.tools.get_mut(&tool_id) {
            tool.last_time = time;
        }
        if suppressed {
            self.end_tool_focus_into(tool_id, &mut out);
            return out;
        }
        if let Some(tool) = self.tools.get_mut(&tool_id)
            && tool.frame_dirty
        {
            tool.frame_dirty = false;
            out.push(TabletEvent::ToolFrame {
                tool: tool_id,
                time,
            });
        }
        out
    }

    pub(crate) fn on_pad_enter(
        &mut self,
        pad_id: TabletPadId,
        tablet_id: TabletId,
        target: Option<ClientSurface>,
        serial: u32,
        suppressed: bool,
    ) -> Vec<TabletEvent> {
        let mut out = Vec::new();
        if suppressed {
            self.end_pad_focus_into(pad_id, None, &mut out);
            return out;
        }
        let tablet_announced = self.tablets.get(&tablet_id).is_some_and(|t| t.announced);
        let pad_announced = self.pads.get(&pad_id).is_some_and(|p| p.announced);
        if !tablet_announced || !pad_announced {
            return out;
        }
        if self
            .pads
            .get(&pad_id)
            .and_then(|p| p.focus.as_ref())
            .is_some()
        {
            self.end_pad_focus_into(pad_id, None, &mut out);
        }
        let Some(ClientSurface {
            client: client_id,
            surface: surface_id,
        }) = target
        else {
            return out;
        };
        if let Some(pad) = self.pads.get_mut(&pad_id) {
            pad.focus = Some(PadFocusState {
                tablet: tablet_id,
                client_id,
                surface_id,
                pressed_buttons: Vec::new(),
                ring_states: HashMap::new(),
                strip_states: HashMap::new(),
                dial_dirty: HashMap::new(),
            });
            out.push(TabletEvent::PadEnter {
                pad: pad_id,
                tablet: tablet_id,
                surface_id,
                serial,
            });
        }
        out
    }

    pub(crate) fn on_pad_leave(&mut self, pad_id: TabletPadId, serial: u32) -> Vec<TabletEvent> {
        let mut out = Vec::new();
        self.end_pad_focus_into(pad_id, Some(serial), &mut out);
        out
    }

    pub(crate) fn on_pad_button(
        &mut self,
        pad_id: TabletPadId,
        time: u32,
        button: u32,
        state: TabletButtonState,
        suppressed: bool,
    ) -> Vec<TabletEvent> {
        let mut out = Vec::new();
        if suppressed {
            self.end_pad_focus_into(pad_id, None, &mut out);
            return out;
        }
        let Some(pad) = self.pads.get_mut(&pad_id) else {
            return out;
        };
        let Some(focus) = pad.focus.as_mut() else {
            return out;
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
        out.push(TabletEvent::PadButton {
            pad: pad_id,
            time,
            button,
            state,
        });
        out
    }

    pub(crate) fn on_pad_group_mode_switch(
        &mut self,
        pad_id: TabletPadId,
        group: u32,
        time: u32,
        serial: u32,
        mode: u32,
        suppressed: bool,
    ) -> Vec<TabletEvent> {
        let mut out = Vec::new();
        if suppressed {
            self.end_pad_focus_into(pad_id, None, &mut out);
            return out;
        }
        if self
            .pads
            .get(&pad_id)
            .and_then(|p| p.focus.as_ref())
            .is_some()
        {
            out.push(TabletEvent::PadGroupModeSwitch {
                pad: pad_id,
                group,
                time,
                serial,
                mode,
            });
        }
        out
    }

    pub(crate) fn on_pad_ring_source(
        &mut self,
        pad_id: TabletPadId,
        group: u32,
        ring: u32,
        source: TabletPadSource,
        suppressed: bool,
    ) -> Vec<TabletEvent> {
        let mut out = Vec::new();
        if suppressed {
            self.end_pad_focus_into(pad_id, None, &mut out);
            return out;
        }
        let Some(focus) = self.pads.get_mut(&pad_id).and_then(|p| p.focus.as_mut()) else {
            return out;
        };
        let axis = focus.ring_states.entry((group, ring)).or_default();
        axis.active = true;
        axis.frame_dirty = true;
        out.push(TabletEvent::PadRingSource {
            pad: pad_id,
            group,
            ring,
            source,
        });
        out
    }

    pub(crate) fn on_pad_ring_angle(
        &mut self,
        pad_id: TabletPadId,
        group: u32,
        ring: u32,
        degrees: f64,
        suppressed: bool,
    ) -> Vec<TabletEvent> {
        let mut out = Vec::new();
        if suppressed {
            self.end_pad_focus_into(pad_id, None, &mut out);
            return out;
        }
        if !degrees.is_finite() {
            warn!(
                pad = pad_id.0,
                group,
                ring,
                degrees,
                "Ignoring host zwp_tablet_pad_ring_v2.angle with non-finite degrees.",
            );
            return out;
        }
        let Some(focus) = self.pads.get_mut(&pad_id).and_then(|p| p.focus.as_mut()) else {
            return out;
        };
        let axis = focus.ring_states.entry((group, ring)).or_default();
        axis.active = true;
        axis.frame_dirty = true;
        out.push(TabletEvent::PadRingAngle {
            pad: pad_id,
            group,
            ring,
            degrees,
        });
        out
    }

    pub(crate) fn on_pad_ring_stop(
        &mut self,
        pad_id: TabletPadId,
        group: u32,
        ring: u32,
        suppressed: bool,
    ) -> Vec<TabletEvent> {
        let mut out = Vec::new();
        if suppressed {
            self.end_pad_focus_into(pad_id, None, &mut out);
            return out;
        }
        let Some(focus) = self.pads.get_mut(&pad_id).and_then(|p| p.focus.as_mut()) else {
            return out;
        };
        let axis = focus.ring_states.entry((group, ring)).or_default();
        axis.active = false;
        axis.frame_dirty = true;
        out.push(TabletEvent::PadRingStop {
            pad: pad_id,
            group,
            ring,
        });
        out
    }

    pub(crate) fn on_pad_ring_frame(
        &mut self,
        pad_id: TabletPadId,
        group: u32,
        ring: u32,
        time: u32,
        suppressed: bool,
    ) -> Vec<TabletEvent> {
        let mut out = Vec::new();
        if suppressed {
            self.end_pad_focus_into(pad_id, None, &mut out);
            return out;
        }
        let Some(focus) = self.pads.get_mut(&pad_id).and_then(|p| p.focus.as_mut()) else {
            return out;
        };
        let Some(axis) = focus.ring_states.get_mut(&(group, ring)) else {
            return out;
        };
        axis.last_time = time;
        if !axis.frame_dirty {
            return out;
        }
        axis.frame_dirty = false;
        out.push(TabletEvent::PadRingFrame {
            pad: pad_id,
            group,
            ring,
            time,
        });
        out
    }

    pub(crate) fn on_pad_strip_source(
        &mut self,
        pad_id: TabletPadId,
        group: u32,
        strip: u32,
        source: TabletPadSource,
        suppressed: bool,
    ) -> Vec<TabletEvent> {
        let mut out = Vec::new();
        if suppressed {
            self.end_pad_focus_into(pad_id, None, &mut out);
            return out;
        }
        let Some(focus) = self.pads.get_mut(&pad_id).and_then(|p| p.focus.as_mut()) else {
            return out;
        };
        let axis = focus.strip_states.entry((group, strip)).or_default();
        axis.active = true;
        axis.frame_dirty = true;
        out.push(TabletEvent::PadStripSource {
            pad: pad_id,
            group,
            strip,
            source,
        });
        out
    }

    pub(crate) fn on_pad_strip_position(
        &mut self,
        pad_id: TabletPadId,
        group: u32,
        strip: u32,
        position: u32,
        suppressed: bool,
    ) -> Vec<TabletEvent> {
        let mut out = Vec::new();
        if suppressed {
            self.end_pad_focus_into(pad_id, None, &mut out);
            return out;
        }
        let Some(focus) = self.pads.get_mut(&pad_id).and_then(|p| p.focus.as_mut()) else {
            return out;
        };
        let axis = focus.strip_states.entry((group, strip)).or_default();
        axis.active = true;
        axis.frame_dirty = true;
        out.push(TabletEvent::PadStripPosition {
            pad: pad_id,
            group,
            strip,
            position,
        });
        out
    }

    pub(crate) fn on_pad_strip_stop(
        &mut self,
        pad_id: TabletPadId,
        group: u32,
        strip: u32,
        suppressed: bool,
    ) -> Vec<TabletEvent> {
        let mut out = Vec::new();
        if suppressed {
            self.end_pad_focus_into(pad_id, None, &mut out);
            return out;
        }
        let Some(focus) = self.pads.get_mut(&pad_id).and_then(|p| p.focus.as_mut()) else {
            return out;
        };
        let axis = focus.strip_states.entry((group, strip)).or_default();
        axis.active = false;
        axis.frame_dirty = true;
        out.push(TabletEvent::PadStripStop {
            pad: pad_id,
            group,
            strip,
        });
        out
    }

    pub(crate) fn on_pad_strip_frame(
        &mut self,
        pad_id: TabletPadId,
        group: u32,
        strip: u32,
        time: u32,
        suppressed: bool,
    ) -> Vec<TabletEvent> {
        let mut out = Vec::new();
        if suppressed {
            self.end_pad_focus_into(pad_id, None, &mut out);
            return out;
        }
        let Some(focus) = self.pads.get_mut(&pad_id).and_then(|p| p.focus.as_mut()) else {
            return out;
        };
        let Some(axis) = focus.strip_states.get_mut(&(group, strip)) else {
            return out;
        };
        axis.last_time = time;
        if !axis.frame_dirty {
            return out;
        }
        axis.frame_dirty = false;
        out.push(TabletEvent::PadStripFrame {
            pad: pad_id,
            group,
            strip,
            time,
        });
        out
    }

    pub(crate) fn on_pad_dial_delta(
        &mut self,
        pad_id: TabletPadId,
        group: u32,
        dial: u32,
        value120: i32,
        suppressed: bool,
    ) -> Vec<TabletEvent> {
        let mut out = Vec::new();
        if suppressed {
            self.end_pad_focus_into(pad_id, None, &mut out);
            return out;
        }
        if value120 == 0 {
            warn!(
                pad = pad_id.0,
                group, dial, "Ignoring host zwp_tablet_pad_dial_v2.delta with zero value120.",
            );
            return out;
        }
        let Some(focus) = self.pads.get_mut(&pad_id).and_then(|p| p.focus.as_mut()) else {
            return out;
        };
        let _ = focus.dial_dirty.entry((group, dial)).or_insert(0);
        out.push(TabletEvent::PadDialDelta {
            pad: pad_id,
            group,
            dial,
            value120,
        });
        out
    }

    pub(crate) fn on_pad_dial_frame(
        &mut self,
        pad_id: TabletPadId,
        group: u32,
        dial: u32,
        time: u32,
        suppressed: bool,
    ) -> Vec<TabletEvent> {
        let mut out = Vec::new();
        if suppressed {
            self.end_pad_focus_into(pad_id, None, &mut out);
            return out;
        }
        let Some(focus) = self.pads.get_mut(&pad_id).and_then(|p| p.focus.as_mut()) else {
            return out;
        };
        if focus.dial_dirty.remove(&(group, dial)).is_none() {
            return out;
        }
        out.push(TabletEvent::PadDialFrame {
            pad: pad_id,
            group,
            dial,
            time,
        });
        out
    }

    pub(crate) fn on_tablet_removed(&mut self, id: TabletId) -> Vec<TabletEvent> {
        let mut out = Vec::new();
        let mut tool_ids: Vec<TabletToolId> = self.tools.keys().copied().collect();
        tool_ids.sort_unstable();
        for tool_id in tool_ids {
            if self
                .tools
                .get(&tool_id)
                .and_then(|t| t.focus.as_ref())
                .is_some_and(|f| f.tablet == id)
            {
                self.end_tool_focus_into(tool_id, &mut out);
            }
        }
        let mut pad_ids: Vec<TabletPadId> = self.pads.keys().copied().collect();
        pad_ids.sort_unstable();
        for pad_id in pad_ids {
            if self
                .pads
                .get(&pad_id)
                .and_then(|p| p.focus.as_ref())
                .is_some_and(|f| f.tablet == id)
            {
                self.end_pad_focus_into(pad_id, None, &mut out);
            }
        }
        if let Some(tablet) = self.tablets.remove(&id)
            && tablet.announced
        {
            out.push(TabletEvent::TabletRemoved(id));
        }
        out
    }

    pub(crate) fn on_tool_removed(&mut self, id: TabletToolId) -> Vec<TabletEvent> {
        let mut out = Vec::new();
        self.end_tool_focus_into(id, &mut out);
        if let Some(tool) = self.tools.remove(&id)
            && tool.announced
        {
            out.push(TabletEvent::ToolRemoved(id));
        }
        out
    }

    pub(crate) fn on_pad_removed(&mut self, id: TabletPadId) -> Vec<TabletEvent> {
        let mut out = Vec::new();
        self.end_pad_focus_into(id, None, &mut out);
        if let Some(pad) = self.pads.remove(&id)
            && pad.announced
        {
            out.push(TabletEvent::PadRemoved(id));
        }
        out
    }

    /// Removes all devices owned by `seat`, emitting active-focus teardowns
    /// followed by `PadRemoved`, `ToolRemoved`, and `TabletRemoved` in
    /// deterministic ID order.
    pub(crate) fn on_seat_removed(&mut self, seat: &S) -> Vec<TabletEvent> {
        let mut out = Vec::new();
        let mut pad_ids: Vec<TabletPadId> = self
            .pads
            .iter()
            .filter_map(|(&id, p)| (p.seat == *seat).then_some(id))
            .collect();
        pad_ids.sort_unstable();
        for pad_id in pad_ids {
            out.extend(self.on_pad_removed(pad_id));
        }

        let mut tool_ids: Vec<TabletToolId> = self
            .tools
            .iter()
            .filter_map(|(&id, t)| (t.seat == *seat).then_some(id))
            .collect();
        tool_ids.sort_unstable();
        for tool_id in tool_ids {
            out.extend(self.on_tool_removed(tool_id));
        }

        let mut tablet_ids: Vec<TabletId> = self
            .tablets
            .iter()
            .filter_map(|(&id, t)| (t.seat == *seat).then_some(id))
            .collect();
        tablet_ids.sort_unstable();
        for tablet_id in tablet_ids {
            out.extend(self.on_tablet_removed(tablet_id));
        }
        out
    }

    /// Removes all devices across every seat (used on dynamic host global
    /// removal), emitting active-focus teardowns and `*Removed` events in
    /// deterministic order.
    pub(crate) fn remove_all_devices(&mut self) -> Vec<TabletEvent> {
        let mut out = Vec::new();
        let mut pad_ids: Vec<TabletPadId> = self.pads.keys().copied().collect();
        pad_ids.sort_unstable();
        for pad_id in pad_ids {
            out.extend(self.on_pad_removed(pad_id));
        }
        let mut tool_ids: Vec<TabletToolId> = self.tools.keys().copied().collect();
        tool_ids.sort_unstable();
        for tool_id in tool_ids {
            out.extend(self.on_tool_removed(tool_id));
        }
        let mut tablet_ids: Vec<TabletId> = self.tablets.keys().copied().collect();
        tablet_ids.sort_unstable();
        for tablet_id in tablet_ids {
            out.extend(self.on_tablet_removed(tablet_id));
        }
        out
    }

    /// Clears active focus for a destroyed remote surface (`wprsd` already
    /// synthesizes local cleanup for the surface).
    pub(crate) fn on_surface_destroyed(&mut self, client_id: ClientId, surface_id: WlSurfaceId) {
        for tool in self.tools.values_mut() {
            if tool
                .focus
                .as_ref()
                .is_some_and(|f| f.client_id == client_id && f.surface_id == surface_id)
            {
                tool.focus = None;
                tool.frame_dirty = false;
            }
        }
        for pad in self.pads.values_mut() {
            if pad
                .focus
                .as_ref()
                .is_some_and(|f| f.client_id == client_id && f.surface_id == surface_id)
            {
                pad.focus = None;
            }
        }
    }

    /// Clears active focus for a disconnected remote client.
    pub(crate) fn on_client_disconnected(&mut self, client_id: ClientId) {
        for tool in self.tools.values_mut() {
            if tool
                .focus
                .as_ref()
                .is_some_and(|f| f.client_id == client_id)
            {
                tool.focus = None;
                tool.frame_dirty = false;
            }
        }
        for pad in self.pads.values_mut() {
            if pad.focus.as_ref().is_some_and(|f| f.client_id == client_id) {
                pad.focus = None;
            }
        }
    }

    /// Clears active tool and pad remote focus on transport disconnect without
    /// emitting wire events, keeping host device descriptors intact for replay
    /// on reconnect.
    pub(crate) fn reset_focus_for_disconnect(&mut self) {
        for tool in self.tools.values_mut() {
            tool.focus = None;
            tool.frame_dirty = false;
        }
        for pad in self.pads.values_mut() {
            pad.focus = None;
        }
    }

    /// Re-emits `TabletAdded`, `ToolAdded`, and `PadAdded` events in
    /// deterministic ID order for every already-announced host tablet device
    /// so a reconnected `wprsd` receives the complete host tablet inventory.
    pub(crate) fn replay_announced_devices(&self) -> Vec<TabletEvent> {
        let mut out = Vec::new();
        let mut tablet_ids: Vec<TabletId> = self
            .tablets
            .iter()
            .filter_map(|(&id, tablet)| tablet.announced.then_some(id))
            .collect();
        tablet_ids.sort_unstable();
        for id in tablet_ids {
            if let Some(tablet) = self.tablets.get(&id) {
                out.push(TabletEvent::TabletAdded {
                    id,
                    descriptor: tablet.descriptor.clone(),
                });
            }
        }

        let mut tool_ids: Vec<TabletToolId> = self
            .tools
            .iter()
            .filter_map(|(&id, tool)| tool.announced.then_some(id))
            .collect();
        tool_ids.sort_unstable();
        for id in tool_ids {
            if let Some(tool) = self.tools.get(&id) {
                out.push(TabletEvent::ToolAdded {
                    id,
                    descriptor: tool.descriptor.clone(),
                });
            }
        }

        let mut pad_ids: Vec<TabletPadId> = self
            .pads
            .iter()
            .filter_map(|(&id, pad)| pad.announced.then_some(id))
            .collect();
        pad_ids.sort_unstable();
        for id in pad_ids {
            if let Some(pad) = self.pads.get(&id) {
                out.push(TabletEvent::PadAdded {
                    id,
                    descriptor: pad.descriptor.clone(),
                });
            }
        }
        out
    }
}

#[derive(Debug)]
struct HostPadRing(ZwpTabletPadRingV2);

impl Drop for HostPadRing {
    fn drop(&mut self) {
        if self.0.is_alive() {
            self.0.destroy();
        }
    }
}

#[derive(Debug)]
struct HostPadStrip(ZwpTabletPadStripV2);

impl Drop for HostPadStrip {
    fn drop(&mut self) {
        if self.0.is_alive() {
            self.0.destroy();
        }
    }
}

#[derive(Debug)]
struct HostPadDial(ZwpTabletPadDialV2);

impl Drop for HostPadDial {
    fn drop(&mut self) {
        if self.0.is_alive() {
            self.0.destroy();
        }
    }
}

#[derive(Debug)]
struct HostPadGroup {
    rings: Vec<HostPadRing>,
    strips: Vec<HostPadStrip>,
    dials: Vec<HostPadDial>,
    group: ZwpTabletPadGroupV2,
}

impl Drop for HostPadGroup {
    fn drop(&mut self) {
        // Destroy child rings, strips, and dials strictly BEFORE group.destroy().
        self.rings.clear();
        self.strips.clear();
        self.dials.clear();
        if self.group.is_alive() {
            self.group.destroy();
        }
    }
}

#[derive(Debug)]
struct HostPad {
    groups: Vec<HostPadGroup>,
    pad: ZwpTabletPadV2,
}

impl Drop for HostPad {
    fn drop(&mut self) {
        // Destroy child groups (and their rings/strips/dials) strictly BEFORE pad.destroy().
        self.groups.clear();
        if self.pad.is_alive() {
            self.pad.destroy();
        }
    }
}

#[derive(Debug)]
struct HostTool {
    cursor_shape_device: Option<WpCursorShapeDeviceV1>,
    tool: ZwpTabletToolV2,
}

impl Drop for HostTool {
    fn drop(&mut self) {
        if let Some(device) = self.cursor_shape_device.take()
            && device.is_alive()
        {
            device.destroy();
        }
        if self.tool.is_alive() {
            self.tool.destroy();
        }
    }
}

#[derive(Debug)]
struct HostTablet(ZwpTabletV2);

impl Drop for HostTablet {
    fn drop(&mut self) {
        if self.0.is_alive() {
            self.0.destroy();
        }
    }
}

/// User data attached to a host `zwp_tablet_seat_v2` proxy.
#[derive(Debug, Clone, Eq, PartialEq)]
pub(crate) struct TabletSeatProxyData {
    seat_id: SctkObjectId,
}

/// RAII container for a host `zwp_tablet_seat_v2` and all devices created from
/// it, guaranteeing strict child-before-parent Wayland destroy ordering.
#[derive(Debug)]
struct HostTabletSeat {
    pads: BTreeMap<TabletPadId, HostPad>,
    tools: BTreeMap<TabletToolId, HostTool>,
    tablets: BTreeMap<TabletId, HostTablet>,
    tablet_seat: ZwpTabletSeatV2,
}

impl Drop for HostTabletSeat {
    fn drop(&mut self) {
        // Destroy child pads (rings/strips/dials -> groups -> pads), tools,
        // and tablets strictly BEFORE `zwp_tablet_seat_v2.destroy()`.
        self.pads.clear();
        self.tools.clear();
        self.tablets.clear();
        if self.tablet_seat.is_alive() {
            self.tablet_seat.destroy();
        }
    }
}

// TODO: Replace this thin wrapper with an upstream `smithay-client-toolkit`
// `zwp_tablet_v2` helper if SCTK adds one (0.21.1 does not provide a
// client-side wrapper for `tablet-v2`).
/// Bound host `zwp_tablet_manager_v2` (v1 & v2) global with RAII `destroy()` on
/// drop and dynamic registry attach/remove support.
#[derive(Debug)]
pub(crate) struct HostTabletManager {
    global_name: u32,
    #[cfg(test)]
    version: u32,
    manager: ZwpTabletManagerV2,
}

impl HostTabletManager {
    pub(crate) fn bind(globals: &GlobalList, qh: &QueueHandle<WprsClientState>) -> Option<Self> {
        let global_name = globals.contents().with_list(|list| {
            list.iter()
                .find(|g| g.interface == ZwpTabletManagerV2::interface().name)
                .map(|g| g.name)
        });
        let Some(global_name) = global_name else {
            debug!("zwp_tablet_manager_v2 is not available.");
            return None;
        };
        match globals.bind::<ZwpTabletManagerV2, _, _>(qh, 1..=MAX_HOST_TABLET_MANAGER_VERSION, ())
        {
            Ok(manager) => Some(Self {
                global_name,
                #[cfg(test)]
                version: manager.version(),
                manager,
            }),
            Err(err) => {
                warn!("zwp_tablet_manager_v2 is not available: {err}");
                None
            },
        }
    }

    pub(crate) fn bind_runtime(
        registry: &RegistryState,
        qh: &QueueHandle<WprsClientState>,
        name: u32,
    ) -> Option<Self> {
        match registry.bind_specific::<ZwpTabletManagerV2, _, _>(
            qh,
            name,
            1..=MAX_HOST_TABLET_MANAGER_VERSION,
            (),
        ) {
            Ok(manager) => Some(Self {
                global_name: name,
                #[cfg(test)]
                version: manager.version(),
                manager,
            }),
            Err(err) => {
                warn!(name, "Failed to bind runtime zwp_tablet_manager_v2: {err}");
                None
            },
        }
    }

    pub(crate) fn global_name(&self) -> u32 {
        self.global_name
    }

    #[cfg(test)]
    pub(crate) fn version(&self) -> u32 {
        self.version
    }

    fn get_tablet_seat(&self, seat: &WlSeat, qh: &QueueHandle<WprsClientState>) -> HostTabletSeat {
        let tablet_seat =
            self.manager
                .get_tablet_seat(seat, qh, TabletSeatProxyData { seat_id: seat.id() });
        HostTabletSeat {
            pads: BTreeMap::new(),
            tools: BTreeMap::new(),
            tablets: BTreeMap::new(),
            tablet_seat,
        }
    }
}

impl Drop for HostTabletManager {
    fn drop(&mut self) {
        if self.manager.is_alive() {
            self.manager.destroy();
        }
    }
}

impl RegistryHandler<WprsClientState> for HostTabletManager {
    fn new_global(
        data: &mut WprsClientState,
        _conn: &Connection,
        qh: &QueueHandle<WprsClientState>,
        name: u32,
        interface: &str,
        _version: u32,
    ) {
        if interface == ZwpTabletManagerV2::interface().name {
            data.on_tablet_global_added(qh, name);
        }
    }

    fn remove_global(
        data: &mut WprsClientState,
        _conn: &Connection,
        _qh: &QueueHandle<WprsClientState>,
        name: u32,
        interface: &str,
    ) {
        if interface == ZwpTabletManagerV2::interface().name {
            data.on_tablet_global_removed(name);
        }
    }
}

/// Complete client-side host tablet seat, proxy index, and protocol tracker
/// owned by [`WprsClientState`].
#[derive(Debug, Default)]
pub(crate) struct ClientTabletState {
    seats: HashMap<SctkObjectId, HostTabletSeat>,
    tablet_by_proxy: HashMap<SctkObjectId, (SctkObjectId, TabletId)>,
    tool_by_proxy: HashMap<SctkObjectId, (SctkObjectId, TabletToolId)>,
    pad_by_proxy: HashMap<SctkObjectId, (SctkObjectId, TabletPadId)>,
    group_by_proxy: HashMap<SctkObjectId, (SctkObjectId, TabletPadId, u32)>,
    ring_by_proxy: HashMap<SctkObjectId, (TabletPadId, u32, u32)>,
    strip_by_proxy: HashMap<SctkObjectId, (TabletPadId, u32, u32)>,
    dial_by_proxy: HashMap<SctkObjectId, (TabletPadId, u32, u32)>,
    tracker: ClientTabletTracker<SctkObjectId>,
}

impl ClientTabletState {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn has_active_tool_grab(&self) -> bool {
        self.tracker.has_active_tool_grab()
    }

    #[cfg(test)]
    pub(crate) fn active_seat_count(&self) -> usize {
        self.seats.len()
    }

    pub(crate) fn ensure_seat(
        &mut self,
        manager: &HostTabletManager,
        seat: &WlSeat,
        qh: &QueueHandle<WprsClientState>,
    ) {
        let seat_id = seat.id();
        if self.seats.contains_key(&seat_id) || !seat.is_alive() {
            return;
        }
        let host_seat = manager.get_tablet_seat(seat, qh);
        self.seats.insert(seat_id, host_seat);
    }

    fn is_live_tablet_seat(&self, seat_id: &SctkObjectId, proxy: &ZwpTabletSeatV2) -> bool {
        self.seats
            .get(seat_id)
            .is_some_and(|s| s.tablet_seat == *proxy)
    }

    fn unindex_pad(&mut self, host_pad: &HostPad) {
        let _ = self.pad_by_proxy.remove(&host_pad.pad.id());
        for group in &host_pad.groups {
            let _ = self.group_by_proxy.remove(&group.group.id());
            for ring in &group.rings {
                let _ = self.ring_by_proxy.remove(&ring.0.id());
            }
            for strip in &group.strips {
                let _ = self.strip_by_proxy.remove(&strip.0.id());
            }
            for dial in &group.dials {
                let _ = self.dial_by_proxy.remove(&dial.0.id());
            }
        }
    }

    fn remove_seat_proxies(&mut self, seat_id: &SctkObjectId) {
        if let Some(host_seat) = self.seats.remove(seat_id) {
            for host_pad in host_seat.pads.values() {
                self.unindex_pad(host_pad);
            }
            for host_tool in host_seat.tools.values() {
                let _ = self.tool_by_proxy.remove(&host_tool.tool.id());
            }
            for host_tablet in host_seat.tablets.values() {
                let _ = self.tablet_by_proxy.remove(&host_tablet.0.id());
            }
            // Dropping `host_seat` destroys pads (children -> groups -> pads),
            // tools, tablets, and finally `zwp_tablet_seat_v2`.
            drop(host_seat);
        }
    }

    pub(crate) fn on_seat_removed(&mut self, seat_id: &SctkObjectId) -> Vec<TabletEvent> {
        let events = self.tracker.on_seat_removed(seat_id);
        self.remove_seat_proxies(seat_id);
        events
    }

    pub(crate) fn remove_all_for_global_removal(&mut self) -> Vec<TabletEvent> {
        let events = self.tracker.remove_all_devices();
        let seat_ids: Vec<SctkObjectId> = self.seats.keys().cloned().collect();
        for seat_id in seat_ids {
            self.remove_seat_proxies(&seat_id);
        }
        events
    }

    /// Drops every host tablet proxy in strict child-before-parent order on
    /// `WprsClientState::drop` without sending wire events.
    pub(crate) fn clear_all_proxies(&mut self) {
        let _ = self.tracker.remove_all_devices();
        let seat_ids: Vec<SctkObjectId> = self.seats.keys().cloned().collect();
        for seat_id in seat_ids {
            self.remove_seat_proxies(&seat_id);
        }
    }

    pub(crate) fn on_surface_destroyed(&mut self, client_id: ClientId, surface_id: WlSurfaceId) {
        self.tracker.on_surface_destroyed(client_id, surface_id);
    }

    pub(crate) fn on_client_disconnected(&mut self, client_id: ClientId) {
        self.tracker.on_client_disconnected(client_id);
    }

    pub(crate) fn reset_focus_for_disconnect(&mut self) {
        self.tracker.reset_focus_for_disconnect();
    }

    pub(crate) fn replay_announced_devices(&self) -> Vec<TabletEvent> {
        self.tracker.replay_announced_devices()
    }

    pub(crate) fn set_tool_cursor(
        &self,
        tool_id: TabletToolId,
        serial: u32,
        surface: Option<&WlSurface>,
        hotspot: Point<i32>,
    ) {
        for seat in self.seats.values() {
            if let Some(host_tool) = seat.tools.get(&tool_id) {
                if host_tool.tool.is_alive() {
                    host_tool
                        .tool
                        .set_cursor(serial, surface, hotspot.x, hotspot.y);
                }
                return;
            }
        }
    }

    pub(crate) fn set_tool_cursor_shape(
        &mut self,
        tool_id: TabletToolId,
        serial: u32,
        shape: CursorShape,
        manager: &CursorShapeManager,
        qh: &QueueHandle<WprsClientState>,
    ) {
        for seat in self.seats.values_mut() {
            let Some(host_tool) = seat.tools.get_mut(&tool_id) else {
                continue;
            };
            if !host_tool.tool.is_alive() {
                return;
            }
            let device = host_tool.cursor_shape_device.get_or_insert_with(|| {
                manager
                    .inner()
                    .get_tablet_tool_v2(&host_tool.tool, qh, GlobalData)
            });
            if device.is_alive() {
                device.set_shape(serial, shape.to_wp_shape(device.version()));
            }
            return;
        }
    }

    pub(crate) fn set_pad_feedback(
        &self,
        pad_id: TabletPadId,
        target: TabletFeedbackTarget,
        description: String,
        serial: u32,
    ) {
        for seat in self.seats.values() {
            let Some(host_pad) = seat.pads.get(&pad_id) else {
                continue;
            };
            match target {
                TabletFeedbackTarget::Button { button } => {
                    if host_pad.pad.is_alive() {
                        host_pad.pad.set_feedback(button, description, serial);
                    }
                },
                TabletFeedbackTarget::Ring { group, ring } => {
                    if let Some(host_ring) = host_pad
                        .groups
                        .get(group as usize)
                        .and_then(|g| g.rings.get(ring as usize))
                        && host_ring.0.is_alive()
                    {
                        host_ring.0.set_feedback(description, serial);
                    }
                },
                TabletFeedbackTarget::Strip { group, strip } => {
                    if let Some(host_strip) = host_pad
                        .groups
                        .get(group as usize)
                        .and_then(|g| g.strips.get(strip as usize))
                        && host_strip.0.is_alive()
                    {
                        host_strip.0.set_feedback(description, serial);
                    }
                },
                TabletFeedbackTarget::Dial { group, dial } => {
                    if let Some(host_dial) = host_pad
                        .groups
                        .get(group as usize)
                        .and_then(|g| g.dials.get(dial as usize))
                        && host_dial.0.is_alive()
                    {
                        host_dial.0.set_feedback(description, serial);
                    }
                },
            }
            return;
        }
    }
}

impl WprsClientState {
    pub(crate) fn send_tablet_event(&self, event: TabletEvent) {
        self.serializer
            .writer()
            .send(SendType::Object(Event::Tablet(event)));
    }

    pub(crate) fn send_tablet_events(&self, events: Vec<TabletEvent>) {
        if events.is_empty() {
            return;
        }
        let writer = self.serializer.writer();
        for event in events {
            writer.send(SendType::Object(Event::Tablet(event)));
        }
    }

    pub(crate) fn cancel_all_tablet_focus(&mut self) {
        let events = self.tablet.tracker.cancel_all_active_focus();
        self.send_tablet_events(events);
    }

    pub(crate) fn clear_all_host_tablet_seats(&mut self) {
        self.tablet.clear_all_proxies();
    }

    pub(crate) fn on_host_seat_removed_tablet(&mut self, seat_id: &SctkObjectId) {
        let events = self.tablet.on_seat_removed(seat_id);
        self.send_tablet_events(events);
    }

    pub(crate) fn on_tablet_global_added(&mut self, qh: &QueueHandle<Self>, name: u32) {
        if self.globals.tablet_manager.is_some() {
            return;
        }
        let Some(manager) = HostTabletManager::bind_runtime(&self.globals.registry_state, qh, name)
        else {
            return;
        };
        for seat_obj in &self.input.seat_objects {
            self.tablet.ensure_seat(&manager, &seat_obj.seat, qh);
        }
        self.globals.tablet_manager = Some(manager);
    }

    pub(crate) fn on_tablet_global_removed(&mut self, name: u32) {
        if !self
            .globals
            .tablet_manager
            .as_ref()
            .is_some_and(|mgr| mgr.global_name() == name)
        {
            return;
        }
        // Destroy all host tablet seats and their children strictly BEFORE
        // dropping `zwp_tablet_manager_v2`.
        let events = self.tablet.remove_all_for_global_removal();
        self.globals.tablet_manager = None;
        self.send_tablet_events(events);
    }

    pub(crate) fn on_tablet_surface_destroyed(
        &mut self,
        client_id: ClientId,
        surface_id: WlSurfaceId,
    ) {
        self.tablet.on_surface_destroyed(client_id, surface_id);
    }

    pub(crate) fn on_tablet_client_disconnected(&mut self, client_id: ClientId) {
        self.tablet.on_client_disconnected(client_id);
    }

    fn cancel_undropped_dnd_if_no_grab(&mut self) {
        if !self.tablet.has_active_tool_grab()
            && !self.input.touch.has_active_slots()
            && self.input.pressed_buttons.is_empty()
            && let Some(source_id) = self.selection.take_undropped_dnd_source()
        {
            self.serializer
                .writer()
                .send(SendType::Object(Event::Data(DataEvent::SourceEvent(
                    DataSourceEvent::DnDCancelled { source_id },
                ))));
        }
    }
}

impl Dispatch<ZwpTabletSeatV2, TabletSeatProxyData> for WprsClientState {
    event_created_child!(WprsClientState, ZwpTabletSeatV2, [
        zwp_tablet_seat_v2::EVT_TABLET_ADDED_OPCODE => (ZwpTabletV2, ()),
        zwp_tablet_seat_v2::EVT_TOOL_ADDED_OPCODE => (ZwpTabletToolV2, ()),
        zwp_tablet_seat_v2::EVT_PAD_ADDED_OPCODE => (ZwpTabletPadV2, ()),
    ]);

    #[instrument(skip_all, level = "debug")]
    fn event(
        state: &mut Self,
        proxy: &ZwpTabletSeatV2,
        event: zwp_tablet_seat_v2::Event,
        data: &TabletSeatProxyData,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if !state.tablet.is_live_tablet_seat(&data.seat_id, proxy) {
            match event {
                zwp_tablet_seat_v2::Event::TabletAdded { id } if id.is_alive() => {
                    id.destroy();
                },
                zwp_tablet_seat_v2::Event::ToolAdded { id } if id.is_alive() => {
                    id.destroy();
                },
                zwp_tablet_seat_v2::Event::PadAdded { id } if id.is_alive() => {
                    id.destroy();
                },
                _ => {},
            }
            return;
        }

        match event {
            zwp_tablet_seat_v2::Event::TabletAdded { id: tablet_proxy } => {
                let tablet_id = state.tablet.tracker.register_tablet(data.seat_id.clone());
                let proxy_id = tablet_proxy.id();
                state
                    .tablet
                    .tablet_by_proxy
                    .insert(proxy_id, (data.seat_id.clone(), tablet_id));
                if let Some(seat) = state.tablet.seats.get_mut(&data.seat_id) {
                    seat.tablets.insert(tablet_id, HostTablet(tablet_proxy));
                }
            },
            zwp_tablet_seat_v2::Event::ToolAdded { id: tool_proxy } => {
                let tool_id = state.tablet.tracker.register_tool(data.seat_id.clone());
                let proxy_id = tool_proxy.id();
                state
                    .tablet
                    .tool_by_proxy
                    .insert(proxy_id, (data.seat_id.clone(), tool_id));
                if let Some(seat) = state.tablet.seats.get_mut(&data.seat_id) {
                    seat.tools.insert(
                        tool_id,
                        HostTool {
                            cursor_shape_device: None,
                            tool: tool_proxy,
                        },
                    );
                }
            },
            zwp_tablet_seat_v2::Event::PadAdded { id: pad_proxy } => {
                let pad_id = state.tablet.tracker.register_pad(data.seat_id.clone());
                let proxy_id = pad_proxy.id();
                state
                    .tablet
                    .pad_by_proxy
                    .insert(proxy_id, (data.seat_id.clone(), pad_id));
                if let Some(seat) = state.tablet.seats.get_mut(&data.seat_id) {
                    seat.pads.insert(
                        pad_id,
                        HostPad {
                            groups: Vec::new(),
                            pad: pad_proxy,
                        },
                    );
                }
            },
            _ => {},
        }
    }
}

impl Dispatch<ZwpTabletV2, ()> for WprsClientState {
    #[instrument(skip_all, level = "debug")]
    fn event(
        state: &mut Self,
        proxy: &ZwpTabletV2,
        event: zwp_tablet_v2::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        let Some((seat_id, tablet_id)) = state.tablet.tablet_by_proxy.get(&proxy.id()).cloned()
        else {
            return;
        };
        match event {
            zwp_tablet_v2::Event::Name { name } => {
                state.tablet.tracker.on_tablet_name(tablet_id, name);
            },
            zwp_tablet_v2::Event::Id { vid, pid } => {
                state.tablet.tracker.on_tablet_id(tablet_id, vid, pid);
            },
            zwp_tablet_v2::Event::Path { path } => {
                state.tablet.tracker.on_tablet_path(tablet_id, path);
            },
            zwp_tablet_v2::Event::Bustype { bustype } => {
                if let WEnum::Value(bt) = bustype
                    && let Some(wire_bt) = tablet_bus_type_from_client(bt)
                {
                    state.tablet.tracker.on_tablet_bustype(tablet_id, wire_bt);
                }
            },
            zwp_tablet_v2::Event::Done => {
                if let Some(ev) = state.tablet.tracker.on_tablet_done(tablet_id) {
                    state.send_tablet_event(ev);
                }
            },
            zwp_tablet_v2::Event::Removed => {
                let events = state.tablet.tracker.on_tablet_removed(tablet_id);
                let _ = state.tablet.tablet_by_proxy.remove(&proxy.id());
                if let Some(seat) = state.tablet.seats.get_mut(&seat_id) {
                    let _ = seat.tablets.remove(&tablet_id);
                }
                state.send_tablet_events(events);
            },
            _ => {},
        }
    }
}

impl Dispatch<ZwpTabletToolV2, ()> for WprsClientState {
    #[instrument(skip_all, level = "debug")]
    fn event(
        state: &mut Self,
        proxy: &ZwpTabletToolV2,
        event: zwp_tablet_tool_v2::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        let Some((seat_id, tool_id)) = state.tablet.tool_by_proxy.get(&proxy.id()).cloned() else {
            return;
        };
        let suppress = state.is_input_suppressed(BootTime::now());
        match event {
            zwp_tablet_tool_v2::Event::Type { tool_type } => {
                if let WEnum::Value(tt) = tool_type
                    && let Some(wire_tt) = tablet_tool_type_from_client(tt)
                {
                    state.tablet.tracker.on_tool_type(tool_id, wire_tt);
                }
            },
            zwp_tablet_tool_v2::Event::HardwareSerial {
                hardware_serial_hi,
                hardware_serial_lo,
            } => {
                state.tablet.tracker.on_tool_hardware_serial(
                    tool_id,
                    hardware_serial_hi,
                    hardware_serial_lo,
                );
            },
            zwp_tablet_tool_v2::Event::HardwareIdWacom {
                hardware_id_hi,
                hardware_id_lo,
            } => {
                state.tablet.tracker.on_tool_hardware_id_wacom(
                    tool_id,
                    hardware_id_hi,
                    hardware_id_lo,
                );
            },
            zwp_tablet_tool_v2::Event::Capability { capability } => {
                if let WEnum::Value(cap) = capability
                    && let Some(wire_cap) = tablet_tool_capability_from_client(cap)
                {
                    state.tablet.tracker.on_tool_capability(tool_id, wire_cap);
                }
            },
            zwp_tablet_tool_v2::Event::Done => {
                if let Some(ev) = state.tablet.tracker.on_tool_done(tool_id) {
                    state.send_tablet_event(ev);
                }
            },
            zwp_tablet_tool_v2::Event::Removed => {
                let events = state.tablet.tracker.on_tool_removed(tool_id);
                let _ = state.tablet.tool_by_proxy.remove(&proxy.id());
                if let Some(seat) = state.tablet.seats.get_mut(&seat_id) {
                    let _ = seat.tools.remove(&tool_id);
                }
                state.send_tablet_events(events);
                state.cancel_undropped_dnd_if_no_grab();
            },
            zwp_tablet_tool_v2::Event::ProximityIn {
                serial,
                tablet,
                surface,
            } => {
                let Some(&(_, tablet_id)) = state.tablet.tablet_by_proxy.get(&tablet.id()) else {
                    return;
                };
                let target = state
                    .object_bimap
                    .get_by_right(&surface.id())
                    .copied()
                    .filter(|cs| !state.is_surface_detached(cs.client, cs.surface));
                let events = state
                    .tablet
                    .tracker
                    .on_tool_proximity_in(tool_id, tablet_id, target, serial, suppress);
                state.send_tablet_events(events);
            },
            zwp_tablet_tool_v2::Event::ProximityOut => {
                let events = state.tablet.tracker.on_tool_proximity_out(tool_id);
                state.send_tablet_events(events);
                state.cancel_undropped_dnd_if_no_grab();
            },
            zwp_tablet_tool_v2::Event::Down { serial } => {
                let (events, grab_serial) =
                    state.tablet.tracker.on_tool_down(tool_id, serial, suppress);
                if let Some(serial) = grab_serial {
                    state.input.last_implicit_grab_serial = Some(serial);
                }
                state.send_tablet_events(events);
            },
            zwp_tablet_tool_v2::Event::Up => {
                let events = state.tablet.tracker.on_tool_up(tool_id, suppress);
                state.send_tablet_events(events);
                state.cancel_undropped_dnd_if_no_grab();
            },
            zwp_tablet_tool_v2::Event::Motion { x, y } => {
                let events = state
                    .tablet
                    .tracker
                    .on_tool_motion(tool_id, Point { x, y }, suppress);
                state.send_tablet_events(events);
            },
            zwp_tablet_tool_v2::Event::Pressure { pressure } => {
                let events = state
                    .tablet
                    .tracker
                    .on_tool_pressure(tool_id, pressure, suppress);
                state.send_tablet_events(events);
            },
            zwp_tablet_tool_v2::Event::Distance { distance } => {
                let events = state
                    .tablet
                    .tracker
                    .on_tool_distance(tool_id, distance, suppress);
                state.send_tablet_events(events);
            },
            zwp_tablet_tool_v2::Event::Tilt { tilt_x, tilt_y } => {
                let events = state
                    .tablet
                    .tracker
                    .on_tool_tilt(tool_id, tilt_x, tilt_y, suppress);
                state.send_tablet_events(events);
            },
            zwp_tablet_tool_v2::Event::Rotation { degrees } => {
                let events = state
                    .tablet
                    .tracker
                    .on_tool_rotation(tool_id, degrees, suppress);
                state.send_tablet_events(events);
            },
            zwp_tablet_tool_v2::Event::Slider { position } => {
                let events = state
                    .tablet
                    .tracker
                    .on_tool_slider(tool_id, position, suppress);
                state.send_tablet_events(events);
            },
            zwp_tablet_tool_v2::Event::Wheel { degrees, clicks } => {
                let events = state
                    .tablet
                    .tracker
                    .on_tool_wheel(tool_id, degrees, clicks, suppress);
                state.send_tablet_events(events);
            },
            zwp_tablet_tool_v2::Event::Button {
                serial,
                button,
                state: btn_state,
            } => {
                let WEnum::Value(btn_state) = btn_state else {
                    return;
                };
                let Some(wire_state) = tablet_button_state_from_client_tool(btn_state) else {
                    return;
                };
                let (events, grab_serial) = state
                    .tablet
                    .tracker
                    .on_tool_button(tool_id, serial, button, wire_state, suppress);
                if let Some(serial) = grab_serial {
                    state.input.last_implicit_grab_serial = Some(serial);
                }
                state.send_tablet_events(events);
                if wire_state == TabletButtonState::Released {
                    state.cancel_undropped_dnd_if_no_grab();
                }
            },
            zwp_tablet_tool_v2::Event::Frame { time } => {
                let events = state.tablet.tracker.on_tool_frame(tool_id, time, suppress);
                state.send_tablet_events(events);
            },
            _ => {},
        }
    }
}

impl Dispatch<ZwpTabletPadV2, ()> for WprsClientState {
    event_created_child!(WprsClientState, ZwpTabletPadV2, [
        zwp_tablet_pad_v2::EVT_GROUP_OPCODE => (ZwpTabletPadGroupV2, ()),
    ]);

    #[instrument(skip_all, level = "debug")]
    fn event(
        state: &mut Self,
        proxy: &ZwpTabletPadV2,
        event: zwp_tablet_pad_v2::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        let Some((seat_id, pad_id)) = state.tablet.pad_by_proxy.get(&proxy.id()).cloned() else {
            if let zwp_tablet_pad_v2::Event::Group { pad_group } = event
                && pad_group.is_alive()
            {
                pad_group.destroy();
            }
            return;
        };
        let suppress = state.is_input_suppressed(BootTime::now());
        match event {
            zwp_tablet_pad_v2::Event::Group { pad_group } => {
                let Some(group_idx) = state.tablet.tracker.on_pad_group_added(pad_id) else {
                    if pad_group.is_alive() {
                        pad_group.destroy();
                    }
                    return;
                };
                let group_proxy_id = pad_group.id();
                state
                    .tablet
                    .group_by_proxy
                    .insert(group_proxy_id, (seat_id.clone(), pad_id, group_idx));
                if let Some(host_pad) = state
                    .tablet
                    .seats
                    .get_mut(&seat_id)
                    .and_then(|s| s.pads.get_mut(&pad_id))
                {
                    host_pad.groups.push(HostPadGroup {
                        rings: Vec::new(),
                        strips: Vec::new(),
                        dials: Vec::new(),
                        group: pad_group,
                    });
                }
            },
            zwp_tablet_pad_v2::Event::Path { path } => {
                state.tablet.tracker.on_pad_path(pad_id, path);
            },
            zwp_tablet_pad_v2::Event::Buttons { buttons } => {
                state.tablet.tracker.on_pad_buttons(pad_id, buttons);
            },
            zwp_tablet_pad_v2::Event::Done => {
                if let Some(ev) = state.tablet.tracker.on_pad_done(pad_id) {
                    state.send_tablet_event(ev);
                }
            },
            zwp_tablet_pad_v2::Event::Button {
                time,
                button,
                state: btn_state,
            } => {
                let WEnum::Value(btn_state) = btn_state else {
                    return;
                };
                let Some(wire_state) = tablet_button_state_from_client_pad(btn_state) else {
                    return;
                };
                let events = state
                    .tablet
                    .tracker
                    .on_pad_button(pad_id, time, button, wire_state, suppress);
                state.send_tablet_events(events);
            },
            zwp_tablet_pad_v2::Event::Enter {
                serial,
                tablet,
                surface,
            } => {
                let Some(&(_, tablet_id)) = state.tablet.tablet_by_proxy.get(&tablet.id()) else {
                    return;
                };
                let target = state
                    .object_bimap
                    .get_by_right(&surface.id())
                    .copied()
                    .filter(|cs| !state.is_surface_detached(cs.client, cs.surface));
                let events = state
                    .tablet
                    .tracker
                    .on_pad_enter(pad_id, tablet_id, target, serial, suppress);
                state.send_tablet_events(events);
            },
            zwp_tablet_pad_v2::Event::Leave { serial, surface: _ } => {
                let events = state.tablet.tracker.on_pad_leave(pad_id, serial);
                state.send_tablet_events(events);
            },
            zwp_tablet_pad_v2::Event::Removed => {
                let events = state.tablet.tracker.on_pad_removed(pad_id);
                if let Some(host_pad) = state
                    .tablet
                    .seats
                    .get_mut(&seat_id)
                    .and_then(|s| s.pads.remove(&pad_id))
                {
                    state.tablet.unindex_pad(&host_pad);
                    // Drop sends ring/strip/dial -> group -> pad destroy strictly in order.
                    drop(host_pad);
                }
                state.send_tablet_events(events);
            },
            _ => {},
        }
    }
}

impl Dispatch<ZwpTabletPadGroupV2, ()> for WprsClientState {
    event_created_child!(WprsClientState, ZwpTabletPadGroupV2, [
        zwp_tablet_pad_group_v2::EVT_RING_OPCODE => (ZwpTabletPadRingV2, ()),
        zwp_tablet_pad_group_v2::EVT_STRIP_OPCODE => (ZwpTabletPadStripV2, ()),
        zwp_tablet_pad_group_v2::EVT_DIAL_OPCODE => (ZwpTabletPadDialV2, ()),
    ]);

    #[instrument(skip_all, level = "debug")]
    fn event(
        state: &mut Self,
        proxy: &ZwpTabletPadGroupV2,
        event: zwp_tablet_pad_group_v2::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        let Some((seat_id, pad_id, group_idx)) =
            state.tablet.group_by_proxy.get(&proxy.id()).cloned()
        else {
            match event {
                zwp_tablet_pad_group_v2::Event::Ring { ring } if ring.is_alive() => {
                    ring.destroy();
                },
                zwp_tablet_pad_group_v2::Event::Strip { strip } if strip.is_alive() => {
                    strip.destroy();
                },
                zwp_tablet_pad_group_v2::Event::Dial { dial } if dial.is_alive() => {
                    dial.destroy();
                },
                _ => {},
            }
            return;
        };
        let suppress = state.is_input_suppressed(BootTime::now());
        match event {
            zwp_tablet_pad_group_v2::Event::Buttons { buttons } => {
                let decoded = decode_u32_array(&buttons);
                if let Some(ev) = state
                    .tablet
                    .tracker
                    .on_pad_group_buttons(pad_id, group_idx, decoded)
                {
                    state.send_tablet_event(ev);
                }
            },
            zwp_tablet_pad_group_v2::Event::Ring { ring } => {
                let Some(ring_idx) = state
                    .tablet
                    .tracker
                    .on_pad_group_ring_added(pad_id, group_idx)
                else {
                    if ring.is_alive() {
                        ring.destroy();
                    }
                    return;
                };
                state
                    .tablet
                    .ring_by_proxy
                    .insert(ring.id(), (pad_id, group_idx, ring_idx));
                if let Some(host_group) = state
                    .tablet
                    .seats
                    .get_mut(&seat_id)
                    .and_then(|s| s.pads.get_mut(&pad_id))
                    .and_then(|p| p.groups.get_mut(group_idx as usize))
                {
                    host_group.rings.push(HostPadRing(ring));
                }
            },
            zwp_tablet_pad_group_v2::Event::Strip { strip } => {
                let Some(strip_idx) = state
                    .tablet
                    .tracker
                    .on_pad_group_strip_added(pad_id, group_idx)
                else {
                    if strip.is_alive() {
                        strip.destroy();
                    }
                    return;
                };
                state
                    .tablet
                    .strip_by_proxy
                    .insert(strip.id(), (pad_id, group_idx, strip_idx));
                if let Some(host_group) = state
                    .tablet
                    .seats
                    .get_mut(&seat_id)
                    .and_then(|s| s.pads.get_mut(&pad_id))
                    .and_then(|p| p.groups.get_mut(group_idx as usize))
                {
                    host_group.strips.push(HostPadStrip(strip));
                }
            },
            zwp_tablet_pad_group_v2::Event::Dial { dial } => {
                let Some(dial_idx) = state
                    .tablet
                    .tracker
                    .on_pad_group_dial_added(pad_id, group_idx)
                else {
                    if dial.is_alive() {
                        dial.destroy();
                    }
                    return;
                };
                state
                    .tablet
                    .dial_by_proxy
                    .insert(dial.id(), (pad_id, group_idx, dial_idx));
                if let Some(host_group) = state
                    .tablet
                    .seats
                    .get_mut(&seat_id)
                    .and_then(|s| s.pads.get_mut(&pad_id))
                    .and_then(|p| p.groups.get_mut(group_idx as usize))
                {
                    host_group.dials.push(HostPadDial(dial));
                }
            },
            zwp_tablet_pad_group_v2::Event::Modes { modes } => {
                state
                    .tablet
                    .tracker
                    .on_pad_group_modes(pad_id, group_idx, modes);
            },
            zwp_tablet_pad_group_v2::Event::Done => {
                if let Some(ev) = state.tablet.tracker.on_pad_group_done(pad_id, group_idx) {
                    state.send_tablet_event(ev);
                }
            },
            zwp_tablet_pad_group_v2::Event::ModeSwitch { time, serial, mode } => {
                let events = state
                    .tablet
                    .tracker
                    .on_pad_group_mode_switch(pad_id, group_idx, time, serial, mode, suppress);
                state.send_tablet_events(events);
            },
            _ => {},
        }
    }
}

impl Dispatch<ZwpTabletPadRingV2, ()> for WprsClientState {
    #[instrument(skip_all, level = "debug")]
    fn event(
        state: &mut Self,
        proxy: &ZwpTabletPadRingV2,
        event: zwp_tablet_pad_ring_v2::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        let Some(&(pad_id, group_idx, ring_idx)) = state.tablet.ring_by_proxy.get(&proxy.id())
        else {
            return;
        };
        let suppress = state.is_input_suppressed(BootTime::now());
        match event {
            zwp_tablet_pad_ring_v2::Event::Source { source } => {
                if let WEnum::Value(src) = source
                    && let Some(wire_src) = tablet_pad_source_from_client_ring(src)
                {
                    let events = state
                        .tablet
                        .tracker
                        .on_pad_ring_source(pad_id, group_idx, ring_idx, wire_src, suppress);
                    state.send_tablet_events(events);
                }
            },
            zwp_tablet_pad_ring_v2::Event::Angle { degrees } => {
                let events = state
                    .tablet
                    .tracker
                    .on_pad_ring_angle(pad_id, group_idx, ring_idx, degrees, suppress);
                state.send_tablet_events(events);
            },
            zwp_tablet_pad_ring_v2::Event::Stop => {
                let events = state
                    .tablet
                    .tracker
                    .on_pad_ring_stop(pad_id, group_idx, ring_idx, suppress);
                state.send_tablet_events(events);
            },
            zwp_tablet_pad_ring_v2::Event::Frame { time } => {
                let events = state
                    .tablet
                    .tracker
                    .on_pad_ring_frame(pad_id, group_idx, ring_idx, time, suppress);
                state.send_tablet_events(events);
            },
            _ => {},
        }
    }
}

impl Dispatch<ZwpTabletPadStripV2, ()> for WprsClientState {
    #[instrument(skip_all, level = "debug")]
    fn event(
        state: &mut Self,
        proxy: &ZwpTabletPadStripV2,
        event: zwp_tablet_pad_strip_v2::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        let Some(&(pad_id, group_idx, strip_idx)) = state.tablet.strip_by_proxy.get(&proxy.id())
        else {
            return;
        };
        let suppress = state.is_input_suppressed(BootTime::now());
        match event {
            zwp_tablet_pad_strip_v2::Event::Source { source } => {
                if let WEnum::Value(src) = source
                    && let Some(wire_src) = tablet_pad_source_from_client_strip(src)
                {
                    let events = state
                        .tablet
                        .tracker
                        .on_pad_strip_source(pad_id, group_idx, strip_idx, wire_src, suppress);
                    state.send_tablet_events(events);
                }
            },
            zwp_tablet_pad_strip_v2::Event::Position { position } => {
                let events = state
                    .tablet
                    .tracker
                    .on_pad_strip_position(pad_id, group_idx, strip_idx, position, suppress);
                state.send_tablet_events(events);
            },
            zwp_tablet_pad_strip_v2::Event::Stop => {
                let events = state
                    .tablet
                    .tracker
                    .on_pad_strip_stop(pad_id, group_idx, strip_idx, suppress);
                state.send_tablet_events(events);
            },
            zwp_tablet_pad_strip_v2::Event::Frame { time } => {
                let events = state
                    .tablet
                    .tracker
                    .on_pad_strip_frame(pad_id, group_idx, strip_idx, time, suppress);
                state.send_tablet_events(events);
            },
            _ => {},
        }
    }
}

impl Dispatch<ZwpTabletPadDialV2, ()> for WprsClientState {
    #[instrument(skip_all, level = "debug")]
    fn event(
        state: &mut Self,
        proxy: &ZwpTabletPadDialV2,
        event: zwp_tablet_pad_dial_v2::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        let Some(&(pad_id, group_idx, dial_idx)) = state.tablet.dial_by_proxy.get(&proxy.id())
        else {
            return;
        };
        let suppress = state.is_input_suppressed(BootTime::now());
        match event {
            zwp_tablet_pad_dial_v2::Event::Delta { value120 } => {
                let events = state
                    .tablet
                    .tracker
                    .on_pad_dial_delta(pad_id, group_idx, dial_idx, value120, suppress);
                state.send_tablet_events(events);
            },
            zwp_tablet_pad_dial_v2::Event::Frame { time } => {
                let events = state
                    .tablet
                    .tracker
                    .on_pad_dial_frame(pad_id, group_idx, dial_idx, time, suppress);
                state.send_tablet_events(events);
            },
            _ => {},
        }
    }
}

#[cfg(test)]
#[path = "tablet_tests.rs"]
mod tests;

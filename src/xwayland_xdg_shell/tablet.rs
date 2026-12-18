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

//! Thin 1:1 `zwp_tablet_manager_v2` proxy (v1 and v2) bridging tablet seats,
//! tablets, tools, pads, pad groups, rings, strips, and dials between the outer
//! Wayland compositor and inner `Xwayland`.

#![forbid(unsafe_code)]

use std::collections::HashMap;

use smithay::input::Seat;
use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_manager_v2 as srv_mgr;
use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_manager_v2::ZwpTabletManagerV2 as SrvTabletManager;
use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_pad_dial_v2 as srv_dial;
use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_pad_dial_v2::ZwpTabletPadDialV2 as SrvTabletPadDial;
use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_pad_group_v2 as srv_group;
use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_pad_group_v2::ZwpTabletPadGroupV2 as SrvTabletPadGroup;
use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_pad_ring_v2 as srv_ring;
use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_pad_ring_v2::ZwpTabletPadRingV2 as SrvTabletPadRing;
use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_pad_strip_v2 as srv_strip;
use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_pad_strip_v2::ZwpTabletPadStripV2 as SrvTabletPadStrip;
use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_pad_v2 as srv_pad;
use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_pad_v2::ZwpTabletPadV2 as SrvTabletPad;
use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_seat_v2 as srv_seat;
use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_seat_v2::ZwpTabletSeatV2 as SrvTabletSeat;
use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_tool_v2 as srv_tool;
use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_tool_v2::ZwpTabletToolV2 as SrvTabletTool;
use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_v2 as srv_tablet;
use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_v2::ZwpTabletV2 as SrvTablet;
use smithay::reexports::wayland_server::Client;
use smithay::reexports::wayland_server::DataInit;
use smithay::reexports::wayland_server::Dispatch;
use smithay::reexports::wayland_server::DisplayHandle;
use smithay::reexports::wayland_server::GlobalDispatch;
use smithay::reexports::wayland_server::New;
use smithay::reexports::wayland_server::Resource;
use smithay::reexports::wayland_server::backend::ClientId as BackendClientId;
use smithay::reexports::wayland_server::backend::ObjectId as CompositorObjectId;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface as SrvWlSurface;
use smithay::utils::SERIAL_COUNTER;
use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::Dispatch as ClientDispatch;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::QueueHandle;
use smithay_client_toolkit::reexports::client::WEnum;
use smithay_client_toolkit::reexports::client::backend::ObjectId as ClientObjectId;
use smithay_client_toolkit::reexports::client::event_created_child;
use smithay_client_toolkit::reexports::client::globals::GlobalList;
use smithay_client_toolkit::reexports::client::protocol::wl_seat::WlSeat as ClientWlSeat;
use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_manager_v2::ZwpTabletManagerV2 as CliTabletManager;
use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_pad_dial_v2 as cli_dial;
use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_pad_dial_v2::ZwpTabletPadDialV2 as CliTabletPadDial;
use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_pad_group_v2 as cli_group;
use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_pad_group_v2::ZwpTabletPadGroupV2 as CliTabletPadGroup;
use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_pad_ring_v2 as cli_ring;
use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_pad_ring_v2::ZwpTabletPadRingV2 as CliTabletPadRing;
use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_pad_strip_v2 as cli_strip;
use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_pad_strip_v2::ZwpTabletPadStripV2 as CliTabletPadStrip;
use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_pad_v2 as cli_pad;
use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_pad_v2::ZwpTabletPadV2 as CliTabletPad;
use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_seat_v2 as cli_seat;
use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_seat_v2::ZwpTabletSeatV2 as CliTabletSeat;
use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_tool_v2 as cli_tool;
use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_tool_v2::ZwpTabletToolV2 as CliTabletTool;
use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_v2 as cli_tablet;
use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_v2::ZwpTabletV2 as CliTablet;
use smithay_client_toolkit::registry::RegistryHandler;
use smithay_client_toolkit::registry::RegistryState;

use crate::prelude::*;
use crate::xwayland_xdg_shell::MAX_WAYLAND_METADATA_BYTES;
use crate::xwayland_xdg_shell::WprsState;
use crate::xwayland_xdg_shell::input_proxies::BoundedSerialMap;
use crate::xwayland_xdg_shell::input_proxies::can_view_xwayland_client;
use crate::xwayland_xdg_shell::input_proxies::find_global_name;
use crate::xwayland_xdg_shell::input_proxies::logical_coord_to_client;
use crate::xwayland_xdg_shell::round_to_i32_half_up;
use crate::xwayland_xdg_shell::sanitize_wayland_string;

const MAX_TABLET_VERSION: u32 = 2;

/// Marker global data avoiding conflict with Smithay's `GlobalData` dispatch.
#[derive(Debug, Default, Copy, Clone)]
pub(crate) struct TabletManagerGlobalData;

/// Bound outer `zwp_tablet_manager_v2` global (v1..=2).
#[derive(Debug)]
pub(crate) struct OuterTabletManager {
    global_name: u32,
    manager: CliTabletManager,
}

impl OuterTabletManager {
    pub(crate) fn bind(globals: &GlobalList, qh: &QueueHandle<WprsState>) -> Option<Self> {
        let global_name = find_global_name(globals, CliTabletManager::interface().name)?;
        match globals.bind::<CliTabletManager, _, _>(qh, 1..=MAX_TABLET_VERSION, ()) {
            Ok(manager) => Some(Self {
                global_name,
                manager,
            }),
            Err(err) => {
                warn!("Outer zwp_tablet_manager_v2 is not available: {err}");
                None
            },
        }
    }

    pub(crate) fn bind_runtime(
        registry: &RegistryState,
        qh: &QueueHandle<WprsState>,
        name: u32,
    ) -> Option<Self> {
        match registry.bind_specific::<CliTabletManager, _, _>(qh, name, 1..=MAX_TABLET_VERSION, ())
        {
            Ok(manager) => Some(Self {
                global_name: name,
                manager,
            }),
            Err(err) => {
                warn!(name, "Failed to bind runtime zwp_tablet_manager_v2: {err}");
                None
            },
        }
    }

    pub(crate) const fn global_name(&self) -> u32 {
        self.global_name
    }

    pub(crate) fn version(&self) -> u32 {
        self.manager.version().min(MAX_TABLET_VERSION)
    }

    fn get_tablet_seat(&self, seat: &ClientWlSeat, qh: &QueueHandle<WprsState>) -> CliTabletSeat {
        self.manager.get_tablet_seat(seat, qh, ())
    }
}

impl Drop for OuterTabletManager {
    fn drop(&mut self) {
        self.manager.destroy();
    }
}

impl RegistryHandler<WprsState> for OuterTabletManager {
    fn new_global(
        data: &mut WprsState,
        _conn: &Connection,
        qh: &QueueHandle<WprsState>,
        name: u32,
        interface: &str,
        _version: u32,
    ) {
        if interface == CliTabletManager::interface().name {
            data.on_outer_tablet_manager_added(qh, name);
        }
    }

    fn remove_global(
        data: &mut WprsState,
        _conn: &Connection,
        _qh: &QueueHandle<WprsState>,
        name: u32,
        interface: &str,
    ) {
        if interface == CliTabletManager::interface().name {
            data.on_outer_tablet_manager_removed(name);
        }
    }
}

// ---------------------------------------------------------------------------
// Inner/outer resource user data and descriptors
// ---------------------------------------------------------------------------

#[derive(Debug, Copy, Clone)]
pub(crate) struct InnerTabletSeatData {
    id: u64,
}

#[derive(Debug, Clone)]
pub(crate) struct InnerOuterRef {
    outer_id: ClientObjectId,
}

#[derive(Debug, Default, Clone)]
struct TabletDesc {
    name: Option<String>,
    id: Option<(u32, u32)>,
    paths: Vec<String>,
    bustype: Option<u32>,
    done: bool,
}

#[derive(Debug)]
struct OuterTabletEntry {
    tablet_seat_id: ClientObjectId,
    proxy: CliTablet,
    desc: TabletDesc,
    inner_by_seat: HashMap<u64, SrvTablet>,
}

#[derive(Debug, Default, Clone)]
struct ToolDesc {
    tool_type: Option<u32>,
    hardware_serial: Option<(u32, u32)>,
    hardware_id_wacom: Option<(u32, u32)>,
    capabilities: Vec<u32>,
    done: bool,
}

#[derive(Debug)]
struct OuterToolEntry {
    tablet_seat_id: ClientObjectId,
    proxy: CliTabletTool,
    desc: ToolDesc,
    in_proximity_surface: Option<CompositorObjectId>,
    inner_by_seat: HashMap<u64, SrvTabletTool>,
}

#[derive(Debug, Default, Clone)]
struct PadGroupDesc {
    buttons: Option<Vec<u8>>,
    modes: Option<u32>,
    rings: Vec<ClientObjectId>,
    strips: Vec<ClientObjectId>,
    dials: Vec<ClientObjectId>,
    done: bool,
}

#[derive(Debug)]
struct OuterPadGroupEntry {
    pad_id: ClientObjectId,
    proxy: CliTabletPadGroup,
    desc: PadGroupDesc,
    inner_by_seat: HashMap<u64, SrvTabletPadGroup>,
}

#[derive(Debug)]
struct OuterPadRingEntry {
    group_id: ClientObjectId,
    proxy: CliTabletPadRing,
    inner_by_seat: HashMap<u64, SrvTabletPadRing>,
}

#[derive(Debug)]
struct OuterPadStripEntry {
    group_id: ClientObjectId,
    proxy: CliTabletPadStrip,
    inner_by_seat: HashMap<u64, SrvTabletPadStrip>,
}

#[derive(Debug)]
struct OuterPadDialEntry {
    group_id: ClientObjectId,
    proxy: CliTabletPadDial,
    inner_by_seat: HashMap<u64, SrvTabletPadDial>,
}

#[derive(Debug, Default, Clone)]
struct PadDesc {
    paths: Vec<String>,
    buttons: Option<u32>,
    groups: Vec<ClientObjectId>,
    done: bool,
}

#[derive(Debug)]
struct OuterPadEntry {
    tablet_seat_id: ClientObjectId,
    proxy: CliTabletPad,
    desc: PadDesc,
    entered_surface: Option<(CompositorObjectId, SrvWlSurface)>,
    inner_by_seat: HashMap<u64, SrvTabletPad>,
}

/// Bridges `zwp_tablet_manager_v2` devices and events between all bound outer
/// `wl_seat`s and inner `zwp_tablet_seat_v2` resources.
#[derive(Debug, Default)]
pub(crate) struct TabletBridge {
    next_seat_id: u64,
    inner_seats: HashMap<u64, SrvTabletSeat>,
    /// Maps outer `wl_seat` `ObjectId` -> outer `zwp_tablet_seat_v2`.
    outer_seats: HashMap<ClientObjectId, CliTabletSeat>,
    tablets: HashMap<ClientObjectId, OuterTabletEntry>,
    tools: HashMap<ClientObjectId, OuterToolEntry>,
    pads: HashMap<ClientObjectId, OuterPadEntry>,
    groups: HashMap<ClientObjectId, OuterPadGroupEntry>,
    rings: HashMap<ClientObjectId, OuterPadRingEntry>,
    strips: HashMap<ClientObjectId, OuterPadStripEntry>,
    dials: HashMap<ClientObjectId, OuterPadDialEntry>,
    /// Inner `proximity_in` / `pad.enter` serial -> outer serial.
    serial_map: BoundedSerialMap<()>,
}

impl TabletBridge {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    fn allocate_seat_id(&mut self) -> u64 {
        self.next_seat_id = self
            .next_seat_id
            .checked_add(1)
            .expect("TabletBridge seat ID counter overflowed u64");
        self.next_seat_id
    }

    fn emit_tablet_to_seat(
        dh: &DisplayHandle,
        seat_id: u64,
        inner_seat: &SrvTabletSeat,
        entry: &mut OuterTabletEntry,
    ) {
        if entry.inner_by_seat.contains_key(&seat_id) || !inner_seat.is_alive() {
            return;
        }
        let Some(client) = inner_seat.client() else {
            return;
        };
        let Ok(res) =
            client.create_resource::<SrvTablet, (), WprsState>(dh, inner_seat.version(), ())
        else {
            return;
        };
        inner_seat.tablet_added(&res);
        if let Some(name) = &entry.desc.name {
            res.name(name.clone());
        }
        if let Some((vid, pid)) = entry.desc.id {
            res.id(vid, pid);
        }
        for path in &entry.desc.paths {
            res.path(path.clone());
        }
        if let Some(bustype) = entry.desc.bustype
            && res.version() >= srv_tablet::EVT_BUSTYPE_SINCE
            && let Ok(bt) = srv_tablet::Bustype::try_from(bustype)
        {
            res.bustype(bt);
        }
        if entry.desc.done {
            res.done();
        }
        entry.inner_by_seat.insert(seat_id, res);
    }

    fn emit_tool_to_seat(
        dh: &DisplayHandle,
        seat_id: u64,
        inner_seat: &SrvTabletSeat,
        entry: &mut OuterToolEntry,
    ) {
        if entry.inner_by_seat.contains_key(&seat_id) || !inner_seat.is_alive() {
            return;
        }
        let Some(client) = inner_seat.client() else {
            return;
        };
        let Ok(res) = client.create_resource::<SrvTabletTool, InnerOuterRef, WprsState>(
            dh,
            inner_seat.version(),
            InnerOuterRef {
                outer_id: entry.proxy.id(),
            },
        ) else {
            return;
        };
        inner_seat.tool_added(&res);
        if let Some(ty) = entry.desc.tool_type
            && let Ok(val) = srv_tool::Type::try_from(ty)
        {
            res._type(val);
        }
        if let Some((hi, lo)) = entry.desc.hardware_serial {
            res.hardware_serial(hi, lo);
        }
        if let Some((hi, lo)) = entry.desc.hardware_id_wacom {
            res.hardware_id_wacom(hi, lo);
        }
        for &cap in &entry.desc.capabilities {
            if let Ok(val) = srv_tool::Capability::try_from(cap) {
                res.capability(val);
            }
        }
        if entry.desc.done {
            res.done();
        }
        entry.inner_by_seat.insert(seat_id, res);
    }

    fn emit_group_to_seat(
        dh: &DisplayHandle,
        seat_id: u64,
        inner_pad: &SrvTabletPad,
        group_id: &ClientObjectId,
        groups: &mut HashMap<ClientObjectId, OuterPadGroupEntry>,
        rings: &mut HashMap<ClientObjectId, OuterPadRingEntry>,
        strips: &mut HashMap<ClientObjectId, OuterPadStripEntry>,
        dials: &mut HashMap<ClientObjectId, OuterPadDialEntry>,
    ) {
        let Some(group) = groups.get_mut(group_id) else {
            return;
        };
        if group.inner_by_seat.contains_key(&seat_id) || !inner_pad.is_alive() {
            return;
        }
        let Some(client) = inner_pad.client() else {
            return;
        };
        let ver = inner_pad.version();
        let Ok(res) = client.create_resource::<SrvTabletPadGroup, (), WprsState>(dh, ver, ())
        else {
            return;
        };
        inner_pad.group(&res);
        if let Some(buttons) = &group.desc.buttons {
            res.buttons(buttons.clone());
        }
        for ring_id in &group.desc.rings {
            if let Some(ring) = rings.get_mut(ring_id)
                && let Ok(rr) = client
                    .create_resource::<SrvTabletPadRing, InnerOuterRef, WprsState>(
                        dh,
                        ver,
                        InnerOuterRef {
                            outer_id: ring.proxy.id(),
                        },
                    )
            {
                res.ring(&rr);
                ring.inner_by_seat.insert(seat_id, rr);
            }
        }
        for strip_id in &group.desc.strips {
            if let Some(strip) = strips.get_mut(strip_id)
                && let Ok(sr) = client
                    .create_resource::<SrvTabletPadStrip, InnerOuterRef, WprsState>(
                        dh,
                        ver,
                        InnerOuterRef {
                            outer_id: strip.proxy.id(),
                        },
                    )
            {
                res.strip(&sr);
                strip.inner_by_seat.insert(seat_id, sr);
            }
        }
        if ver >= srv_group::EVT_DIAL_SINCE {
            for dial_id in &group.desc.dials {
                if let Some(dial) = dials.get_mut(dial_id)
                    && let Ok(dr) = client
                        .create_resource::<SrvTabletPadDial, InnerOuterRef, WprsState>(
                            dh,
                            ver,
                            InnerOuterRef {
                                outer_id: dial.proxy.id(),
                            },
                        )
                {
                    res.dial(&dr);
                    dial.inner_by_seat.insert(seat_id, dr);
                }
            }
        }
        if let Some(modes) = group.desc.modes {
            res.modes(modes);
        }
        if group.desc.done {
            res.done();
        }
        group.inner_by_seat.insert(seat_id, res);
    }

    fn emit_pad_to_seat(
        dh: &DisplayHandle,
        seat_id: u64,
        inner_seat: &SrvTabletSeat,
        pad: &mut OuterPadEntry,
        groups: &mut HashMap<ClientObjectId, OuterPadGroupEntry>,
        rings: &mut HashMap<ClientObjectId, OuterPadRingEntry>,
        strips: &mut HashMap<ClientObjectId, OuterPadStripEntry>,
        dials: &mut HashMap<ClientObjectId, OuterPadDialEntry>,
    ) {
        if pad.inner_by_seat.contains_key(&seat_id) || !inner_seat.is_alive() {
            return;
        }
        let Some(client) = inner_seat.client() else {
            return;
        };
        let Ok(res) = client.create_resource::<SrvTabletPad, InnerOuterRef, WprsState>(
            dh,
            inner_seat.version(),
            InnerOuterRef {
                outer_id: pad.proxy.id(),
            },
        ) else {
            return;
        };
        inner_seat.pad_added(&res);
        for group_id in &pad.desc.groups {
            Self::emit_group_to_seat(dh, seat_id, &res, group_id, groups, rings, strips, dials);
        }
        for path in &pad.desc.paths {
            res.path(path.clone());
        }
        if let Some(buttons) = pad.desc.buttons {
            res.buttons(buttons);
        }
        if pad.desc.done {
            res.done();
        }
        pad.inner_by_seat.insert(seat_id, res);
    }

    fn replay_all_to_seat(&mut self, dh: &DisplayHandle, seat_id: u64, inner_seat: &SrvTabletSeat) {
        for tablet in self.tablets.values_mut() {
            Self::emit_tablet_to_seat(dh, seat_id, inner_seat, tablet);
        }
        for tool in self.tools.values_mut() {
            Self::emit_tool_to_seat(dh, seat_id, inner_seat, tool);
        }
        for pad in self.pads.values_mut() {
            Self::emit_pad_to_seat(
                dh,
                seat_id,
                inner_seat,
                pad,
                &mut self.groups,
                &mut self.rings,
                &mut self.strips,
                &mut self.dials,
            );
        }
    }

    fn remove_inner_seat(&mut self, seat_id: u64) {
        let _ = self.inner_seats.remove(&seat_id);
        for t in self.tablets.values_mut() {
            let _ = t.inner_by_seat.remove(&seat_id);
        }
        for t in self.tools.values_mut() {
            let _ = t.inner_by_seat.remove(&seat_id);
        }
        for p in self.pads.values_mut() {
            let _ = p.inner_by_seat.remove(&seat_id);
        }
        for g in self.groups.values_mut() {
            let _ = g.inner_by_seat.remove(&seat_id);
        }
        for r in self.rings.values_mut() {
            let _ = r.inner_by_seat.remove(&seat_id);
        }
        for s in self.strips.values_mut() {
            let _ = s.inner_by_seat.remove(&seat_id);
        }
        for d in self.dials.values_mut() {
            let _ = d.inner_by_seat.remove(&seat_id);
        }
    }

    fn remove_outer_pad(&mut self, pad_id: &ClientObjectId) {
        let Some(pad) = self.pads.remove(pad_id) else {
            return;
        };
        let entered_inner = pad
            .entered_surface
            .map(|(_, s)| s)
            .filter(Resource::is_alive);
        let leave_serial: u32 = SERIAL_COUNTER.next_serial().into();
        for inner in pad.inner_by_seat.values() {
            if inner.is_alive() {
                if let Some(surf) = &entered_inner {
                    inner.leave(leave_serial, surf);
                }
                inner.removed();
            }
        }
        let group_ids: Vec<ClientObjectId> = self
            .groups
            .iter()
            .filter(|(_, g)| &g.pad_id == pad_id)
            .map(|(id, _)| id.clone())
            .collect();
        for gid in &group_ids {
            for r in self.rings.values().filter(|r| &r.group_id == gid) {
                r.proxy.destroy();
            }
            self.rings.retain(|_, r| &r.group_id != gid);
            for s in self.strips.values().filter(|s| &s.group_id == gid) {
                s.proxy.destroy();
            }
            self.strips.retain(|_, s| &s.group_id != gid);
            for d in self.dials.values().filter(|d| &d.group_id == gid) {
                d.proxy.destroy();
            }
            self.dials.retain(|_, d| &d.group_id != gid);
        }
        for gid in &group_ids {
            if let Some(g) = self.groups.remove(gid) {
                g.proxy.destroy();
            }
        }
        pad.proxy.destroy();
    }

    fn remove_outer_tool(&mut self, tool_id: &ClientObjectId) {
        let Some(tool) = self.tools.remove(tool_id) else {
            return;
        };
        let in_prox = tool.in_proximity_surface.is_some();
        for inner in tool.inner_by_seat.values() {
            if inner.is_alive() {
                if in_prox {
                    inner.proximity_out();
                    inner.frame(0);
                }
                inner.removed();
            }
        }
        tool.proxy.destroy();
    }

    fn remove_outer_tablet(&mut self, tablet_id: &ClientObjectId) {
        let Some(tablet) = self.tablets.remove(tablet_id) else {
            return;
        };
        for inner in tablet.inner_by_seat.values() {
            if inner.is_alive() {
                inner.removed();
            }
        }
        tablet.proxy.destroy();
    }

    pub(crate) fn on_outer_surface_removed(
        &mut self,
        surface_id: &CompositorObjectId,
        inner_surface: Option<&SrvWlSurface>,
    ) {
        for tool in self.tools.values_mut() {
            if tool.in_proximity_surface.as_ref() == Some(surface_id) {
                tool.in_proximity_surface = None;
                for inner in tool.inner_by_seat.values() {
                    if inner.is_alive() {
                        inner.proximity_out();
                        inner.frame(0);
                    }
                }
            }
        }
        for pad in self.pads.values_mut() {
            if pad
                .entered_surface
                .as_ref()
                .is_some_and(|(id, _)| id == surface_id)
                && let Some((_, stored_surface)) = pad.entered_surface.take()
            {
                let leave_surface = inner_surface
                    .filter(|s| s.is_alive())
                    .or_else(|| stored_surface.is_alive().then_some(&stored_surface));
                if let Some(leave_surface) = leave_surface {
                    let serial: u32 = SERIAL_COUNTER.next_serial().into();
                    for inner in pad.inner_by_seat.values() {
                        if inner.is_alive() {
                            inner.leave(serial, leave_surface);
                        }
                    }
                }
            }
        }
    }

    pub(crate) fn on_outer_seat_removed(&mut self, seat_id: &ClientObjectId) {
        let Some(outer_tablet_seat) = self.outer_seats.remove(seat_id) else {
            return;
        };
        let ts_id = outer_tablet_seat.id();
        let pad_ids: Vec<ClientObjectId> = self
            .pads
            .iter()
            .filter(|(_, p)| p.tablet_seat_id == ts_id)
            .map(|(id, _)| id.clone())
            .collect();
        for id in pad_ids {
            self.remove_outer_pad(&id);
        }
        let tool_ids: Vec<ClientObjectId> = self
            .tools
            .iter()
            .filter(|(_, t)| t.tablet_seat_id == ts_id)
            .map(|(id, _)| id.clone())
            .collect();
        for id in tool_ids {
            self.remove_outer_tool(&id);
        }
        let tablet_ids: Vec<ClientObjectId> = self
            .tablets
            .iter()
            .filter(|(_, t)| t.tablet_seat_id == ts_id)
            .map(|(id, _)| id.clone())
            .collect();
        for id in tablet_ids {
            self.remove_outer_tablet(&id);
        }
        outer_tablet_seat.destroy();
    }

    /// Destroys all outer tablet proxies strictly leaf-to-root and notifies
    /// surviving inner resources via `removed()`.
    pub(crate) fn clear_all_outer(&mut self) {
        let seat_ids: Vec<ClientObjectId> = self.outer_seats.keys().cloned().collect();
        for id in seat_ids {
            self.on_outer_seat_removed(&id);
        }
        // Drain any orphaned entries whose outer tablet seat was already gone.
        let pad_ids: Vec<ClientObjectId> = self.pads.keys().cloned().collect();
        for id in pad_ids {
            self.remove_outer_pad(&id);
        }
        let tool_ids: Vec<ClientObjectId> = self.tools.keys().cloned().collect();
        for id in tool_ids {
            self.remove_outer_tool(&id);
        }
        let tablet_ids: Vec<ClientObjectId> = self.tablets.keys().cloned().collect();
        for id in tablet_ids {
            self.remove_outer_tablet(&id);
        }
        for (_, r) in self.rings.drain() {
            r.proxy.destroy();
        }
        for (_, s) in self.strips.drain() {
            s.proxy.destroy();
        }
        for (_, d) in self.dials.drain() {
            d.proxy.destroy();
        }
        for (_, g) in self.groups.drain() {
            g.proxy.destroy();
        }
        self.serial_map.clear();
    }
}

// ---------------------------------------------------------------------------
// WprsState integration
// ---------------------------------------------------------------------------

impl WprsState {
    fn ensure_outer_tablet_seats(&mut self) {
        if self.tablet_bridge.inner_seats.is_empty() {
            return;
        }
        let Some(cs) = self.client_state() else {
            return;
        };
        let Some(manager) = cs.tablet_manager.as_ref() else {
            return;
        };
        let seats: Vec<ClientWlSeat> = cs
            .seat_state
            .seats()
            .filter(|s| s.is_alive() && !self.tablet_bridge.outer_seats.contains_key(&s.id()))
            .collect();
        if seats.is_empty() {
            return;
        }
        let mut created = Vec::with_capacity(seats.len());
        for seat in seats {
            let ts = manager.get_tablet_seat(&seat, &cs.qh);
            created.push((seat.id(), ts));
        }
        let conn = cs.conn.clone();
        for (seat_id, ts) in created {
            self.tablet_bridge.outer_seats.insert(seat_id, ts);
        }
        let _ = conn.flush();
    }

    pub(crate) fn sync_dynamic_tablet_inner_global(&mut self) {
        let desired = self
            .client_state()
            .and_then(|cs| cs.tablet_manager.as_ref())
            .map(OuterTabletManager::version);
        let dh = self.compositor_state.dh.clone();
        if let Some(id) = self
            .compositor_state
            .tablet_global
            .sync::<SrvTabletManager, _>(&dh, desired, TabletManagerGlobalData)
        {
            self.retire_inner_global(id);
        }
    }

    pub(crate) fn on_outer_tablet_manager_added(&mut self, qh: &QueueHandle<Self>, name: u32) {
        let Some(cs) = self.client_state_mut() else {
            return;
        };
        if cs.tablet_manager.is_some() {
            return;
        }
        let Some(manager) = OuterTabletManager::bind_runtime(&cs.registry_state, qh, name) else {
            return;
        };
        cs.tablet_manager = Some(manager);
        self.sync_dynamic_tablet_inner_global();
        self.ensure_outer_tablet_seats();
    }

    pub(crate) fn on_outer_tablet_manager_removed(&mut self, name: u32) {
        let matches = self
            .client_state()
            .and_then(|cs| cs.tablet_manager.as_ref())
            .is_some_and(|mgr| mgr.global_name() == name);
        if !matches {
            return;
        }
        self.tablet_bridge.clear_all_outer();
        if let Some(cs) = self.client_state_mut() {
            cs.tablet_manager = None;
        }
        self.sync_dynamic_tablet_inner_global();
    }

    pub(crate) fn on_outer_seat_added_tablet(&mut self) {
        self.ensure_outer_tablet_seats();
    }

    pub(crate) fn on_outer_seat_removed_tablet(&mut self, seat_id: &ClientObjectId) {
        self.tablet_bridge.on_outer_seat_removed(seat_id);
    }

    pub(crate) fn on_surface_removed_tablet(&mut self, surface_id: &CompositorObjectId) {
        let inner = self.compositor_surface_from_id(surface_id);
        self.tablet_bridge
            .on_outer_surface_removed(surface_id, inner.as_ref());
    }

    pub(crate) fn clear_all_outer_tablet_proxies(&mut self) {
        self.tablet_bridge.clear_all_outer();
    }
}

// ---------------------------------------------------------------------------
// Server-side Dispatch implementations
// ---------------------------------------------------------------------------

impl GlobalDispatch<SrvTabletManager, TabletManagerGlobalData> for WprsState {
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &Client,
        resource: New<SrvTabletManager>,
        _global_data: &TabletManagerGlobalData,
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, TabletManagerGlobalData);
    }

    fn can_view(client: Client, _global_data: &TabletManagerGlobalData) -> bool {
        can_view_xwayland_client(&client)
    }
}

impl Dispatch<SrvTabletManager, TabletManagerGlobalData> for WprsState {
    fn request(
        state: &mut Self,
        _client: &Client,
        _manager: &SrvTabletManager,
        request: srv_mgr::Request,
        _data: &TabletManagerGlobalData,
        dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            srv_mgr::Request::GetTabletSeat { tablet_seat, seat } => {
                let valid = seat.is_alive()
                    && Seat::<Self>::from_resource(&seat)
                        .is_some_and(|s| s == state.compositor_state.seat);
                if !valid {
                    warn!("Ignoring get_tablet_seat for unknown wl_seat.");
                    data_init.init(tablet_seat, InnerTabletSeatData { id: 0 });
                    return;
                }
                let seat_id = state.tablet_bridge.allocate_seat_id();
                let res = data_init.init(tablet_seat, InnerTabletSeatData { id: seat_id });
                state.tablet_bridge.replay_all_to_seat(dh, seat_id, &res);
                state.tablet_bridge.inner_seats.insert(seat_id, res);
                state.ensure_outer_tablet_seats();
            },
            srv_mgr::Request::Destroy => {},
            _ => {},
        }
    }
}

impl Dispatch<SrvTabletSeat, InnerTabletSeatData> for WprsState {
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &SrvTabletSeat,
        request: srv_seat::Request,
        data: &InnerTabletSeatData,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        if matches!(request, srv_seat::Request::Destroy) && data.id != 0 {
            state.tablet_bridge.remove_inner_seat(data.id);
        }
    }

    fn destroyed(
        state: &mut Self,
        _client: BackendClientId,
        _resource: &SrvTabletSeat,
        data: &InnerTabletSeatData,
    ) {
        if data.id != 0 {
            state.tablet_bridge.remove_inner_seat(data.id);
        }
    }
}

impl Dispatch<SrvTablet, ()> for WprsState {
    fn request(
        _state: &mut Self,
        _client: &Client,
        _resource: &SrvTablet,
        _request: srv_tablet::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
    }
}

impl Dispatch<SrvTabletPadGroup, ()> for WprsState {
    fn request(
        _state: &mut Self,
        _client: &Client,
        _resource: &SrvTabletPadGroup,
        _request: srv_group::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
    }
}

impl Dispatch<SrvTabletTool, InnerOuterRef> for WprsState {
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &SrvTabletTool,
        request: srv_tool::Request,
        data: &InnerOuterRef,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        let srv_tool::Request::SetCursor {
            serial,
            surface,
            hotspot_x,
            hotspot_y,
        } = request
        else {
            return;
        };
        let Some((outer_serial, ())) = state.tablet_bridge.serial_map.lookup(serial) else {
            return;
        };
        let Some(outer_tool) = state
            .tablet_bridge
            .tools
            .get(&data.outer_id)
            .map(|t| t.proxy.clone())
        else {
            return;
        };
        let outer_surface = match &surface {
            Some(inner_surf) if inner_surf.is_alive() => {
                state.ensure_outer_cursor_surface(inner_surf)
            },
            _ => None,
        };
        let scale = state.compositor_state.xwayland_client_scale();
        let hx = round_to_i32_half_up(f64::from(hotspot_x) / scale.max(1e-6));
        let hy = round_to_i32_half_up(f64::from(hotspot_y) / scale.max(1e-6));
        outer_tool.set_cursor(outer_serial, outer_surface.as_ref(), hx, hy);
        if let Some(cs) = state.client_state() {
            let _ = cs.conn.flush();
        }
    }
}

impl Dispatch<SrvTabletPad, InnerOuterRef> for WprsState {
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &SrvTabletPad,
        request: srv_pad::Request,
        data: &InnerOuterRef,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        if let srv_pad::Request::SetFeedback {
            button,
            description,
            serial,
        } = request
            && let Some((outer_serial, ())) = state.tablet_bridge.serial_map.lookup(serial)
            && let Some(pad) = state.tablet_bridge.pads.get(&data.outer_id)
        {
            let desc = sanitize_wayland_string(&description, MAX_WAYLAND_METADATA_BYTES);
            pad.proxy.set_feedback(button, desc, outer_serial);
        }
    }
}

impl Dispatch<SrvTabletPadRing, InnerOuterRef> for WprsState {
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &SrvTabletPadRing,
        request: srv_ring::Request,
        data: &InnerOuterRef,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        if let srv_ring::Request::SetFeedback {
            description,
            serial,
        } = request
            && let Some((outer_serial, ())) = state.tablet_bridge.serial_map.lookup(serial)
            && let Some(ring) = state.tablet_bridge.rings.get(&data.outer_id)
        {
            let desc = sanitize_wayland_string(&description, MAX_WAYLAND_METADATA_BYTES);
            ring.proxy.set_feedback(desc, outer_serial);
        }
    }
}

impl Dispatch<SrvTabletPadStrip, InnerOuterRef> for WprsState {
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &SrvTabletPadStrip,
        request: srv_strip::Request,
        data: &InnerOuterRef,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        if let srv_strip::Request::SetFeedback {
            description,
            serial,
        } = request
            && let Some((outer_serial, ())) = state.tablet_bridge.serial_map.lookup(serial)
            && let Some(strip) = state.tablet_bridge.strips.get(&data.outer_id)
        {
            let desc = sanitize_wayland_string(&description, MAX_WAYLAND_METADATA_BYTES);
            strip.proxy.set_feedback(desc, outer_serial);
        }
    }
}

impl Dispatch<SrvTabletPadDial, InnerOuterRef> for WprsState {
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &SrvTabletPadDial,
        request: srv_dial::Request,
        data: &InnerOuterRef,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        if let srv_dial::Request::SetFeedback {
            description,
            serial,
        } = request
            && let Some((outer_serial, ())) = state.tablet_bridge.serial_map.lookup(serial)
            && let Some(dial) = state.tablet_bridge.dials.get(&data.outer_id)
        {
            let desc = sanitize_wayland_string(&description, MAX_WAYLAND_METADATA_BYTES);
            dial.proxy.set_feedback(desc, outer_serial);
        }
    }
}

// ---------------------------------------------------------------------------
// Client-side Dispatch implementations
// ---------------------------------------------------------------------------

fn wenum_to_u32<T: Into<u32>>(value: WEnum<T>) -> u32 {
    match value {
        WEnum::Value(v) => v.into(),
        WEnum::Unknown(v) => v,
    }
}

impl ClientDispatch<CliTabletManager, ()> for WprsState {
    fn event(
        _state: &mut Self,
        _proxy: &CliTabletManager,
        _event: <CliTabletManager as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl ClientDispatch<CliTabletSeat, ()> for WprsState {
    event_created_child!(WprsState, CliTabletSeat, [
        cli_seat::EVT_TABLET_ADDED_OPCODE => (CliTablet, ()),
        cli_seat::EVT_TOOL_ADDED_OPCODE => (CliTabletTool, ()),
        cli_seat::EVT_PAD_ADDED_OPCODE => (CliTabletPad, ()),
    ]);

    fn event(
        state: &mut Self,
        proxy: &CliTabletSeat,
        event: cli_seat::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        let dh = state.compositor_state.dh.clone();
        let ts_id = proxy.id();
        match event {
            cli_seat::Event::TabletAdded { id } => {
                let outer_id = id.id();
                let mut entry = OuterTabletEntry {
                    tablet_seat_id: ts_id,
                    proxy: id,
                    desc: TabletDesc::default(),
                    inner_by_seat: HashMap::new(),
                };
                for (&seat_id, inner_seat) in &state.tablet_bridge.inner_seats {
                    TabletBridge::emit_tablet_to_seat(&dh, seat_id, inner_seat, &mut entry);
                }
                state.tablet_bridge.tablets.insert(outer_id, entry);
            },
            cli_seat::Event::ToolAdded { id } => {
                let outer_id = id.id();
                let mut entry = OuterToolEntry {
                    tablet_seat_id: ts_id,
                    proxy: id,
                    desc: ToolDesc::default(),
                    in_proximity_surface: None,
                    inner_by_seat: HashMap::new(),
                };
                for (&seat_id, inner_seat) in &state.tablet_bridge.inner_seats {
                    TabletBridge::emit_tool_to_seat(&dh, seat_id, inner_seat, &mut entry);
                }
                state.tablet_bridge.tools.insert(outer_id, entry);
            },
            cli_seat::Event::PadAdded { id } => {
                let outer_id = id.id();
                let mut entry = OuterPadEntry {
                    tablet_seat_id: ts_id,
                    proxy: id,
                    desc: PadDesc::default(),
                    entered_surface: None,
                    inner_by_seat: HashMap::new(),
                };
                for (&seat_id, inner_seat) in &state.tablet_bridge.inner_seats {
                    TabletBridge::emit_pad_to_seat(
                        &dh,
                        seat_id,
                        inner_seat,
                        &mut entry,
                        &mut state.tablet_bridge.groups,
                        &mut state.tablet_bridge.rings,
                        &mut state.tablet_bridge.strips,
                        &mut state.tablet_bridge.dials,
                    );
                }
                state.tablet_bridge.pads.insert(outer_id, entry);
            },
            _ => {},
        }
    }
}

impl ClientDispatch<CliTablet, ()> for WprsState {
    fn event(
        state: &mut Self,
        proxy: &CliTablet,
        event: cli_tablet::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        let outer_id = proxy.id();
        if matches!(event, cli_tablet::Event::Removed) {
            state.tablet_bridge.remove_outer_tablet(&outer_id);
            return;
        }
        let Some(entry) = state.tablet_bridge.tablets.get_mut(&outer_id) else {
            return;
        };
        match event {
            cli_tablet::Event::Name { name } => {
                entry.desc.name = Some(name.clone());
                for inner in entry.inner_by_seat.values() {
                    if inner.is_alive() {
                        inner.name(name.clone());
                    }
                }
            },
            cli_tablet::Event::Id { vid, pid } => {
                entry.desc.id = Some((vid, pid));
                for inner in entry.inner_by_seat.values() {
                    if inner.is_alive() {
                        inner.id(vid, pid);
                    }
                }
            },
            cli_tablet::Event::Path { path } => {
                entry.desc.paths.push(path.clone());
                for inner in entry.inner_by_seat.values() {
                    if inner.is_alive() {
                        inner.path(path.clone());
                    }
                }
            },
            cli_tablet::Event::Bustype { bustype } => {
                let raw = wenum_to_u32(bustype);
                entry.desc.bustype = Some(raw);
                if let Ok(bt) = srv_tablet::Bustype::try_from(raw) {
                    for inner in entry.inner_by_seat.values() {
                        if inner.is_alive() && inner.version() >= srv_tablet::EVT_BUSTYPE_SINCE {
                            inner.bustype(bt);
                        }
                    }
                }
            },
            cli_tablet::Event::Done => {
                entry.desc.done = true;
                for inner in entry.inner_by_seat.values() {
                    if inner.is_alive() {
                        inner.done();
                    }
                }
            },
            _ => {},
        }
    }
}

impl ClientDispatch<CliTabletTool, ()> for WprsState {
    fn event(
        state: &mut Self,
        proxy: &CliTabletTool,
        event: cli_tool::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        let outer_id = proxy.id();
        if matches!(event, cli_tool::Event::Removed) {
            state.tablet_bridge.remove_outer_tool(&outer_id);
            return;
        }
        match event {
            cli_tool::Event::Type { tool_type } => {
                let raw = wenum_to_u32(tool_type);
                if let Some(entry) = state.tablet_bridge.tools.get_mut(&outer_id) {
                    entry.desc.tool_type = Some(raw);
                    if let Ok(val) = srv_tool::Type::try_from(raw) {
                        for inner in entry.inner_by_seat.values() {
                            if inner.is_alive() {
                                inner._type(val);
                            }
                        }
                    }
                }
            },
            cli_tool::Event::HardwareSerial {
                hardware_serial_hi,
                hardware_serial_lo,
            } => {
                if let Some(entry) = state.tablet_bridge.tools.get_mut(&outer_id) {
                    entry.desc.hardware_serial = Some((hardware_serial_hi, hardware_serial_lo));
                    for inner in entry.inner_by_seat.values() {
                        if inner.is_alive() {
                            inner.hardware_serial(hardware_serial_hi, hardware_serial_lo);
                        }
                    }
                }
            },
            cli_tool::Event::HardwareIdWacom {
                hardware_id_hi,
                hardware_id_lo,
            } => {
                if let Some(entry) = state.tablet_bridge.tools.get_mut(&outer_id) {
                    entry.desc.hardware_id_wacom = Some((hardware_id_hi, hardware_id_lo));
                    for inner in entry.inner_by_seat.values() {
                        if inner.is_alive() {
                            inner.hardware_id_wacom(hardware_id_hi, hardware_id_lo);
                        }
                    }
                }
            },
            cli_tool::Event::Capability { capability } => {
                let raw = wenum_to_u32(capability);
                if let Some(entry) = state.tablet_bridge.tools.get_mut(&outer_id) {
                    entry.desc.capabilities.push(raw);
                    if let Ok(val) = srv_tool::Capability::try_from(raw) {
                        for inner in entry.inner_by_seat.values() {
                            if inner.is_alive() {
                                inner.capability(val);
                            }
                        }
                    }
                }
            },
            cli_tool::Event::Done => {
                if let Some(entry) = state.tablet_bridge.tools.get_mut(&outer_id) {
                    entry.desc.done = true;
                    for inner in entry.inner_by_seat.values() {
                        if inner.is_alive() {
                            inner.done();
                        }
                    }
                }
            },
            cli_tool::Event::ProximityIn {
                serial,
                tablet,
                surface,
            } => {
                let Some(comp_id) = state.surface_bimap.get_by_right(&surface.id()).cloned() else {
                    return;
                };
                let Some(inner_surface) = state.compositor_surface_from_id(&comp_id) else {
                    return;
                };
                let tablet_id = tablet.id();
                let inner_serial: u32 = SERIAL_COUNTER.next_serial().into();
                state
                    .tablet_bridge
                    .serial_map
                    .record(inner_serial, serial, ());
                let Some(tablet_entry) = state.tablet_bridge.tablets.get(&tablet_id) else {
                    return;
                };
                let Some(tool_entry) = state.tablet_bridge.tools.get_mut(&outer_id) else {
                    return;
                };
                tool_entry.in_proximity_surface = Some(comp_id);
                for (&seat_id, inner_tool) in &tool_entry.inner_by_seat {
                    if inner_tool.is_alive()
                        && let Some(inner_tablet) = tablet_entry.inner_by_seat.get(&seat_id)
                        && inner_tablet.is_alive()
                    {
                        inner_tool.proximity_in(inner_serial, inner_tablet, &inner_surface);
                    }
                }
            },
            cli_tool::Event::ProximityOut => {
                let Some(entry) = state.tablet_bridge.tools.get_mut(&outer_id) else {
                    return;
                };
                if entry.in_proximity_surface.take().is_some() {
                    for inner in entry.inner_by_seat.values() {
                        if inner.is_alive() {
                            inner.proximity_out();
                        }
                    }
                }
            },
            cli_tool::Event::Down { serial } => {
                if let Some(cs) = state.client_state_mut() {
                    cs.last_implicit_grab_serial = serial;
                }
                let inner_serial: u32 = SERIAL_COUNTER.next_serial().into();
                state
                    .tablet_bridge
                    .serial_map
                    .record(inner_serial, serial, ());
                let Some(entry) = state.tablet_bridge.tools.get(&outer_id) else {
                    return;
                };
                if entry.in_proximity_surface.is_some() {
                    for inner in entry.inner_by_seat.values() {
                        if inner.is_alive() {
                            inner.down(inner_serial);
                        }
                    }
                }
            },
            cli_tool::Event::Up => {
                if let Some(entry) = state.tablet_bridge.tools.get(&outer_id)
                    && entry.in_proximity_surface.is_some()
                {
                    for inner in entry.inner_by_seat.values() {
                        if inner.is_alive() {
                            inner.up();
                        }
                    }
                }
            },
            cli_tool::Event::Motion { x, y } => {
                if !x.is_finite() || !y.is_finite() {
                    return;
                }
                let scale = state.compositor_state.xwayland_client_scale();
                let sx = logical_coord_to_client(x, scale);
                let sy = logical_coord_to_client(y, scale);
                if let Some(entry) = state.tablet_bridge.tools.get(&outer_id)
                    && entry.in_proximity_surface.is_some()
                {
                    for inner in entry.inner_by_seat.values() {
                        if inner.is_alive() {
                            inner.motion(sx, sy);
                        }
                    }
                }
            },
            cli_tool::Event::Pressure { pressure } => {
                if let Some(entry) = state.tablet_bridge.tools.get(&outer_id)
                    && entry.in_proximity_surface.is_some()
                {
                    for inner in entry.inner_by_seat.values() {
                        if inner.is_alive() {
                            inner.pressure(pressure);
                        }
                    }
                }
            },
            cli_tool::Event::Distance { distance } => {
                if let Some(entry) = state.tablet_bridge.tools.get(&outer_id)
                    && entry.in_proximity_surface.is_some()
                {
                    for inner in entry.inner_by_seat.values() {
                        if inner.is_alive() {
                            inner.distance(distance);
                        }
                    }
                }
            },
            cli_tool::Event::Tilt { tilt_x, tilt_y } => {
                if let Some(entry) = state.tablet_bridge.tools.get(&outer_id)
                    && entry.in_proximity_surface.is_some()
                {
                    for inner in entry.inner_by_seat.values() {
                        if inner.is_alive() {
                            inner.tilt(tilt_x, tilt_y);
                        }
                    }
                }
            },
            cli_tool::Event::Rotation { degrees } => {
                if let Some(entry) = state.tablet_bridge.tools.get(&outer_id)
                    && entry.in_proximity_surface.is_some()
                {
                    for inner in entry.inner_by_seat.values() {
                        if inner.is_alive() {
                            inner.rotation(degrees);
                        }
                    }
                }
            },
            cli_tool::Event::Slider { position } => {
                if let Some(entry) = state.tablet_bridge.tools.get(&outer_id)
                    && entry.in_proximity_surface.is_some()
                {
                    for inner in entry.inner_by_seat.values() {
                        if inner.is_alive() {
                            inner.slider(position);
                        }
                    }
                }
            },
            cli_tool::Event::Wheel { degrees, clicks } => {
                if let Some(entry) = state.tablet_bridge.tools.get(&outer_id)
                    && entry.in_proximity_surface.is_some()
                {
                    for inner in entry.inner_by_seat.values() {
                        if inner.is_alive() {
                            inner.wheel(degrees, clicks);
                        }
                    }
                }
            },
            cli_tool::Event::Button {
                serial,
                button,
                state: btn_state,
            } => {
                if let Some(cs) = state.client_state_mut()
                    && matches!(btn_state, WEnum::Value(cli_tool::ButtonState::Pressed))
                {
                    cs.last_implicit_grab_serial = serial;
                }
                let Ok(srv_state) = srv_tool::ButtonState::try_from(wenum_to_u32(btn_state)) else {
                    return;
                };
                let inner_serial: u32 = SERIAL_COUNTER.next_serial().into();
                if let Some(entry) = state.tablet_bridge.tools.get(&outer_id)
                    && entry.in_proximity_surface.is_some()
                {
                    for inner in entry.inner_by_seat.values() {
                        if inner.is_alive() {
                            inner.button(inner_serial, button, srv_state);
                        }
                    }
                }
            },
            cli_tool::Event::Frame { time } => {
                if let Some(entry) = state.tablet_bridge.tools.get(&outer_id) {
                    for inner in entry.inner_by_seat.values() {
                        if inner.is_alive() {
                            inner.frame(time);
                        }
                    }
                }
            },
            _ => {},
        }
    }
}

impl ClientDispatch<CliTabletPad, ()> for WprsState {
    event_created_child!(WprsState, CliTabletPad, [
        cli_pad::EVT_GROUP_OPCODE => (CliTabletPadGroup, ()),
    ]);

    fn event(
        state: &mut Self,
        proxy: &CliTabletPad,
        event: cli_pad::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        let outer_id = proxy.id();
        if matches!(event, cli_pad::Event::Removed) {
            state.tablet_bridge.remove_outer_pad(&outer_id);
            return;
        }
        match event {
            cli_pad::Event::Group { pad_group } => {
                let group_id = pad_group.id();
                state.tablet_bridge.groups.insert(
                    group_id.clone(),
                    OuterPadGroupEntry {
                        pad_id: outer_id.clone(),
                        proxy: pad_group,
                        desc: PadGroupDesc::default(),
                        inner_by_seat: HashMap::new(),
                    },
                );
                let dh = state.compositor_state.dh.clone();
                if let Some(pad) = state.tablet_bridge.pads.get_mut(&outer_id) {
                    pad.desc.groups.push(group_id.clone());
                    for (&seat_id, inner_pad) in &pad.inner_by_seat {
                        TabletBridge::emit_group_to_seat(
                            &dh,
                            seat_id,
                            inner_pad,
                            &group_id,
                            &mut state.tablet_bridge.groups,
                            &mut state.tablet_bridge.rings,
                            &mut state.tablet_bridge.strips,
                            &mut state.tablet_bridge.dials,
                        );
                    }
                }
            },
            cli_pad::Event::Path { path } => {
                if let Some(pad) = state.tablet_bridge.pads.get_mut(&outer_id) {
                    pad.desc.paths.push(path.clone());
                    for inner in pad.inner_by_seat.values() {
                        if inner.is_alive() {
                            inner.path(path.clone());
                        }
                    }
                }
            },
            cli_pad::Event::Buttons { buttons } => {
                if let Some(pad) = state.tablet_bridge.pads.get_mut(&outer_id) {
                    pad.desc.buttons = Some(buttons);
                    for inner in pad.inner_by_seat.values() {
                        if inner.is_alive() {
                            inner.buttons(buttons);
                        }
                    }
                }
            },
            cli_pad::Event::Done => {
                if let Some(pad) = state.tablet_bridge.pads.get_mut(&outer_id) {
                    pad.desc.done = true;
                    for inner in pad.inner_by_seat.values() {
                        if inner.is_alive() {
                            inner.done();
                        }
                    }
                }
            },
            cli_pad::Event::Enter {
                serial,
                tablet,
                surface,
            } => {
                let Some(comp_id) = state.surface_bimap.get_by_right(&surface.id()).cloned() else {
                    return;
                };
                let Some(inner_surface) = state.compositor_surface_from_id(&comp_id) else {
                    return;
                };
                let inner_serial: u32 = SERIAL_COUNTER.next_serial().into();
                state
                    .tablet_bridge
                    .serial_map
                    .record(inner_serial, serial, ());
                let Some(tablet_entry) = state.tablet_bridge.tablets.get(&tablet.id()) else {
                    return;
                };
                let Some(pad) = state.tablet_bridge.pads.get_mut(&outer_id) else {
                    return;
                };
                pad.entered_surface = Some((comp_id, inner_surface.clone()));
                for (&seat_id, inner_pad) in &pad.inner_by_seat {
                    if inner_pad.is_alive()
                        && let Some(inner_tablet) = tablet_entry.inner_by_seat.get(&seat_id)
                        && inner_tablet.is_alive()
                    {
                        inner_pad.enter(inner_serial, inner_tablet, &inner_surface);
                    }
                }
            },
            cli_pad::Event::Leave {
                serial: _,
                surface: _,
            } => {
                if let Some(pad) = state.tablet_bridge.pads.get_mut(&outer_id)
                    && let Some((_, inner_surface)) = pad.entered_surface.take()
                    && inner_surface.is_alive()
                {
                    let inner_serial: u32 = SERIAL_COUNTER.next_serial().into();
                    for inner_pad in pad.inner_by_seat.values() {
                        if inner_pad.is_alive() {
                            inner_pad.leave(inner_serial, &inner_surface);
                        }
                    }
                }
            },
            cli_pad::Event::Button {
                time,
                button,
                state: btn_state,
            } => {
                let Ok(srv_state) = srv_pad::ButtonState::try_from(wenum_to_u32(btn_state)) else {
                    return;
                };
                if let Some(pad) = state.tablet_bridge.pads.get(&outer_id)
                    && pad.entered_surface.is_some()
                {
                    for inner_pad in pad.inner_by_seat.values() {
                        if inner_pad.is_alive() {
                            inner_pad.button(time, button, srv_state);
                        }
                    }
                }
            },
            _ => {},
        }
    }
}

impl ClientDispatch<CliTabletPadGroup, ()> for WprsState {
    event_created_child!(WprsState, CliTabletPadGroup, [
        cli_group::EVT_RING_OPCODE => (CliTabletPadRing, ()),
        cli_group::EVT_STRIP_OPCODE => (CliTabletPadStrip, ()),
        cli_group::EVT_DIAL_OPCODE => (CliTabletPadDial, ()),
    ]);

    fn event(
        state: &mut Self,
        proxy: &CliTabletPadGroup,
        event: cli_group::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        let group_id = proxy.id();
        let dh = state.compositor_state.dh.clone();
        match event {
            cli_group::Event::Buttons { buttons } => {
                if let Some(group) = state.tablet_bridge.groups.get_mut(&group_id) {
                    group.desc.buttons = Some(buttons.clone());
                    for inner in group.inner_by_seat.values() {
                        if inner.is_alive() {
                            inner.buttons(buttons.clone());
                        }
                    }
                }
            },
            cli_group::Event::Ring { ring } => {
                let ring_id = ring.id();
                let mut ring_entry = OuterPadRingEntry {
                    group_id: group_id.clone(),
                    proxy: ring,
                    inner_by_seat: HashMap::new(),
                };
                if let Some(group) = state.tablet_bridge.groups.get_mut(&group_id) {
                    group.desc.rings.push(ring_id.clone());
                    for (&seat_id, inner_group) in &group.inner_by_seat {
                        if let Some(client) = inner_group.client()
                            && let Ok(rr) = client
                                .create_resource::<SrvTabletPadRing, InnerOuterRef, Self>(
                                    &dh,
                                    inner_group.version(),
                                    InnerOuterRef {
                                        outer_id: ring_id.clone(),
                                    },
                                )
                        {
                            inner_group.ring(&rr);
                            ring_entry.inner_by_seat.insert(seat_id, rr);
                        }
                    }
                }
                state.tablet_bridge.rings.insert(ring_id, ring_entry);
            },
            cli_group::Event::Strip { strip } => {
                let strip_id = strip.id();
                let mut strip_entry = OuterPadStripEntry {
                    group_id: group_id.clone(),
                    proxy: strip,
                    inner_by_seat: HashMap::new(),
                };
                if let Some(group) = state.tablet_bridge.groups.get_mut(&group_id) {
                    group.desc.strips.push(strip_id.clone());
                    for (&seat_id, inner_group) in &group.inner_by_seat {
                        if let Some(client) = inner_group.client()
                            && let Ok(sr) = client
                                .create_resource::<SrvTabletPadStrip, InnerOuterRef, Self>(
                                    &dh,
                                    inner_group.version(),
                                    InnerOuterRef {
                                        outer_id: strip_id.clone(),
                                    },
                                )
                        {
                            inner_group.strip(&sr);
                            strip_entry.inner_by_seat.insert(seat_id, sr);
                        }
                    }
                }
                state.tablet_bridge.strips.insert(strip_id, strip_entry);
            },
            cli_group::Event::Dial { dial } => {
                let dial_id = dial.id();
                let mut dial_entry = OuterPadDialEntry {
                    group_id: group_id.clone(),
                    proxy: dial,
                    inner_by_seat: HashMap::new(),
                };
                if let Some(group) = state.tablet_bridge.groups.get_mut(&group_id) {
                    group.desc.dials.push(dial_id.clone());
                    for (&seat_id, inner_group) in &group.inner_by_seat {
                        if inner_group.version() >= srv_group::EVT_DIAL_SINCE
                            && let Some(client) = inner_group.client()
                            && let Ok(dr) = client
                                .create_resource::<SrvTabletPadDial, InnerOuterRef, Self>(
                                    &dh,
                                    inner_group.version(),
                                    InnerOuterRef {
                                        outer_id: dial_id.clone(),
                                    },
                                )
                        {
                            inner_group.dial(&dr);
                            dial_entry.inner_by_seat.insert(seat_id, dr);
                        }
                    }
                }
                state.tablet_bridge.dials.insert(dial_id, dial_entry);
            },
            cli_group::Event::Modes { modes } => {
                if let Some(group) = state.tablet_bridge.groups.get_mut(&group_id) {
                    group.desc.modes = Some(modes);
                    for inner in group.inner_by_seat.values() {
                        if inner.is_alive() {
                            inner.modes(modes);
                        }
                    }
                }
            },
            cli_group::Event::Done => {
                if let Some(group) = state.tablet_bridge.groups.get_mut(&group_id) {
                    group.desc.done = true;
                    for inner in group.inner_by_seat.values() {
                        if inner.is_alive() {
                            inner.done();
                        }
                    }
                }
            },
            cli_group::Event::ModeSwitch { time, serial, mode } => {
                let inner_serial: u32 = SERIAL_COUNTER.next_serial().into();
                state
                    .tablet_bridge
                    .serial_map
                    .record(inner_serial, serial, ());
                if let Some(group) = state.tablet_bridge.groups.get(&group_id) {
                    for inner in group.inner_by_seat.values() {
                        if inner.is_alive() {
                            inner.mode_switch(time, inner_serial, mode);
                        }
                    }
                }
            },
            _ => {},
        }
    }
}

impl ClientDispatch<CliTabletPadRing, ()> for WprsState {
    fn event(
        state: &mut Self,
        proxy: &CliTabletPadRing,
        event: cli_ring::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        let Some(ring) = state.tablet_bridge.rings.get(&proxy.id()) else {
            return;
        };
        match event {
            cli_ring::Event::Source { source } => {
                if let Ok(src) = srv_ring::Source::try_from(wenum_to_u32(source)) {
                    for inner in ring.inner_by_seat.values() {
                        if inner.is_alive() {
                            inner.source(src);
                        }
                    }
                }
            },
            cli_ring::Event::Angle { degrees } => {
                for inner in ring.inner_by_seat.values() {
                    if inner.is_alive() {
                        inner.angle(degrees);
                    }
                }
            },
            cli_ring::Event::Stop => {
                for inner in ring.inner_by_seat.values() {
                    if inner.is_alive() {
                        inner.stop();
                    }
                }
            },
            cli_ring::Event::Frame { time } => {
                for inner in ring.inner_by_seat.values() {
                    if inner.is_alive() {
                        inner.frame(time);
                    }
                }
            },
            _ => {},
        }
    }
}

impl ClientDispatch<CliTabletPadStrip, ()> for WprsState {
    fn event(
        state: &mut Self,
        proxy: &CliTabletPadStrip,
        event: cli_strip::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        let Some(strip) = state.tablet_bridge.strips.get(&proxy.id()) else {
            return;
        };
        match event {
            cli_strip::Event::Source { source } => {
                if let Ok(src) = srv_strip::Source::try_from(wenum_to_u32(source)) {
                    for inner in strip.inner_by_seat.values() {
                        if inner.is_alive() {
                            inner.source(src);
                        }
                    }
                }
            },
            cli_strip::Event::Position { position } => {
                for inner in strip.inner_by_seat.values() {
                    if inner.is_alive() {
                        inner.position(position);
                    }
                }
            },
            cli_strip::Event::Stop => {
                for inner in strip.inner_by_seat.values() {
                    if inner.is_alive() {
                        inner.stop();
                    }
                }
            },
            cli_strip::Event::Frame { time } => {
                for inner in strip.inner_by_seat.values() {
                    if inner.is_alive() {
                        inner.frame(time);
                    }
                }
            },
            _ => {},
        }
    }
}

impl ClientDispatch<CliTabletPadDial, ()> for WprsState {
    fn event(
        state: &mut Self,
        proxy: &CliTabletPadDial,
        event: cli_dial::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        let Some(dial) = state.tablet_bridge.dials.get(&proxy.id()) else {
            return;
        };
        match event {
            cli_dial::Event::Delta { value120 } => {
                for inner in dial.inner_by_seat.values() {
                    if inner.is_alive() {
                        inner.delta(value120);
                    }
                }
            },
            cli_dial::Event::Frame { time } => {
                for inner in dial.inner_by_seat.values() {
                    if inner.is_alive() {
                        inner.frame(time);
                    }
                }
            },
            _ => {},
        }
    }
}

#[cfg(test)]
#[path = "tablet_tests.rs"]
mod tests;

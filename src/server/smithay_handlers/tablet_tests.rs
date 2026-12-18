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

use super::*;
use crate::serialization::tablet::TabletBusType;
use crate::serialization::tablet::TabletPadGroupDescriptor;
use crate::serialization::tablet::TabletToolCapability;
use crate::serialization::tablet::TabletToolType;

#[derive(Clone)]
struct MockRes;

impl TabletResources for MockRes {
    type Client = u32;
    type Surface = u32;
    type Seat = u32;
    type Tablet = u64;
    type Tool = u64;
    type Pad = u64;
    type Group = u64;
    type Ring = u64;
    type Strip = u64;
    type Dial = u64;
}

#[derive(Debug, PartialEq)]
enum MockEvent {
    TabletAdded {
        seat: u32,
        tablet: u64,
        bustype_emitted: bool,
    },
    TabletRemoved(u64),
    ToolAdded {
        seat: u32,
        tool: u64,
    },
    ToolRemoved(u64),
    ToolProxIn {
        tool: u64,
        serial: u32,
        tablet: u64,
        surface: u32,
    },
    ToolProxOut(u64),
    ToolDown {
        tool: u64,
        serial: u32,
    },
    ToolUp(u64),
    ToolMotion {
        tool: u64,
        x: f64,
        y: f64,
    },
    ToolPressure {
        tool: u64,
        pressure: u32,
    },
    ToolButton {
        tool: u64,
        serial: u32,
        button: u32,
        state: TabletButtonState,
    },
    ToolFrame {
        tool: u64,
        time: u32,
    },
    PadAdded {
        seat: u32,
        pad: u64,
    },
    PadGroupAdded {
        pad: u64,
        group: u64,
    },
    PadGroupButtons {
        group: u64,
        buttons: Vec<u32>,
    },
    PadGroupRing {
        group: u64,
        ring: u64,
    },
    PadGroupStrip {
        group: u64,
        strip: u64,
    },
    PadGroupDial {
        group: u64,
        dial: u64,
    },
    PadGroupDone(u64),
    PadDone(u64),
    PadRemoved(u64),
    PadEnter {
        pad: u64,
        serial: u32,
        tablet: u64,
        surface: u32,
    },
    PadLeave {
        pad: u64,
        serial: u32,
        surface: u32,
    },
    PadButton {
        pad: u64,
        time: u32,
        button: u32,
        state: TabletButtonState,
    },
    PadGroupModeSwitch {
        group: u64,
        time: u32,
        serial: u32,
        mode: u32,
    },
    PadRingSource {
        ring: u64,
        source: TabletPadSource,
    },
    PadRingAngle {
        ring: u64,
        degrees: f64,
    },
    PadRingStop(u64),
    PadRingFrame {
        ring: u64,
        time: u32,
    },
    PadStripSource {
        strip: u64,
        source: TabletPadSource,
    },
    PadStripPosition {
        strip: u64,
        position: u32,
    },
    PadStripStop(u64),
    PadStripFrame {
        strip: u64,
        time: u32,
    },
    PadDialDelta {
        dial: u64,
        value120: i32,
    },
    PadDialFrame {
        dial: u64,
        time: u32,
    },
}

struct MockEmitter {
    next_obj: u64,
    next_serial: u32,
    events: Vec<MockEvent>,
}

impl MockEmitter {
    fn new() -> Self {
        Self {
            next_obj: 1,
            next_serial: 1000,
            events: Vec::new(),
        }
    }

    fn alloc(&mut self) -> u64 {
        let id = self.next_obj;
        self.next_obj += 1;
        id
    }
}

impl TabletEmitter<MockRes> for MockEmitter {
    fn create_tablet(
        &mut self,
        _client: &u32,
        _id: TabletId,
        _handle: TabletResourceHandle,
        _version: u32,
    ) -> Option<u64> {
        Some(self.alloc())
    }

    fn emit_tablet_descriptor(
        &mut self,
        seat: &u32,
        tablet: &u64,
        version: u32,
        desc: &TabletDescriptor,
    ) {
        self.events.push(MockEvent::TabletAdded {
            seat: *seat,
            tablet: *tablet,
            bustype_emitted: supports_tablet_bustype(version) && desc.bustype.is_some(),
        });
    }

    fn emit_tablet_removed(&mut self, tablet: &u64) {
        self.events.push(MockEvent::TabletRemoved(*tablet));
    }

    fn create_tool(
        &mut self,
        _client: &u32,
        _id: TabletToolId,
        _handle: ToolResourceHandle,
        _version: u32,
    ) -> Option<u64> {
        Some(self.alloc())
    }

    fn emit_tool_descriptor(&mut self, seat: &u32, tool: &u64, _desc: &TabletToolDescriptor) {
        self.events.push(MockEvent::ToolAdded {
            seat: *seat,
            tool: *tool,
        });
    }

    fn emit_tool_removed(&mut self, tool: &u64) {
        self.events.push(MockEvent::ToolRemoved(*tool));
    }

    fn emit_tool_proximity_in(&mut self, tool: &u64, serial: u32, tablet: &u64, surface: &u32) {
        self.events.push(MockEvent::ToolProxIn {
            tool: *tool,
            serial,
            tablet: *tablet,
            surface: *surface,
        });
    }

    fn emit_tool_proximity_out(&mut self, tool: &u64) {
        self.events.push(MockEvent::ToolProxOut(*tool));
    }

    fn emit_tool_down(&mut self, tool: &u64, serial: u32) {
        self.events.push(MockEvent::ToolDown {
            tool: *tool,
            serial,
        });
    }

    fn emit_tool_up(&mut self, tool: &u64) {
        self.events.push(MockEvent::ToolUp(*tool));
    }

    fn emit_tool_motion(&mut self, tool: &u64, x: f64, y: f64) {
        self.events
            .push(MockEvent::ToolMotion { tool: *tool, x, y });
    }

    fn emit_tool_pressure(&mut self, tool: &u64, pressure: u32) {
        self.events.push(MockEvent::ToolPressure {
            tool: *tool,
            pressure,
        });
    }

    fn emit_tool_distance(&mut self, _tool: &u64, _distance: u32) {}
    fn emit_tool_tilt(&mut self, _tool: &u64, _tilt_x: f64, _tilt_y: f64) {}
    fn emit_tool_rotation(&mut self, _tool: &u64, _degrees: f64) {}
    fn emit_tool_slider(&mut self, _tool: &u64, _position: i32) {}
    fn emit_tool_wheel(&mut self, _tool: &u64, _degrees: f64, _clicks: i32) {}

    fn emit_tool_button(&mut self, tool: &u64, serial: u32, button: u32, state: TabletButtonState) {
        self.events.push(MockEvent::ToolButton {
            tool: *tool,
            serial,
            button,
            state,
        });
    }

    fn emit_tool_frame(&mut self, tool: &u64, time: u32) {
        self.events.push(MockEvent::ToolFrame { tool: *tool, time });
    }

    fn create_pad(
        &mut self,
        _client: &u32,
        _id: TabletPadId,
        _handle: PadResourceHandle,
        _version: u32,
    ) -> Option<u64> {
        Some(self.alloc())
    }

    fn create_pad_group(
        &mut self,
        _client: &u32,
        _pad_id: TabletPadId,
        _pad_handle: PadResourceHandle,
        _group_idx: u32,
        _handle: GroupResourceHandle,
        _version: u32,
    ) -> Option<u64> {
        Some(self.alloc())
    }

    fn create_pad_ring(
        &mut self,
        _client: &u32,
        _pad_id: TabletPadId,
        _pad_handle: PadResourceHandle,
        _group_idx: u32,
        _ring_idx: u32,
        _handle: RingResourceHandle,
        _version: u32,
    ) -> Option<u64> {
        Some(self.alloc())
    }

    fn create_pad_strip(
        &mut self,
        _client: &u32,
        _pad_id: TabletPadId,
        _pad_handle: PadResourceHandle,
        _group_idx: u32,
        _strip_idx: u32,
        _handle: StripResourceHandle,
        _version: u32,
    ) -> Option<u64> {
        Some(self.alloc())
    }

    fn create_pad_dial(
        &mut self,
        _client: &u32,
        _pad_id: TabletPadId,
        _pad_handle: PadResourceHandle,
        _group_idx: u32,
        _dial_idx: u32,
        _handle: DialResourceHandle,
        _version: u32,
    ) -> Option<u64> {
        Some(self.alloc())
    }

    fn emit_pad_added(&mut self, seat: &u32, pad: &u64) {
        self.events.push(MockEvent::PadAdded {
            seat: *seat,
            pad: *pad,
        });
    }

    fn emit_pad_group_added(&mut self, pad: &u64, group: &u64) {
        self.events.push(MockEvent::PadGroupAdded {
            pad: *pad,
            group: *group,
        });
    }

    fn emit_pad_group_buttons(&mut self, group: &u64, buttons: &[u32]) {
        self.events.push(MockEvent::PadGroupButtons {
            group: *group,
            buttons: buttons.to_vec(),
        });
    }

    fn emit_pad_group_ring(&mut self, group: &u64, ring: &u64) {
        self.events.push(MockEvent::PadGroupRing {
            group: *group,
            ring: *ring,
        });
    }

    fn emit_pad_group_strip(&mut self, group: &u64, strip: &u64) {
        self.events.push(MockEvent::PadGroupStrip {
            group: *group,
            strip: *strip,
        });
    }

    fn emit_pad_group_dial(&mut self, group: &u64, dial: &u64) {
        self.events.push(MockEvent::PadGroupDial {
            group: *group,
            dial: *dial,
        });
    }

    fn emit_pad_group_modes(&mut self, _group: &u64, _modes: u32) {}

    fn emit_pad_group_done(&mut self, group: &u64) {
        self.events.push(MockEvent::PadGroupDone(*group));
    }

    fn emit_pad_path(&mut self, _pad: &u64, _path: &str) {}
    fn emit_pad_buttons(&mut self, _pad: &u64, _buttons: u32) {}

    fn emit_pad_done(&mut self, pad: &u64) {
        self.events.push(MockEvent::PadDone(*pad));
    }

    fn emit_pad_removed(&mut self, pad: &u64) {
        self.events.push(MockEvent::PadRemoved(*pad));
    }

    fn emit_pad_enter(&mut self, pad: &u64, serial: u32, tablet: &u64, surface: &u32) {
        self.events.push(MockEvent::PadEnter {
            pad: *pad,
            serial,
            tablet: *tablet,
            surface: *surface,
        });
    }

    fn emit_pad_leave(&mut self, pad: &u64, serial: u32, surface: &u32) {
        self.events.push(MockEvent::PadLeave {
            pad: *pad,
            serial,
            surface: *surface,
        });
    }

    fn emit_pad_button(&mut self, pad: &u64, time: u32, button: u32, state: TabletButtonState) {
        self.events.push(MockEvent::PadButton {
            pad: *pad,
            time,
            button,
            state,
        });
    }

    fn emit_pad_group_mode_switch(&mut self, group: &u64, time: u32, serial: u32, mode: u32) {
        self.events.push(MockEvent::PadGroupModeSwitch {
            group: *group,
            time,
            serial,
            mode,
        });
    }

    fn emit_pad_ring_source(&mut self, ring: &u64, source: TabletPadSource) {
        self.events.push(MockEvent::PadRingSource {
            ring: *ring,
            source,
        });
    }

    fn emit_pad_ring_angle(&mut self, ring: &u64, degrees: f64) {
        self.events.push(MockEvent::PadRingAngle {
            ring: *ring,
            degrees,
        });
    }

    fn emit_pad_ring_stop(&mut self, ring: &u64) {
        self.events.push(MockEvent::PadRingStop(*ring));
    }

    fn emit_pad_ring_frame(&mut self, ring: &u64, time: u32) {
        self.events
            .push(MockEvent::PadRingFrame { ring: *ring, time });
    }

    fn emit_pad_strip_source(&mut self, strip: &u64, source: TabletPadSource) {
        self.events.push(MockEvent::PadStripSource {
            strip: *strip,
            source,
        });
    }

    fn emit_pad_strip_position(&mut self, strip: &u64, position: u32) {
        self.events.push(MockEvent::PadStripPosition {
            strip: *strip,
            position,
        });
    }

    fn emit_pad_strip_stop(&mut self, strip: &u64) {
        self.events.push(MockEvent::PadStripStop(*strip));
    }

    fn emit_pad_strip_frame(&mut self, strip: &u64, time: u32) {
        self.events.push(MockEvent::PadStripFrame {
            strip: *strip,
            time,
        });
    }

    fn emit_pad_dial_delta(&mut self, dial: &u64, value120: i32) {
        self.events.push(MockEvent::PadDialDelta {
            dial: *dial,
            value120,
        });
    }

    fn emit_pad_dial_frame(&mut self, dial: &u64, time: u32) {
        self.events
            .push(MockEvent::PadDialFrame { dial: *dial, time });
    }

    fn next_synthetic_serial(&mut self) -> u32 {
        let s = self.next_serial;
        self.next_serial += 1;
        s
    }
}

#[test]
fn test_server_tablet_version_gating_and_u32_array() {
    assert!(!supports_tablet_bustype(1));
    assert!(supports_tablet_bustype(2));
    assert!(!supports_pad_group_dial(1));
    assert!(supports_pad_group_dial(2));

    let encoded = encode_u32_array(&[0, 3, 7]);
    assert_eq!(encoded.len(), 12);
    let decoded: Vec<u32> = encoded
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_ne_bytes)
        .collect();
    assert_eq!(decoded, vec![0, 3, 7]);
}

#[test]
fn test_server_tablet_registry_isolation_late_bind_v1_v2_and_cleanup() {
    let mut reg = ServerTabletRegistry::<MockRes>::new();
    let mut em = MockEmitter::new();

    // Register host devices BEFORE any remote client binds.
    let tablet_id = TabletId(1);
    let tool_id = TabletToolId(2);
    let pad_id = TabletPadId(3);
    reg.on_tablet_added(
        tablet_id,
        TabletDescriptor {
            name: Some("Pen Display".to_string()),
            vid_pid: Some((0x056a, 0x0357)),
            paths: vec!["/dev/input/event0".to_string()],
            bustype: Some(TabletBusType::Usb),
        },
        &mut em,
    );
    reg.on_tool_added(
        tool_id,
        TabletToolDescriptor {
            tool_type: Some(TabletToolType::Pen),
            hardware_serial: Some(0xabcd),
            hardware_id_wacom: Some(0x802),
            capabilities: vec![TabletToolCapability::Pressure, TabletToolCapability::Tilt],
        },
        &mut em,
    );
    reg.on_pad_added(
        pad_id,
        TabletPadDescriptor {
            paths: vec!["/dev/input/event1".to_string()],
            buttons: Some(4),
            groups: vec![TabletPadGroupDescriptor {
                buttons: vec![0, 1],
                rings: 1,
                strips: 1,
                dials: 1,
                modes: Some(2),
            }],
        },
        &mut em,
    );
    assert!(em.events.is_empty());

    // Client 1 binds at v2 (gets bustype + dial); Client 2 binds at v1 (gets neither).
    let s1 = reg.allocate_seat_handle();
    reg.add_seat(s1, 10, 100, 2, &mut em);
    let c1_tablet = em
        .events
        .iter()
        .find_map(|e| match *e {
            MockEvent::TabletAdded {
                seat: 100,
                tablet,
                bustype_emitted,
            } => {
                assert!(bustype_emitted);
                Some(tablet)
            },
            _ => None,
        })
        .unwrap();
    let c1_tool = em
        .events
        .iter()
        .find_map(|e| match *e {
            MockEvent::ToolAdded { seat: 100, tool } => Some(tool),
            _ => None,
        })
        .unwrap();
    let c1_pad = em
        .events
        .iter()
        .find_map(|e| match *e {
            MockEvent::PadAdded { seat: 100, pad } => Some(pad),
            _ => None,
        })
        .unwrap();
    assert!(
        em.events
            .iter()
            .any(|e| matches!(e, MockEvent::PadGroupDial { .. }))
    );

    em.events.clear();
    let s2 = reg.allocate_seat_handle();
    reg.add_seat(s2, 20, 200, 1, &mut em);
    assert!(em.events.iter().any(|e| matches!(
        e,
        MockEvent::TabletAdded {
            seat: 200,
            bustype_emitted: false,
            ..
        }
    )));
    assert!(
        !em.events
            .iter()
            .any(|e| matches!(e, MockEvent::PadGroupDial { .. }))
    );
    em.events.clear();

    // Destroying Client 1's tablet_seat preserves existing tablet/tool/pad resources.
    reg.remove_seat(s1);
    assert_eq!(reg.seat_count(), 1);

    // Focus tool & pad on Client 1's surface 500: Client 2 receives ZERO live events!
    reg.on_tool_proximity_in(tool_id, tablet_id, 10, WlSurfaceId(500), 500, 11, &mut em);
    reg.on_tool_motion(tool_id, 42.5, 84.0, &mut em);
    reg.on_tool_down(tool_id, 12, &mut em);
    reg.on_tool_button(tool_id, 13, 0x14b, TabletButtonState::Pressed, &mut em);
    reg.on_tool_pressure(tool_id, 30000, &mut em);
    reg.on_tool_frame(tool_id, 900, &mut em);

    assert!(reg.validate_set_cursor(tool_id, &10, 11));
    assert!(!reg.validate_set_cursor(tool_id, &10, 12));
    assert!(!reg.validate_set_cursor(tool_id, &20, 11));
    assert_eq!(
        reg.grab_location_for_serial(12, |&s| s == 500),
        Some((42.5, 84.0))
    );
    assert_eq!(
        reg.grab_location_for_serial(13, |&s| s == 500),
        Some((42.5, 84.0))
    );

    // Only Client 1's tool received events.
    assert!(em.events.iter().all(|e| match *e {
        MockEvent::ToolProxIn { tool, tablet, .. } => tool == c1_tool && tablet == c1_tablet,
        MockEvent::ToolMotion { tool, .. }
        | MockEvent::ToolDown { tool, .. }
        | MockEvent::ToolButton { tool, .. }
        | MockEvent::ToolPressure { tool, .. }
        | MockEvent::ToolFrame { tool, .. } => tool == c1_tool,
        _ => false,
    }));
    em.events.clear();

    // Pad enter + mode_switch + set_feedback validation.
    reg.on_pad_enter(pad_id, tablet_id, 10, WlSurfaceId(500), 500, 21, &mut em);
    reg.on_pad_group_mode_switch(pad_id, 0, 901, 22, 1, &mut em);
    reg.on_pad_ring_source(pad_id, 0, 0, TabletPadSource::Finger, &mut em);
    reg.on_pad_ring_angle(pad_id, 0, 0, 45.0, &mut em);
    reg.on_pad_ring_frame(pad_id, 0, 0, 902, &mut em);
    reg.on_pad_strip_source(pad_id, 0, 0, TabletPadSource::Finger, &mut em);
    reg.on_pad_strip_position(pad_id, 0, 0, 1234, &mut em);
    reg.on_pad_strip_frame(pad_id, 0, 0, 903, &mut em);
    reg.on_pad_dial_delta(pad_id, 0, 0, 120, &mut em);
    reg.on_pad_dial_frame(pad_id, 0, 0, 904, &mut em);

    assert!(
        reg.validate_set_feedback(pad_id, &10, TabletFeedbackTarget::Button { button: 0 }, 22,)
    );
    // Reserved button (not in any group) and wrong client / wrong serial rejected.
    assert!(!reg.validate_set_feedback(
        pad_id,
        &10,
        TabletFeedbackTarget::Button { button: 3 },
        22,
    ));
    assert!(!reg.validate_set_feedback(
        pad_id,
        &10,
        TabletFeedbackTarget::Ring { group: 0, ring: 0 },
        21,
    ));
    assert!(reg.validate_set_feedback(
        pad_id,
        &10,
        TabletFeedbackTarget::Dial { group: 0, dial: 0 },
        22,
    ));
    assert!(!reg.validate_set_feedback(
        pad_id,
        &20,
        TabletFeedbackTarget::Dial { group: 0, dial: 0 },
        22,
    ));
    em.events.clear();

    // Surface destruction ends active stylus stroke + buttons + proximity and
    // active pad ring/strip interactions + pad.leave.
    reg.on_surface_destroyed(WlSurfaceId(500), &500, &mut em);
    assert!(em.events.contains(&MockEvent::ToolUp(c1_tool)));
    assert!(em.events.contains(&MockEvent::ToolProxOut(c1_tool)));
    assert!(em.events.iter().any(|e| matches!(
        e,
        MockEvent::ToolButton {
            tool,
            button: 0x14b,
            state: TabletButtonState::Released,
            ..
        } if *tool == c1_tool
    )));
    assert!(
        em.events
            .iter()
            .any(|e| matches!(e, MockEvent::PadRingStop(_)))
    );
    assert!(
        em.events
            .iter()
            .any(|e| matches!(e, MockEvent::PadStripStop(_)))
    );
    assert!(em.events.iter().any(|e| matches!(
        e,
        MockEvent::PadLeave { pad, surface: 500, .. } if *pad == c1_pad
    )));
    assert!(!reg.validate_set_cursor(tool_id, &10, 11));
    assert!(!reg.validate_set_feedback(
        pad_id,
        &10,
        TabletFeedbackTarget::Button { button: 0 },
        22,
    ));
    em.events.clear();

    // wprsc disconnect emits removed on all live pads, tools, and tablets,
    // clearing device tables while preserving live remote seats.
    reg.on_wprsc_disconnected(&mut em);
    assert_eq!(reg.tablet_count(), 0);
    assert_eq!(reg.tool_count(), 0);
    assert_eq!(reg.pad_count(), 0);
    assert_eq!(reg.seat_count(), 1);
    assert!(em.events.contains(&MockEvent::PadRemoved(c1_pad)));
    assert!(em.events.contains(&MockEvent::ToolRemoved(c1_tool)));
    assert!(em.events.contains(&MockEvent::TabletRemoved(c1_tablet)));
}

#[derive(Debug, Clone, PartialEq)]
enum WireTabletEvent {
    TabletAdded(u32),
    TabletName(String),
    TabletId(u32, u32),
    TabletPath(String),
    TabletBustype(u32),
    TabletDone,
    TabletRemoved(u32),
    ToolAdded(u32),
    ToolType(u32),
    ToolHardwareSerial(u32, u32),
    ToolHardwareIdWacom(u32, u32),
    ToolCapability(u32),
    ToolDone,
    ToolRemoved(u32),
    ToolProximityIn {
        serial: u32,
        tablet_proto_id: u32,
        surface_proto_id: u32,
    },
    ToolProximityOut,
    ToolDown(u32),
    ToolUp,
    ToolMotion(f64, f64),
    ToolPressure(u32),
    ToolDistance(u32),
    ToolTilt(f64, f64),
    ToolRotation(f64),
    ToolSlider(i32),
    ToolWheel(f64, i32),
    ToolButton {
        serial: u32,
        button: u32,
        pressed: bool,
    },
    ToolFrame(u32),
    PadAdded(u32),
    PadPath(String),
    PadButtons(u32),
    PadDone,
    PadRemoved(u32),
    PadEnter {
        serial: u32,
        tablet_proto_id: u32,
        surface_proto_id: u32,
    },
    PadLeave {
        serial: u32,
        surface_proto_id: u32,
    },
    PadButton {
        time: u32,
        button: u32,
        pressed: bool,
    },
    PadGroupAdded(u32),
    PadGroupButtons(Vec<u32>),
    PadGroupModes(u32),
    PadGroupDone,
    PadGroupModeSwitch {
        time: u32,
        serial: u32,
        mode: u32,
    },
    PadRingAdded(u32),
    PadRingSource(u32),
    PadRingAngle(f64),
    PadRingStop,
    PadRingFrame(u32),
    PadStripAdded(u32),
    PadStripSource(u32),
    PadStripPosition(u32),
    PadStripStop,
    PadStripFrame(u32),
    PadDialAdded(u32),
    PadDialDelta(i32),
    PadDialFrame(u32),
}

#[derive(Default)]
struct TabletWireClientData {
    registry: Option<smithay_client_toolkit::reexports::client::protocol::wl_registry::WlRegistry>,
    compositor:
        Option<smithay_client_toolkit::reexports::client::protocol::wl_compositor::WlCompositor>,
    xdg_wm_base:
        Option<smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_wm_base::XdgWmBase>,
    seat: Option<smithay_client_toolkit::reexports::client::protocol::wl_seat::WlSeat>,
    extra_seats: Vec<smithay_client_toolkit::reexports::client::protocol::wl_seat::WlSeat>,
    tablet_manager_global: Option<(u32, u32)>,
    cursor_shape_manager_v1: Option<
        smithay_client_toolkit::reexports::protocols::wp::cursor_shape::v1::client::wp_cursor_shape_manager_v1::WpCursorShapeManagerV1,
    >,
    cursor_shape_manager_v2: Option<
        smithay_client_toolkit::reexports::protocols::wp::cursor_shape::v1::client::wp_cursor_shape_manager_v1::WpCursorShapeManagerV1,
    >,
    tablet_manager: Option<
        smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_manager_v2::ZwpTabletManagerV2,
    >,
    tablet_proxies: Vec<
        smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_v2::ZwpTabletV2,
    >,
    tool_proxies: Vec<
        smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_tool_v2::ZwpTabletToolV2,
    >,
    pad_proxies: Vec<
        smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_pad_v2::ZwpTabletPadV2,
    >,
    pad_group_proxies: Vec<
        smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_pad_group_v2::ZwpTabletPadGroupV2,
    >,
    pad_ring_proxies: Vec<
        smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_pad_ring_v2::ZwpTabletPadRingV2,
    >,
    pad_strip_proxies: Vec<
        smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_pad_strip_v2::ZwpTabletPadStripV2,
    >,
    pad_dial_proxies: Vec<
        smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_pad_dial_v2::ZwpTabletPadDialV2,
    >,
    tablet_events: Vec<WireTabletEvent>,
}

impl
    smithay_client_toolkit::reexports::client::Dispatch<
        smithay_client_toolkit::reexports::client::protocol::wl_registry::WlRegistry,
        (),
    > for TabletWireClientData
{
    fn event(
        state: &mut Self,
        registry: &smithay_client_toolkit::reexports::client::protocol::wl_registry::WlRegistry,
        event: smithay_client_toolkit::reexports::client::protocol::wl_registry::Event,
        _data: &(),
        _conn: &smithay_client_toolkit::reexports::client::Connection,
        qh: &smithay_client_toolkit::reexports::client::QueueHandle<Self>,
    ) {
        use smithay_client_toolkit::reexports::client::protocol::wl_compositor::WlCompositor;
        use smithay_client_toolkit::reexports::client::protocol::wl_registry;
        use smithay_client_toolkit::reexports::client::protocol::wl_seat::WlSeat;
        use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_manager_v2::ZwpTabletManagerV2;
        use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_wm_base::XdgWmBase;

        if let wl_registry::Event::Global {
            name,
            interface,
            version,
        } = event
        {
            match interface.as_str() {
                "wl_compositor" => {
                    state.compositor =
                        Some(registry.bind::<WlCompositor, _, _>(name, version.min(6), qh, ()));
                },
                "xdg_wm_base" => {
                    state.xdg_wm_base =
                        Some(registry.bind::<XdgWmBase, _, _>(name, version.min(6), qh, ()));
                },
                "wl_seat" => {
                    let bound = registry.bind::<WlSeat, _, _>(name, version.min(7), qh, ());
                    if state.seat.is_none() {
                        state.seat = Some(bound);
                    } else {
                        state.extra_seats.push(bound);
                    }
                },
                "zwp_tablet_manager_v2" => {
                    state.tablet_manager_global = Some((name, version));
                    state.tablet_manager = Some(registry.bind::<ZwpTabletManagerV2, _, _>(
                        name,
                        version.min(2),
                        qh,
                        (),
                    ));
                },
                "wp_cursor_shape_manager_v1" => {
                    use smithay_client_toolkit::reexports::protocols::wp::cursor_shape::v1::client::wp_cursor_shape_manager_v1::WpCursorShapeManagerV1;
                    state.cursor_shape_manager_v1 =
                        Some(registry.bind::<WpCursorShapeManagerV1, _, _>(name, 1, qh, ()));
                    state.cursor_shape_manager_v2 = Some(
                        registry.bind::<WpCursorShapeManagerV1, _, _>(name, version.min(2), qh, ()),
                    );
                },
                _ => {},
            }
        }
    }
}

impl
    smithay_client_toolkit::reexports::client::Dispatch<
        smithay_client_toolkit::reexports::client::protocol::wl_callback::WlCallback,
        std::sync::Arc<std::sync::atomic::AtomicBool>,
    > for TabletWireClientData
{
    fn event(
        _state: &mut Self,
        _proxy: &smithay_client_toolkit::reexports::client::protocol::wl_callback::WlCallback,
        event: smithay_client_toolkit::reexports::client::protocol::wl_callback::Event,
        done: &std::sync::Arc<std::sync::atomic::AtomicBool>,
        _conn: &smithay_client_toolkit::reexports::client::Connection,
        _qh: &smithay_client_toolkit::reexports::client::QueueHandle<Self>,
    ) {
        if matches!(
            event,
            smithay_client_toolkit::reexports::client::protocol::wl_callback::Event::Done { .. }
        ) {
            done.store(true, std::sync::atomic::Ordering::Release);
        }
    }
}

smithay_client_toolkit::reexports::client::delegate_noop!(
    TabletWireClientData: ignore smithay_client_toolkit::reexports::client::protocol::wl_compositor::WlCompositor
);
smithay_client_toolkit::reexports::client::delegate_noop!(
    TabletWireClientData: ignore smithay_client_toolkit::reexports::protocols::wp::cursor_shape::v1::client::wp_cursor_shape_manager_v1::WpCursorShapeManagerV1
);
smithay_client_toolkit::reexports::client::delegate_noop!(
    TabletWireClientData: ignore smithay_client_toolkit::reexports::protocols::wp::cursor_shape::v1::client::wp_cursor_shape_device_v1::WpCursorShapeDeviceV1
);
smithay_client_toolkit::reexports::client::delegate_noop!(
    TabletWireClientData: ignore smithay_client_toolkit::reexports::client::protocol::wl_surface::WlSurface
);
smithay_client_toolkit::reexports::client::delegate_noop!(
    TabletWireClientData: ignore smithay_client_toolkit::reexports::client::protocol::wl_seat::WlSeat
);
smithay_client_toolkit::reexports::client::delegate_noop!(
    TabletWireClientData: ignore smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_wm_base::XdgWmBase
);
smithay_client_toolkit::reexports::client::delegate_noop!(
    TabletWireClientData: ignore smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_surface::XdgSurface
);
smithay_client_toolkit::reexports::client::delegate_noop!(
    TabletWireClientData: ignore smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_toplevel::XdgToplevel
);
smithay_client_toolkit::reexports::client::delegate_noop!(
    TabletWireClientData: ignore smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_manager_v2::ZwpTabletManagerV2
);

impl
    smithay_client_toolkit::reexports::client::Dispatch<
        smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_seat_v2::ZwpTabletSeatV2,
        (),
    > for TabletWireClientData
{
    smithay_client_toolkit::reexports::client::event_created_child!(
        TabletWireClientData,
        smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_seat_v2::ZwpTabletSeatV2,
        [
            smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_seat_v2::EVT_TABLET_ADDED_OPCODE => (
                smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_v2::ZwpTabletV2,
                ()
            ),
            smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_seat_v2::EVT_TOOL_ADDED_OPCODE => (
                smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_tool_v2::ZwpTabletToolV2,
                ()
            ),
            smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_seat_v2::EVT_PAD_ADDED_OPCODE => (
                smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_pad_v2::ZwpTabletPadV2,
                ()
            ),
        ]
    );

    fn event(
        state: &mut Self,
        _proxy: &smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_seat_v2::ZwpTabletSeatV2,
        event: smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_seat_v2::Event,
        _data: &(),
        _conn: &smithay_client_toolkit::reexports::client::Connection,
        _qh: &smithay_client_toolkit::reexports::client::QueueHandle<Self>,
    ) {
        use smithay_client_toolkit::reexports::client::Proxy;
        use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_seat_v2;
        match event {
            zwp_tablet_seat_v2::Event::TabletAdded { id } => {
                state
                    .tablet_events
                    .push(WireTabletEvent::TabletAdded(id.id().protocol_id()));
                state.tablet_proxies.push(id);
            },
            zwp_tablet_seat_v2::Event::ToolAdded { id } => {
                state
                    .tablet_events
                    .push(WireTabletEvent::ToolAdded(id.id().protocol_id()));
                state.tool_proxies.push(id);
            },
            zwp_tablet_seat_v2::Event::PadAdded { id } => {
                state
                    .tablet_events
                    .push(WireTabletEvent::PadAdded(id.id().protocol_id()));
                state.pad_proxies.push(id);
            },
            _ => {},
        }
    }
}

impl
    smithay_client_toolkit::reexports::client::Dispatch<
        smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_v2::ZwpTabletV2,
        (),
    > for TabletWireClientData
{
    fn event(
        state: &mut Self,
        proxy: &smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_v2::ZwpTabletV2,
        event: smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_v2::Event,
        _data: &(),
        _conn: &smithay_client_toolkit::reexports::client::Connection,
        _qh: &smithay_client_toolkit::reexports::client::QueueHandle<Self>,
    ) {
        use smithay_client_toolkit::reexports::client::Proxy;
        use smithay_client_toolkit::reexports::client::WEnum;
        use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_v2;
        match event {
            zwp_tablet_v2::Event::Name { name } => {
                state.tablet_events.push(WireTabletEvent::TabletName(name));
            },
            zwp_tablet_v2::Event::Id { vid, pid } => {
                state
                    .tablet_events
                    .push(WireTabletEvent::TabletId(vid, pid));
            },
            zwp_tablet_v2::Event::Path { path } => {
                state.tablet_events.push(WireTabletEvent::TabletPath(path));
            },
            zwp_tablet_v2::Event::Bustype { bustype } => {
                let raw = match bustype {
                    WEnum::Value(v) => v as u32,
                    WEnum::Unknown(u) => u,
                };
                state
                    .tablet_events
                    .push(WireTabletEvent::TabletBustype(raw));
            },
            zwp_tablet_v2::Event::Done => state.tablet_events.push(WireTabletEvent::TabletDone),
            zwp_tablet_v2::Event::Removed => {
                state
                    .tablet_events
                    .push(WireTabletEvent::TabletRemoved(proxy.id().protocol_id()));
            },
            _ => {},
        }
    }
}

impl
    smithay_client_toolkit::reexports::client::Dispatch<
        smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_tool_v2::ZwpTabletToolV2,
        (),
    > for TabletWireClientData
{
    fn event(
        state: &mut Self,
        proxy: &smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_tool_v2::ZwpTabletToolV2,
        event: smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_tool_v2::Event,
        _data: &(),
        _conn: &smithay_client_toolkit::reexports::client::Connection,
        _qh: &smithay_client_toolkit::reexports::client::QueueHandle<Self>,
    ) {
        use smithay_client_toolkit::reexports::client::Proxy;
        use smithay_client_toolkit::reexports::client::WEnum;
        use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_tool_v2;
        match event {
            zwp_tablet_tool_v2::Event::Type { tool_type } => {
                let raw = match tool_type {
                    WEnum::Value(v) => v as u32,
                    WEnum::Unknown(u) => u,
                };
                state.tablet_events.push(WireTabletEvent::ToolType(raw));
            },
            zwp_tablet_tool_v2::Event::HardwareSerial {
                hardware_serial_hi,
                hardware_serial_lo,
            } => {
                state
                    .tablet_events
                    .push(WireTabletEvent::ToolHardwareSerial(
                        hardware_serial_hi,
                        hardware_serial_lo,
                    ));
            },
            zwp_tablet_tool_v2::Event::HardwareIdWacom {
                hardware_id_hi,
                hardware_id_lo,
            } => {
                state
                    .tablet_events
                    .push(WireTabletEvent::ToolHardwareIdWacom(
                        hardware_id_hi,
                        hardware_id_lo,
                    ));
            },
            zwp_tablet_tool_v2::Event::Capability { capability } => {
                let raw = match capability {
                    WEnum::Value(v) => v as u32,
                    WEnum::Unknown(u) => u,
                };
                state
                    .tablet_events
                    .push(WireTabletEvent::ToolCapability(raw));
            },
            zwp_tablet_tool_v2::Event::Done => state.tablet_events.push(WireTabletEvent::ToolDone),
            zwp_tablet_tool_v2::Event::Removed => {
                state
                    .tablet_events
                    .push(WireTabletEvent::ToolRemoved(proxy.id().protocol_id()));
            },
            zwp_tablet_tool_v2::Event::ProximityIn {
                serial,
                tablet,
                surface,
            } => {
                state.tablet_events.push(WireTabletEvent::ToolProximityIn {
                    serial,
                    tablet_proto_id: tablet.id().protocol_id(),
                    surface_proto_id: surface.id().protocol_id(),
                });
            },
            zwp_tablet_tool_v2::Event::ProximityOut => {
                state.tablet_events.push(WireTabletEvent::ToolProximityOut);
            },
            zwp_tablet_tool_v2::Event::Down { serial } => {
                state.tablet_events.push(WireTabletEvent::ToolDown(serial));
            },
            zwp_tablet_tool_v2::Event::Up => state.tablet_events.push(WireTabletEvent::ToolUp),
            zwp_tablet_tool_v2::Event::Motion { x, y } => {
                state.tablet_events.push(WireTabletEvent::ToolMotion(x, y));
            },
            zwp_tablet_tool_v2::Event::Pressure { pressure } => {
                state
                    .tablet_events
                    .push(WireTabletEvent::ToolPressure(pressure));
            },
            zwp_tablet_tool_v2::Event::Distance { distance } => {
                state
                    .tablet_events
                    .push(WireTabletEvent::ToolDistance(distance));
            },
            zwp_tablet_tool_v2::Event::Tilt { tilt_x, tilt_y } => {
                state
                    .tablet_events
                    .push(WireTabletEvent::ToolTilt(tilt_x, tilt_y));
            },
            zwp_tablet_tool_v2::Event::Rotation { degrees } => {
                state
                    .tablet_events
                    .push(WireTabletEvent::ToolRotation(degrees));
            },
            zwp_tablet_tool_v2::Event::Slider { position } => {
                state
                    .tablet_events
                    .push(WireTabletEvent::ToolSlider(position));
            },
            zwp_tablet_tool_v2::Event::Wheel { degrees, clicks } => {
                state
                    .tablet_events
                    .push(WireTabletEvent::ToolWheel(degrees, clicks));
            },
            zwp_tablet_tool_v2::Event::Button {
                serial,
                button,
                state: btn_state,
            } => {
                let pressed = matches!(
                    btn_state,
                    WEnum::Value(zwp_tablet_tool_v2::ButtonState::Pressed)
                );
                state.tablet_events.push(WireTabletEvent::ToolButton {
                    serial,
                    button,
                    pressed,
                });
            },
            zwp_tablet_tool_v2::Event::Frame { time } => {
                state.tablet_events.push(WireTabletEvent::ToolFrame(time));
            },
            _ => {},
        }
    }
}

impl
    smithay_client_toolkit::reexports::client::Dispatch<
        smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_pad_v2::ZwpTabletPadV2,
        (),
    > for TabletWireClientData
{
    smithay_client_toolkit::reexports::client::event_created_child!(
        TabletWireClientData,
        smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_pad_v2::ZwpTabletPadV2,
        [
            smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_pad_v2::EVT_GROUP_OPCODE => (
                smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_pad_group_v2::ZwpTabletPadGroupV2,
                ()
            ),
        ]
    );

    fn event(
        state: &mut Self,
        proxy: &smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_pad_v2::ZwpTabletPadV2,
        event: smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_pad_v2::Event,
        _data: &(),
        _conn: &smithay_client_toolkit::reexports::client::Connection,
        _qh: &smithay_client_toolkit::reexports::client::QueueHandle<Self>,
    ) {
        use smithay_client_toolkit::reexports::client::Proxy;
        use smithay_client_toolkit::reexports::client::WEnum;
        use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_pad_v2;
        match event {
            zwp_tablet_pad_v2::Event::Group { pad_group } => {
                state
                    .tablet_events
                    .push(WireTabletEvent::PadGroupAdded(pad_group.id().protocol_id()));
                state.pad_group_proxies.push(pad_group);
            },
            zwp_tablet_pad_v2::Event::Path { path } => {
                state.tablet_events.push(WireTabletEvent::PadPath(path));
            },
            zwp_tablet_pad_v2::Event::Buttons { buttons } => {
                state
                    .tablet_events
                    .push(WireTabletEvent::PadButtons(buttons));
            },
            zwp_tablet_pad_v2::Event::Done => state.tablet_events.push(WireTabletEvent::PadDone),
            zwp_tablet_pad_v2::Event::Removed => {
                state
                    .tablet_events
                    .push(WireTabletEvent::PadRemoved(proxy.id().protocol_id()));
            },
            zwp_tablet_pad_v2::Event::Enter {
                serial,
                tablet,
                surface,
            } => {
                state.tablet_events.push(WireTabletEvent::PadEnter {
                    serial,
                    tablet_proto_id: tablet.id().protocol_id(),
                    surface_proto_id: surface.id().protocol_id(),
                });
            },
            zwp_tablet_pad_v2::Event::Leave { serial, surface } => {
                state.tablet_events.push(WireTabletEvent::PadLeave {
                    serial,
                    surface_proto_id: surface.id().protocol_id(),
                });
            },
            zwp_tablet_pad_v2::Event::Button {
                time,
                button,
                state: btn_state,
            } => {
                let pressed = matches!(
                    btn_state,
                    WEnum::Value(zwp_tablet_pad_v2::ButtonState::Pressed)
                );
                state.tablet_events.push(WireTabletEvent::PadButton {
                    time,
                    button,
                    pressed,
                });
            },
            _ => {},
        }
    }
}

impl
    smithay_client_toolkit::reexports::client::Dispatch<
        smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_pad_group_v2::ZwpTabletPadGroupV2,
        (),
    > for TabletWireClientData
{
    smithay_client_toolkit::reexports::client::event_created_child!(
        TabletWireClientData,
        smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_pad_group_v2::ZwpTabletPadGroupV2,
        [
            smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_pad_group_v2::EVT_RING_OPCODE => (
                smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_pad_ring_v2::ZwpTabletPadRingV2,
                ()
            ),
            smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_pad_group_v2::EVT_STRIP_OPCODE => (
                smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_pad_strip_v2::ZwpTabletPadStripV2,
                ()
            ),
            smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_pad_group_v2::EVT_DIAL_OPCODE => (
                smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_pad_dial_v2::ZwpTabletPadDialV2,
                ()
            ),
        ]
    );

    fn event(
        state: &mut Self,
        _proxy: &smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_pad_group_v2::ZwpTabletPadGroupV2,
        event: smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_pad_group_v2::Event,
        _data: &(),
        _conn: &smithay_client_toolkit::reexports::client::Connection,
        _qh: &smithay_client_toolkit::reexports::client::QueueHandle<Self>,
    ) {
        use smithay_client_toolkit::reexports::client::Proxy;
        use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_pad_group_v2;
        match event {
            zwp_tablet_pad_group_v2::Event::Buttons { buttons } => {
                let decoded: Vec<u32> = buttons
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .copied()
                    .map(u32::from_ne_bytes)
                    .collect();
                state
                    .tablet_events
                    .push(WireTabletEvent::PadGroupButtons(decoded));
            },
            zwp_tablet_pad_group_v2::Event::Ring { ring } => {
                state
                    .tablet_events
                    .push(WireTabletEvent::PadRingAdded(ring.id().protocol_id()));
                state.pad_ring_proxies.push(ring);
            },
            zwp_tablet_pad_group_v2::Event::Strip { strip } => {
                state
                    .tablet_events
                    .push(WireTabletEvent::PadStripAdded(strip.id().protocol_id()));
                state.pad_strip_proxies.push(strip);
            },
            zwp_tablet_pad_group_v2::Event::Dial { dial } => {
                state
                    .tablet_events
                    .push(WireTabletEvent::PadDialAdded(dial.id().protocol_id()));
                state.pad_dial_proxies.push(dial);
            },
            zwp_tablet_pad_group_v2::Event::Modes { modes } => {
                state
                    .tablet_events
                    .push(WireTabletEvent::PadGroupModes(modes));
            },
            zwp_tablet_pad_group_v2::Event::Done => {
                state.tablet_events.push(WireTabletEvent::PadGroupDone);
            },
            zwp_tablet_pad_group_v2::Event::ModeSwitch { time, serial, mode } => {
                state
                    .tablet_events
                    .push(WireTabletEvent::PadGroupModeSwitch { time, serial, mode });
            },
            _ => {},
        }
    }
}

impl
    smithay_client_toolkit::reexports::client::Dispatch<
        smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_pad_ring_v2::ZwpTabletPadRingV2,
        (),
    > for TabletWireClientData
{
    fn event(
        state: &mut Self,
        _proxy: &smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_pad_ring_v2::ZwpTabletPadRingV2,
        event: smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_pad_ring_v2::Event,
        _data: &(),
        _conn: &smithay_client_toolkit::reexports::client::Connection,
        _qh: &smithay_client_toolkit::reexports::client::QueueHandle<Self>,
    ) {
        use smithay_client_toolkit::reexports::client::WEnum;
        use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_pad_ring_v2;
        match event {
            zwp_tablet_pad_ring_v2::Event::Source { source } => {
                let raw = match source {
                    WEnum::Value(v) => v as u32,
                    WEnum::Unknown(u) => u,
                };
                state
                    .tablet_events
                    .push(WireTabletEvent::PadRingSource(raw));
            },
            zwp_tablet_pad_ring_v2::Event::Angle { degrees } => {
                state
                    .tablet_events
                    .push(WireTabletEvent::PadRingAngle(degrees));
            },
            zwp_tablet_pad_ring_v2::Event::Stop => {
                state.tablet_events.push(WireTabletEvent::PadRingStop);
            },
            zwp_tablet_pad_ring_v2::Event::Frame { time } => {
                state
                    .tablet_events
                    .push(WireTabletEvent::PadRingFrame(time));
            },
            _ => {},
        }
    }
}

impl
    smithay_client_toolkit::reexports::client::Dispatch<
        smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_pad_strip_v2::ZwpTabletPadStripV2,
        (),
    > for TabletWireClientData
{
    fn event(
        state: &mut Self,
        _proxy: &smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_pad_strip_v2::ZwpTabletPadStripV2,
        event: smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_pad_strip_v2::Event,
        _data: &(),
        _conn: &smithay_client_toolkit::reexports::client::Connection,
        _qh: &smithay_client_toolkit::reexports::client::QueueHandle<Self>,
    ) {
        use smithay_client_toolkit::reexports::client::WEnum;
        use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_pad_strip_v2;
        match event {
            zwp_tablet_pad_strip_v2::Event::Source { source } => {
                let raw = match source {
                    WEnum::Value(v) => v as u32,
                    WEnum::Unknown(u) => u,
                };
                state
                    .tablet_events
                    .push(WireTabletEvent::PadStripSource(raw));
            },
            zwp_tablet_pad_strip_v2::Event::Position { position } => {
                state
                    .tablet_events
                    .push(WireTabletEvent::PadStripPosition(position));
            },
            zwp_tablet_pad_strip_v2::Event::Stop => {
                state.tablet_events.push(WireTabletEvent::PadStripStop);
            },
            zwp_tablet_pad_strip_v2::Event::Frame { time } => {
                state
                    .tablet_events
                    .push(WireTabletEvent::PadStripFrame(time));
            },
            _ => {},
        }
    }
}

impl
    smithay_client_toolkit::reexports::client::Dispatch<
        smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_pad_dial_v2::ZwpTabletPadDialV2,
        (),
    > for TabletWireClientData
{
    fn event(
        state: &mut Self,
        _proxy: &smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_pad_dial_v2::ZwpTabletPadDialV2,
        event: smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_pad_dial_v2::Event,
        _data: &(),
        _conn: &smithay_client_toolkit::reexports::client::Connection,
        _qh: &smithay_client_toolkit::reexports::client::QueueHandle<Self>,
    ) {
        use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_pad_dial_v2;
        match event {
            zwp_tablet_pad_dial_v2::Event::Delta { value120 } => {
                state
                    .tablet_events
                    .push(WireTabletEvent::PadDialDelta(value120));
            },
            zwp_tablet_pad_dial_v2::Event::Frame { time } => {
                state
                    .tablet_events
                    .push(WireTabletEvent::PadDialFrame(time));
            },
            _ => {},
        }
    }
}

struct ExtraTabletWireClient {
    conn: smithay_client_toolkit::reexports::client::Connection,
    queue: smithay_client_toolkit::reexports::client::EventQueue<TabletWireClientData>,
    qh: smithay_client_toolkit::reexports::client::QueueHandle<TabletWireClientData>,
    client_data: TabletWireClientData,
}

struct TabletWireHarness {
    display: smithay::reexports::wayland_server::Display<WprsServerState>,
    _event_loop: smithay::reexports::calloop::EventLoop<'static, WprsServerState>,
    state: WprsServerState,
    rx: crate::serialization::PriorityReceiver<SendType<Request>>,
    conn_id: u64,
    conn: Option<smithay_client_toolkit::reexports::client::Connection>,
    queue: Option<smithay_client_toolkit::reexports::client::EventQueue<TabletWireClientData>>,
    qh: smithay_client_toolkit::reexports::client::QueueHandle<TabletWireClientData>,
    client_data: TabletWireClientData,
}

impl Drop for TabletWireHarness {
    fn drop(&mut self) {
        // Close the client socket and dispatch EOF before `display` drops so
        // Smithay clears `PrivateSurfaceData`'s self-referential `children`
        // entries instead of leaking `WlSurface`s under LeakSanitizer.
        drop(std::mem::take(&mut self.client_data));
        self.queue.take();
        self.conn.take();
        let _ = self.display.dispatch_clients(&mut self.state);
    }
}

impl TabletWireHarness {
    fn new(connected: bool) -> Self {
        use std::os::unix::net::UnixStream;
        use std::sync::Arc;
        use std::time::Duration;

        use smithay::reexports::calloop::EventLoop;
        use smithay::reexports::wayland_server::Display;
        use smithay_client_toolkit::reexports::client::Connection;

        use crate::serialization::RecvType;
        use crate::serialization::Serializer;
        use crate::server::smithay_handlers::ClientState;

        let display: Display<WprsServerState> = Display::new().unwrap();
        let event_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
        let serializer = Serializer::new_test_server();
        let mut state = WprsServerState::new(
            display.handle(),
            event_loop.handle(),
            serializer,
            false,
            Duration::from_millis(16),
            false,
            None,
        )
        .unwrap();
        let (conn_id, rx) = if connected {
            let (conn_id, rx) = state.serializer.connect_test_client();
            state.handle_event(
                conn_id,
                RecvType::Connected(crate::serialization::ClientAttachInfo::default()),
            );
            state.handle_event(
                conn_id,
                crate::serialization::RecvType::Object(crate::serialization::Event::Output(
                    crate::serialization::wayland::OutputEvent::SyncComplete,
                )),
            );
            (conn_id, rx)
        } else {
            (0, crate::serialization::PriorityReceiver::empty())
        };

        let (server_sock, client_sock) = UnixStream::pair().unwrap();
        display
            .handle()
            .insert_client(
                server_sock,
                Arc::new(ClientState::new(state.serializer.writer())),
            )
            .unwrap();

        let conn = Connection::from_socket(client_sock).unwrap();
        let queue = conn.new_event_queue();
        let qh = queue.handle();
        let reg = conn.display().get_registry(&qh, ());

        let mut harness = Self {
            display,
            _event_loop: event_loop,
            state,
            rx,
            conn_id,
            conn: Some(conn),
            queue: Some(queue),
            qh,
            client_data: TabletWireClientData {
                registry: Some(reg),
                ..TabletWireClientData::default()
            },
        };
        harness.roundtrip();
        harness.roundtrip();
        harness.drain_requests();
        harness
    }

    fn add_extra_client(&mut self) -> ExtraTabletWireClient {
        use std::os::unix::net::UnixStream;
        use std::sync::Arc;

        use smithay_client_toolkit::reexports::client::Connection;

        use crate::server::smithay_handlers::ClientState;

        let (server_sock, client_sock) = UnixStream::pair().unwrap();
        self.display
            .handle()
            .insert_client(
                server_sock,
                Arc::new(ClientState::new(self.state.serializer.writer())),
            )
            .unwrap();
        let conn = Connection::from_socket(client_sock).unwrap();
        let queue = conn.new_event_queue();
        let qh = queue.handle();
        let reg = conn.display().get_registry(&qh, ());
        let mut extra = ExtraTabletWireClient {
            conn,
            queue,
            qh,
            client_data: TabletWireClientData {
                registry: Some(reg),
                ..TabletWireClientData::default()
            },
        };
        self.roundtrip_extra(&mut extra);
        self.roundtrip_extra(&mut extra);
        extra
    }

    fn roundtrip(&mut self) {
        let err = self.try_roundtrip();
        assert!(err.is_none(), "unexpected protocol error: {err:?}");
    }

    fn try_roundtrip(
        &mut self,
    ) -> Option<smithay_client_toolkit::reexports::client::backend::protocol::ProtocolError> {
        use std::sync::Arc;
        use std::sync::atomic::AtomicBool;
        use std::sync::atomic::Ordering;

        let conn = self.conn.as_ref().expect("connection active");
        let queue = self.queue.as_mut().expect("event queue active");
        let done = Arc::new(AtomicBool::new(false));
        let _cb = conn.display().sync(&self.qh, Arc::clone(&done));
        for _ in 0..64 {
            let _ = conn.flush();
            self.display.dispatch_clients(&mut self.state).unwrap();
            self.display.flush_clients().unwrap();
            if let Some(guard) = queue.prepare_read() {
                let _ = guard.read();
            }
            let _ = queue.dispatch_pending(&mut self.client_data);
            if let Some(err) = conn.protocol_error() {
                return Some(err);
            }
            if done.load(Ordering::Acquire) {
                return None;
            }
        }
        panic!("roundtrip did not finish");
    }

    fn roundtrip_extra(&mut self, extra: &mut ExtraTabletWireClient) {
        use std::sync::Arc;
        use std::sync::atomic::AtomicBool;
        use std::sync::atomic::Ordering;

        let done = Arc::new(AtomicBool::new(false));
        let _cb = extra.conn.display().sync(&extra.qh, Arc::clone(&done));
        for _ in 0..64 {
            let _ = extra.conn.flush();
            self.display.dispatch_clients(&mut self.state).unwrap();
            self.display.flush_clients().unwrap();
            if let Some(guard) = extra.queue.prepare_read() {
                let _ = guard.read();
            }
            let _ = extra.queue.dispatch_pending(&mut extra.client_data);
            if let Some(err) = extra.conn.protocol_error() {
                panic!("unexpected extra client protocol error: {err:?}");
            }
            if done.load(Ordering::Acquire) {
                return;
            }
        }
        panic!("extra roundtrip did not finish");
    }

    fn disconnect_wprsc(&mut self) {
        let conn_id = self.conn_id;
        self.state.serializer.disconnect_test_client(conn_id);
        self.state
            .handle_event(conn_id, crate::serialization::RecvType::Disconnected);
    }

    fn connect_wprsc(&mut self) {
        let (conn_id, rx) = self.state.serializer.connect_test_client();
        self.conn_id = conn_id;
        self.rx = rx;
        self.state.handle_event(
            conn_id,
            crate::serialization::RecvType::Connected(
                crate::serialization::ClientAttachInfo::default(),
            ),
        );
        self.state.handle_event(
            conn_id,
            crate::serialization::RecvType::Object(crate::serialization::Event::Output(
                crate::serialization::wayland::OutputEvent::SyncComplete,
            )),
        );
    }

    fn drain_requests(&self) -> Vec<Request> {
        let mut out = Vec::new();
        while let Ok(msg) = self.rx.try_recv() {
            if let SendType::Object(req) = msg {
                out.push(req);
            }
        }
        out
    }
}

fn last_committed_tablet_surface_id(reqs: &[Request]) -> WlSurfaceId {
    use crate::serialization::wayland::SurfaceRequest;
    use crate::serialization::wayland::SurfaceRequestPayload;

    reqs.iter()
        .rev()
        .find_map(|req| match req {
            Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(_),
            }) => Some(surface.surface),
            _ => None,
        })
        .expect("Expected SurfaceRequestPayload::Commit.")
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_zwp_tablet_v2_late_bind_v1_v2_stylus_pad_serial_map_and_isolation_wire() {
    use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_manager_v2::ZwpTabletManagerV2;

    use crate::serialization::Event;
    use crate::serialization::RecvType;
    use crate::serialization::xdg_shell::Move;
    use crate::serialization::xdg_shell::ToplevelRequest;
    use crate::serialization::xdg_shell::ToplevelRequestPayload;

    let mut h = TabletWireHarness::new(true);
    assert_eq!(h.client_data.tablet_manager_global.map(|(_, v)| v), Some(2));

    // Add tablet, tool, and pad BEFORE any remote client calls get_tablet_seat.
    let tablet_id = TabletId(1);
    let tool_id = TabletToolId(2);
    let pad_id = TabletPadId(3);
    h.state.handle_event(
        h.conn_id,
        RecvType::Object(Event::Tablet(TabletEvent::TabletAdded {
            id: tablet_id,
            descriptor: TabletDescriptor {
                name: Some("Wacom Intuos Pro".to_string()),
                vid_pid: Some((0x056a, 0x0357)),
                paths: vec![
                    "/dev/input/event10".to_string(),
                    "/dev/input/event11".to_string(),
                ],
                bustype: Some(TabletBusType::Usb),
            },
        })),
    );
    h.state.handle_event(
        h.conn_id,
        RecvType::Object(Event::Tablet(TabletEvent::ToolAdded {
            id: tool_id,
            descriptor: TabletToolDescriptor {
                tool_type: Some(TabletToolType::Finger),
                hardware_serial: Some(0x1122_3344_5566_7788),
                hardware_id_wacom: Some(0x802),
                capabilities: vec![
                    TabletToolCapability::Tilt,
                    TabletToolCapability::Pressure,
                    TabletToolCapability::Distance,
                    TabletToolCapability::Rotation,
                    TabletToolCapability::Slider,
                    TabletToolCapability::Wheel,
                ],
            },
        })),
    );
    h.state.handle_event(
        h.conn_id,
        RecvType::Object(Event::Tablet(TabletEvent::PadAdded {
            id: pad_id,
            descriptor: TabletPadDescriptor {
                paths: vec!["/dev/input/event12".to_string()],
                buttons: Some(4),
                groups: vec![TabletPadGroupDescriptor {
                    buttons: vec![0, 1],
                    rings: 1,
                    strips: 1,
                    dials: 1,
                    modes: Some(3),
                }],
            },
        })),
    );
    assert_eq!(h.state.tablet_manager_state.tablet_count(), 1);
    assert_eq!(h.state.tablet_manager_state.tool_count(), 1);
    assert_eq!(h.state.tablet_manager_state.pad_count(), 1);

    // Client 1 binds at v2 and calls get_tablet_seat -> receives full replay
    // including v2 bustype and dial.
    let c1_mgr = h.client_data.tablet_manager.clone().unwrap();
    let c1_seat = h.client_data.seat.clone().unwrap();
    let c1_tablet_seat = c1_mgr.get_tablet_seat(&c1_seat, &h.qh, ());
    h.roundtrip();
    assert_eq!(h.state.tablet_manager_state.seat_count(), 1);
    assert_eq!(h.client_data.tablet_proxies.len(), 1);
    assert_eq!(h.client_data.tool_proxies.len(), 1);
    assert_eq!(h.client_data.pad_proxies.len(), 1);
    assert_eq!(h.client_data.pad_group_proxies.len(), 1);
    assert_eq!(h.client_data.pad_ring_proxies.len(), 1);
    assert_eq!(h.client_data.pad_strip_proxies.len(), 1);
    assert_eq!(h.client_data.pad_dial_proxies.len(), 1);
    assert!(
        h.client_data
            .tablet_events
            .contains(&WireTabletEvent::TabletName("Wacom Intuos Pro".to_string()))
    );
    assert!(
        h.client_data
            .tablet_events
            .contains(&WireTabletEvent::TabletId(0x056a, 0x0357))
    );
    assert!(
        h.client_data
            .tablet_events
            .contains(&WireTabletEvent::TabletPath(
                "/dev/input/event11".to_string()
            ))
    );
    assert!(
        h.client_data
            .tablet_events
            .contains(&WireTabletEvent::TabletBustype(3))
    );
    assert!(
        h.client_data
            .tablet_events
            .contains(&WireTabletEvent::ToolType(0x145))
    );
    assert!(
        h.client_data
            .tablet_events
            .contains(&WireTabletEvent::ToolHardwareSerial(
                0x1122_3344,
                0x5566_7788
            ))
    );
    assert!(
        h.client_data
            .tablet_events
            .contains(&WireTabletEvent::PadGroupModes(3))
    );
    assert!(
        h.client_data
            .tablet_events
            .contains(&WireTabletEvent::PadDone)
    );
    h.client_data.tablet_events.clear();

    // Destroying zwp_tablet_seat_v2 leaves existing child resources active.
    c1_tablet_seat.destroy();
    h.roundtrip();
    assert_eq!(h.state.tablet_manager_state.seat_count(), 0);

    // Client 2 binds zwp_tablet_manager_v2 at v1: must NOT receive bustype or dial!
    let mut c2 = h.add_extra_client();
    let (mgr_name, _) = c2.client_data.tablet_manager_global.unwrap();
    let c2_mgr_v1 = c2
        .client_data
        .registry
        .as_ref()
        .unwrap()
        .bind::<ZwpTabletManagerV2, _, _>(mgr_name, 1, &c2.qh, ());
    let c2_seat = c2.client_data.seat.clone().unwrap();
    let _c2_tablet_seat = c2_mgr_v1.get_tablet_seat(&c2_seat, &c2.qh, ());
    h.roundtrip_extra(&mut c2);
    assert_eq!(c2.client_data.tablet_proxies.len(), 1);
    assert_eq!(c2.client_data.tool_proxies.len(), 1);
    assert_eq!(c2.client_data.pad_proxies.len(), 1);
    assert!(c2.client_data.pad_dial_proxies.is_empty());
    assert!(
        !c2.client_data
            .tablet_events
            .iter()
            .any(|e| matches!(e, WireTabletEvent::TabletBustype(_)))
    );
    c2.client_data.tablet_events.clear();

    // Create a committed toplevel on Client 1.
    let c1_comp = h.client_data.compositor.clone().unwrap();
    let c1_xdg = h.client_data.xdg_wm_base.clone().unwrap();
    let surf_a = c1_comp.create_surface(&h.qh, ());
    let xdg_a = c1_xdg.get_xdg_surface(&surf_a, &h.qh, ());
    let tl_a = xdg_a.get_toplevel(&h.qh, ());
    surf_a.commit();
    h.roundtrip();
    let sid_a = last_committed_tablet_surface_id(&h.drain_requests());

    // Deliver full stylus frame to Client 1's surface A.
    for ev in [
        TabletEvent::ToolProximityIn {
            tool: tool_id,
            tablet: tablet_id,
            surface_id: sid_a,
            serial: 500,
        },
        TabletEvent::ToolMotion {
            tool: tool_id,
            position: Point { x: 120.5, y: 80.25 },
        },
        TabletEvent::ToolDown {
            tool: tool_id,
            serial: 501,
        },
        TabletEvent::ToolPressure {
            tool: tool_id,
            pressure: 40000,
        },
        TabletEvent::ToolDistance {
            tool: tool_id,
            distance: 512,
        },
        TabletEvent::ToolTilt {
            tool: tool_id,
            tilt_x: -12.5,
            tilt_y: 18.0,
        },
        TabletEvent::ToolRotation {
            tool: tool_id,
            degrees: 33.5,
        },
        TabletEvent::ToolSlider {
            tool: tool_id,
            position: -1024,
        },
        TabletEvent::ToolWheel {
            tool: tool_id,
            degrees: 15.0,
            clicks: 1,
        },
        TabletEvent::ToolButton {
            tool: tool_id,
            serial: Some(502),
            button: 0x14b,
            state: TabletButtonState::Pressed,
        },
        TabletEvent::ToolFrame {
            tool: tool_id,
            time: 7000,
        },
    ] {
        h.state
            .handle_event(h.conn_id, RecvType::Object(Event::Tablet(ev)));
    }
    h.roundtrip();
    h.roundtrip_extra(&mut c2);

    // Client 2 must remain completely isolated.
    assert!(c2.client_data.tablet_events.is_empty());

    let prox_serial = h
        .client_data
        .tablet_events
        .iter()
        .find_map(|e| match *e {
            WireTabletEvent::ToolProximityIn { serial, .. } => Some(serial),
            _ => None,
        })
        .expect("Client 1 must receive ToolProximityIn");
    let down_serial = h
        .client_data
        .tablet_events
        .iter()
        .find_map(|e| match *e {
            WireTabletEvent::ToolDown(s) => Some(s),
            _ => None,
        })
        .expect("Client 1 must receive ToolDown");
    assert!(
        h.client_data
            .tablet_events
            .contains(&WireTabletEvent::ToolPressure(40000))
    );
    assert!(
        h.client_data
            .tablet_events
            .contains(&WireTabletEvent::ToolDistance(512))
    );
    assert!(
        h.client_data
            .tablet_events
            .contains(&WireTabletEvent::ToolSlider(-1024))
    );
    assert!(
        h.client_data
            .tablet_events
            .contains(&WireTabletEvent::ToolFrame(7000))
    );

    // Client 1 calls set_cursor twice with the SAME proximity_in serial: first
    // custom cursor surface, then hidden (None). Both must map to host serial 500!
    let cursor_surf = c1_comp.create_surface(&h.qh, ());
    let c1_tool = h.client_data.tool_proxies[0].clone();
    c1_tool.set_cursor(prox_serial, Some(&cursor_surf), 6, 9);
    c1_tool.set_cursor(prox_serial, None, 0, 0);
    h.roundtrip();
    let reqs = h.drain_requests();
    let set_cursors: Vec<&TabletRequest> = reqs
        .iter()
        .filter_map(|r| match r {
            Request::Tablet(tr @ TabletRequest::SetCursor { .. }) => Some(tr),
            _ => None,
        })
        .collect();
    assert_eq!(set_cursors.len(), 2);
    assert!(matches!(
        set_cursors[0],
        TabletRequest::SetCursor {
            tool,
            serial: 500,
            cursor: Some(TabletCursorSurface {
                hotspot: Point { x: 6, y: 9 },
                ..
            }),
        } if *tool == tool_id
    ));
    assert_eq!(
        set_cursors[1],
        &TabletRequest::SetCursor {
            tool: tool_id,
            serial: 500,
            cursor: None,
        }
    );

    // Stylus down serial resolves xdg_toplevel.move via SerialMap to host serial 501!
    tl_a._move(&c1_seat, down_serial);
    h.roundtrip();
    let reqs = h.drain_requests();
    assert!(reqs.iter().any(|r| matches!(
        r,
        Request::Toplevel(ToplevelRequest {
            payload: ToplevelRequestPayload::Move(Move { serial: 501 }),
            ..
        })
    )));

    // Pad enter + mode_switch + button + ring + strip + dial + set_feedback!
    for ev in [
        TabletEvent::PadEnter {
            pad: pad_id,
            tablet: tablet_id,
            surface_id: sid_a,
            serial: 600,
        },
        TabletEvent::PadGroupModeSwitch {
            pad: pad_id,
            group: 0,
            time: 7001,
            serial: 601,
            mode: 2,
        },
        TabletEvent::PadButton {
            pad: pad_id,
            time: 7002,
            button: 0,
            state: TabletButtonState::Pressed,
        },
        TabletEvent::PadRingSource {
            pad: pad_id,
            group: 0,
            ring: 0,
            source: TabletPadSource::Finger,
        },
        TabletEvent::PadRingAngle {
            pad: pad_id,
            group: 0,
            ring: 0,
            degrees: 135.0,
        },
        TabletEvent::PadRingFrame {
            pad: pad_id,
            group: 0,
            ring: 0,
            time: 7003,
        },
        TabletEvent::PadStripSource {
            pad: pad_id,
            group: 0,
            strip: 0,
            source: TabletPadSource::Finger,
        },
        TabletEvent::PadStripPosition {
            pad: pad_id,
            group: 0,
            strip: 0,
            position: 32000,
        },
        TabletEvent::PadStripFrame {
            pad: pad_id,
            group: 0,
            strip: 0,
            time: 7004,
        },
        TabletEvent::PadDialDelta {
            pad: pad_id,
            group: 0,
            dial: 0,
            value120: -120,
        },
        TabletEvent::PadDialFrame {
            pad: pad_id,
            group: 0,
            dial: 0,
            time: 7005,
        },
    ] {
        h.state
            .handle_event(h.conn_id, RecvType::Object(Event::Tablet(ev)));
    }
    h.roundtrip();
    h.roundtrip_extra(&mut c2);
    assert!(c2.client_data.tablet_events.is_empty());

    let mode_serial = h
        .client_data
        .tablet_events
        .iter()
        .find_map(|e| match *e {
            WireTabletEvent::PadGroupModeSwitch {
                serial, mode: 2, ..
            } => Some(serial),
            _ => None,
        })
        .expect("Client 1 must receive PadGroupModeSwitch");
    assert!(
        h.client_data
            .tablet_events
            .contains(&WireTabletEvent::PadRingAngle(135.0))
    );
    assert!(
        h.client_data
            .tablet_events
            .contains(&WireTabletEvent::PadStripPosition(32000))
    );
    assert!(
        h.client_data
            .tablet_events
            .contains(&WireTabletEvent::PadDialDelta(-120))
    );

    // Client 1 calls set_feedback on button, ring, strip, and dial reusing the
    // SAME mode_switch serial (and Client 2 unfocused attempt is ignored).
    let c1_pad = h.client_data.pad_proxies[0].clone();
    let c1_ring = h.client_data.pad_ring_proxies[0].clone();
    let c1_strip = h.client_data.pad_strip_proxies[0].clone();
    let c1_dial = h.client_data.pad_dial_proxies[0].clone();
    c1_pad.set_feedback(0, "Undo".to_string(), mode_serial);
    c1_pad.set_feedback(3, "Reserved".to_string(), mode_serial);
    c1_ring.set_feedback("Zoom".to_string(), mode_serial);
    c1_strip.set_feedback("Opacity".to_string(), mode_serial);
    c1_dial.set_feedback("Rotate".to_string(), mode_serial);
    c2.client_data.pad_proxies[0].set_feedback(0, "Spoof".to_string(), mode_serial);
    h.roundtrip();
    h.roundtrip_extra(&mut c2);

    let reqs = h.drain_requests();
    let feedbacks: Vec<(&TabletFeedbackTarget, &str, u32)> = reqs
        .iter()
        .filter_map(|r| match r {
            Request::Tablet(TabletRequest::SetFeedback {
                pad,
                target,
                description,
                serial,
            }) if *pad == pad_id => Some((target, description.as_str(), *serial)),
            _ => None,
        })
        .collect();
    assert_eq!(
        feedbacks,
        vec![
            (&TabletFeedbackTarget::Button { button: 0 }, "Undo", 601),
            (
                &TabletFeedbackTarget::Ring { group: 0, ring: 0 },
                "Zoom",
                601,
            ),
            (
                &TabletFeedbackTarget::Strip { group: 0, strip: 0 },
                "Opacity",
                601,
            ),
            (
                &TabletFeedbackTarget::Dial { group: 0, dial: 0 },
                "Rotate",
                601,
            ),
        ]
    );

    // Abrupt Client 2 disconnect cleans up its seat cleanly without affecting Client 1.
    drop(c2);
    h.roundtrip();
    assert_eq!(h.state.tablet_manager_state.seat_count(), 0);

    // Foreign wl_seat on get_tablet_seat initializes inert without panicking
    // or registering a seat or emitting devices.
    let _foreign_seat_handle = h.state.seat_state.new_wl_seat(&h.state.dh, "foreign");
    h.roundtrip();
    let foreign_seat = h
        .client_data
        .extra_seats
        .last()
        .cloned()
        .expect("Client must bind foreign wl_seat global.");
    h.client_data.tablet_events.clear();
    let inert_tseat = c1_mgr.get_tablet_seat(&foreign_seat, &h.qh, ());
    h.roundtrip();
    assert_eq!(h.state.tablet_manager_state.seat_count(), 0);
    assert!(h.client_data.tablet_events.is_empty());
    inert_tseat.destroy();
    h.roundtrip();
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_zwp_tablet_v2_surface_destroy_disconnect_and_role_error_wire() {
    use crate::serialization::Event;
    use crate::serialization::RecvType;

    let mut h = TabletWireHarness::new(true);

    let c1_mgr = h.client_data.tablet_manager.clone().unwrap();
    let c1_seat = h.client_data.seat.clone().unwrap();
    let _c1_tseat = c1_mgr.get_tablet_seat(&c1_seat, &h.qh, ());
    h.roundtrip();

    let tablet_id = TabletId(1);
    let tool_id = TabletToolId(2);
    let pad_id = TabletPadId(3);
    h.state.handle_event(
        h.conn_id,
        RecvType::Object(Event::Tablet(TabletEvent::TabletAdded {
            id: tablet_id,
            descriptor: TabletDescriptor::default(),
        })),
    );
    h.state.handle_event(
        h.conn_id,
        RecvType::Object(Event::Tablet(TabletEvent::ToolAdded {
            id: tool_id,
            descriptor: TabletToolDescriptor {
                tool_type: Some(TabletToolType::Pen),
                ..TabletToolDescriptor::default()
            },
        })),
    );
    h.state.handle_event(
        h.conn_id,
        RecvType::Object(Event::Tablet(TabletEvent::PadAdded {
            id: pad_id,
            descriptor: TabletPadDescriptor {
                groups: vec![TabletPadGroupDescriptor {
                    buttons: vec![0],
                    rings: 1,
                    strips: 1,
                    dials: 0,
                    modes: Some(2),
                }],
                ..TabletPadDescriptor::default()
            },
        })),
    );
    h.roundtrip();

    let c1_comp = h.client_data.compositor.clone().unwrap();
    let c1_xdg = h.client_data.xdg_wm_base.clone().unwrap();
    let surf = c1_comp.create_surface(&h.qh, ());
    let xdg = c1_xdg.get_xdg_surface(&surf, &h.qh, ());
    let tl = xdg.get_toplevel(&h.qh, ());
    surf.commit();
    h.roundtrip();
    let sid = last_committed_tablet_surface_id(&h.drain_requests());
    h.client_data.tablet_events.clear();

    // Active stroke + pad ring/strip interaction on `surf`.
    for ev in [
        TabletEvent::ToolProximityIn {
            tool: tool_id,
            tablet: tablet_id,
            surface_id: sid,
            serial: 700,
        },
        TabletEvent::ToolDown {
            tool: tool_id,
            serial: 701,
        },
        TabletEvent::ToolButton {
            tool: tool_id,
            serial: Some(702),
            button: 0x14c,
            state: TabletButtonState::Pressed,
        },
        TabletEvent::ToolFrame {
            tool: tool_id,
            time: 8000,
        },
        TabletEvent::PadEnter {
            pad: pad_id,
            tablet: tablet_id,
            surface_id: sid,
            serial: 703,
        },
        TabletEvent::PadRingSource {
            pad: pad_id,
            group: 0,
            ring: 0,
            source: TabletPadSource::Finger,
        },
        TabletEvent::PadRingFrame {
            pad: pad_id,
            group: 0,
            ring: 0,
            time: 8001,
        },
    ] {
        h.state
            .handle_event(h.conn_id, RecvType::Object(Event::Tablet(ev)));
    }
    h.roundtrip();
    h.client_data.tablet_events.clear();

    // Destroying the focused surface synthesizes ToolUp + button release +
    // ToolProximityOut + ToolFrame AND PadRingStop + PadRingFrame + PadLeave.
    tl.destroy();
    xdg.destroy();
    surf.destroy();
    h.roundtrip();
    assert!(
        h.client_data
            .tablet_events
            .contains(&WireTabletEvent::ToolUp)
    );
    assert!(
        h.client_data
            .tablet_events
            .contains(&WireTabletEvent::ToolProximityOut)
    );
    assert!(h.client_data.tablet_events.iter().any(|e| matches!(
        e,
        WireTabletEvent::ToolButton {
            button: 0x14c,
            pressed: false,
            ..
        }
    )));
    assert!(
        h.client_data
            .tablet_events
            .contains(&WireTabletEvent::PadRingStop)
    );
    assert!(
        h.client_data
            .tablet_events
            .iter()
            .any(|e| matches!(e, WireTabletEvent::PadLeave { .. }))
    );

    // Create a second surface, focus it, then disconnect wprsc: emits ToolUp,
    // ToolProximityOut, and removed on pad, tool, and tablet, clearing all tables.
    let surf2 = c1_comp.create_surface(&h.qh, ());
    let xdg2 = c1_xdg.get_xdg_surface(&surf2, &h.qh, ());
    let _tl2 = xdg2.get_toplevel(&h.qh, ());
    surf2.commit();
    h.roundtrip();
    let sid2 = last_committed_tablet_surface_id(&h.drain_requests());
    h.client_data.tablet_events.clear();

    h.state.handle_event(
        h.conn_id,
        RecvType::Object(Event::Tablet(TabletEvent::ToolProximityIn {
            tool: tool_id,
            tablet: tablet_id,
            surface_id: sid2,
            serial: 800,
        })),
    );
    h.state.handle_event(
        h.conn_id,
        RecvType::Object(Event::Tablet(TabletEvent::ToolDown {
            tool: tool_id,
            serial: 801,
        })),
    );
    h.state.handle_event(
        h.conn_id,
        RecvType::Object(Event::Tablet(TabletEvent::ToolFrame {
            tool: tool_id,
            time: 8100,
        })),
    );
    h.roundtrip();
    h.client_data.tablet_events.clear();

    h.disconnect_wprsc();
    h.roundtrip();
    assert_eq!(h.state.tablet_manager_state.tablet_count(), 0);
    assert_eq!(h.state.tablet_manager_state.tool_count(), 0);
    assert_eq!(h.state.tablet_manager_state.pad_count(), 0);
    assert!(
        h.client_data
            .tablet_events
            .contains(&WireTabletEvent::ToolUp)
    );
    assert!(
        h.client_data
            .tablet_events
            .contains(&WireTabletEvent::ToolProximityOut)
    );
    assert!(
        h.client_data
            .tablet_events
            .iter()
            .any(|e| matches!(e, WireTabletEvent::PadRemoved(_)))
    );
    assert!(
        h.client_data
            .tablet_events
            .iter()
            .any(|e| matches!(e, WireTabletEvent::ToolRemoved(_)))
    );
    assert!(
        h.client_data
            .tablet_events
            .iter()
            .any(|e| matches!(e, WireTabletEvent::TabletRemoved(_)))
    );

    // Passing a surface that already has xdg_toplevel role to set_cursor raises
    // zwp_tablet_tool_v2::Error::Role.
    h.connect_wprsc();
    h.state.handle_event(
        h.conn_id,
        RecvType::Object(Event::Tablet(TabletEvent::TabletAdded {
            id: TabletId(10),
            descriptor: TabletDescriptor::default(),
        })),
    );
    h.state.handle_event(
        h.conn_id,
        RecvType::Object(Event::Tablet(TabletEvent::ToolAdded {
            id: TabletToolId(20),
            descriptor: TabletToolDescriptor::default(),
        })),
    );
    h.roundtrip();
    h.client_data.tablet_events.clear();
    h.state.handle_event(
        h.conn_id,
        RecvType::Object(Event::Tablet(TabletEvent::ToolProximityIn {
            tool: TabletToolId(20),
            tablet: TabletId(10),
            surface_id: sid2,
            serial: 900,
        })),
    );
    h.state.handle_event(
        h.conn_id,
        RecvType::Object(Event::Tablet(TabletEvent::ToolFrame {
            tool: TabletToolId(20),
            time: 9000,
        })),
    );
    h.roundtrip();
    let prox_serial = h
        .client_data
        .tablet_events
        .iter()
        .find_map(|e| match *e {
            WireTabletEvent::ToolProximityIn { serial, .. } => Some(serial),
            _ => None,
        })
        .unwrap();
    let new_tool = h.client_data.tool_proxies.last().unwrap().clone();
    new_tool.set_cursor(prox_serial, Some(&surf2), 0, 0);
    let err = h
        .try_roundtrip()
        .expect("Expected zwp_tablet_tool_v2::Error::Role protocol error");
    assert_eq!(err.code, 0);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_cursor_shape_v1_tablet_tool_and_invalid_shape_wire() {
    use smithay_client_toolkit::reexports::protocols::wp::cursor_shape::v1::client::wp_cursor_shape_device_v1::Shape;

    use crate::serialization::Event;
    use crate::serialization::RecvType;
    use crate::serialization::wayland::CursorShape;

    let mut h = TabletWireHarness::new(true);
    let qh = h.qh.clone();
    let seat = h.client_data.seat.clone().unwrap();
    let _tablet_seat = h
        .client_data
        .tablet_manager
        .as_ref()
        .unwrap()
        .get_tablet_seat(&seat, &qh, ());
    let surf = h
        .client_data
        .compositor
        .as_ref()
        .unwrap()
        .create_surface(&qh, ());
    let xdg_surf = h
        .client_data
        .xdg_wm_base
        .as_ref()
        .unwrap()
        .get_xdg_surface(&surf, &qh, ());
    let _toplevel = xdg_surf.get_toplevel(&qh, ());
    surf.commit();
    h.roundtrip();
    let sid = last_committed_tablet_surface_id(&h.drain_requests());

    let tablet_id = TabletId(1);
    let tool_id = TabletToolId(2);
    h.state.handle_event(
        h.conn_id,
        RecvType::Object(Event::Tablet(TabletEvent::TabletAdded {
            id: tablet_id,
            descriptor: TabletDescriptor::default(),
        })),
    );
    h.state.handle_event(
        h.conn_id,
        RecvType::Object(Event::Tablet(TabletEvent::ToolAdded {
            id: tool_id,
            descriptor: TabletToolDescriptor::default(),
        })),
    );
    h.roundtrip();
    h.client_data.tablet_events.clear();
    h.state.handle_event(
        h.conn_id,
        RecvType::Object(Event::Tablet(TabletEvent::ToolProximityIn {
            tool: tool_id,
            tablet: tablet_id,
            surface_id: sid,
            serial: 555,
        })),
    );
    h.state.handle_event(
        h.conn_id,
        RecvType::Object(Event::Tablet(TabletEvent::ToolFrame {
            tool: tool_id,
            time: 100,
        })),
    );
    h.roundtrip();
    let prox_serial = h
        .client_data
        .tablet_events
        .iter()
        .find_map(|e| match *e {
            WireTabletEvent::ToolProximityIn { serial, .. } => Some(serial),
            _ => None,
        })
        .unwrap();
    let tool = h.client_data.tool_proxies[0].clone();
    let mgr_v2 = h.client_data.cursor_shape_manager_v2.clone().unwrap();
    let dev_v2 = mgr_v2.get_tablet_tool_v2(&tool, &qh, ());
    let _ = h.drain_requests();

    // Stale serial is ignored; matching proximity serial forwards `SetCursorShape`.
    dev_v2.set_shape(prox_serial.wrapping_add(1), Shape::Wait);
    dev_v2.set_shape(prox_serial, Shape::Crosshair);
    h.roundtrip();
    assert_eq!(
        h.drain_requests(),
        vec![Request::Tablet(TabletRequest::SetCursorShape {
            tool: tool_id,
            serial: 555,
            shape: CursorShape::Crosshair,
        })]
    );

    // Requesting a v2-only shape on a v1 device posts `InvalidShape` (1).
    let mgr_v1 = h.client_data.cursor_shape_manager_v1.clone().unwrap();
    let dev_v1 = mgr_v1.get_tablet_tool_v2(&tool, &qh, ());
    dev_v1.set_shape(prox_serial, Shape::DndAsk);
    let err = h
        .try_roundtrip()
        .expect("Expected wp_cursor_shape_device_v1::Error::InvalidShape");
    assert_eq!(err.code, 1);
}

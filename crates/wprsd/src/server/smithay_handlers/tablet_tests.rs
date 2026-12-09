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

use wprs_proto::serialization::tablet::TabletBusType;
use wprs_proto::serialization::tablet::TabletPadGroupDescriptor;
use wprs_proto::serialization::tablet::TabletToolCapability;
use wprs_proto::serialization::tablet::TabletToolType;

use super::*;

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

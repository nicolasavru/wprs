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

#[test]
fn test_client_tablet_descriptor_buffering_and_pad_done_ordering() {
    let mut tracker = ClientTabletTracker::<u32>::new();

    // Tablet descriptor buffered until done().
    let tablet_id = tracker.register_tablet(1);
    tracker.on_tablet_name(tablet_id, "Intuos Pro".to_string());
    tracker.on_tablet_name(tablet_id, "Bad\0Name".to_string()); // ignored
    tracker.on_tablet_id(tablet_id, 0x056a, 0x0357);
    tracker.on_tablet_path(tablet_id, "/dev/input/event1".to_string());
    tracker.on_tablet_path(tablet_id, "/dev/input/event2".to_string());
    tracker.on_tablet_bustype(tablet_id, TabletBusType::Usb);
    let added = tracker.on_tablet_done(tablet_id).unwrap();
    assert_eq!(
        added,
        TabletEvent::TabletAdded {
            id: tablet_id,
            descriptor: TabletDescriptor {
                name: Some("Intuos Pro".to_string()),
                vid_pid: Some((0x056a, 0x0357)),
                paths: vec![
                    "/dev/input/event1".to_string(),
                    "/dev/input/event2".to_string(),
                ],
                bustype: Some(TabletBusType::Usb),
            },
        }
    );
    // Duplicate done is ignored.
    assert!(tracker.on_tablet_done(tablet_id).is_none());

    // Tool descriptor buffered until done(), deduplicating capabilities.
    let tool_id = tracker.register_tool(1);
    tracker.on_tool_type(tool_id, TabletToolType::Pen);
    tracker.on_tool_hardware_serial(tool_id, 0x1122_3344, 0x5566_7788);
    tracker.on_tool_hardware_id_wacom(tool_id, 0, 0x802);
    tracker.on_tool_capability(tool_id, TabletToolCapability::Pressure);
    tracker.on_tool_capability(tool_id, TabletToolCapability::Pressure);
    tracker.on_tool_capability(tool_id, TabletToolCapability::Tilt);
    let added_tool = tracker.on_tool_done(tool_id).unwrap();
    assert_eq!(
        added_tool,
        TabletEvent::ToolAdded {
            id: tool_id,
            descriptor: TabletToolDescriptor {
                tool_type: Some(TabletToolType::Pen),
                hardware_serial: Some(0x1122_3344_5566_7788),
                hardware_id_wacom: Some(0x802),
                capabilities: vec![TabletToolCapability::Pressure, TabletToolCapability::Tilt],
            },
        }
    );

    // Pad with pad.done() arriving BEFORE group.done() waits for group.done()!
    let pad_id = tracker.register_pad(1);
    let g0 = tracker.on_pad_group_added(pad_id).unwrap();
    assert_eq!(g0, 0);
    assert_eq!(tracker.on_pad_group_ring_added(pad_id, g0), Some(0));
    assert_eq!(tracker.on_pad_group_strip_added(pad_id, g0), Some(0));
    assert_eq!(tracker.on_pad_group_dial_added(pad_id, g0), Some(0));
    assert!(
        tracker
            .on_pad_group_buttons(pad_id, g0, vec![0, 1])
            .is_none()
    );
    tracker.on_pad_group_modes(pad_id, g0, 3);
    tracker.on_pad_path(pad_id, "/dev/input/event3".to_string());
    tracker.on_pad_buttons(pad_id, 4);
    assert!(tracker.on_pad_done(pad_id).is_none());
    let added_pad = tracker.on_pad_group_done(pad_id, g0).unwrap();
    assert_eq!(
        added_pad,
        TabletEvent::PadAdded {
            id: pad_id,
            descriptor: TabletPadDescriptor {
                paths: vec!["/dev/input/event3".to_string()],
                buttons: Some(4),
                groups: vec![TabletPadGroupDescriptor {
                    buttons: vec![0, 1],
                    rings: 1,
                    strips: 1,
                    dials: 1,
                    modes: Some(3),
                }],
            },
        }
    );

    // Post-done group.buttons broadcasts a live PadGroupButtons event.
    assert_eq!(
        tracker.on_pad_group_buttons(pad_id, g0, vec![0]),
        Some(TabletEvent::PadGroupButtons {
            pad: pad_id,
            group: 0,
            buttons: vec![0],
        })
    );

    // Unannounced device removed silently without emitting TabletRemoved.
    let unannounced = tracker.register_tablet(1);
    assert!(tracker.on_tablet_removed(unannounced).is_empty());

    // Decode u32 array handles aligned and malformed trailing bytes.
    let mut raw = Vec::new();
    raw.extend_from_slice(&0u32.to_ne_bytes());
    raw.extend_from_slice(&5u32.to_ne_bytes());
    raw.push(0xff);
    assert_eq!(decode_u32_array(&raw), vec![0, 5]);
}

#[test]
fn test_client_tablet_non_remote_filtering_lock_surface_and_seat_teardown() {
    let mut tracker = ClientTabletTracker::<u32>::new();
    let tablet_id = tracker.register_tablet(1);
    let _ = tracker.on_tablet_done(tablet_id);
    let tool_id = tracker.register_tool(1);
    let _ = tracker.on_tool_done(tool_id);
    let pad_id = tracker.register_pad(1);
    let g0 = tracker.on_pad_group_added(pad_id).unwrap();
    let _ = tracker.on_pad_group_ring_added(pad_id, g0);
    let _ = tracker.on_pad_group_strip_added(pad_id, g0);
    let _ = tracker.on_pad_group_dial_added(pad_id, g0);
    let _ = tracker.on_pad_group_done(pad_id, g0);
    let _ = tracker.on_pad_done(pad_id);

    // Proximity/enter on a non-remote surface produces zero wire events, and
    // subsequent motion/pressure/frames are dropped completely.
    assert!(
        tracker
            .on_tool_proximity_in(tool_id, tablet_id, None, 10, false)
            .is_empty()
    );
    assert!(
        tracker
            .on_tool_motion(tool_id, Point { x: 10.0, y: 20.0 }, false)
            .is_empty()
    );
    assert!(tracker.on_tool_down(tool_id, 11, false).0.is_empty());
    assert!(tracker.on_tool_frame(tool_id, 100, false).is_empty());
    assert!(tracker.on_tool_proximity_out(tool_id).is_empty());
    assert!(
        tracker
            .on_pad_enter(pad_id, tablet_id, None, 12, false)
            .is_empty()
    );
    assert!(
        tracker
            .on_pad_ring_angle(pad_id, 0, 0, 90.0, false)
            .is_empty()
    );
    assert!(
        tracker
            .on_pad_ring_frame(pad_id, 0, 0, 101, false)
            .is_empty()
    );
    assert!(tracker.on_pad_leave(pad_id, 13).is_empty());

    // Enter a remote surface, start a stroke + button + pad ring/strip/dial,
    // reject non-finite floats and zero dial deltas.
    let s1 = Some(ClientSurface {
        client: ClientId(1),
        surface: WlSurfaceId(50),
    });
    assert_eq!(
        tracker.on_tool_proximity_in(tool_id, tablet_id, s1, 20, false),
        vec![TabletEvent::ToolProximityIn {
            tool: tool_id,
            tablet: tablet_id,
            surface_id: WlSurfaceId(50),
            serial: 20,
        }]
    );
    assert!(
        tracker
            .on_tool_motion(
                tool_id,
                Point {
                    x: f64::NAN,
                    y: 1.0,
                },
                false,
            )
            .is_empty()
    );
    let (down_evs, grab_serial) = tracker.on_tool_down(tool_id, 21, false);
    assert_eq!(grab_serial, Some(21));
    assert_eq!(
        down_evs,
        vec![TabletEvent::ToolDown {
            tool: tool_id,
            serial: 21,
        }]
    );
    let (btn_evs, btn_grab) =
        tracker.on_tool_button(tool_id, 22, 0x14b, TabletButtonState::Pressed, false);
    assert_eq!(btn_grab, Some(22));
    assert_eq!(btn_evs.len(), 1);
    assert!(tracker.has_active_tool_grab());
    assert_eq!(
        tracker.on_tool_frame(tool_id, 200, false),
        vec![TabletEvent::ToolFrame {
            tool: tool_id,
            time: 200,
        }]
    );

    assert_eq!(
        tracker.on_pad_enter(pad_id, tablet_id, s1, 30, false).len(),
        1
    );
    assert_eq!(
        tracker
            .on_pad_ring_source(pad_id, 0, 0, TabletPadSource::Finger, false)
            .len(),
        1
    );
    assert!(
        tracker
            .on_pad_ring_angle(pad_id, 0, 0, f64::INFINITY, false)
            .is_empty()
    );
    assert_eq!(tracker.on_pad_ring_frame(pad_id, 0, 0, 201, false).len(), 1);
    assert!(tracker.on_pad_dial_delta(pad_id, 0, 0, 0, false).is_empty());
    assert_eq!(tracker.on_pad_dial_delta(pad_id, 0, 0, 120, false).len(), 1);

    // SessionLocked(true) cleanly ends active tool stroke + button + proximity
    // and pad ring stop/frame + dial frame + pad leave while keeping devices.
    let lock_events = tracker.cancel_all_active_focus();
    assert!(!tracker.has_active_tool_grab());
    assert_eq!(
        lock_events,
        vec![
            TabletEvent::ToolUp { tool: tool_id },
            TabletEvent::ToolButton {
                tool: tool_id,
                serial: None,
                button: 0x14b,
                state: TabletButtonState::Released,
            },
            TabletEvent::ToolProximityOut { tool: tool_id },
            TabletEvent::ToolFrame {
                tool: tool_id,
                time: 200,
            },
            TabletEvent::PadRingStop {
                pad: pad_id,
                group: 0,
                ring: 0,
            },
            TabletEvent::PadRingFrame {
                pad: pad_id,
                group: 0,
                ring: 0,
                time: 201,
            },
            TabletEvent::PadDialFrame {
                pad: pad_id,
                group: 0,
                dial: 0,
                time: 0,
            },
            TabletEvent::PadLeave {
                pad: pad_id,
                serial: None,
            },
        ]
    );
    // Suppressed events while locked are ignored.
    assert!(
        tracker
            .on_tool_proximity_in(tool_id, tablet_id, s1, 40, true)
            .is_empty()
    );
    assert!(!tracker.is_empty());

    // Local surface destruction clears focus silently (no redundant leave).
    assert_eq!(
        tracker
            .on_tool_proximity_in(tool_id, tablet_id, s1, 41, false)
            .len(),
        1
    );
    tracker.on_surface_destroyed(ClientId(1), WlSurfaceId(50));
    assert!(tracker.on_tool_proximity_out(tool_id).is_empty());

    // Seat removal emits PadRemoved -> ToolRemoved -> TabletRemoved and empties tracker.
    let seat_removed = tracker.on_seat_removed(&1);
    assert_eq!(
        seat_removed,
        vec![
            TabletEvent::PadRemoved(pad_id),
            TabletEvent::ToolRemoved(tool_id),
            TabletEvent::TabletRemoved(tablet_id),
        ]
    );
    assert!(tracker.is_empty());
}

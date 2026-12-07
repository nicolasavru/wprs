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
fn test_supports_touch_release_version_gating() {
    assert!(!supports_touch_release(1));
    assert!(!supports_touch_release(2));
    assert!(supports_touch_release(3));
    assert!(supports_touch_release(6));
    assert!(supports_touch_release(9));
}

#[test]
fn test_touch_tracker_multitouch_lifecycle_and_frame_filtering() {
    let mut tracker = TouchTracker::<u32>::default();
    let s1 = Some(ClientSurface {
        client: ClientId(1),
        surface: WlSurfaceId(10),
    });
    let s2 = Some(ClientSurface {
        client: ClientId(2),
        surface: WlSurfaceId(20),
    });

    // Empty frame and orphan motion/shape/orientation/up/cancel produce nothing.
    assert_eq!(tracker.on_frame(&1, false), None);
    assert_eq!(
        tracker.on_motion(&1, 1, 0, Point { x: 1.0, y: 2.0 }, false),
        None
    );
    assert_eq!(tracker.on_shape(&1, 0, 5.0, 3.0, false), None);
    assert_eq!(tracker.on_orientation(&1, 0, 45.0, false), None);
    assert_eq!(tracker.on_up(&1, 1, 1, 0, false), None);
    assert_eq!(tracker.on_cancel(&1), None);
    assert!(tracker.is_empty());

    // Non-remote surface down -> motion -> shape -> orientation -> up -> frame
    // are completely filtered out without emitting a single wire event.
    assert_eq!(
        tracker.on_down(1, None, 10, 100, 7, Point { x: 5.0, y: 6.0 }, false),
        Vec::new()
    );
    assert_eq!(
        tracker.on_motion(&1, 101, 7, Point { x: 7.0, y: 8.0 }, false),
        None
    );
    assert_eq!(tracker.on_shape(&1, 7, 10.0, 6.0, false), None);
    assert_eq!(tracker.on_orientation(&1, 7, 15.0, false), None);
    assert_eq!(tracker.on_frame(&1, false), None);
    assert_eq!(tracker.on_up(&1, 11, 102, 7, false), None);
    assert_eq!(tracker.on_frame(&1, false), None);
    assert!(tracker.is_empty());

    // Two remote fingers across two surfaces in one frame, plus one ignored
    // finger on a non-remote surface.
    assert_eq!(
        tracker.on_down(1, s1, 20, 200, 0, Point { x: 12.5, y: 24.0 }, false),
        vec![TouchEvent::Down {
            serial: 20,
            time: 200,
            surface_id: WlSurfaceId(10),
            id: 0,
            position: Point { x: 12.5, y: 24.0 },
        }]
    );
    assert_eq!(
        tracker.on_down(1, None, 21, 200, 9, Point { x: 1.0, y: 1.0 }, false),
        Vec::new()
    );
    assert_eq!(
        tracker.on_down(1, s2, 22, 200, 1, Point { x: 30.0, y: 40.5 }, false),
        vec![TouchEvent::Down {
            serial: 22,
            time: 200,
            surface_id: WlSurfaceId(20),
            id: 1,
            position: Point { x: 30.0, y: 40.5 },
        }]
    );
    assert_eq!(
        tracker.on_shape(&1, 0, 18.0, 10.0, false),
        Some(TouchEvent::Shape {
            id: 0,
            major: 18.0,
            minor: 10.0,
        })
    );
    assert_eq!(
        tracker.on_orientation(&1, 0, -30.0, false),
        Some(TouchEvent::Orientation {
            id: 0,
            orientation: -30.0,
        })
    );
    assert_eq!(tracker.on_frame(&1, false), Some(TouchEvent::Frame));
    // Redundant second frame with no intervening remote events is dropped.
    assert_eq!(tracker.on_frame(&1, false), None);

    // Motion only on ignored finger 9 must not emit a frame.
    assert_eq!(
        tracker.on_motion(&1, 205, 9, Point { x: 2.0, y: 2.0 }, false),
        None
    );
    assert_eq!(tracker.on_frame(&1, false), None);

    // Motion on both remote fingers + frame.
    assert_eq!(
        tracker.on_motion(&1, 210, 0, Point { x: 14.0, y: 25.0 }, false),
        Some(TouchEvent::Motion {
            time: 210,
            id: 0,
            position: Point { x: 14.0, y: 25.0 },
        })
    );
    assert_eq!(
        tracker.on_motion(&1, 210, 1, Point { x: 32.0, y: 41.0 }, false),
        Some(TouchEvent::Motion {
            time: 210,
            id: 1,
            position: Point { x: 32.0, y: 41.0 },
        })
    );
    assert_eq!(tracker.on_frame(&1, false), Some(TouchEvent::Frame));

    // Up on finger 0, then up on finger 1; trailing frame must still flush
    // after the last slot lifts, then clean up all tracker state.
    assert_eq!(
        tracker.on_up(&1, 23, 220, 0, false),
        Some(TouchEvent::Up {
            serial: 23,
            time: 220,
            id: 0,
        })
    );
    assert!(tracker.has_active_slots());
    assert_eq!(
        tracker.on_up(&1, 24, 220, 1, false),
        Some(TouchEvent::Up {
            serial: 24,
            time: 220,
            id: 1,
        })
    );
    assert!(!tracker.has_active_slots());
    assert_eq!(tracker.on_frame(&1, false), Some(TouchEvent::Frame));
    assert!(tracker.is_empty());
}

#[test]
fn test_touch_tracker_multiseat_slot_collision_remapping() {
    let mut tracker = TouchTracker::<u32>::default();
    let s1 = Some(ClientSurface {
        client: ClientId(1),
        surface: WlSurfaceId(10),
    });
    let s2 = Some(ClientSurface {
        client: ClientId(1),
        surface: WlSurfaceId(11),
    });

    // Seat 1 presses host slot 0 -> keeps remote ID 0.
    let ev1 = tracker.on_down(1, s1, 1, 10, 0, Point { x: 1.0, y: 1.0 }, false);
    assert_eq!(
        ev1,
        vec![TouchEvent::Down {
            serial: 1,
            time: 10,
            surface_id: WlSurfaceId(10),
            id: 0,
            position: Point { x: 1.0, y: 1.0 },
        }]
    );

    // Seat 2 also presses host slot 0 -> remapped to non-colliding remote ID 1.
    let ev2 = tracker.on_down(2, s2, 2, 11, 0, Point { x: 2.0, y: 2.0 }, false);
    assert_eq!(
        ev2,
        vec![TouchEvent::Down {
            serial: 2,
            time: 11,
            surface_id: WlSurfaceId(11),
            id: 1,
            position: Point { x: 2.0, y: 2.0 },
        }]
    );

    // Subsequent motion/shape/orientation/up on seat 2 use remote ID 1.
    assert_eq!(
        tracker.on_motion(&2, 12, 0, Point { x: 3.0, y: 4.0 }, false),
        Some(TouchEvent::Motion {
            time: 12,
            id: 1,
            position: Point { x: 3.0, y: 4.0 },
        })
    );
    assert_eq!(
        tracker.on_up(&2, 3, 13, 0, false),
        Some(TouchEvent::Up {
            serial: 3,
            time: 13,
            id: 1,
        })
    );
    assert_eq!(tracker.on_frame(&2, false), Some(TouchEvent::Frame));

    // Seat 1's slot 0 is still active and unaffected.
    assert!(tracker.has_active_slots());
    assert_eq!(
        tracker.on_up(&1, 4, 14, 0, false),
        Some(TouchEvent::Up {
            serial: 4,
            time: 14,
            id: 0,
        })
    );
    assert_eq!(tracker.on_frame(&1, false), Some(TouchEvent::Frame));
    assert!(tracker.is_empty());
}

#[test]
fn test_touch_tracker_suppression_cancel_removal_and_teardown() {
    let mut tracker = TouchTracker::<u32>::default();
    let s1 = Some(ClientSurface {
        client: ClientId(1),
        surface: WlSurfaceId(10),
    });
    let s2 = Some(ClientSurface {
        client: ClientId(2),
        surface: WlSurfaceId(20),
    });

    // Active touch cancelled by suppression (`SessionLocked` or stall).
    assert_eq!(
        tracker
            .on_down(1, s1, 1, 10, 0, Point { x: 5.0, y: 5.0 }, false)
            .len(),
        1
    );
    assert_eq!(tracker.on_frame(&1, false), Some(TouchEvent::Frame));
    assert_eq!(
        tracker.on_motion(&1, 11, 0, Point { x: 6.0, y: 6.0 }, true),
        Some(TouchEvent::Cancel)
    );
    // Repeated suppression emits nothing; after unlock, orphan motion/up are ignored.
    assert_eq!(
        tracker.on_down(1, s1, 2, 12, 1, Point { x: 1.0, y: 1.0 }, true),
        Vec::new()
    );
    assert_eq!(
        tracker.on_motion(&1, 13, 0, Point { x: 7.0, y: 7.0 }, false),
        None
    );
    assert_eq!(tracker.on_up(&1, 3, 14, 0, false), None);
    assert!(tracker.is_empty());

    // Host touch removal while active emits a single Cancel and clears tracking.
    assert_eq!(
        tracker
            .on_down(1, s1, 5, 50, 0, Point { x: 1.0, y: 2.0 }, false)
            .len(),
        1
    );
    assert_eq!(tracker.on_frame(&1, false), Some(TouchEvent::Frame));
    assert_eq!(tracker.on_touch_removed(&1), Some(TouchEvent::Cancel));
    assert_eq!(tracker.on_touch_removed(&1), None);
    assert!(tracker.is_empty());

    // Surface destruction and client disconnect prune only matching slots
    // without emitting wire events (`wprsd` handles destruction directly).
    assert_eq!(
        tracker
            .on_down(1, s1, 6, 60, 0, Point { x: 1.0, y: 2.0 }, false)
            .len(),
        1
    );
    assert_eq!(
        tracker
            .on_down(1, s2, 7, 60, 1, Point { x: 3.0, y: 4.0 }, false)
            .len(),
        1
    );
    assert_eq!(tracker.on_frame(&1, false), Some(TouchEvent::Frame));

    tracker.on_surface_destroyed(ClientId(1), WlSurfaceId(10));
    assert_eq!(
        tracker.on_motion(&1, 61, 0, Point { x: 2.0, y: 3.0 }, false),
        None
    );
    assert_eq!(
        tracker.on_motion(&1, 61, 1, Point { x: 4.0, y: 5.0 }, false),
        Some(TouchEvent::Motion {
            time: 61,
            id: 1,
            position: Point { x: 4.0, y: 5.0 },
        })
    );
    assert_eq!(tracker.on_frame(&1, false), Some(TouchEvent::Frame));

    tracker.on_client_disconnected(ClientId(2));
    assert!(tracker.is_empty());

    // Non-finite floats are rejected cleanly without mutating slot state.
    assert_eq!(
        tracker.on_down(
            1,
            s1,
            8,
            80,
            0,
            Point {
                x: f64::NAN,
                y: 1.0
            },
            false
        ),
        Vec::new()
    );
    assert!(tracker.is_empty());
    assert_eq!(
        tracker
            .on_down(1, s1, 9, 90, 0, Point { x: 1.0, y: 2.0 }, false)
            .len(),
        1
    );
    assert_eq!(tracker.on_frame(&1, false), Some(TouchEvent::Frame));
    assert_eq!(
        tracker.on_motion(
            &1,
            91,
            0,
            Point {
                x: f64::INFINITY,
                y: 0.0
            },
            false
        ),
        None
    );
    assert_eq!(tracker.on_shape(&1, 0, f64::NAN, 1.0, false), None);
    assert_eq!(
        tracker.on_orientation(&1, 0, f64::NEG_INFINITY, false),
        None
    );
    assert_eq!(tracker.on_frame(&1, false), None);

    // Duplicate down on an already-active slot cancels stale state first.
    assert_eq!(
        tracker.on_down(1, s2, 10, 95, 0, Point { x: 9.0, y: 9.0 }, false),
        vec![
            TouchEvent::Cancel,
            TouchEvent::Down {
                serial: 10,
                time: 95,
                surface_id: WlSurfaceId(20),
                id: 0,
                position: Point { x: 9.0, y: 9.0 },
            },
        ]
    );
    assert_eq!(tracker.cancel_all(), Some(TouchEvent::Cancel));
    assert_eq!(tracker.cancel_all(), None);
    assert!(tracker.is_empty());
}

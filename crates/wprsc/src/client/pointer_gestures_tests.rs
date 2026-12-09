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
fn test_pointer_gestures_version_gating() {
    assert!(!supports_manager_release(0));
    assert!(!supports_manager_release(1));
    assert!(supports_manager_release(2));
    assert!(supports_manager_release(3));

    assert!(!supports_hold_gesture(0));
    assert!(!supports_hold_gesture(1));
    assert!(!supports_hold_gesture(2));
    assert!(supports_hold_gesture(3));
}

#[test]
fn test_tracker_swipe_pinch_hold_lifecycle() {
    let mut tracker = PointerGestureTracker::<u32>::default();
    let target = Some(ClientSurface {
        client: ClientId(1),
        surface: WlSurfaceId(42),
    });

    // Swipe begin -> update -> end.
    assert_eq!(
        tracker.on_begin(PointerGestureKind::Swipe, 1, target, 10, 1000, 3, false),
        vec![PointerGestureEvent {
            surface_id: WlSurfaceId(42),
            time: 1000,
            kind: PointerGestureEventKind::SwipeBegin {
                serial: 10,
                fingers: 3,
            },
        }]
    );
    assert_eq!(
        tracker.on_swipe_update(&1, 1016, 12.5, -4.25, false),
        vec![PointerGestureEvent {
            surface_id: WlSurfaceId(42),
            time: 1016,
            kind: PointerGestureEventKind::SwipeUpdate {
                dx: 12.5,
                dy: -4.25,
            },
        }]
    );
    assert_eq!(
        tracker.on_end(PointerGestureKind::Swipe, &1, 11, 1032, false, false),
        vec![PointerGestureEvent {
            surface_id: WlSurfaceId(42),
            time: 1032,
            kind: PointerGestureEventKind::SwipeEnd {
                serial: Some(11),
                cancelled: false,
            },
        }]
    );
    assert!(tracker.is_empty());

    // Pinch begin -> update -> cancelled end.
    assert_eq!(
        tracker.on_begin(PointerGestureKind::Pinch, 1, target, 20, 2000, 2, false),
        vec![PointerGestureEvent {
            surface_id: WlSurfaceId(42),
            time: 2000,
            kind: PointerGestureEventKind::PinchBegin {
                serial: 20,
                fingers: 2,
            },
        }]
    );
    assert_eq!(
        tracker.on_pinch_update(&1, 2016, 1.5, -2.5, 1.75, 15.0, false),
        vec![PointerGestureEvent {
            surface_id: WlSurfaceId(42),
            time: 2016,
            kind: PointerGestureEventKind::PinchUpdate {
                dx: 1.5,
                dy: -2.5,
                scale: 1.75,
                rotation: 15.0,
            },
        }]
    );
    assert_eq!(
        tracker.on_end(PointerGestureKind::Pinch, &1, 21, 2032, true, false),
        vec![PointerGestureEvent {
            surface_id: WlSurfaceId(42),
            time: 2032,
            kind: PointerGestureEventKind::PinchEnd {
                serial: Some(21),
                cancelled: true,
            },
        }]
    );
    assert!(tracker.is_empty());

    // Hold begin -> end.
    assert_eq!(
        tracker.on_begin(PointerGestureKind::Hold, 1, target, 30, 3000, 4, false),
        vec![PointerGestureEvent {
            surface_id: WlSurfaceId(42),
            time: 3000,
            kind: PointerGestureEventKind::HoldBegin {
                serial: 30,
                fingers: 4,
            },
        }]
    );
    assert_eq!(
        tracker.on_end(PointerGestureKind::Hold, &1, 31, 3050, false, false),
        vec![PointerGestureEvent {
            surface_id: WlSurfaceId(42),
            time: 3050,
            kind: PointerGestureEventKind::HoldEnd {
                serial: Some(31),
                cancelled: false,
            },
        }]
    );
    assert!(tracker.is_empty());
}

#[test]
fn test_tracker_unknown_surface_orphan_and_non_finite_rejection() {
    let mut tracker = PointerGestureTracker::<u32>::default();

    // Idle orphan updates/ends are ignored.
    assert!(tracker.on_swipe_update(&1, 100, 1.0, 2.0, false).is_empty());
    assert!(
        tracker
            .on_pinch_update(&1, 101, 1.0, 2.0, 1.5, 5.0, false)
            .is_empty()
    );
    for kind in PointerGestureKind::ALL {
        assert!(tracker.on_end(kind, &1, 1, 102, false, false).is_empty());
    }

    // Gesture starting on an unknown/non-remote host surface is ignored along
    // with its subsequent updates and end.
    assert!(
        tracker
            .on_begin(PointerGestureKind::Swipe, 1, None, 5, 200, 3, false)
            .is_empty()
    );
    assert!(tracker.on_swipe_update(&1, 210, 4.0, 5.0, false).is_empty());
    assert!(
        tracker
            .on_end(PointerGestureKind::Swipe, &1, 6, 220, false, false)
            .is_empty()
    );
    assert!(tracker.is_empty());

    // Active swipe on pointer 1 ignores cross-kind, wrong-pointer, and
    // non-finite updates without disturbing the active swipe.
    let target = Some(ClientSurface {
        client: ClientId(2),
        surface: WlSurfaceId(99),
    });
    assert_eq!(
        tracker
            .on_begin(PointerGestureKind::Swipe, 1, target, 7, 300, 3, false)
            .len(),
        1
    );
    assert!(
        tracker
            .on_pinch_update(&1, 305, 1.0, 1.0, 1.2, 3.0, false)
            .is_empty()
    );
    assert!(
        tracker
            .on_end(PointerGestureKind::Pinch, &1, 8, 306, false, false)
            .is_empty()
    );
    assert!(
        tracker
            .on_end(PointerGestureKind::Hold, &1, 9, 307, false, false)
            .is_empty()
    );
    assert!(tracker.on_swipe_update(&2, 308, 1.0, 1.0, false).is_empty());
    assert!(
        tracker
            .on_end(PointerGestureKind::Swipe, &2, 10, 309, false, false)
            .is_empty()
    );
    assert!(
        tracker
            .on_swipe_update(&1, 310, f64::NAN, 1.0, false)
            .is_empty()
    );
    assert!(
        tracker
            .on_swipe_update(&1, 311, 1.0, f64::INFINITY, false)
            .is_empty()
    );
    assert_eq!(
        tracker.on_end(PointerGestureKind::Swipe, &1, 11, 320, false, false),
        vec![PointerGestureEvent::end(
            PointerGestureKind::Swipe,
            WlSurfaceId(99),
            Some(11),
            320,
            false,
        )]
    );
    assert!(tracker.is_empty());

    // Non-finite pinch fields are also rejected without ending the pinch.
    assert_eq!(
        tracker
            .on_begin(PointerGestureKind::Pinch, 1, target, 12, 400, 2, false)
            .len(),
        1
    );
    assert!(
        tracker
            .on_pinch_update(&1, 410, 0.0, 0.0, f64::NAN, 0.0, false)
            .is_empty()
    );
    assert!(
        tracker
            .on_pinch_update(&1, 411, 0.0, 0.0, 1.0, f64::NEG_INFINITY, false)
            .is_empty()
    );
    assert_eq!(
        tracker.on_end(PointerGestureKind::Pinch, &1, 13, 420, false, false),
        vec![PointerGestureEvent::end(
            PointerGestureKind::Pinch,
            WlSurfaceId(99),
            Some(13),
            420,
            false,
        )]
    );
    assert!(tracker.is_empty());
}

#[test]
fn test_tracker_overlapping_begin_and_cancellation_synthesis() {
    let mut tracker = PointerGestureTracker::<u32>::default();
    let s1 = Some(ClientSurface {
        client: ClientId(1),
        surface: WlSurfaceId(10),
    });
    let s2 = Some(ClientSurface {
        client: ClientId(2),
        surface: WlSurfaceId(20),
    });

    // Overlapping Hold -> Swipe cancels Hold first before beginning Swipe.
    assert_eq!(
        tracker
            .on_begin(PointerGestureKind::Hold, 1, s1, 1, 100, 3, false)
            .len(),
        1
    );
    assert_eq!(
        tracker.on_begin(PointerGestureKind::Swipe, 1, s1, 2, 150, 3, false),
        vec![
            PointerGestureEvent::end(PointerGestureKind::Hold, WlSurfaceId(10), None, 100, true),
            PointerGestureEvent::begin(PointerGestureKind::Swipe, WlSurfaceId(10), 2, 150, 3),
        ]
    );

    // Begin on a non-remote surface on another pointer does not cancel pointer 1.
    assert!(
        tracker
            .on_begin(PointerGestureKind::Pinch, 2, None, 3, 160, 2, false)
            .is_empty()
    );
    // Begin on a non-remote surface on the SAME pointer cancels pointer 1's active swipe.
    assert_eq!(
        tracker.on_begin(PointerGestureKind::Pinch, 1, None, 4, 170, 2, false),
        vec![PointerGestureEvent::end(
            PointerGestureKind::Swipe,
            WlSurfaceId(10),
            None,
            150,
            true,
        )]
    );
    assert!(tracker.is_empty());

    // Lock / suppression via `cancel_all` uses the last observed update time
    // and suppresses subsequent begin/update/end without duplicating end.
    assert_eq!(
        tracker
            .on_begin(PointerGestureKind::Swipe, 1, s1, 10, 500, 3, false)
            .len(),
        1
    );
    assert_eq!(tracker.on_swipe_update(&1, 525, 2.0, 3.0, false).len(), 1);
    assert_eq!(
        tracker.cancel_all(),
        vec![PointerGestureEvent::end(
            PointerGestureKind::Swipe,
            WlSurfaceId(10),
            None,
            525,
            true,
        )]
    );
    assert!(tracker.on_swipe_update(&1, 530, 1.0, 1.0, true).is_empty());
    assert!(
        tracker
            .on_end(PointerGestureKind::Swipe, &1, 11, 540, false, true)
            .is_empty()
    );
    assert!(
        tracker
            .on_begin(PointerGestureKind::Pinch, 1, s1, 12, 550, 2, true)
            .is_empty()
    );

    // Suppression arriving mid-gesture via `on_pinch_update` synthesizes cancelled end.
    assert_eq!(
        tracker
            .on_begin(PointerGestureKind::Pinch, 1, s1, 20, 600, 2, false)
            .len(),
        1
    );
    assert_eq!(
        tracker.on_pinch_update(&1, 610, 1.0, 1.0, 1.1, 2.0, true),
        vec![PointerGestureEvent::end(
            PointerGestureKind::Pinch,
            WlSurfaceId(10),
            None,
            600,
            true,
        )]
    );
    assert!(tracker.is_empty());

    // Suppression arriving right on `on_end` forces `cancelled: true`.
    assert_eq!(
        tracker
            .on_begin(PointerGestureKind::Hold, 1, s1, 30, 700, 2, false)
            .len(),
        1
    );
    assert_eq!(
        tracker.on_end(PointerGestureKind::Hold, &1, 31, 710, false, true),
        vec![PointerGestureEvent::end(
            PointerGestureKind::Hold,
            WlSurfaceId(10),
            Some(31),
            710,
            true,
        )]
    );
    assert!(tracker.is_empty());

    // Pointer / surface / client scoped cancellations.
    assert_eq!(
        tracker
            .on_begin(PointerGestureKind::Swipe, 1, s1, 40, 800, 3, false)
            .len(),
        1
    );
    assert!(tracker.cancel_for_pointer(&2).is_empty());
    assert!(
        tracker
            .cancel_for_surface(ClientId(2), WlSurfaceId(20))
            .is_empty()
    );
    assert!(tracker.cancel_for_client(ClientId(2)).is_empty());
    assert_eq!(
        tracker.cancel_for_pointer(&1),
        vec![PointerGestureEvent::end(
            PointerGestureKind::Swipe,
            WlSurfaceId(10),
            None,
            800,
            true,
        )]
    );

    assert_eq!(
        tracker
            .on_begin(PointerGestureKind::Pinch, 1, s2, 50, 900, 2, false)
            .len(),
        1
    );
    assert_eq!(
        tracker.cancel_for_surface(ClientId(2), WlSurfaceId(20)),
        vec![PointerGestureEvent::end(
            PointerGestureKind::Pinch,
            WlSurfaceId(20),
            None,
            900,
            true,
        )]
    );

    assert_eq!(
        tracker
            .on_begin(PointerGestureKind::Hold, 1, s2, 60, 950, 3, false)
            .len(),
        1
    );
    assert_eq!(
        tracker.cancel_for_client(ClientId(2)),
        vec![PointerGestureEvent::end(
            PointerGestureKind::Hold,
            WlSurfaceId(20),
            None,
            950,
            true,
        )]
    );

    assert_eq!(
        tracker
            .on_begin(PointerGestureKind::Swipe, 1, s1, 70, 990, 3, false)
            .len(),
        1
    );
    assert_eq!(
        tracker.cancel_for_surface_id(WlSurfaceId(10)),
        vec![PointerGestureEvent::end(
            PointerGestureKind::Swipe,
            WlSurfaceId(10),
            None,
            990,
            true,
        )]
    );
    assert!(tracker.is_empty());
}

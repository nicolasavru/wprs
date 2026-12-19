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

fn motion(sid: u64, x: f64, y: f64) -> PointerEvent {
    PointerEvent {
        surface_id: WlSurfaceId(sid),
        position: (x, y).into(),
        kind: PointerEventKind::Motion { time: 0 },
    }
}

fn axis(sid: u64, dy: f64, stop: bool, source: Option<AxisSource>) -> PointerEvent {
    PointerEvent {
        surface_id: WlSurfaceId(sid),
        position: (10.0, 20.0).into(),
        kind: PointerEventKind::Axis {
            time: 0,
            horizontal: AxisScroll::default(),
            vertical: AxisScroll {
                absolute: dy,
                stop,
                ..AxisScroll::default()
            },
            source,
        },
    }
}

#[test]
fn test_pointer_coalescer_leading_edge_intervals_and_flush() {
    let t0 = Instant::now();
    let mut coalescer = PointerCoalescer::default();
    let wan = PointerCoalesceContext {
        is_dragging: false,
        is_wan: true,
        uplink_congested: false,
        pointer_constrained: false,
    };
    assert_eq!(wan.motion_interval(), MOTION_INTERVAL_WAN);
    assert_eq!(
        PointerCoalesceContext {
            uplink_congested: true,
            ..wan
        }
        .motion_interval(),
        MOTION_INTERVAL_WAN_CONGESTED
    );
    assert_eq!(
        PointerCoalesceContext {
            is_dragging: true,
            ..wan
        }
        .motion_interval(),
        MOTION_INTERVAL_DRAGGING
    );
    assert_eq!(
        PointerCoalesceContext::default().motion_interval(),
        MOTION_INTERVAL_LAN
    );
    assert_eq!(
        PointerCoalesceContext::default().axis_interval(),
        AXIS_INTERVAL_LAN
    );
    assert_eq!(wan.axis_interval(), AXIS_INTERVAL_WAN);

    // First motion fires immediately with zero delay.
    let m1 = motion(1, 1.0, 2.0);
    let out1 = coalescer.push(vec![m1], wan, t0);
    assert_eq!(out1.send_now, vec![vec![m1]]);
    assert_eq!(out1.flush_at, None);

    // Subsequent motions within 8 ms collapse to the latest position.
    let m2 = motion(1, 3.0, 4.0);
    let m3 = motion(1, 5.0, 6.0);
    let out2 = coalescer.push(vec![m2], wan, t0 + Duration::from_millis(2));
    assert!(out2.send_now.is_empty());
    assert_eq!(out2.flush_at, Some(t0 + MOTION_INTERVAL_WAN));

    let out3 = coalescer.push(vec![m3], wan, t0 + Duration::from_millis(5));
    assert!(out3.send_now.is_empty());
    assert_eq!(out3.flush_at, Some(t0 + MOTION_INTERVAL_WAN));

    assert_eq!(coalescer.flush_if_due(t0 + Duration::from_millis(7)), None);
    assert_eq!(
        coalescer.flush_if_due(t0 + MOTION_INTERVAL_WAN),
        Some(vec![m3])
    );
    assert_eq!(coalescer.pending_deadline(), None);
}

#[test]
fn test_pointer_coalescer_barriers_axis_merge_and_constraints() {
    let t0 = Instant::now();
    let mut coalescer = PointerCoalescer::default();
    let lan = PointerCoalesceContext::default();

    // Leading-edge axis fires immediately; next two within 4 ms merge; stop flushes first.
    let a1 = axis(1, 5.0, false, Some(AxisSource::Finger));
    let a2 = axis(1, 3.0, false, Some(AxisSource::Finger));
    let a3 = axis(1, 2.0, false, Some(AxisSource::Finger));
    let a_stop = axis(1, 0.0, true, Some(AxisSource::Finger));
    assert_eq!(coalescer.push(vec![a1], lan, t0).send_now, vec![vec![a1]]);
    assert!(
        coalescer
            .push(vec![a2], lan, t0 + Duration::from_millis(1))
            .send_now
            .is_empty()
    );
    assert!(
        coalescer
            .push(vec![a3], lan, t0 + Duration::from_millis(2))
            .send_now
            .is_empty()
    );
    let stop_out = coalescer.push(vec![a_stop], lan, t0 + Duration::from_millis(3));
    assert_eq!(
        stop_out.send_now,
        vec![
            vec![axis(1, 5.0, false, Some(AxisSource::Finger))],
            vec![a_stop]
        ]
    );
    assert_eq!(stop_out.flush_at, None);

    // Mismatched axis source flushes previous merged axis before queuing new one.
    let w1 = axis(1, 1.0, false, Some(AxisSource::Wheel));
    let w2 = axis(1, 2.0, false, Some(AxisSource::Wheel));
    let f1 = axis(1, 4.0, false, Some(AxisSource::Finger));
    let _ = coalescer.push(vec![w1], lan, t0 + Duration::from_millis(10));
    assert!(
        coalescer
            .push(vec![w2], lan, t0 + Duration::from_millis(11))
            .send_now
            .is_empty()
    );
    let mismatch = coalescer.push(vec![f1], lan, t0 + Duration::from_millis(12));
    assert_eq!(mismatch.send_now, vec![vec![w2]]);
    assert_eq!(
        coalescer.flush_all(t0 + Duration::from_millis(13)),
        Some(vec![f1])
    );

    // Pointer-constrained surfaces bypass coalescing completely.
    let constrained = PointerCoalesceContext {
        pointer_constrained: true,
        is_wan: true,
        ..lan
    };
    let m1 = motion(1, 1.0, 1.0);
    let m2 = motion(1, 2.0, 2.0);
    assert_eq!(
        coalescer
            .push(vec![m1], constrained, t0 + Duration::from_millis(20))
            .send_now,
        vec![vec![m1]]
    );
    assert_eq!(
        coalescer
            .push(vec![m2], constrained, t0 + Duration::from_millis(20))
            .send_now,
        vec![vec![m2]]
    );

    // Surface destruction drops only that surface's pending frame.
    let _ = coalescer.push(
        vec![motion(7, 0.0, 0.0)],
        lan,
        t0 + Duration::from_millis(30),
    );
    let _ = coalescer.push(
        vec![motion(7, 9.0, 9.0)],
        lan,
        t0 + Duration::from_millis(31),
    );
    coalescer.clear_for_surface(WlSurfaceId(8));
    assert!(coalescer.pending_deadline().is_some());
    coalescer.clear_for_surface(WlSurfaceId(7));
    assert_eq!(coalescer.pending_deadline(), None);
}

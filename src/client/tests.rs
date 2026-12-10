// Copyright 2024 Google LLC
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

use std::sync::Barrier;
use std::thread;
use std::time::Instant;

use super::*;

#[test]
fn test_capabilities_latch_single_assignment() {
    let latch = CapabilitiesLatch::default();
    assert_eq!(latch.get(Duration::ZERO), None);

    latch.set(Capabilities { xwayland: true }).unwrap();
    assert_eq!(
        latch.get(Duration::ZERO),
        Some(Capabilities { xwayland: true })
    );

    assert!(latch.set(Capabilities { xwayland: false }).is_err());
    assert_eq!(
        latch.get(Duration::ZERO),
        Some(Capabilities { xwayland: true })
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_capabilities_latch_wait_notify_all_and_timeout() {
    let latch = Arc::new(CapabilitiesLatch::default());
    let start = Instant::now();
    assert_eq!(latch.get(Duration::from_millis(20)), None);
    assert!(start.elapsed() >= Duration::from_millis(10));

    let barrier = Arc::new(Barrier::new(3));
    let spawn_waiter = || {
        let latch = Arc::clone(&latch);
        let barrier = Arc::clone(&barrier);
        thread::spawn(move || {
            barrier.wait();
            let wait_start = Instant::now();
            let caps = latch.get(Duration::from_secs(5));
            (caps, wait_start.elapsed())
        })
    };
    let w1 = spawn_waiter();
    let w2 = spawn_waiter();

    barrier.wait();
    // Let both waiters park inside `Condvar::wait_timeout_while` before notifying.
    thread::sleep(Duration::from_millis(50));
    let expected = Capabilities { xwayland: true };
    latch.set(expected.clone()).unwrap();

    let (r1, e1) = w1.join().unwrap();
    let (r2, e2) = w2.join().unwrap();
    assert_eq!(r1, Some(expected.clone()));
    assert_eq!(r2, Some(expected));
    assert!(
        e1 < Duration::from_secs(2),
        "Waiter 1 timed out instead of waking on notify_all: {e1:?}."
    );
    assert!(
        e2 < Duration::from_secs(2),
        "Waiter 2 timed out instead of waking on notify_all: {e2:?}."
    );
}

#[test]
fn test_reorder_children_list_deduplicates_and_never_moves_self() {
    let p = WlSurfaceId(1);
    let c1 = WlSurfaceId(2);
    let c2 = WlSurfaceId(3);
    let pos = |id, x, y| SubsurfacePosition {
        id,
        position: (x, y).into(),
    };

    // Even if `p` isn't at index 0 and `new_order` contains duplicate IDs
    // or unknown IDs, `reorder_children_list` deduplicates cleanly and
    // never emits `p` itself as a `wl_subsurface` move target.
    let mut current = vec![pos(c1, 0, 0), pos(p, 0, 0), pos(c2, 0, 0)];
    let moves = reorder_children_list(
        p,
        &mut current,
        &[
            pos(c1, 10, 20),
            pos(c2, 30, 40),
            pos(c2, 99, 99),
            pos(WlSurfaceId(999), 0, 0),
            pos(p, 0, 0),
        ],
    );
    assert!(moves.iter().all(|&(moved, _)| moved != p));
    assert_eq!(
        current,
        vec![pos(p, 0, 0), pos(c2, 99, 99), pos(c1, 10, 20)]
    );
}

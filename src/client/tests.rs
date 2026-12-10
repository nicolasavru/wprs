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

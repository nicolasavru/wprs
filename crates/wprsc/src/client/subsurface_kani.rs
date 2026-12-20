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

//! Kani bounded model-checking proofs for cycle-bounded synchronized
//! subsurface bottom-up commit ordering (`collect_sync_subsurface_commit_order`).

use wprs_protocol::serialization::wayland::WlSurfaceId;

use super::collect_sync_subsurface_commit_order;

const KANI_SET_CAP: usize = 3;

/// Fixed-capacity set substituting `std::collections::HashSet` exclusively
/// under `#[cfg(kani)]` so `collect_sync_subsurface_commit_order` runs without
/// SipHash or `getrandom`.
#[derive(Debug)]
pub(super) struct KaniSet<T> {
    slots: [Option<T>; KANI_SET_CAP],
    len: usize,
}

impl<T: Eq> KaniSet<T> {
    pub(super) fn new() -> Self {
        Self {
            slots: [const { None }; KANI_SET_CAP],
            len: 0,
        }
    }

    pub(super) fn len(&self) -> usize {
        self.len
    }

    pub(super) fn contains(&self, value: &T) -> bool {
        if self.len > 0 && matches!(&self.slots[0], Some(v) if v == value) {
            return true;
        }
        if self.len > 1 && matches!(&self.slots[1], Some(v) if v == value) {
            return true;
        }
        if self.len > 2 && matches!(&self.slots[2], Some(v) if v == value) {
            return true;
        }
        false
    }

    pub(super) fn insert(&mut self, value: T) -> bool {
        if self.contains(&value) {
            return false;
        }
        assert!(
            self.len < KANI_SET_CAP,
            "KaniSet capacity exceeded ({KANI_SET_CAP})"
        );
        self.slots[self.len] = Some(value);
        self.len += 1;
        true
    }
}

impl<T: Eq> From<[T; 1]> for KaniSet<T> {
    fn from([v]: [T; 1]) -> Self {
        let mut set = Self::new();
        set.insert(v);
        set
    }
}

impl<T: Eq> FromIterator<T> for KaniSet<T> {
    fn from_iter<I: IntoIterator<Item = T>>(iter: I) -> Self {
        let mut set = Self::new();
        for item in iter {
            set.insert(item);
        }
        set
    }
}

pub(super) struct KaniSetIntoIter<T> {
    slots: [Option<T>; KANI_SET_CAP],
    idx: usize,
    len: usize,
}

impl<T> Iterator for KaniSetIntoIter<T> {
    type Item = T;

    fn next(&mut self) -> Option<T> {
        if self.idx >= self.len {
            return None;
        }
        let item = self.slots[self.idx].take();
        self.idx += 1;
        item
    }
}

impl<T> IntoIterator for KaniSet<T> {
    type Item = T;
    type IntoIter = KaniSetIntoIter<T>;

    fn into_iter(self) -> Self::IntoIter {
        KaniSetIntoIter {
            slots: self.slots,
            idx: 0,
            len: self.len,
        }
    }
}

#[allow(dead_code)]
unsafe fn stub_realloc_nonnull(
    _ptr: *mut u8,
    _layout: std::alloc::Layout,
    _new_size: usize,
) -> *mut u8 {
    unreachable!("collect_sync_subsurface_commit_order pre-allocates ordered/result Vecs")
}

#[kani::proof]
#[kani::unwind(3)]
#[kani::stub(std::alloc::realloc, stub_realloc_nonnull)]
fn verify_sync_subsurface_commit_order_root_and_self_loop() {
    // Standalone root (`parent(0) = None`) and self-loop (`parent(0) = Some(0)`):
    // both terminate cleanly and emit `[WlSurfaceId(0)]` without duplication.
    let order_root = collect_sync_subsurface_commit_order(&[WlSurfaceId(0)], 1, |_| None);
    assert_eq!(order_root.len(), 1);
    assert_eq!(order_root[0], WlSurfaceId(0));
    std::mem::forget(order_root);

    let order_self =
        collect_sync_subsurface_commit_order(&[WlSurfaceId(0)], 1, |_| Some(WlSurfaceId(0)));
    assert_eq!(order_self.len(), 1);
    assert_eq!(order_self[0], WlSurfaceId(0));
    std::mem::forget(order_self);
}

#[kani::proof]
#[kani::unwind(3)]
#[kani::stub(std::alloc::realloc, stub_realloc_nonnull)]
fn verify_sync_subsurface_commit_order_two_node_chain_and_cycle() {
    // Symbolic 2-node graph `0 -> 1` with arbitrary `parent(1) in {None, 0, 1}`
    // (covering acyclic child->parent, 2-cycle `0 <-> 1`, and self-loop on `1`).
    let p1: u8 = kani::any();
    kani::assume(p1 <= 2);
    let parents: [Option<u64>; 2] = [Some(1), (p1 < 2).then_some(u64::from(p1))];

    let order = collect_sync_subsurface_commit_order(&[WlSurfaceId(0)], 1, |id| {
        parents
            .get(id.0 as usize)
            .copied()
            .flatten()
            .map(WlSurfaceId)
    });

    assert_eq!(order.len(), 2);
    if p1 == 2 {
        assert_eq!(order[0], WlSurfaceId(0));
        assert_eq!(order[1], WlSurfaceId(1));
    } else {
        assert_ne!(order[0], order[1]);
    }
    std::mem::forget(order);
}

#[kani::proof]
#[kani::unwind(4)]
#[kani::stub(std::alloc::realloc, stub_realloc_nonnull)]
fn verify_sync_subsurface_commit_order_three_node_chain_and_cycle() {
    // Symbolic 3-node graph starting at `0 -> 1 -> 2` with arbitrary `parent(2)`
    // (`None` = depth-2 acyclic chain, `Some(0)` = 3-cycle, `Some(1)` = lasso,
    // `Some(2)` = self-loop): `to_commit` has exact cardinality 3, proving
    // termination, uniqueness, and strict bottom-up ordering `0 < 1 < 2` on the
    // acyclic chain.
    let p2: u8 = kani::any::<u8>() & 3;
    let parents: [Option<u64>; 3] = [Some(1), Some(2), (p2 < 3).then_some(u64::from(p2))];

    let order = collect_sync_subsurface_commit_order(&[WlSurfaceId(0)], 2, |id| {
        parents
            .get(id.0 as usize)
            .copied()
            .flatten()
            .map(WlSurfaceId)
    });

    assert_eq!(order.len(), 3);
    assert_ne!(order[0], order[1]);
    assert_ne!(order[0], order[2]);
    assert_ne!(order[1], order[2]);
    if p2 == 3 {
        assert_eq!(order[0], WlSurfaceId(0));
        assert_eq!(order[1], WlSurfaceId(1));
        assert_eq!(order[2], WlSurfaceId(2));
    }
    std::mem::forget(order);
}

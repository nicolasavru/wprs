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

//! Kani bounded model-checking proofs for `RemoteNotificationAllocator`
//! non-zero wrapping ID allocation / FIFO cap and `NotificationIdMap`
//! bounded 1-to-1 bijection invariants.

use super::NotificationIdMap;
use super::RemoteNotificationAllocator;

const KANI_CAP: usize = 3;

/// Fixed-capacity stack queue substituting `std::collections::VecDeque`
/// exclusively under `#[cfg(kani)]` so bounded FIFO operations avoid
/// `RawVec::grow` / ring-wrap symbolic blowup in CBMC.
#[derive(Debug)]
pub(super) struct KaniQueue<T> {
    items: [T; KANI_CAP],
    len: usize,
}

impl<T: Copy + Default> KaniQueue<T> {
    pub(super) fn new() -> Self {
        Self {
            items: [T::default(); KANI_CAP],
            len: 0,
        }
    }

    pub(super) fn len(&self) -> usize {
        self.len
    }

    pub(super) fn iter(&self) -> std::slice::Iter<'_, T> {
        self.items[..self.len].iter()
    }

    pub(super) fn push_back(&mut self, value: T) {
        assert!(self.len < KANI_CAP, "KaniQueue capacity exceeded");
        self.items[self.len] = value;
        self.len += 1;
    }

    pub(super) fn pop_front(&mut self) -> Option<T> {
        if self.len == 0 {
            return None;
        }
        let first = self.items[0];
        for i in 1..self.len {
            self.items[i - 1] = self.items[i];
        }
        self.len -= 1;
        Some(first)
    }

    pub(super) fn remove(&mut self, idx: usize) -> Option<T> {
        if idx >= self.len {
            return None;
        }
        let val = self.items[idx];
        for i in (idx + 1)..self.len {
            self.items[i - 1] = self.items[i];
        }
        self.len -= 1;
        Some(val)
    }

    pub(super) fn clear(&mut self) {
        self.len = 0;
    }
}

/// Fixed-capacity set substituting `std::collections::HashSet` exclusively
/// under `#[cfg(kani)]`.
#[derive(Debug)]
pub(super) struct KaniSet<T> {
    slots: [Option<T>; KANI_CAP],
}

impl<T: Eq> KaniSet<T> {
    pub(super) fn new() -> Self {
        Self {
            slots: [const { None }; KANI_CAP],
        }
    }

    pub(super) fn len(&self) -> usize {
        self.slots.iter().filter(|s| s.is_some()).count()
    }

    pub(super) fn is_empty(&self) -> bool {
        self.slots.iter().all(Option::is_none)
    }

    pub(super) fn contains(&self, value: &T) -> bool {
        self.slots
            .iter()
            .any(|slot| matches!(slot, Some(v) if v == value))
    }

    pub(super) fn insert(&mut self, value: T) -> bool {
        if self.contains(&value) {
            return false;
        }
        for slot in &mut self.slots {
            if slot.is_none() {
                *slot = Some(value);
                return true;
            }
        }
        panic!("KaniSet capacity exceeded ({KANI_CAP})");
    }

    pub(super) fn remove(&mut self, value: &T) -> bool {
        for slot in &mut self.slots {
            if matches!(slot, Some(v) if v == value) {
                *slot = None;
                return true;
            }
        }
        false
    }
}

/// Fixed-capacity map substituting `std::collections::HashMap` exclusively
/// under `#[cfg(kani)]`.
#[derive(Debug)]
pub(super) struct KaniMap<K, V> {
    slots: [Option<(K, V)>; KANI_CAP],
}

impl<K: Eq, V> KaniMap<K, V> {
    pub(super) fn new() -> Self {
        Self {
            slots: [const { None }; KANI_CAP],
        }
    }

    pub(super) fn len(&self) -> usize {
        self.slots.iter().filter(|s| s.is_some()).count()
    }

    pub(super) fn is_empty(&self) -> bool {
        self.slots.iter().all(Option::is_none)
    }

    pub(super) fn get(&self, key: &K) -> Option<&V> {
        for slot in &self.slots {
            if let Some((k, v)) = slot
                && k == key
            {
                return Some(v);
            }
        }
        None
    }

    pub(super) fn insert(&mut self, key: K, value: V) -> Option<V> {
        for slot in &mut self.slots {
            if let Some((k, v)) = slot
                && *k == key
            {
                return Some(std::mem::replace(v, value));
            }
        }
        for slot in &mut self.slots {
            if slot.is_none() {
                *slot = Some((key, value));
                return None;
            }
        }
        panic!("KaniMap capacity exceeded ({KANI_CAP})");
    }

    pub(super) fn remove(&mut self, key: &K) -> Option<V> {
        for slot in &mut self.slots {
            if matches!(slot, Some((k, _)) if k == key) {
                return slot.take().map(|(_, v)| v);
            }
        }
        None
    }

    pub(super) fn clear(&mut self) {
        for slot in &mut self.slots {
            *slot = None;
        }
    }
}

fn assert_id_map_bijection(map: &NotificationIdMap, max_entries: usize) {
    assert_eq!(map.remote_to_local.len(), map.local_to_remote.len());
    assert_eq!(map.remote_to_local.len(), map.order.len());
    assert!(map.len() <= max_entries);
    for slot in &map.remote_to_local.slots {
        if let Some((remote_id, local_id)) = *slot {
            assert_ne!(remote_id, 0);
            assert_ne!(local_id, 0);
            assert_eq!(map.remote_for_local(local_id), Some(remote_id));
            assert!(map.order.iter().any(|&id| id == remote_id));
        }
    }
    for slot in &map.local_to_remote.slots {
        if let Some((local_id, remote_id)) = *slot {
            assert_eq!(map.local_for_remote(remote_id), Some(local_id));
        }
    }
}

#[kani::proof]
#[kani::unwind(5)]
fn verify_remote_notification_allocator_cap_and_wraparound() {
    let max_entries: usize = if kani::any() { 1 } else { 2 };
    let mut alloc = RemoteNotificationAllocator::new(max_entries);
    alloc.next_id = match kani::any::<u8>() % 3 {
        0 => 1,
        1 => u32::MAX - 1,
        _ => u32::MAX,
    };

    // Concrete seed allocation followed by 2 symbolic operations reaches
    // capacity, FIFO eviction, `u32::MAX -> 1` wraparound, replacement, and
    // removal without cubic symbolic loop blowup.
    let seed = alloc.allocate(0);
    assert_ne!(seed, 0);
    assert!(alloc.contains(seed));
    assert_eq!(alloc.len(), 1);

    for _ in 0..2usize {
        if kani::any() {
            let replaces_id: u32 = match kani::any::<u8>() % 4 {
                0 => 0,
                1 => 1,
                2 => u32::MAX,
                _ => 42,
            };
            let id = alloc.allocate(replaces_id);
            assert_ne!(id, 0);
            if replaces_id != 0 {
                assert_eq!(id, replaces_id);
            }
            assert!(alloc.contains(id));
        } else {
            let target: u32 = match kani::any::<u8>() % 3 {
                0 => 1,
                1 => u32::MAX,
                _ => 42,
            };
            let existed = alloc.contains(target);
            assert_eq!(alloc.remove(target), existed);
            assert!(!alloc.contains(target));
        }
        assert!(alloc.len() <= max_entries);
        assert_eq!(alloc.len(), alloc.order.len());
        assert_eq!(alloc.is_empty(), alloc.len() == 0);
        assert!(!alloc.contains(0));
    }
}

#[kani::proof]
#[kani::unwind(5)]
fn verify_notification_id_map_bijection_and_cap() {
    let max_entries: usize = if kani::any() { 1 } else { 2 };
    let mut map = NotificationIdMap::new(max_entries);
    assert_eq!(map.insert(1, 1), None);
    assert_id_map_bijection(&map, max_entries);

    for _ in 0..2usize {
        let remote_id: u32 = u32::from(kani::any::<u8>() % 4);
        let local_id: u32 = u32::from(kani::any::<u8>() % 4);
        match kani::any::<u8>() % 3 {
            0 => {
                let evicted = map.insert(remote_id, local_id);
                if remote_id == 0 || local_id == 0 {
                    assert!(evicted.is_none());
                } else {
                    assert_eq!(map.local_for_remote(remote_id), Some(local_id));
                    assert_eq!(map.remote_for_local(local_id), Some(remote_id));
                    assert_eq!(map.local_id_for_replace(remote_id), local_id);
                }
            },
            1 => {
                let prev = map.remote_for_local(local_id);
                assert_eq!(map.remove_by_local(local_id), prev);
                assert_eq!(map.remote_for_local(local_id), None);
            },
            _ => {
                let prev = map.local_for_remote(remote_id);
                assert_eq!(map.remove_by_remote(remote_id), prev);
                assert_eq!(map.local_for_remote(remote_id), None);
            },
        }
        assert_id_map_bijection(&map, max_entries);
    }

    map.clear();
    assert!(map.is_empty());
    assert_id_map_bijection(&map, max_entries);
}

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

//! Small fixed-capacity sorted map/set drop-in replacements for
//! `std::collections::{BTreeMap, BTreeSet}` compiled exclusively under
//! `#[cfg(kani)]`.
//!
//! `std::collections::BTreeMap` uses type-erased `NonNull<LeafNode>` /
//! `InternalNode` pointer casts and rebalancing logic that causes CBMC
//! symbolic execution to time out even on 1-element sets. Keeping production
//! builds (`#[cfg(not(kani))]`) on `std::collections::{BTreeMap, BTreeSet}`
//! while substituting this stack-allocated sorted array under `#[cfg(kani)]`
//! lets Kani verify the unmodified production state-machine logic of
//! `SerialMap`, `SyncTreeTracker`, `SeatFocusState`, `FrameBackpressure`, and
//! `PresentationPacer` with tight, sound unwinding bounds.

use std::cmp::Ordering;
use std::fmt;
use std::hash::Hash;
use std::hash::Hasher;

const CAP: usize = 4;

/// Fixed-capacity sorted-unique set matching the `BTreeSet` API used by
/// `wprsd`'s pure-Rust state machines.
#[derive(Clone)]
pub struct KaniBTreeSet<T> {
    items: [Option<T>; CAP],
    len: usize,
}

impl<T> Default for KaniBTreeSet<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: fmt::Debug> fmt::Debug for KaniBTreeSet<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_set().entries(self.iter()).finish()
    }
}

impl<T: PartialEq> PartialEq for KaniBTreeSet<T> {
    fn eq(&self, other: &Self) -> bool {
        if self.len != other.len {
            return false;
        }
        let mut i = 0;
        while i < self.len {
            if self.items[i] != other.items[i] {
                return false;
            }
            i += 1;
        }
        true
    }
}

impl<T: Eq> Eq for KaniBTreeSet<T> {}

impl<T: Hash> Hash for KaniBTreeSet<T> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.len.hash(state);
        for item in self.iter() {
            item.hash(state);
        }
    }
}

impl<T> KaniBTreeSet<T> {
    pub(crate) const fn new() -> Self {
        Self {
            items: [const { None }; CAP],
            len: 0,
        }
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = &T> {
        self.items[..self.len].iter().filter_map(Option::as_ref)
    }

    pub(crate) fn contains(&self, value: &T) -> bool
    where
        T: Ord,
    {
        let mut i = 0;
        while i < self.len {
            if let Some(ref cur) = self.items[i] {
                match cur.cmp(value) {
                    Ordering::Equal => return true,
                    Ordering::Greater => return false,
                    Ordering::Less => {},
                }
            }
            i += 1;
        }
        false
    }

    pub(crate) fn insert(&mut self, value: T) -> bool
    where
        T: Ord,
    {
        let mut pos = 0;
        while pos < self.len {
            if let Some(ref cur) = self.items[pos] {
                match cur.cmp(&value) {
                    Ordering::Equal => return false,
                    Ordering::Greater => break,
                    Ordering::Less => {},
                }
            }
            pos += 1;
        }
        assert!(self.len < CAP, "KaniBTreeSet exceeded bounded capacity");
        let mut j = self.len;
        while j > pos {
            self.items[j] = self.items[j - 1].take();
            j -= 1;
        }
        self.items[pos] = Some(value);
        self.len += 1;
        true
    }

    pub(crate) fn remove(&mut self, value: &T) -> bool
    where
        T: Ord,
    {
        let mut pos = 0;
        let mut found = false;
        while pos < self.len {
            if let Some(ref cur) = self.items[pos] {
                match cur.cmp(value) {
                    Ordering::Equal => {
                        found = true;
                        break;
                    },
                    Ordering::Greater => return false,
                    Ordering::Less => {},
                }
            }
            pos += 1;
        }
        if !found {
            return false;
        }
        self.items[pos] = None;
        let mut j = pos;
        while j + 1 < self.len {
            self.items[j] = self.items[j + 1].take();
            j += 1;
        }
        self.len -= 1;
        true
    }
}

impl<T: Ord> Extend<T> for KaniBTreeSet<T> {
    fn extend<I: IntoIterator<Item = T>>(&mut self, iter: I) {
        for item in iter {
            self.insert(item);
        }
    }
}

pub struct KaniBTreeSetIntoIter<T> {
    items: [Option<T>; CAP],
    idx: usize,
    len: usize,
}

impl<T> Iterator for KaniBTreeSetIntoIter<T> {
    type Item = T;

    fn next(&mut self) -> Option<Self::Item> {
        if self.idx >= self.len {
            return None;
        }
        let item = self.items[self.idx].take();
        self.idx += 1;
        item
    }
}

impl<T> IntoIterator for KaniBTreeSet<T> {
    type Item = T;
    type IntoIter = KaniBTreeSetIntoIter<T>;

    fn into_iter(self) -> Self::IntoIter {
        KaniBTreeSetIntoIter {
            items: self.items,
            idx: 0,
            len: self.len,
        }
    }
}

/// Fixed-capacity sorted-unique map matching the `BTreeMap` API used by
/// `wprsd`'s pure-Rust state machines.
#[derive(Clone)]
pub(crate) struct KaniBTreeMap<K, V> {
    entries: [Option<(K, V)>; CAP],
    len: usize,
}

impl<K, V> Default for KaniBTreeMap<K, V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K: fmt::Debug, V: fmt::Debug> fmt::Debug for KaniBTreeMap<K, V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_map()
            .entries(
                self.entries[..self.len]
                    .iter()
                    .filter_map(|e| e.as_ref().map(|(k, v)| (k, v))),
            )
            .finish()
    }
}

impl<K: PartialEq, V: PartialEq> PartialEq for KaniBTreeMap<K, V> {
    fn eq(&self, other: &Self) -> bool {
        if self.len != other.len {
            return false;
        }
        let mut i = 0;
        while i < self.len {
            if self.entries[i] != other.entries[i] {
                return false;
            }
            i += 1;
        }
        true
    }
}

impl<K: Eq, V: Eq> Eq for KaniBTreeMap<K, V> {}

impl<K: Hash, V: Hash> Hash for KaniBTreeMap<K, V> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.len.hash(state);
        for entry in &self.entries[..self.len] {
            if let Some((k, v)) = entry {
                k.hash(state);
                v.hash(state);
            }
        }
    }
}

pub(crate) struct KaniBTreeMapKeys<'a, K, V>(std::slice::Iter<'a, Option<(K, V)>>);

impl<'a, K, V> Iterator for KaniBTreeMapKeys<'a, K, V> {
    type Item = &'a K;

    fn next(&mut self) -> Option<Self::Item> {
        for entry in self.0.by_ref() {
            if let Some((k, _)) = entry {
                return Some(k);
            }
        }
        None
    }
}

pub(crate) struct KaniEntry<'a, K, V> {
    map: &'a mut KaniBTreeMap<K, V>,
    key: K,
}

impl<'a, K: Ord, V: Default> KaniEntry<'a, K, V> {
    pub(crate) fn or_default(self) -> &'a mut V {
        let mut pos = 0;
        while pos < self.map.len {
            if let Some((ref k, _)) = self.map.entries[pos] {
                match k.cmp(&self.key) {
                    Ordering::Equal => {
                        return &mut self.map.entries[pos].as_mut().unwrap().1;
                    },
                    Ordering::Greater => break,
                    Ordering::Less => {},
                }
            }
            pos += 1;
        }
        assert!(self.map.len < CAP, "KaniBTreeMap exceeded bounded capacity");
        let mut j = self.map.len;
        while j > pos {
            self.map.entries[j] = self.map.entries[j - 1].take();
            j -= 1;
        }
        self.map.entries[pos] = Some((self.key, V::default()));
        self.map.len += 1;
        &mut self.map.entries[pos].as_mut().unwrap().1
    }
}

impl<K, V> KaniBTreeMap<K, V> {
    pub(crate) const fn new() -> Self {
        Self {
            entries: [const { None }; CAP],
            len: 0,
        }
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    pub(crate) fn clear(&mut self) {
        let mut i = 0;
        while i < self.len {
            self.entries[i] = None;
            i += 1;
        }
        self.len = 0;
    }

    pub(crate) fn get(&self, key: &K) -> Option<&V>
    where
        K: Ord,
    {
        let mut i = 0;
        while i < self.len {
            if let Some((ref k, ref v)) = self.entries[i] {
                match k.cmp(key) {
                    Ordering::Equal => return Some(v),
                    Ordering::Greater => return None,
                    Ordering::Less => {},
                }
            }
            i += 1;
        }
        None
    }

    pub(crate) fn get_mut(&mut self, key: &K) -> Option<&mut V>
    where
        K: Ord,
    {
        let mut i = 0;
        while i < self.len {
            if let Some((ref k, _)) = self.entries[i] {
                match k.cmp(key) {
                    Ordering::Equal => return Some(&mut self.entries[i].as_mut().unwrap().1),
                    Ordering::Greater => return None,
                    Ordering::Less => {},
                }
            }
            i += 1;
        }
        None
    }

    pub(crate) fn insert(&mut self, key: K, value: V) -> Option<V>
    where
        K: Ord,
    {
        let mut pos = 0;
        while pos < self.len {
            if let Some((ref k, _)) = self.entries[pos] {
                match k.cmp(&key) {
                    Ordering::Equal => {
                        let (_, prev) = self.entries[pos].replace((key, value)).unwrap();
                        return Some(prev);
                    },
                    Ordering::Greater => break,
                    Ordering::Less => {},
                }
            }
            pos += 1;
        }
        assert!(self.len < CAP, "KaniBTreeMap exceeded bounded capacity");
        let mut j = self.len;
        while j > pos {
            self.entries[j] = self.entries[j - 1].take();
            j -= 1;
        }
        self.entries[pos] = Some((key, value));
        self.len += 1;
        None
    }

    pub(crate) fn remove(&mut self, key: &K) -> Option<V>
    where
        K: Ord,
    {
        let mut pos = 0;
        let mut found = false;
        while pos < self.len {
            if let Some((ref k, _)) = self.entries[pos] {
                match k.cmp(key) {
                    Ordering::Equal => {
                        found = true;
                        break;
                    },
                    Ordering::Greater => return None,
                    Ordering::Less => {},
                }
            }
            pos += 1;
        }
        if !found {
            return None;
        }
        let (_, removed) = self.entries[pos].take().unwrap();
        let mut j = pos;
        while j + 1 < self.len {
            self.entries[j] = self.entries[j + 1].take();
            j += 1;
        }
        self.len -= 1;
        Some(removed)
    }

    pub(crate) fn entry(&mut self, key: K) -> KaniEntry<'_, K, V>
    where
        K: Ord,
    {
        KaniEntry { map: self, key }
    }

    pub(crate) fn keys(&self) -> KaniBTreeMapKeys<'_, K, V> {
        KaniBTreeMapKeys(self.entries[..self.len].iter())
    }

    pub(crate) fn values(&self) -> impl Iterator<Item = &V> {
        self.entries[..self.len]
            .iter()
            .filter_map(|e| e.as_ref().map(|(_, v)| v))
    }

    pub(crate) fn retain<F>(&mut self, mut keep: F)
    where
        F: FnMut(&K, &mut V) -> bool,
    {
        let mut write = 0;
        let mut read = 0;
        while read < self.len {
            let mut entry = self.entries[read].take().unwrap();
            if keep(&entry.0, &mut entry.1) {
                self.entries[write] = Some(entry);
                write += 1;
            }
            read += 1;
        }
        self.len = write;
    }
}

#[kani::proof]
#[kani::unwind(6)]
fn verify_kani_btree_collections_sorted_unique_semantics() {
    let mut set = KaniBTreeSet::<u32>::new();
    let a: u32 = kani::any();
    let b: u32 = kani::any();
    assert!(set.insert(a));
    assert!(!set.insert(a));
    assert_eq!(set.insert(b), a != b);
    assert_eq!(set.len(), if a == b { 1 } else { 2 });
    assert!(set.contains(&a) && set.contains(&b));
    let mut iter = set.clone().into_iter();
    if a != b {
        assert_eq!(iter.next(), Some(a.min(b)));
        assert_eq!(iter.next(), Some(a.max(b)));
        assert_eq!(iter.next(), None);
    } else {
        assert_eq!(iter.next(), Some(a));
        assert_eq!(iter.next(), None);
    }
    assert!(set.remove(&a));
    assert!(!set.contains(&a));
    assert_eq!(set.contains(&b), a != b);

    let mut map = KaniBTreeMap::<u32, u8>::new();
    let v1: u8 = kani::any();
    let v2: u8 = kani::any();
    assert_eq!(map.insert(a, v1), None);
    assert_eq!(map.insert(b, v2), (a == b).then_some(v1));
    assert_eq!(map.get(&b), Some(&v2));
    assert_eq!(map.remove(&b), Some(v2));
    assert_eq!(map.get(&b), None);
}

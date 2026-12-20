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

//! Kani bounded model-checking proofs for session `BandDict` L2 slot refcount
//! conservation across server/client lockstep Define, pin, Retire,
//! L2 eviction, WAL `restore_l2_ref`, and in-band clear.

use super::ClientBandDict;
use super::ClientBandDictTable;
use super::ServerBandDictTable;
use super::ZstdDDict;
use crate::format::BandDictKind;
use crate::format::BandDictMeta;
use crate::format::BandDictOp;
use crate::format::EncodedBytes;
use crate::prelude::Result;

const KANI_DICT_CAP: usize = 2;

/// Zero-sized placeholder substituting `std::thread::JoinHandle<T>` inside
/// `PendingDictBuild` exclusively under `#[cfg(kani)]`, preventing `Drop` glue
/// from pulling `std::panicking::catch_unwind` into Kani's intrinsic lowering.
#[derive(Debug)]
pub(super) struct KaniJoinHandle<T>(std::marker::PhantomData<T>);

impl<T> KaniJoinHandle<T> {
    pub(super) fn join(self) -> Result<T, ()> {
        unreachable!("Kani does not spawn background dict build threads")
    }
}

/// Fixed-capacity stack map substituting `std::collections::HashMap`
/// exclusively under `#[cfg(kani)]` so `ServerBandDictTable` and
/// `ClientBandDictTable` run without `getrandom` or SipHash.
#[derive(Debug)]
pub(super) struct KaniDictMap<K, V> {
    slots: [Option<(K, V)>; KANI_DICT_CAP],
    len: usize,
}

impl<K, V> Default for KaniDictMap<K, V> {
    fn default() -> Self {
        Self {
            slots: [const { None }; KANI_DICT_CAP],
            len: 0,
        }
    }
}

pub(super) struct KaniDictEntry<'a, K, V> {
    map: &'a mut KaniDictMap<K, V>,
    key: K,
}

impl<'a, K: Eq, V: Default> KaniDictEntry<'a, K, V> {
    pub(super) fn or_default(self) -> &'a mut V {
        let mut idx = 0;
        while idx < self.map.len {
            if matches!(&self.map.slots[idx], Some((k, _)) if *k == self.key) {
                return &mut self.map.slots[idx].as_mut().unwrap().1;
            }
            idx += 1;
        }
        assert!(
            self.map.len < KANI_DICT_CAP,
            "KaniDictMap capacity exceeded ({KANI_DICT_CAP})"
        );
        let pos = self.map.len;
        self.map.slots[pos] = Some((self.key, V::default()));
        self.map.len += 1;
        &mut self.map.slots[pos].as_mut().unwrap().1
    }
}

impl<K: Eq, V> KaniDictMap<K, V> {
    pub(super) fn new() -> Self {
        Self::default()
    }

    pub(super) fn len(&self) -> usize {
        self.len
    }

    pub(super) fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub(super) fn contains_key(&self, key: &K) -> bool {
        if self.len > 0 && matches!(&self.slots[0], Some((k, _)) if k == key) {
            return true;
        }
        if self.len > 1 && matches!(&self.slots[1], Some((k, _)) if k == key) {
            return true;
        }
        false
    }

    pub(super) fn get(&self, key: &K) -> Option<&V> {
        if self.len > 0
            && let Some((k, v)) = &self.slots[0]
            && k == key
        {
            return Some(v);
        }
        if self.len > 1
            && let Some((k, v)) = &self.slots[1]
            && k == key
        {
            return Some(v);
        }
        None
    }

    pub(super) fn get_mut(&mut self, key: &K) -> Option<&mut V> {
        if self.len > 0 && matches!(&self.slots[0], Some((k, _)) if k == key) {
            return Some(&mut self.slots[0].as_mut().unwrap().1);
        }
        if self.len > 1 && matches!(&self.slots[1], Some((k, _)) if k == key) {
            return Some(&mut self.slots[1].as_mut().unwrap().1);
        }
        None
    }

    pub(super) fn insert(&mut self, key: K, value: V) -> Option<V> {
        if self.len > 0 && matches!(&self.slots[0], Some((k, _)) if *k == key) {
            return Some(std::mem::replace(
                &mut self.slots[0].as_mut().unwrap().1,
                value,
            ));
        }
        if self.len > 1 && matches!(&self.slots[1], Some((k, _)) if *k == key) {
            return Some(std::mem::replace(
                &mut self.slots[1].as_mut().unwrap().1,
                value,
            ));
        }
        assert!(
            self.len < KANI_DICT_CAP,
            "KaniDictMap capacity exceeded ({KANI_DICT_CAP})"
        );
        let pos = self.len;
        self.slots[pos] = Some((key, value));
        self.len += 1;
        None
    }

    pub(super) fn remove(&mut self, key: &K) -> Option<V> {
        if self.len > 0 && matches!(&self.slots[0], Some((k, _)) if k == key) {
            let removed = self.slots[0].take().map(|(_, v)| v);
            if self.len == 2 {
                self.slots[0] = self.slots[1].take();
            }
            self.len -= 1;
            return removed;
        }
        if self.len > 1 && matches!(&self.slots[1], Some((k, _)) if k == key) {
            let removed = self.slots[1].take().map(|(_, v)| v);
            self.len -= 1;
            return removed;
        }
        None
    }

    pub(super) fn clear(&mut self) {
        self.slots[0] = None;
        self.slots[1] = None;
        self.len = 0;
    }

    pub(super) fn iter(&self) -> impl Iterator<Item = (&K, &V)> {
        self.slots[..self.len].iter().map(|slot| {
            let (k, v) = slot.as_ref().unwrap();
            (k, v)
        })
    }

    pub(super) fn values(&self) -> impl Iterator<Item = &V> {
        self.slots[..self.len]
            .iter()
            .map(|slot| &slot.as_ref().unwrap().1)
    }

    pub(super) fn values_mut(&mut self) -> impl Iterator<Item = &mut V> {
        self.slots[..self.len]
            .iter_mut()
            .map(|slot| &mut slot.as_mut().unwrap().1)
    }

    pub(super) fn entry(&mut self, key: K) -> KaniDictEntry<'_, K, V> {
        KaniDictEntry { map: self, key }
    }
}

impl<'a, K: Eq, V> IntoIterator for &'a KaniDictMap<K, V> {
    type Item = (&'a K, &'a V);
    type IntoIter = std::iter::Map<
        std::slice::Iter<'a, Option<(K, V)>>,
        fn(&'a Option<(K, V)>) -> (&'a K, &'a V),
    >;

    fn into_iter(self) -> Self::IntoIter {
        fn unwrap_ref<K, V>(slot: &Option<(K, V)>) -> (&K, &V) {
            let (k, v) = slot.as_ref().unwrap();
            (k, v)
        }
        self.slots[..self.len].iter().map(unwrap_ref)
    }
}

#[allow(dead_code)]
fn stub_backtrace_fmt(
    _: &std::backtrace::Backtrace,
    _: &mut std::fmt::Formatter<'_>,
) -> std::fmt::Result {
    Ok(())
}

#[allow(dead_code)]
fn stub_fmt_format(_: std::fmt::Arguments<'_>) -> String {
    String::new()
}

#[allow(dead_code)]
fn stub_anyhow_drop(_: &mut anyhow::Error) {}

fn assert_dict_tables_in_lockstep(
    srv: &ServerBandDictTable,
    cli: &ClientBandDictTable,
    slot_dicts: &[u32; 2],
) {
    assert_eq!(srv.active_count(), cli.active_count());
    assert_eq!(srv.live_count(), cli.live_count());
    for dict_id in [1u32, 2u32] {
        let expected_refs = slot_dicts.iter().filter(|&&d| d == dict_id).count() as u32;
        assert_eq!(srv.l2_refcount(dict_id), expected_refs);
        assert_eq!(cli.l2_refcount(dict_id), expected_refs);
        if expected_refs > 0 {
            assert!(cli.get_live(dict_id).is_some());
        }
    }
}

#[allow(dead_code)]
fn stub_client_band_dict_from_wire(
    meta: BandDictMeta,
    _kind: BandDictKind,
    _data: &EncodedBytes,
) -> Result<ClientBandDict> {
    meta.validate()?;
    Ok(ClientBandDict {
        meta,
        ddict: ZstdDDict::new_for_kani(1),
    })
}

#[kani::proof]
#[kani::unwind(4)]
#[kani::stub(
    std::backtrace::Backtrace::capture,
    std::backtrace::Backtrace::disabled
)]
#[kani::stub(<std::backtrace::Backtrace as std::fmt::Display>::fmt, stub_backtrace_fmt)]
#[kani::stub(<std::backtrace::Backtrace as std::fmt::Debug>::fmt, stub_backtrace_fmt)]
#[kani::stub(std::fmt::format, stub_fmt_format)]
#[kani::stub(<anyhow::Error as std::ops::Drop>::drop, stub_anyhow_drop)]
#[kani::stub(ClientBandDict::from_wire, stub_client_band_dict_from_wire)]
fn verify_band_dict_define_pin_retire_and_reap_lockstep() {
    let mut srv = ServerBandDictTable::new();
    let mut cli = ClientBandDictTable::new();
    let meta = BandDictMeta {
        dict_bg: [0, 0, 0],
        dict_pad_h: 0,
    };

    // 1. Define dicts 1 and 2 on both server and client.
    srv.insert_active_for_kani(1);
    srv.insert_active_for_kani(2);
    let define_ops = [
        BandDictOp::Define {
            dict_id: 1,
            kind: BandDictKind::RawContent,
            meta,
            data: EncodedBytes::Uncompressed(vec![1u8]),
        },
        BandDictOp::Define {
            dict_id: 2,
            kind: BandDictKind::RawContent,
            meta,
            data: EncodedBytes::Uncompressed(vec![2u8]),
        },
    ];
    cli.apply_ops(&define_ops).unwrap();
    std::mem::forget(define_ops);

    // 2. Pin 2 symbolic L2 slots (`0` = stateless, `1` = dict 1, `2` = dict 2).
    let d0 = u32::from(kani::any::<u8>() % 3);
    let d1 = u32::from(kani::any::<u8>() % 3);
    let mut slot_dicts = [d0, d1];
    if d0 != 0 {
        srv.inc_l2_ref(d0);
        cli.inc_l2_ref(d0);
    }
    if d1 != 0 {
        srv.inc_l2_ref(d1);
        cli.inc_l2_ref(d1);
    }
    assert_dict_tables_in_lockstep(&srv, &cli, &slot_dicts);

    // 3. Optionally retire dict 1 on both sides while potentially pinned by L2.
    let retired_1: bool = kani::any();
    if retired_1 {
        assert!(srv.retire_for_kani(1));
        cli.apply_ops(&[BandDictOp::Retire { dict_id: 1 }]).unwrap();
        assert!(cli.get_active(1).is_none());
        assert_eq!(cli.get_live(1).is_some(), srv.l2_refcount(1) > 0);
        assert!(cli.apply_ops(&[BandDictOp::Retire { dict_id: 1 }]).is_err());
    }
    assert_dict_tables_in_lockstep(&srv, &cli, &slot_dicts);

    // 4. Evict both L2 slots; any retired dict must be reaped immediately once
    // its last L2 pin drops.
    if slot_dicts[0] != 0 {
        srv.dec_l2_ref(slot_dicts[0]);
        cli.dec_l2_ref(slot_dicts[0]);
        slot_dicts[0] = 0;
    }
    if slot_dicts[1] != 0 {
        srv.dec_l2_ref(slot_dicts[1]);
        cli.dec_l2_ref(slot_dicts[1]);
        slot_dicts[1] = 0;
    }
    assert_dict_tables_in_lockstep(&srv, &cli, &slot_dicts);
    if retired_1 {
        assert_eq!(srv.live_count(), 1);
        assert_eq!(cli.live_count(), 1);
        assert!(cli.get_live(1).is_none());
    }
    std::mem::forget(srv);
    std::mem::forget(cli);
}

#[kani::proof]
#[kani::unwind(4)]
#[kani::stub(
    std::backtrace::Backtrace::capture,
    std::backtrace::Backtrace::disabled
)]
#[kani::stub(<std::backtrace::Backtrace as std::fmt::Display>::fmt, stub_backtrace_fmt)]
#[kani::stub(<std::backtrace::Backtrace as std::fmt::Debug>::fmt, stub_backtrace_fmt)]
#[kani::stub(std::fmt::format, stub_fmt_format)]
#[kani::stub(<anyhow::Error as std::ops::Drop>::drop, stub_anyhow_drop)]
#[kani::stub(ClientBandDict::from_wire, stub_client_band_dict_from_wire)]
fn verify_band_dict_wal_restore_l2_ref_and_clear() {
    let mut srv = ServerBandDictTable::new();
    let mut cli = ClientBandDictTable::new();
    let meta = BandDictMeta {
        dict_bg: [0, 0, 0],
        dict_pad_h: 0,
    };

    srv.insert_active_for_kani(1);
    srv.insert_active_for_kani(2);
    let define_ops = [
        BandDictOp::Define {
            dict_id: 1,
            kind: BandDictKind::RawContent,
            meta,
            data: EncodedBytes::Uncompressed(vec![1u8]),
        },
        BandDictOp::Define {
            dict_id: 2,
            kind: BandDictKind::RawContent,
            meta,
            data: EncodedBytes::Uncompressed(vec![2u8]),
        },
    ];
    cli.apply_ops(&define_ops).unwrap();
    std::mem::forget(define_ops);

    let retired_first: bool = kani::any();
    if retired_first {
        assert!(srv.retire_for_kani(1));
        assert_eq!(srv.live_count(), 1);
        assert_eq!(srv.active_count(), 1);
    }
    // `restore_l2_ref(1)` either increments an existing entry or resurrects a
    // retired+reaped entry as retired (`active == false`, `l2_refs == 1`).
    srv.restore_l2_ref(1);
    assert_eq!(srv.l2_refcount(1), 1);
    assert_eq!(srv.live_count(), 2);
    assert_eq!(srv.active_count(), if retired_first { 1 } else { 2 });

    srv.dec_l2_ref(1);
    assert_eq!(srv.l2_refcount(1), 0);
    assert_eq!(srv.live_count(), if retired_first { 1 } else { 2 });

    srv.clear();
    cli.clear();
    assert_eq!(srv.active_count(), 0);
    assert_eq!(srv.live_count(), 0);
    assert_eq!(cli.active_count(), 0);
    assert_eq!(cli.live_count(), 0);
    std::mem::forget(srv);
    std::mem::forget(cli);
}

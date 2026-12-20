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

//! Kani bounded model-checking proofs for `SerialMap` `u32::MAX -> 0`
//! wraparound pruning arithmetic and per-client `(ClientId, SerialKind)`
//! ownership isolation.

use smithay::utils::Serial;
use wprs_protocol::serialization::ClientId;

use super::SerialEntry;
use super::SerialKind;
use super::SerialMap;

fn any_serial_kind() -> SerialKind {
    match kani::any::<u8>() % 18 {
        0 => SerialKind::PointerEnter,
        1 => SerialKind::PointerLeave,
        2 => SerialKind::PointerButtonPress,
        3 => SerialKind::PointerButtonRelease,
        4 => SerialKind::PointerGesture,
        5 => SerialKind::KeyboardEnter,
        6 => SerialKind::KeyboardLeave,
        7 => SerialKind::KeyboardKey,
        8 => SerialKind::TouchDown,
        9 => SerialKind::TouchUp,
        10 => SerialKind::DataDeviceEnter,
        11 => SerialKind::TabletToolProximity,
        12 => SerialKind::TabletToolDown,
        13 => SerialKind::TabletToolButton,
        14 => SerialKind::TabletPadEnter,
        15 => SerialKind::TabletPadLeave,
        16 => SerialKind::TabletPadModeSwitch,
        _ => SerialKind::Configure,
    }
}

#[kani::proof]
fn verify_serial_map_wraparound_pruning_arithmetic() {
    let last_serial: u32 = kani::any();
    let age: u32 = kani::any();
    let key = last_serial.wrapping_sub(age);

    // Exact pruning predicate from `SerialMap::prune`:
    // `self.last_serial.wrapping_sub(k) < Self::PRUNE_AGE`.
    let retained = last_serial.wrapping_sub(key) < SerialMap::PRUNE_AGE;

    if age < SerialMap::PRUNE_AGE {
        assert!(retained);
    } else {
        assert!(!retained);
    }

    // Explicitly verify wraparound across `u32::MAX -> 0`: advancing by
    // `delta <= PRUNE_AGE - 1` from any `start` retains `start`, while
    // advancing by `PRUNE_AGE..=PRUNE_THRESHOLD` evicts `start`.
    let start: u32 = kani::any();
    let delta: u32 = kani::any();
    kani::assume(delta <= SerialMap::PRUNE_THRESHOLD as u32);
    let after = start.wrapping_add(delta);
    assert_eq!(
        after.wrapping_sub(start) < SerialMap::PRUNE_AGE,
        delta < SerialMap::PRUNE_AGE
    );
}

#[kani::proof]
#[kani::unwind(6)]
fn verify_serial_map_client_ownership_kind_isolation_and_wrap_eviction() {
    let mut map = SerialMap::new();

    let c1 = ClientId(kani::any());
    let c2 = ClientId(kani::any());
    kani::assume(c1 != c2);

    let k1 = any_serial_kind();
    let k2 = any_serial_kind();
    let expected_kind = any_serial_kind();
    let host1: u32 = kani::any();
    let host2: u32 = kani::any();

    // Exercise wraparound across `u32::MAX -> 0` as well as arbitrary distinct
    // serials.
    let base: u32 = if kani::any() { u32::MAX } else { kani::any() };
    let s1 = Serial::from(base);
    let s2 = Serial::from(base.wrapping_add(1));

    map.insert_mapped(s1, c1, k1, host1);
    map.insert_mapped(s2, c2, k2, host2);

    // Strict client ownership isolation: `c2` can never read `c1`'s serial,
    // and `c1` can never read `c2`'s serial.
    assert_eq!(map.get_for_client(s1, c2), None);
    assert_eq!(map.get_for_client(s2, c1), None);
    assert_eq!(
        map.get_for_client(s1, c1),
        Some(SerialEntry {
            host_serial: host1,
            client: c1,
            kind: k1,
        })
    );
    assert_eq!(
        map.get_for_client(s2, c2),
        Some(SerialEntry {
            host_serial: host2,
            client: c2,
            kind: k2,
        })
    );

    // Combined `(client, kind)` check rejects both cross-client and mismatched
    // `SerialKind` lookups.
    let lookup_owned = |m: &SerialMap, serial: Serial, client: ClientId, kind: SerialKind| {
        m.get_for_client(serial, client)
            .filter(|entry| entry.kind == kind)
    };
    assert_eq!(lookup_owned(&map, s1, c2, k1), None);
    assert_eq!(lookup_owned(&map, s1, c2, expected_kind), None);
    if expected_kind != k1 {
        assert_eq!(lookup_owned(&map, s1, c1, expected_kind), None);
    } else {
        assert!(lookup_owned(&map, s1, c1, expected_kind).is_some());
    }

    // `SerialKind` authorization predicates never admit leave/configure/DnD
    // enter serials for activation or grabs.
    if matches!(
        k1,
        SerialKind::PointerLeave
            | SerialKind::KeyboardLeave
            | SerialKind::DataDeviceEnter
            | SerialKind::TabletPadLeave
            | SerialKind::Configure
    ) {
        assert!(!k1.is_activation_input());
        assert!(!k1.is_interactive_grab());
        assert!(!k1.is_popup_or_menu_grab());
    }

    // Re-issuing wrapped serial `s1` to `c2` atomically evicts `c1`'s claim:
    // no dual ownership can remain.
    let host3: u32 = kani::any();
    map.insert_mapped(s1, c2, expected_kind, host3);
    assert_eq!(map.get_for_client(s1, c1), None);
    assert_eq!(
        map.get_for_client(s1, c2),
        Some(SerialEntry {
            host_serial: host3,
            client: c2,
            kind: expected_kind,
        })
    );

    map.clear();
    assert_eq!(map.get_entry(s1), None);
    assert_eq!(map.get_entry(s2), None);
}

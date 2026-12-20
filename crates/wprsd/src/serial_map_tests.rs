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

use smithay::utils::Serial;
use wprs_protocol::serialization::ClientId;

use super::*;

#[test]
fn test_serial_map_get_is_nondestructive() {
    let mut map = SerialMap::new();
    let c1 = ClientId(1);
    let c2 = ClientId(2);
    let s1 = map.insert(c1, SerialKind::PointerButtonPress, 42);
    let s2 = map.insert(c2, SerialKind::KeyboardKey, 99);

    assert_eq!(
        map.get_for_client(s1, c1),
        Some(SerialEntry {
            host_serial: 42,
            client: c1,
            kind: SerialKind::PointerButtonPress,
        })
    );
    assert_eq!(map.get_for_client(s1, c1).map(|e| e.host_serial), Some(42));
    assert_eq!(map.get_for_client(s1, c2), None);
    assert_eq!(map.get_for_client(s2, c1), None);
    assert_eq!(
        map.get_for_client(s2, c2),
        Some(SerialEntry {
            host_serial: 99,
            client: c2,
            kind: SerialKind::KeyboardKey,
        })
    );
    assert_eq!(
        map.get_entry(Serial::from(u32::from(s2).wrapping_add(1000))),
        None
    );
    map.clear();
    assert_eq!(map.get_entry(s1), None);
    assert_eq!(map.get_entry(s2), None);
}

#[test]
fn test_serial_map_prune_monotonic() {
    let mut map = SerialMap::new();
    let client = ClientId(7);
    let threshold = SerialMap::PRUNE_THRESHOLD as u32;
    let prune_age = SerialMap::PRUNE_AGE;

    for s in 1..=threshold {
        map.insert_with_server_serial(s, client, SerialKind::PointerEnter, s + 10_000);
    }
    assert_eq!(map.map.len(), SerialMap::PRUNE_THRESHOLD);
    assert_eq!(
        map.get_for_client(Serial::from(1), client)
            .map(|e| e.host_serial),
        Some(10_001)
    );

    let last = threshold + 1;
    let ret = map.insert_with_server_serial(last, client, SerialKind::PointerEnter, last + 10_000);
    assert_eq!(ret, Serial::from(last));
    assert_eq!(map.map.len(), prune_age as usize);

    let oldest_kept = last - (prune_age - 1);
    let newest_pruned = last - prune_age;
    assert_eq!(
        map.get_entry(Serial::from(oldest_kept))
            .map(|e| e.host_serial),
        Some(oldest_kept + 10_000)
    );
    assert_eq!(map.get_entry(Serial::from(newest_pruned)), None);
    assert_eq!(map.get_entry(Serial::from(1)), None);
    assert_eq!(
        map.get_entry(Serial::from(last)).map(|e| e.host_serial),
        Some(last + 10_000)
    );

    for s in 1..=last {
        let expected = (last - s < prune_age).then_some(s + 10_000);
        assert_eq!(
            map.get_entry(Serial::from(s)).map(|e| e.host_serial),
            expected
        );
    }
}

#[test]
fn test_serial_map_prune_wraparound_at_zero() {
    let mut map = SerialMap::new();
    let client = ClientId(3);
    let threshold = SerialMap::PRUNE_THRESHOLD as u32;
    let prune_age = SerialMap::PRUNE_AGE;
    let start = u32::MAX - (threshold - 1);

    for offset in 0..threshold {
        let s = start.wrapping_add(offset);
        map.insert_with_server_serial(s, client, SerialKind::TouchDown, offset);
    }
    assert_eq!(map.map.len(), SerialMap::PRUNE_THRESHOLD);
    assert_eq!(
        map.get_entry(Serial::from(start)).map(|e| e.host_serial),
        Some(0)
    );
    assert_eq!(
        map.get_entry(Serial::from(u32::MAX)).map(|e| e.host_serial),
        Some(threshold - 1)
    );

    // Wrapping past `u32::MAX` to `last_serial == 0` triggers prune.
    let ret = map.insert_with_server_serial(0, client, SerialKind::TouchDown, threshold);
    assert_eq!(ret, Serial::from(0));
    assert_eq!(map.map.len(), prune_age as usize);

    let oldest_kept = 0u32.wrapping_sub(prune_age - 1);
    let newest_pruned = 0u32.wrapping_sub(prune_age);
    assert_eq!(
        map.get_entry(Serial::from(0)).map(|e| e.host_serial),
        Some(threshold)
    );
    assert_eq!(
        map.get_entry(Serial::from(u32::MAX)).map(|e| e.host_serial),
        Some(threshold - 1)
    );
    assert_eq!(
        map.get_entry(Serial::from(oldest_kept))
            .map(|e| e.host_serial),
        Some(threshold - (prune_age - 1))
    );
    assert_eq!(map.get_entry(Serial::from(newest_pruned)), None);
    assert_eq!(map.get_entry(Serial::from(start)), None);

    for offset in 0..=threshold {
        let s = start.wrapping_add(offset);
        let expected = (0u32.wrapping_sub(s) < prune_age).then_some(offset);
        assert_eq!(
            map.get_entry(Serial::from(s)).map(|e| e.host_serial),
            expected
        );
    }
}

#[test]
fn test_serial_map_prune_wraparound_post_zero_evicts_stale_pre_wrap() {
    let mut map = SerialMap::new();
    let client = ClientId(9);
    let threshold = SerialMap::PRUNE_THRESHOLD as u32;
    let prune_age = SerialMap::PRUNE_AGE;
    let post_zero = prune_age / 2;
    let start = post_zero.wrapping_sub(threshold);

    // Insert `threshold + 1` consecutive wrapping serials ending at `post_zero`.
    for offset in 0..=threshold {
        let s = start.wrapping_add(offset);
        map.insert_with_server_serial(s, client, SerialKind::KeyboardEnter, offset);
    }
    assert_eq!(map.map.len(), prune_age as usize);

    let oldest_kept = post_zero.wrapping_sub(prune_age - 1);
    let newest_pruned = post_zero.wrapping_sub(prune_age);
    assert_eq!(
        map.get_entry(Serial::from(post_zero))
            .map(|e| e.host_serial),
        Some(threshold)
    );
    assert_eq!(
        map.get_entry(Serial::from(0)).map(|e| e.host_serial),
        Some(threshold - post_zero)
    );
    assert_eq!(
        map.get_entry(Serial::from(u32::MAX)).map(|e| e.host_serial),
        Some(threshold - post_zero - 1)
    );
    assert_eq!(
        map.get_entry(Serial::from(oldest_kept))
            .map(|e| e.host_serial),
        Some(threshold - (prune_age - 1))
    );
    assert_eq!(map.get_entry(Serial::from(newest_pruned)), None);
    assert_eq!(map.get_entry(Serial::from(start)), None);

    // Advance past `PRUNE_AGE` to trigger a second prune and confirm every
    // pre-wrap entry near `u32::MAX` is evicted.
    let second_last = post_zero + (threshold - prune_age) + 1;
    for s in (post_zero + 1)..=second_last {
        map.insert_with_server_serial(s, client, SerialKind::KeyboardEnter, s + 50_000);
    }
    assert_eq!(map.map.len(), prune_age as usize);
    assert_eq!(map.get_entry(Serial::from(u32::MAX)), None);
    assert_eq!(map.get_entry(Serial::from(oldest_kept)), None);
    assert_eq!(map.get_entry(Serial::from(0)), None);
    assert_eq!(map.get_entry(Serial::from(second_last - prune_age)), None);
    for s in (second_last - (prune_age - 1))..=second_last {
        assert_eq!(
            map.get_entry(Serial::from(s)).map(|e| e.host_serial),
            Some(s + 50_000)
        );
    }
}

#[test]
fn test_serial_kind_classification() {
    assert!(SerialKind::PointerButtonPress.is_interactive_grab());
    assert!(SerialKind::TouchDown.is_interactive_grab());
    assert!(SerialKind::TabletToolDown.is_interactive_grab());
    assert!(!SerialKind::PointerEnter.is_interactive_grab());
    assert!(!SerialKind::KeyboardKey.is_interactive_grab());
    assert!(!SerialKind::PointerLeave.is_interactive_grab());
    assert!(SerialKind::KeyboardKey.is_popup_or_menu_grab());
    assert!(!SerialKind::PointerEnter.is_popup_or_menu_grab());
    assert!(!SerialKind::DataDeviceEnter.is_activation_input());
    assert!(!SerialKind::PointerLeave.is_activation_input());
    assert!(!SerialKind::KeyboardLeave.is_activation_input());
    assert!(!SerialKind::TabletPadLeave.is_activation_input());
    assert!(SerialKind::PointerEnter.is_activation_input());
}

#[test]
fn test_serial_map_insert_mapped_configure_serial() {
    let mut map = SerialMap::new();
    let c1 = ClientId(10);
    let c2 = ClientId(20);
    let server_serial = Serial::from(512);
    map.insert_mapped(server_serial, c1, SerialKind::Configure, 9001);

    assert_eq!(
        map.get_for_client(server_serial, c1),
        Some(SerialEntry {
            host_serial: 9001,
            client: c1,
            kind: SerialKind::Configure,
        })
    );
    assert_eq!(map.get_for_client(server_serial, c2), None);
    assert!(!SerialKind::Configure.is_interactive_grab());
    assert!(!SerialKind::Configure.is_popup_or_menu_grab());
}

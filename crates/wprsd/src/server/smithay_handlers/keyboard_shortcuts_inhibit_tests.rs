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

use wprs_proto::serialization::ClientId;

use super::*;

fn cs(client: u64, surface: u64) -> ClientSurface {
    ClientSurface {
        client: ClientId(client),
        surface: WlSurfaceId(surface),
    }
}

#[test]
fn test_registry_already_inhibited_and_coexistence_with_xwayland_grabs() {
    let mut reg: KeyboardShortcutsInhibitRegistry<u32, u32> =
        KeyboardShortcutsInhibitRegistry::new();
    let s1 = cs(1, 10);

    // First inhibitor transitions 0 -> 1.
    let (h1, out1) = reg.create_inhibitor(s1, 101, false).unwrap();
    assert_eq!(
        out1,
        InsertInhibitorOutcome {
            send_inhibit: true,
            activate_immediately: false,
        }
    );
    assert!(reg.has_shortcut_inhibitor(s1.surface));
    assert!(reg.is_surface_inhibited(s1.surface));
    assert_eq!(reg.inhibited_surface_count(), 1);
    assert_eq!(reg.inhibitor_count(), 1);
    assert_eq!(reg.grab_count(), 0);

    // Duplicate shortcut inhibitor on the same surface is rejected with AlreadyInhibited.
    assert_eq!(
        reg.create_inhibitor(s1, 102, false),
        Err(AlreadyInhibitedError)
    );
    assert_eq!(reg.inhibitor_count(), 1);

    // Coexisting XWayland grabs on the same surface are allowed and do not
    // re-emit wire inhibition (1 -> 2 -> 3).
    let (g1, g1_wire) = reg.create_grab(s1, 201);
    let (g2, g2_wire) = reg.create_grab(s1, 202);
    assert!(!g1_wire);
    assert!(!g2_wire);
    assert_eq!(reg.inhibited_surface_count(), 1);
    assert_eq!(reg.grab_count(), 2);

    // Host activation marks the live inhibitor active and caches `host_active`.
    assert_eq!(
        reg.on_host_event(
            KeyboardShortcutsInhibitEvent {
                surface: s1,
                active: true,
            },
            false,
        ),
        Some((101, true))
    );
    assert!(reg.is_inhibitor_active(s1.surface));

    // Destroying the shortcut inhibitor while grabs remain does NOT uninhibit
    // on the wire (3 -> 2), and frees the shortcut-inhibitor slot.
    assert_eq!(reg.destroy_inhibitor(h1), None);
    assert_eq!(reg.destroy_inhibitor(h1), None);
    assert!(!reg.has_shortcut_inhibitor(s1.surface));
    assert!(reg.is_surface_inhibited(s1.surface));
    assert_eq!(reg.inhibitor_count(), 0);
    assert_eq!(reg.grab_count(), 2);

    // Creating a new shortcut inhibitor while `host_active == true` (via the
    // surviving grabs) activates it immediately without re-sending wire inhibit.
    let (h2, out2) = reg.create_inhibitor(s1, 103, false).unwrap();
    assert_eq!(
        out2,
        InsertInhibitorOutcome {
            send_inhibit: false,
            activate_immediately: true,
        }
    );
    assert!(reg.is_inhibitor_active(s1.surface));

    // Destroying both grabs while `h2` survives keeps inhibition alive;
    // destroying `h2` finally transitions 1 -> 0.
    assert_eq!(reg.destroy_grab(g1), None);
    assert_eq!(reg.destroy_grab(g1), None);
    assert_eq!(reg.destroy_grab(g2), None);
    assert_eq!(reg.grab_count(), 0);
    assert_eq!(reg.destroy_inhibitor(h2), Some(s1));
    assert_eq!(reg.inhibited_surface_count(), 0);
    assert_eq!(reg.inhibitor_count(), 0);
}

#[test]
fn test_registry_grab_first_then_host_active_then_inhibitor_and_dedup() {
    let mut reg: KeyboardShortcutsInhibitRegistry<u32, u32> =
        KeyboardShortcutsInhibitRegistry::new();
    let s1 = cs(2, 20);

    // XWayland grab starts inhibition (0 -> 1).
    let (g1, g1_wire) = reg.create_grab(s1, 301);
    assert!(g1_wire);

    // Host reports active while only a grab exists: no inhibitor resource to
    // notify yet, but `host_active` is recorded.
    assert_eq!(
        reg.on_host_event(
            KeyboardShortcutsInhibitEvent {
                surface: s1,
                active: true,
            },
            false,
        ),
        None
    );

    // While session-locked, a new inhibitor must NOT activate immediately.
    let (h_locked, out_locked) = reg.create_inhibitor(s1, 401, true).unwrap();
    assert_eq!(
        out_locked,
        InsertInhibitorOutcome {
            send_inhibit: false,
            activate_immediately: false,
        }
    );
    assert!(!reg.is_inhibitor_active(s1.surface));
    assert_eq!(reg.destroy_inhibitor(h_locked), None);

    // When unlocked, creating an inhibitor picks up `host_active == true`.
    let (h1, out1) = reg.create_inhibitor(s1, 402, false).unwrap();
    assert!(out1.activate_immediately);
    assert!(!out1.send_inhibit);

    // Duplicate `active: true` is deduplicated.
    assert_eq!(
        reg.on_host_event(
            KeyboardShortcutsInhibitEvent {
                surface: s1,
                active: true,
            },
            false,
        ),
        None
    );

    // Mismatched ClientId is ignored.
    assert_eq!(
        reg.on_host_event(
            KeyboardShortcutsInhibitEvent {
                surface: cs(99, 20),
                active: false,
            },
            false,
        ),
        None
    );
    assert!(reg.is_inhibitor_active(s1.surface));

    // `active: false` transitions active -> inactive once; duplicate is ignored.
    assert_eq!(
        reg.on_host_event(
            KeyboardShortcutsInhibitEvent {
                surface: s1,
                active: false,
            },
            false,
        ),
        Some((402, false))
    );
    assert_eq!(
        reg.on_host_event(
            KeyboardShortcutsInhibitEvent {
                surface: s1,
                active: false,
            },
            false,
        ),
        None
    );

    // `active: true` while `session_locked == true` is suppressed.
    assert_eq!(
        reg.on_host_event(
            KeyboardShortcutsInhibitEvent {
                surface: s1,
                active: true,
            },
            true,
        ),
        None
    );
    assert!(!reg.is_inhibitor_active(s1.surface));

    assert_eq!(reg.destroy_inhibitor(h1), None);
    assert_eq!(reg.destroy_grab(g1), Some(s1));
}

#[test]
fn test_registry_deactivate_all_surface_destroy_and_resync_pruning() {
    let mut reg: KeyboardShortcutsInhibitRegistry<(u32, bool), (u32, bool)> =
        KeyboardShortcutsInhibitRegistry::new();
    let s1 = cs(2, 30);
    let s2 = cs(1, 10);
    let s3 = cs(1, 20);
    let s4 = cs(3, 40);

    let (h1, _) = reg.create_inhibitor(s1, (1, true), false).unwrap();
    let (h2, _) = reg.create_inhibitor(s2, (2, true), false).unwrap();
    let (_h3, _) = reg.create_inhibitor(s3, (3, false), false).unwrap();
    let (g4, _) = reg.create_grab(s4, (4, true));
    let (_g2_dead, _) = reg.create_grab(s2, (5, false));

    // Activate only `s1` and `s4` (`s2` and `s3` stay inactive).
    assert_eq!(
        reg.on_host_event(
            KeyboardShortcutsInhibitEvent {
                surface: s1,
                active: true,
            },
            false,
        ),
        Some(((1, true), true))
    );
    assert_eq!(
        reg.on_host_event(
            KeyboardShortcutsInhibitEvent {
                surface: s4,
                active: true,
            },
            false,
        ),
        None
    );

    // `deactivate_all` emits inactive ONLY for previously-active inhibitors
    // (`s1`), and also clears `s4`'s cached `host_active`.
    assert_eq!(reg.deactivate_all(), vec![(1, true)]);
    assert!(!reg.is_inhibitor_active(s1.surface));
    assert!(reg.deactivate_all().is_empty());

    // Creating an inhibitor on `s4` after `deactivate_all` starts inactive.
    let (h4, out4) = reg.create_inhibitor(s4, (6, true), false).unwrap();
    assert!(!out4.activate_immediately);
    assert_eq!(reg.destroy_inhibitor(h4), None);

    // Surface destruction clears both inhibitor and grabs; subsequent destroys
    // of removed handles are no-ops.
    assert_eq!(reg.on_surface_destroyed(s1.surface), Some(s1));
    assert_eq!(reg.on_surface_destroyed(s1.surface), None);
    assert_eq!(reg.destroy_inhibitor(h1), None);

    // Reconnect resync prunes dead surfaces (`s4` surface dead -> pruned),
    // dead inhibitors (`s3` resource dead -> pruned), and dead grabs (`g2_dead`
    // pruned while `h2` stays alive), returning deterministic `(client, surface)`
    // order.
    let reqs = reg.resync_requests(
        |&(_, alive)| alive,
        |&(_, alive)| alive,
        |sid| sid != s4.surface,
    );
    assert_eq!(
        reqs,
        vec![KeyboardShortcutsInhibitRequest {
            surface: s2,
            inhibit: true,
        }]
    );
    assert_eq!(reg.inhibited_surface_count(), 1);
    assert_eq!(reg.inhibitor_count(), 1);
    assert_eq!(reg.grab_count(), 0);
    assert_eq!(reg.destroy_grab(g4), None);
    assert_eq!(reg.destroy_inhibitor(h2), Some(s2));
}

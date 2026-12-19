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

use wprs_protocol::serialization::ClientId;
use wprs_protocol::serialization::geometry::Rectangle;
use wprs_protocol::serialization::wayland::ClientSurface;
use wprs_protocol::serialization::wayland::PointerConstraintId;
use wprs_protocol::serialization::wayland::PointerConstraintKind;
use wprs_protocol::serialization::wayland::PointerConstraintLifetime;
use wprs_protocol::serialization::wayland::RectangleKind;
use wprs_protocol::serialization::wayland::Region;
use wprs_protocol::serialization::wayland::WlSurfaceId;

use super::ClientPointerConstraintState;
use super::HostInactiveOutcome;
use super::PointerRemovedOutcome;
use super::UpsertCreateOutcome;

fn surface(client: u64, surface: u64) -> ClientSurface {
    ClientSurface {
        client: ClientId(client),
        surface: WlSurfaceId(surface),
    }
}

fn rect_region(x: i32, y: i32, w: i32, h: i32) -> Region {
    Region::from_rects(vec![(RectangleKind::Add, Rectangle::new(x, y, w, h))])
}

#[test]
fn test_upsert_create_idempotent_resync_and_same_surface_replacement() {
    let mut state: ClientPointerConstraintState<u32> = ClientPointerConstraintState::new();
    let s1 = surface(1, 10);
    let r1 = rect_region(0, 0, 50, 50);
    let r2 = rect_region(5, 5, 25, 25);

    assert_eq!(
        state.upsert_create(
            PointerConstraintId(1),
            s1,
            PointerConstraintKind::Locked,
            PointerConstraintLifetime::Persistent,
            Some(r1.clone()),
        ),
        UpsertCreateOutcome::Inserted { replaced: None },
    );

    // Same ID with unchanged region -> idempotent resync.
    assert_eq!(
        state.upsert_create(
            PointerConstraintId(1),
            s1,
            PointerConstraintKind::Locked,
            PointerConstraintLifetime::Persistent,
            Some(r1),
        ),
        UpsertCreateOutcome::Existing {
            region_changed: false
        },
    );

    // Same ID with updated region -> flags region_changed without recreating.
    assert_eq!(
        state.upsert_create(
            PointerConstraintId(1),
            s1,
            PointerConstraintKind::Locked,
            PointerConstraintLifetime::Persistent,
            Some(r2.clone()),
        ),
        UpsertCreateOutcome::Existing {
            region_changed: true
        },
    );
    assert_eq!(state.get(PointerConstraintId(1)).unwrap().region, Some(r2));

    // Activate constraint 1, then replace it on s1 with constraint 2 -> reports
    // displaced active constraint so caller tears down old host proxy first.
    assert!(state.on_host_active(PointerConstraintId(1), 100, false));
    assert_eq!(
        state.upsert_create(
            PointerConstraintId(2),
            s1,
            PointerConstraintKind::Confined,
            PointerConstraintLifetime::Oneshot,
            None,
        ),
        UpsertCreateOutcome::Inserted {
            replaced: Some((PointerConstraintId(1), true)),
        },
    );
    assert_eq!(state.len(), 1);
    assert_eq!(state.id_for_surface(s1), Some(PointerConstraintId(2)));
    assert_eq!(state.get(PointerConstraintId(1)), None);
}

#[test]
fn test_region_cursor_hint_validation_and_stale_pointer_rejection() {
    let mut state: ClientPointerConstraintState<u32> = ClientPointerConstraintState::new();
    let s_lock = surface(1, 10);
    let s_conf = surface(1, 20);
    let lock_id = PointerConstraintId(1);
    let conf_id = PointerConstraintId(2);

    state.upsert_create(
        lock_id,
        s_lock,
        PointerConstraintKind::Locked,
        PointerConstraintLifetime::Persistent,
        None,
    );
    state.upsert_create(
        conf_id,
        s_conf,
        PointerConstraintKind::Confined,
        PointerConstraintLifetime::Oneshot,
        None,
    );

    let r = rect_region(1, 2, 3, 4);
    assert_eq!(state.set_region(lock_id, Some(r.clone())), Some(s_lock));
    assert_eq!(state.get(lock_id).unwrap().region, Some(r));
    assert_eq!(state.set_region(PointerConstraintId(99), None), None);

    // Finite-float and kind validation on cursor position hints.
    assert_eq!(
        state.set_cursor_position_hint(lock_id, 12.5, 34.25),
        Some(s_lock)
    );
    assert_eq!(
        state.get(lock_id).unwrap().cursor_position_hint,
        Some((12.5, 34.25))
    );
    assert_eq!(state.set_cursor_position_hint(lock_id, f64::NAN, 1.0), None);
    assert_eq!(
        state.set_cursor_position_hint(lock_id, 1.0, f64::INFINITY),
        None
    );
    assert_eq!(state.set_cursor_position_hint(conf_id, 1.0, 2.0), None);

    // Activation suppressed while session-locked; duplicate/wrong-pointer
    // events ignored.
    assert!(!state.on_host_active(lock_id, 7, true));
    assert!(state.on_host_active(lock_id, 7, false));
    assert!(!state.on_host_active(lock_id, 7, false));
    assert!(!state.on_host_active(lock_id, 8, false));
    assert_eq!(
        state.on_host_inactive(lock_id, &8),
        HostInactiveOutcome::Ignored
    );
    assert_eq!(
        state.on_host_inactive(lock_id, &7),
        HostInactiveOutcome::Deactivated
    );
    assert_eq!(
        state.on_host_inactive(lock_id, &7),
        HostInactiveOutcome::Ignored
    );

    // Oneshot becomes defunct upon deactivation and is removed immediately.
    assert!(state.on_host_active(conf_id, 7, false));
    assert_eq!(
        state.on_host_inactive(conf_id, &7),
        HostInactiveOutcome::DeactivatedAndDefunct
    );
    assert_eq!(state.get(conf_id), None);
    assert_eq!(state.id_for_surface(s_conf), None);
    assert!(!state.on_host_active(conf_id, 7, false));
}

#[test]
fn test_session_lock_pointer_removal_and_surface_client_cleanup() {
    let mut state: ClientPointerConstraintState<u32> = ClientPointerConstraintState::new();
    let c1_s1 = surface(1, 1);
    let c1_s2 = surface(1, 2);
    let c2_s1 = surface(2, 3);
    let c2_s2 = surface(2, 4);

    let per_id = PointerConstraintId(1);
    let active_one_id = PointerConstraintId(2);
    let pending_one_id = PointerConstraintId(3);
    let ptr_one_id = PointerConstraintId(4);

    state.upsert_create(
        per_id,
        c1_s1,
        PointerConstraintKind::Locked,
        PointerConstraintLifetime::Persistent,
        None,
    );
    state.upsert_create(
        active_one_id,
        c1_s2,
        PointerConstraintKind::Confined,
        PointerConstraintLifetime::Oneshot,
        None,
    );
    state.upsert_create(
        pending_one_id,
        c2_s1,
        PointerConstraintKind::Confined,
        PointerConstraintLifetime::Oneshot,
        None,
    );
    state.upsert_create(
        ptr_one_id,
        c2_s2,
        PointerConstraintKind::Locked,
        PointerConstraintLifetime::Oneshot,
        None,
    );

    assert!(state.on_host_active(per_id, 10, false));
    assert!(state.on_host_active(active_one_id, 10, false));

    // Global removal deactivates active entries in ID order, removes active
    // Oneshot, and keeps Persistent + never-activated Oneshot.
    assert_eq!(
        state.deactivate_all_for_lock_or_global_removal(),
        vec![per_id, active_one_id]
    );
    assert_eq!(
        state.live_ids_sorted(),
        vec![per_id, pending_one_id, ptr_one_id]
    );

    // Removing a host pointer deactivates constraints active on that pointer
    // and marks active Oneshot constraints defunct.
    assert!(state.on_host_active(per_id, 20, false));
    assert!(state.on_host_active(ptr_one_id, 20, false));
    assert_eq!(
        state.on_pointer_removed(&20),
        PointerRemovedOutcome {
            deactivated_ids: vec![per_id, ptr_one_id],
            defunct_ids: vec![ptr_one_id],
        }
    );
    assert_eq!(state.live_ids_sorted(), vec![per_id, pending_one_id]);

    // Surface removal reports active state cleanly.
    assert!(state.on_host_active(per_id, 30, false));
    assert_eq!(state.remove_for_surface(c1_s1), Some((per_id, true)));
    assert_eq!(state.remove_for_surface(c1_s1), None);

    // Client removal cleans up all remaining constraints for that client.
    assert_eq!(
        state.remove_for_client(ClientId(2)),
        vec![(pending_one_id, false)]
    );
    assert!(state.is_empty());
}

#[test]
fn test_deactivate_matching_for_toplevel_escape_preserves_persistent_and_other_toplevels() {
    let mut state: ClientPointerConstraintState<u32> = ClientPointerConstraintState::new();
    let t1_root = surface(1, 10);
    let t1_sub = surface(1, 11);
    let t1_pending_one = surface(1, 12);
    let t2_root = surface(1, 20);

    let id_persist = PointerConstraintId(1);
    let id_active_oneshot = PointerConstraintId(2);
    let id_pending_oneshot = PointerConstraintId(3);
    let id_other_toplevel = PointerConstraintId(4);

    state.upsert_create(
        id_persist,
        t1_root,
        PointerConstraintKind::Locked,
        PointerConstraintLifetime::Persistent,
        None,
    );
    state.upsert_create(
        id_active_oneshot,
        t1_sub,
        PointerConstraintKind::Confined,
        PointerConstraintLifetime::Oneshot,
        None,
    );
    state.upsert_create(
        id_pending_oneshot,
        t1_pending_one,
        PointerConstraintKind::Locked,
        PointerConstraintLifetime::Oneshot,
        None,
    );
    state.upsert_create(
        id_other_toplevel,
        t2_root,
        PointerConstraintKind::Locked,
        PointerConstraintLifetime::Persistent,
        None,
    );

    assert!(state.on_host_active(id_persist, 10, false));
    assert!(state.on_host_active(id_active_oneshot, 10, false));
    assert!(state.on_host_active(id_other_toplevel, 10, false));

    let belongs_to_t1 = |s: ClientSurface| s == t1_root || s == t1_sub || s == t1_pending_one;
    let (all_matching, deactivated) = state.deactivate_matching(belongs_to_t1);
    assert_eq!(
        all_matching,
        vec![id_persist, id_active_oneshot, id_pending_oneshot]
    );
    assert_eq!(deactivated, vec![id_persist, id_active_oneshot]);

    // Active Oneshot became defunct; Persistent & never-activated Oneshot remain
    // for re-materialization on re-grab, and t2 remains active untouched.
    assert_eq!(state.get(id_active_oneshot), None);
    assert_eq!(state.get(id_persist).unwrap().active_pointer, None);
    assert_eq!(state.get(id_pending_oneshot).unwrap().active_pointer, None);
    assert_eq!(
        state.get(id_other_toplevel).unwrap().active_pointer,
        Some(10)
    );
    assert_eq!(
        state.matching_ids_sorted(belongs_to_t1),
        vec![id_persist, id_pending_oneshot]
    );
}

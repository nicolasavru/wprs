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
use wprs_proto::serialization::geometry::Rectangle;
use wprs_proto::serialization::wayland::ClientSurface;
use wprs_proto::serialization::wayland::PointerConstraintEvent;
use wprs_proto::serialization::wayland::PointerConstraintId;
use wprs_proto::serialization::wayland::PointerConstraintKind;
use wprs_proto::serialization::wayland::PointerConstraintLifetime;
use wprs_proto::serialization::wayland::PointerConstraintRequest;
use wprs_proto::serialization::wayland::RectangleKind;
use wprs_proto::serialization::wayland::Region;
use wprs_proto::serialization::wayland::WlSurfaceId;

use super::AlreadyConstrainedError;
use super::PointerConstraintRegistry;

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
fn test_already_constrained_and_clean_recreate() {
    let mut reg: PointerConstraintRegistry<&'static str> = PointerConstraintRegistry::new();
    let s1 = surface(1, 10);
    let s2 = surface(1, 20);

    let id1 = reg
        .create(
            s1,
            PointerConstraintKind::Locked,
            PointerConstraintLifetime::Persistent,
            None,
            "lock-1",
        )
        .unwrap();
    assert_eq!(id1, PointerConstraintId(1));
    assert_eq!(reg.len(), 1);

    // Second constraint (even different kind) on same surface raises AlreadyConstrained.
    assert_eq!(
        reg.create(
            s1,
            PointerConstraintKind::Confined,
            PointerConstraintLifetime::Oneshot,
            None,
            "dup",
        ),
        Err(AlreadyConstrainedError),
    );
    assert_eq!(reg.len(), 1);

    // Different surface succeeds with monotonic ID.
    let id2 = reg
        .create(
            s2,
            PointerConstraintKind::Confined,
            PointerConstraintLifetime::Oneshot,
            None,
            "confine-2",
        )
        .unwrap();
    assert_eq!(id2, PointerConstraintId(2));

    // Destroying id1 frees s1 for a new constraint and is idempotent.
    assert_eq!(reg.destroy(id1).map(|e| e.resource), Some("lock-1"));
    assert_eq!(reg.destroy(id1), None);
    let id3 = reg
        .create(
            s1,
            PointerConstraintKind::Confined,
            PointerConstraintLifetime::Persistent,
            Some(rect_region(0, 0, 50, 50)),
            "confine-3",
        )
        .unwrap();
    assert_eq!(id3, PointerConstraintId(3));

    // Stale event for destroyed id1 is ignored and never touches id3.
    assert_eq!(
        reg.on_host_event(PointerConstraintEvent::Active { id: id1 }, false),
        None
    );
    assert_eq!(
        reg.on_host_event(PointerConstraintEvent::Active { id: id3 }, false),
        Some(("confine-3", true))
    );
}

#[test]
fn test_double_buffered_region_and_cursor_position_hint_on_commit() {
    let mut reg: PointerConstraintRegistry<&'static str> = PointerConstraintRegistry::new();
    let s1 = surface(1, 10);
    let s2 = surface(1, 20);
    let r1 = rect_region(0, 0, 100, 100);
    let r2 = rect_region(10, 20, 30, 40);

    let lock_id = reg
        .create(
            s1,
            PointerConstraintKind::Locked,
            PointerConstraintLifetime::Persistent,
            Some(r1.clone()),
            "lock",
        )
        .unwrap();
    let confine_id = reg
        .create(
            s2,
            PointerConstraintKind::Confined,
            PointerConstraintLifetime::Persistent,
            None,
            "confine",
        )
        .unwrap();

    // Commit with no staged changes emits nothing.
    assert!(reg.commit_surface(s1.surface).is_empty());

    // Staging region + hint does not alter committed state until commit.
    assert!(reg.set_pending_region(lock_id, Some(r2.clone())));
    assert!(reg.set_pending_cursor_position_hint(lock_id, 42.5, 17.25));
    // Non-finite hints and hints on confined pointers are rejected.
    assert!(!reg.set_pending_cursor_position_hint(lock_id, f64::NAN, 1.0));
    assert!(!reg.set_pending_cursor_position_hint(lock_id, 1.0, f64::INFINITY));
    assert!(!reg.set_pending_cursor_position_hint(lock_id, f64::NEG_INFINITY, 0.0));
    assert!(!reg.set_pending_cursor_position_hint(confine_id, 5.0, 5.0));

    // Resync before commit still emits initial committed region (r1) and no hint.
    let pre_commit = reg.resync_requests(|_| true);
    assert_eq!(
        pre_commit,
        vec![
            PointerConstraintRequest::Create {
                id: lock_id,
                surface: s1,
                kind: PointerConstraintKind::Locked,
                lifetime: PointerConstraintLifetime::Persistent,
                region: Some(r1),
            },
            PointerConstraintRequest::Create {
                id: confine_id,
                surface: s2,
                kind: PointerConstraintKind::Confined,
                lifetime: PointerConstraintLifetime::Persistent,
                region: None,
            },
        ]
    );

    // Commit flushes both staged region and cursor position hint.
    let committed = reg.commit_surface(s1.surface);
    assert_eq!(
        committed,
        vec![
            PointerConstraintRequest::SetRegion {
                id: lock_id,
                region: Some(r2.clone()),
            },
            PointerConstraintRequest::SetCursorPositionHint {
                id: lock_id,
                x: 42.5,
                y: 17.25,
            },
        ]
    );
    // Subsequent commit with no new pending edits emits nothing.
    assert!(reg.commit_surface(s1.surface).is_empty());

    // Resync after commit carries updated region and committed cursor hint.
    let post_commit = reg.resync_requests(|_| true);
    assert_eq!(
        post_commit,
        vec![
            PointerConstraintRequest::Create {
                id: lock_id,
                surface: s1,
                kind: PointerConstraintKind::Locked,
                lifetime: PointerConstraintLifetime::Persistent,
                region: Some(r2),
            },
            PointerConstraintRequest::SetCursorPositionHint {
                id: lock_id,
                x: 42.5,
                y: 17.25,
            },
            PointerConstraintRequest::Create {
                id: confine_id,
                surface: s2,
                kind: PointerConstraintKind::Confined,
                lifetime: PointerConstraintLifetime::Persistent,
                region: None,
            },
        ]
    );

    // Clearing region to None takes effect on next commit.
    assert!(reg.set_pending_region(lock_id, None));
    assert_eq!(
        reg.commit_surface(s1.surface),
        vec![PointerConstraintRequest::SetRegion {
            id: lock_id,
            region: None,
        }]
    );
}

#[test]
fn test_oneshot_defunct_and_persistent_reactivation() {
    let mut reg: PointerConstraintRegistry<&'static str> = PointerConstraintRegistry::new();
    let s_one = surface(1, 1);
    let s_per = surface(1, 2);

    let one_id = reg
        .create(
            s_one,
            PointerConstraintKind::Confined,
            PointerConstraintLifetime::Oneshot,
            None,
            "oneshot",
        )
        .unwrap();
    let per_id = reg
        .create(
            s_per,
            PointerConstraintKind::Locked,
            PointerConstraintLifetime::Persistent,
            None,
            "persistent",
        )
        .unwrap();

    // Inactive before Active is deduplicated away.
    assert_eq!(
        reg.on_host_event(PointerConstraintEvent::Inactive { id: one_id }, false),
        None
    );

    // Activate both; duplicate Active is ignored.
    assert_eq!(
        reg.on_host_event(PointerConstraintEvent::Active { id: one_id }, false),
        Some(("oneshot", true))
    );
    assert_eq!(
        reg.on_host_event(PointerConstraintEvent::Active { id: one_id }, false),
        None
    );
    assert_eq!(
        reg.on_host_event(PointerConstraintEvent::Active { id: per_id }, false),
        Some(("persistent", true))
    );

    // Deactivating Oneshot marks it defunct, removes it, and frees s_one.
    assert_eq!(
        reg.on_host_event(PointerConstraintEvent::Inactive { id: one_id }, false),
        Some(("oneshot", false))
    );
    assert_eq!(
        reg.on_host_event(PointerConstraintEvent::Inactive { id: one_id }, false),
        None
    );
    assert_eq!(
        reg.on_host_event(PointerConstraintEvent::Active { id: one_id }, false),
        None
    );
    assert!(!reg.is_surface_constrained(s_one.surface));

    // Deactivating Persistent keeps it live and allows reactivation.
    assert_eq!(
        reg.on_host_event(PointerConstraintEvent::Inactive { id: per_id }, false),
        Some(("persistent", false))
    );
    assert_eq!(
        reg.on_host_event(PointerConstraintEvent::Inactive { id: per_id }, false),
        None
    );
    assert!(reg.is_surface_constrained(s_per.surface));
    assert_eq!(
        reg.on_host_event(PointerConstraintEvent::Active { id: per_id }, false),
        Some(("persistent", true))
    );
}

#[test]
fn test_session_lock_disconnect_and_surface_destroy_lifecycle() {
    let mut reg: PointerConstraintRegistry<&'static str> = PointerConstraintRegistry::new();
    let s1 = surface(1, 10);
    let s2 = surface(1, 20);
    let s3 = surface(1, 30);

    let per_id = reg
        .create(
            s1,
            PointerConstraintKind::Locked,
            PointerConstraintLifetime::Persistent,
            None,
            "persistent-active",
        )
        .unwrap();
    let active_one_id = reg
        .create(
            s2,
            PointerConstraintKind::Confined,
            PointerConstraintLifetime::Oneshot,
            None,
            "oneshot-active",
        )
        .unwrap();
    let pending_one_id = reg
        .create(
            s3,
            PointerConstraintKind::Confined,
            PointerConstraintLifetime::Oneshot,
            None,
            "oneshot-never-active",
        )
        .unwrap();

    // Activation is rejected while session-locked.
    assert_eq!(
        reg.on_host_event(PointerConstraintEvent::Active { id: per_id }, true),
        None
    );

    assert_eq!(
        reg.on_host_event(PointerConstraintEvent::Active { id: per_id }, false),
        Some(("persistent-active", true))
    );
    assert_eq!(
        reg.on_host_event(PointerConstraintEvent::Active { id: active_one_id }, false),
        Some(("oneshot-active", true))
    );

    // Disconnect / SessionLocked(true) deactivates active ones in ID order;
    // active Oneshot becomes defunct while Persistent + never-activated Oneshot
    // survive for resync.
    assert_eq!(
        reg.deactivate_all(),
        vec!["persistent-active", "oneshot-active"]
    );
    assert!(reg.deactivate_all().is_empty());

    let resync = reg.resync_requests(|_| true);
    assert_eq!(
        resync,
        vec![
            PointerConstraintRequest::Create {
                id: per_id,
                surface: s1,
                kind: PointerConstraintKind::Locked,
                lifetime: PointerConstraintLifetime::Persistent,
                region: None,
            },
            PointerConstraintRequest::Create {
                id: pending_one_id,
                surface: s3,
                kind: PointerConstraintKind::Confined,
                lifetime: PointerConstraintLifetime::Oneshot,
                region: None,
            },
        ]
    );

    // Focus switch and leave deactivation helpers.
    assert_eq!(
        reg.on_host_event(PointerConstraintEvent::Active { id: per_id }, false),
        Some(("persistent-active", true))
    );
    assert_eq!(
        reg.deactivate_other_than(s3.surface),
        vec![(
            per_id,
            PointerConstraintLifetime::Persistent,
            "persistent-active"
        )]
    );
    assert_eq!(
        reg.on_host_event(PointerConstraintEvent::Active { id: pending_one_id }, false),
        Some(("oneshot-never-active", true))
    );
    assert_eq!(
        reg.deactivate_for_surface(s3.surface),
        Some((
            pending_one_id,
            PointerConstraintLifetime::Oneshot,
            "oneshot-never-active"
        ))
    );
    assert!(!reg.is_surface_constrained(s3.surface));

    // Surface destruction removes remaining constraint cleanly.
    let removed = reg.on_surface_destroyed(s1.surface).unwrap();
    assert_eq!(removed.id, per_id);
    assert!(!removed.active);
    assert!(reg.is_empty());
}

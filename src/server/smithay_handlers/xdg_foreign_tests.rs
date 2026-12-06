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

//! Pure unit tests for [`XdgForeignRegistry`].

use super::DestroyedImport;
use super::RevokedExport;
use super::XdgForeignRegistry;

#[test]
fn test_export_generates_unique_hex_handles_and_supports_multiple_exports_per_surface() {
    let mut reg: XdgForeignRegistry<u32, &'static str, &'static str> = XdgForeignRegistry::new();
    let (e1, h1) = reg.export_surface(10, "surf-10");
    let (e2, h2) = reg.export_surface(10, "surf-10");

    assert_ne!(e1, e2);
    assert_ne!(h1, h2);
    assert_eq!(h1.len(), 32);
    assert_eq!(h2.len(), 32);
    assert!(h1.bytes().all(|b| b.is_ascii_hexdigit()));
    assert!(h2.bytes().all(|b| b.is_ascii_hexdigit()));
    assert_eq!(reg.live_export_count(), 2);
    assert_eq!(reg.export_for_handle(&h1), Some((e1, &"surf-10")));
    assert_eq!(reg.export_for_handle(&h2), Some((e2, &"surf-10")));

    // Revoking one export leaves the sibling export of the same surface intact.
    assert_eq!(
        reg.revoke_export(e1),
        Some(RevokedExport {
            imports: Vec::new(),
            invalidated_children: Vec::new(),
        }),
    );
    assert_eq!(reg.revoke_export(e1), None);
    assert_eq!(reg.export_for_handle(&h1), None);
    assert_eq!(reg.export_for_handle(&h2), Some((e2, &"surf-10")));
    assert_eq!(reg.live_export_count(), 1);
}

#[test]
fn test_multiple_imports_and_multiple_children_invalidated_on_revoke_and_import_destroy() {
    let mut reg: XdgForeignRegistry<u32, &'static str, &'static str> = XdgForeignRegistry::new();
    let (export_id, handle) = reg.export_surface(1, "parent-1");

    assert_eq!(reg.import_handle("nonexistent", "bad"), None);

    let imp1 = reg.import_handle(&handle, "imp-1").unwrap();
    let imp2 = reg.import_handle(&handle, "imp-2").unwrap();
    assert_eq!(reg.live_import_count(), 2);
    assert_eq!(reg.parent_for_import(imp1), Some((&1, &"parent-1")));
    assert_eq!(reg.parent_for_import(imp2), Some((&1, &"parent-1")));

    // `imp1` parents two children; `imp2` parents a third child.
    assert!(reg.record_child(imp1, 20));
    assert!(reg.record_child(imp1, 10));
    assert!(reg.record_child(imp2, 30));
    assert_eq!(reg.active_child_relationship_count(), 3);

    // Destroying `imp1` invalidates only `imp1`'s children (in deterministic
    // sorted key order) and is idempotent.
    assert_eq!(
        reg.destroy_import(imp1),
        Some(DestroyedImport {
            exported_surface: "parent-1",
            invalidated_children: vec![10, 20],
        }),
    );
    assert_eq!(reg.destroy_import(imp1), None);
    assert!(!reg.record_child(imp1, 99));
    assert_eq!(reg.live_import_count(), 1);
    assert_eq!(reg.active_child_relationship_count(), 1);

    // Revoking the export notifies `imp2` and invalidates child 30.
    assert_eq!(
        reg.revoke_export(export_id),
        Some(RevokedExport {
            imports: vec!["imp-2"],
            invalidated_children: vec![(30, "parent-1")],
        }),
    );
    assert_eq!(reg.live_export_count(), 0);
    assert_eq!(reg.live_import_count(), 0);
    assert_eq!(reg.active_child_relationship_count(), 0);
    assert_eq!(reg.import_handle(&handle, "late"), None);
}

#[test]
fn test_child_reattribution_and_native_detach_prevent_stale_invalidation() {
    let mut reg: XdgForeignRegistry<u32, &'static str, &'static str> = XdgForeignRegistry::new();
    let (e1, h1) = reg.export_surface(1, "p1");
    let (e2, h2) = reg.export_surface(2, "p2");

    let imp1 = reg.import_handle(&h1, "imp-1").unwrap();
    let imp2 = reg.import_handle(&h2, "imp-2").unwrap();

    // Child 10 starts under `imp1`, then re-parents under `imp2`.
    assert!(reg.record_child(imp1, 10));
    assert!(reg.record_child(imp2, 10));
    assert_eq!(reg.active_child_relationship_count(), 1);

    // Revoking `e1` must notify `imp1` without clearing child 10.
    assert_eq!(
        reg.revoke_export(e1),
        Some(RevokedExport {
            imports: vec!["imp-1"],
            invalidated_children: Vec::new(),
        }),
    );
    assert_eq!(reg.active_child_relationship_count(), 1);

    // Native `xdg_toplevel.set_parent` detaches child 10 from `imp2`.
    assert!(reg.detach_child(&10));
    assert!(!reg.detach_child(&10));
    assert_eq!(reg.active_child_relationship_count(), 0);

    // Revoking `e2` notifies `imp2` without touching child 10.
    assert_eq!(
        reg.revoke_export(e2),
        Some(RevokedExport {
            imports: vec!["imp-2"],
            invalidated_children: Vec::new(),
        }),
    );
    assert_eq!(reg.live_export_count(), 0);
    assert_eq!(reg.live_import_count(), 0);
}

#[test]
fn test_surface_destroyed_detaches_child_and_revokes_all_exports_in_chain() {
    // Chain: surface 1 -> surface 2 -> surface 3 (surface 2 is both child of 1
    // and exported twice as parent of 3 and 4).
    let mut reg: XdgForeignRegistry<u32, &'static str, &'static str> = XdgForeignRegistry::new();
    let (e1, h1) = reg.export_surface(1, "s1");
    let (_, h2a) = reg.export_surface(2, "s2");
    let (_, h2b) = reg.export_surface(2, "s2");

    let imp1 = reg.import_handle(&h1, "imp-1").unwrap();
    let imp2a = reg.import_handle(&h2a, "imp-2a").unwrap();
    let imp2b = reg.import_handle(&h2b, "imp-2b").unwrap();

    assert!(reg.record_child(imp1, 2));
    assert!(reg.record_child(imp2a, 3));
    assert!(reg.record_child(imp2b, 4));

    // Destroying middle surface 2 detaches it from `imp1` and revokes both
    // exports of surface 2.
    assert_eq!(
        reg.on_surface_destroyed(&2),
        RevokedExport {
            imports: vec!["imp-2a", "imp-2b"],
            invalidated_children: vec![(3, "s2"), (4, "s2")],
        },
    );
    assert_eq!(reg.live_export_count(), 1);
    assert_eq!(reg.live_import_count(), 1);
    assert_eq!(reg.active_child_relationship_count(), 0);

    // Revoking e1 later notifies `imp1` with no stale child 2.
    assert_eq!(
        reg.revoke_export(e1),
        Some(RevokedExport {
            imports: vec!["imp-1"],
            invalidated_children: Vec::new(),
        }),
    );
    assert_eq!(reg.live_export_count(), 0);
    assert_eq!(reg.live_import_count(), 0);
}

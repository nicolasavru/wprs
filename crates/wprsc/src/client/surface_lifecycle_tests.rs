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

use std::collections::HashMap;
use std::collections::HashSet;

use wprs_protocol::serialization::wayland::WlSurfaceId;

use super::SurfaceCommitAction;
use super::SurfaceLifecycleNode;
use super::SurfaceRoleKind;
use super::are_preserved_roles_compatible;
use super::collect_descendant_popups_lifo;
use super::plan_client_teardown;
use super::plan_initial_sync_reconciliation;
use super::plan_preserved_surfaces;
use super::plan_surface_commit_action;
use super::popup_chain_depth;
use super::subsurface_chain_depth;

#[derive(Debug, Copy, Clone)]
struct TestNode(Option<SurfaceRoleKind>);

impl SurfaceLifecycleNode for TestNode {
    fn role_kind(&self) -> Option<SurfaceRoleKind> {
        self.0
    }
}

fn sid(id: u64) -> WlSurfaceId {
    WlSurfaceId(id)
}

#[test]
fn test_preserved_role_compatibility_and_commit_action() {
    let toplevel_unconf = Some(SurfaceRoleKind::XdgToplevel { configured: false });
    let toplevel_conf = Some(SurfaceRoleKind::XdgToplevel { configured: true });
    let popup_unconf = Some(SurfaceRoleKind::XdgPopup {
        parent: sid(1),
        configured: false,
    });
    let popup_conf = Some(SurfaceRoleKind::XdgPopup {
        parent: sid(1),
        configured: true,
    });
    let sub_sync = Some(SurfaceRoleKind::SubSurface {
        parent: sid(1),
        sync: true,
    });
    let sub_desync = Some(SurfaceRoleKind::SubSurface {
        parent: sid(1),
        sync: false,
    });

    assert!(are_preserved_roles_compatible(None, toplevel_unconf));
    assert!(are_preserved_roles_compatible(
        toplevel_conf,
        toplevel_unconf
    ));
    assert!(are_preserved_roles_compatible(sub_sync, sub_desync));
    assert!(!are_preserved_roles_compatible(toplevel_conf, sub_sync));
    assert!(!are_preserved_roles_compatible(toplevel_conf, popup_conf));
    assert!(!are_preserved_roles_compatible(sub_sync, None));
    assert!(!are_preserved_roles_compatible(
        Some(SurfaceRoleKind::Cursor),
        Some(SurfaceRoleKind::Cursor),
    ));

    assert_eq!(
        plan_surface_commit_action(sub_sync),
        SurfaceCommitAction::SkipSyncSubsurface,
    );
    assert_eq!(
        plan_surface_commit_action(sub_desync),
        SurfaceCommitAction::Draw,
    );
    assert_eq!(
        plan_surface_commit_action(toplevel_unconf),
        SurfaceCommitAction::CommitUnconfiguredToplevel,
    );
    assert_eq!(
        plan_surface_commit_action(toplevel_conf),
        SurfaceCommitAction::Draw,
    );
    assert_eq!(
        plan_surface_commit_action(popup_unconf),
        SurfaceCommitAction::CommitUnconfiguredPopup,
    );
    assert_eq!(
        plan_surface_commit_action(popup_conf),
        SurfaceCommitAction::Draw,
    );
    assert_eq!(
        plan_surface_commit_action(Some(SurfaceRoleKind::Cursor)),
        SurfaceCommitAction::Draw,
    );
    assert_eq!(plan_surface_commit_action(None), SurfaceCommitAction::Draw);
}

#[test]
fn test_collect_descendant_popups_lifo_and_cycle_bound() {
    let mut surfaces = HashMap::new();
    // Toplevel 1 -> Popup 2 -> Popup 3 -> Popup 4; sibling Popup 5 under 1.
    // Unrelated toplevel 10 -> Popup 11.
    surfaces.insert(
        sid(1),
        TestNode(Some(SurfaceRoleKind::XdgToplevel { configured: true })),
    );
    surfaces.insert(
        sid(2),
        TestNode(Some(SurfaceRoleKind::XdgPopup {
            parent: sid(1),
            configured: true,
        })),
    );
    surfaces.insert(
        sid(3),
        TestNode(Some(SurfaceRoleKind::XdgPopup {
            parent: sid(2),
            configured: true,
        })),
    );
    surfaces.insert(
        sid(4),
        TestNode(Some(SurfaceRoleKind::XdgPopup {
            parent: sid(3),
            configured: true,
        })),
    );
    surfaces.insert(
        sid(5),
        TestNode(Some(SurfaceRoleKind::XdgPopup {
            parent: sid(1),
            configured: true,
        })),
    );
    surfaces.insert(
        sid(10),
        TestNode(Some(SurfaceRoleKind::XdgToplevel { configured: true })),
    );
    surfaces.insert(
        sid(11),
        TestNode(Some(SurfaceRoleKind::XdgPopup {
            parent: sid(10),
            configured: true,
        })),
    );

    assert_eq!(popup_chain_depth(&surfaces, sid(1)), 0);
    assert_eq!(popup_chain_depth(&surfaces, sid(4)), 3);

    // Destroying toplevel 1 tears down 4 (depth 3), 3 (depth 2), then 5 & 2 (depth 1, LIFO).
    assert_eq!(
        collect_descendant_popups_lifo(&surfaces, sid(1)),
        vec![sid(4), sid(3), sid(5), sid(2)],
    );
    // Destroying popup 2 tears down only 4 then 3 (never 2 itself or sibling 5).
    assert_eq!(
        collect_descendant_popups_lifo(&surfaces, sid(2)),
        vec![sid(4), sid(3)],
    );
    assert!(collect_descendant_popups_lifo(&surfaces, sid(4)).is_empty());

    // Malformed cycle terminates without looping.
    let mut cyclic = HashMap::new();
    cyclic.insert(
        sid(1),
        TestNode(Some(SurfaceRoleKind::XdgPopup {
            parent: sid(2),
            configured: true,
        })),
    );
    cyclic.insert(
        sid(2),
        TestNode(Some(SurfaceRoleKind::XdgPopup {
            parent: sid(1),
            configured: true,
        })),
    );
    assert_eq!(popup_chain_depth(&cyclic, sid(1)), 2);
    assert_eq!(
        collect_descendant_popups_lifo(&cyclic, sid(1)),
        vec![sid(2)]
    );
}

#[test]
fn test_plan_client_teardown_and_preserved_surfaces() {
    let mut surfaces = HashMap::new();
    surfaces.insert(
        sid(1),
        TestNode(Some(SurfaceRoleKind::XdgToplevel { configured: true })),
    );
    surfaces.insert(
        sid(2),
        TestNode(Some(SurfaceRoleKind::SubSurface {
            parent: sid(1),
            sync: true,
        })),
    );
    surfaces.insert(
        sid(3),
        TestNode(Some(SurfaceRoleKind::SubSurface {
            parent: sid(2),
            sync: true,
        })),
    );
    surfaces.insert(
        sid(4),
        TestNode(Some(SurfaceRoleKind::XdgPopup {
            parent: sid(1),
            configured: true,
        })),
    );
    surfaces.insert(
        sid(5),
        TestNode(Some(SurfaceRoleKind::XdgPopup {
            parent: sid(4),
            configured: true,
        })),
    );
    surfaces.insert(
        sid(6),
        TestNode(Some(SurfaceRoleKind::XdgToplevel { configured: false })),
    );
    surfaces.insert(
        sid(7),
        TestNode(Some(SurfaceRoleKind::SubSurface {
            parent: sid(6),
            sync: false,
        })),
    );
    surfaces.insert(sid(8), TestNode(Some(SurfaceRoleKind::Cursor)));

    let preserved = plan_preserved_surfaces(&surfaces);
    assert_eq!(preserved, HashSet::from([sid(1), sid(2), sid(3)]));
    assert_eq!(subsurface_chain_depth(&surfaces, sid(3)), 2);

    // Non-preserved teardown detaches sub 7, destroys popups 5 then 4, then destroys 6, 7, 8.
    let partial = plan_client_teardown(&surfaces, |id| preserved.contains(&id));
    assert_eq!(partial.subsurfaces_to_detach, vec![sid(7)]);
    assert_eq!(partial.popups_lifo, vec![sid(5), sid(4)]);
    assert_eq!(partial.remaining_surfaces, vec![sid(6), sid(7), sid(8)]);

    // Full teardown detaches deepest subsurfaces first, destroys popups LIFO, then remaining.
    let full = plan_client_teardown(&surfaces, |_| false);
    assert_eq!(full.subsurfaces_to_detach, vec![sid(3), sid(2), sid(7)]);
    assert_eq!(full.popups_lifo, vec![sid(5), sid(4)]);
    assert_eq!(
        full.remaining_surfaces,
        vec![sid(1), sid(2), sid(3), sid(6), sid(7), sid(8)],
    );
}

#[test]
fn test_plan_initial_sync_reconciliation_retains_live_uncommitted_and_prunes_deepest_first() {
    let mut surfaces = HashMap::new();
    // Toplevel 1 was rebound (not stale); sub 2 is uncommitted but live;
    // sub 3 -> sub 4 are stale and not live.
    // Toplevel 10 was NOT rebound (stale) along with its sub 11.
    surfaces.insert(
        sid(1),
        TestNode(Some(SurfaceRoleKind::XdgToplevel { configured: true })),
    );
    surfaces.insert(
        sid(2),
        TestNode(Some(SurfaceRoleKind::SubSurface {
            parent: sid(1),
            sync: true,
        })),
    );
    surfaces.insert(
        sid(3),
        TestNode(Some(SurfaceRoleKind::SubSurface {
            parent: sid(1),
            sync: true,
        })),
    );
    surfaces.insert(
        sid(4),
        TestNode(Some(SurfaceRoleKind::SubSurface {
            parent: sid(3),
            sync: true,
        })),
    );
    surfaces.insert(
        sid(10),
        TestNode(Some(SurfaceRoleKind::XdgToplevel { configured: true })),
    );
    surfaces.insert(
        sid(11),
        TestNode(Some(SurfaceRoleKind::SubSurface {
            parent: sid(10),
            sync: true,
        })),
    );

    let stale = HashSet::from([sid(2), sid(3), sid(4), sid(10), sid(11)]);
    let live_children = HashSet::from([sid(2)]);

    let plan = plan_initial_sync_reconciliation(&surfaces, &stale, &live_children);
    assert_eq!(plan.alive_uncommitted_subsurfaces, vec![sid(2)]);
    // Sub 4 (depth 2) pruned before sub 3 & sub 11 (depth 1), then toplevel 10 (depth 0).
    assert_eq!(plan.to_prune, vec![sid(4), sid(3), sid(11), sid(10)]);
    // Toplevel 1 survives and had pruned child sub 3, so it needs a commit;
    // toplevel 10 is itself pruned so it must NOT appear in surviving_parents_to_commit.
    assert_eq!(plan.surviving_parents_to_commit, vec![sid(1)]);
}

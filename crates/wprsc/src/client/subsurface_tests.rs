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

use std::cell::RefCell;
use std::rc::Rc;

use super::*;

#[derive(Debug, Eq, PartialEq)]
enum Op {
    CreateSurface(WlSurfaceId),
    GetSubsurface {
        child: WlSurfaceId,
        parent: WlSurfaceId,
    },
    DestroySubsurface {
        child: WlSurfaceId,
        parent: WlSurfaceId,
    },
    DestroySurface(WlSurfaceId),
}

struct FakeWlSurface {
    id: WlSurfaceId,
    log: Rc<RefCell<Vec<Op>>>,
}

impl Drop for FakeWlSurface {
    fn drop(&mut self) {
        self.log.borrow_mut().push(Op::DestroySurface(self.id));
    }
}

struct FakeWlSubsurface {
    child: WlSurfaceId,
    parent: WlSurfaceId,
    log: Rc<RefCell<Vec<Op>>>,
}

impl Drop for FakeWlSubsurface {
    fn drop(&mut self) {
        self.log.borrow_mut().push(Op::DestroySubsurface {
            child: self.child,
            parent: self.parent,
        });
    }
}

struct FakeSubSurface {
    parent: WlSurfaceId,
    // Mirrors `RemoteSubSurface` field order: subsurface drops before surface.
    local_subsurface: FakeWlSubsurface,
    local_surface: FakeWlSurface,
}

impl FakeSubSurface {
    fn into_surface(self) -> FakeWlSurface {
        drop(self.local_subsurface);
        self.local_surface
    }
}

enum FakeRole {
    Toplevel(#[expect(dead_code)] FakeWlSurface),
    SubSurface(FakeSubSurface),
}

struct FakeSurface {
    local_surface: Option<FakeWlSurface>,
    role: Option<FakeRole>,
    z_ordered_children: Vec<SubsurfacePosition>,
    frame_callback_completed: bool,
    paused_withheld: bool,
}

impl FakeSurface {
    fn new(id: WlSurfaceId, log: &Rc<RefCell<Vec<Op>>>) -> Self {
        log.borrow_mut().push(Op::CreateSurface(id));
        Self {
            local_surface: Some(FakeWlSurface {
                id,
                log: Rc::clone(log),
            }),
            role: None,
            z_ordered_children: vec![pos(id)],
            frame_callback_completed: true,
            paused_withheld: false,
        }
    }

    fn set_toplevel(&mut self) {
        let surf = self.local_surface.take().unwrap();
        self.role = Some(FakeRole::Toplevel(surf));
    }
}

impl SubSurfaceNode for FakeSurface {
    fn subsurface_parent(&self) -> Option<WlSurfaceId> {
        match &self.role {
            Some(FakeRole::SubSurface(sub)) => Some(sub.parent),
            _ => None,
        }
    }

    fn has_non_subsurface_role(&self) -> bool {
        matches!(self.role, Some(FakeRole::Toplevel(_)))
    }

    fn z_ordered_children(&self) -> &[SubsurfacePosition] {
        &self.z_ordered_children
    }

    fn z_ordered_children_mut(&mut self) -> &mut Vec<SubsurfacePosition> {
        &mut self.z_ordered_children
    }

    fn reset_unmapped_subsurface_pause(&mut self) -> Option<bool> {
        self.frame_callback_completed = true;
        if self.paused_withheld {
            self.paused_withheld = false;
            Some(false)
        } else {
            None
        }
    }

    fn detach_local_subsurface(&mut self) -> Option<(WlSurfaceId, Option<bool>)> {
        if !matches!(self.role, Some(FakeRole::SubSurface(_))) {
            return None;
        }
        let Some(FakeRole::SubSurface(sub)) = self.role.take() else {
            unreachable!();
        };
        let parent = sub.parent;
        self.local_surface = Some(sub.into_surface());
        let pause_transition = self.reset_unmapped_subsurface_pause();
        Some((parent, pause_transition))
    }
}

fn pos(id: WlSurfaceId) -> SubsurfacePosition {
    SubsurfacePosition {
        id,
        position: (0, 0).into(),
    }
}

fn attach_fake(
    log: &Rc<RefCell<Vec<Op>>>,
    surfaces: &mut HashMap<WlSurfaceId, FakeSurface>,
    parent_id: WlSurfaceId,
    child_id: WlSurfaceId,
) -> Result<()> {
    assert!(surfaces.contains_key(&parent_id));
    let surface = surfaces.get_mut(&child_id).location(loc!())?;
    let local_surface = surface.local_surface.take().location(loc!())?;
    log.borrow_mut().push(Op::GetSubsurface {
        child: child_id,
        parent: parent_id,
    });
    surface.role = Some(FakeRole::SubSurface(FakeSubSurface {
        parent: parent_id,
        local_subsurface: FakeWlSubsurface {
            child: child_id,
            parent: parent_id,
            log: Rc::clone(log),
        },
        local_surface,
    }));
    Ok(())
}

#[test]
fn test_parent_destroy_detaches_child_before_parent_drop_and_allows_reparent() {
    let log = Rc::new(RefCell::new(Vec::new()));
    let mut surfaces = HashMap::new();
    let p1 = WlSurfaceId(1);
    let p2 = WlSurfaceId(2);
    let child = WlSurfaceId(35);

    let mut parent1 = FakeSurface::new(p1, &log);
    parent1.set_toplevel();
    surfaces.insert(p1, parent1);
    surfaces.insert(child, FakeSurface::new(child, &log));

    set_subsurface_role_in(
        p1,
        child,
        &mut surfaces,
        &mut |id| Ok(FakeSurface::new(id, &log)),
        &mut |s, p, c| attach_fake(&log, s, p, c),
    )
    .unwrap();
    assert_eq!(surfaces[&child].subsurface_parent(), Some(p1));
    log.borrow_mut().clear();

    // Destroying `p1` (e.g. tooltip popup closed) must destroy child's
    // `wl_subsurface` BEFORE `p1`'s `wl_surface`, while keeping `child`'s
    // `wl_surface` alive for tooltip reuse.
    destroy_surface_in(p1, &mut surfaces);
    assert_eq!(
        *log.borrow(),
        vec![
            Op::DestroySubsurface { child, parent: p1 },
            Op::DestroySurface(p1),
        ]
    );
    assert!(!surfaces.contains_key(&p1));
    assert!(surfaces[&child].role.is_none());
    assert!(surfaces[&child].local_surface.is_some());

    // Reattaching the surviving `child` surface to a new parent `p2`
    // (even before `p2` has committed) creates a placeholder `p2` and
    // attaches a fresh `wl_subsurface`.
    log.borrow_mut().clear();
    set_subsurface_role_in(
        p2,
        child,
        &mut surfaces,
        &mut |id| Ok(FakeSurface::new(id, &log)),
        &mut |s, p, c| attach_fake(&log, s, p, c),
    )
    .unwrap();
    assert_eq!(
        *log.borrow(),
        vec![
            Op::CreateSurface(p2),
            Op::GetSubsurface { child, parent: p2 },
        ]
    );
    assert_eq!(surfaces[&child].subsurface_parent(), Some(p2));
    assert_eq!(surfaces[&p2].z_ordered_children, vec![pos(p2), pos(child)]);
}

#[test]
fn test_reparent_while_old_parent_alive_and_populate_subsurfaces_lifecycle() {
    let log = Rc::new(RefCell::new(Vec::new()));
    let mut surfaces = HashMap::new();
    let p1 = WlSurfaceId(10);
    let p2 = WlSurfaceId(20);
    let c1 = WlSurfaceId(30);
    let c2 = WlSurfaceId(40);

    surfaces.insert(p1, FakeSurface::new(p1, &log));
    surfaces.insert(p2, FakeSurface::new(p2, &log));
    log.borrow_mut().clear();

    // `populate_subsurfaces` uses `surface_state.z_ordered_children` to
    // create placeholder uncommitted children `c1` and `c2`.
    populate_subsurfaces_in(
        p1,
        &[pos(c1), pos(c2), pos(p1)],
        &mut surfaces,
        &mut |id| Ok(FakeSurface::new(id, &log)),
        &mut |s, p, c| attach_fake(&log, s, p, c),
    )
    .unwrap();
    assert_eq!(surfaces[&c1].subsurface_parent(), Some(p1));
    assert_eq!(surfaces[&c2].subsurface_parent(), Some(p1));
    assert_eq!(
        surfaces[&p1].z_ordered_children,
        vec![pos(p1), pos(c1), pos(c2)]
    );

    // Reparenting `c1` to `p2` via `p2`'s commit while `p1` is still alive
    // destroys the old `(c1, p1)` subsurface BEFORE `get_subsurface(c1, p2)`
    // and removes `c1` from `p1.z_ordered_children`.
    log.borrow_mut().clear();
    populate_subsurfaces_in(
        p2,
        &[pos(c1), pos(p2)],
        &mut surfaces,
        &mut |id| Ok(FakeSurface::new(id, &log)),
        &mut |s, p, c| attach_fake(&log, s, p, c),
    )
    .unwrap();
    assert_eq!(
        *log.borrow(),
        vec![
            Op::DestroySubsurface {
                child: c1,
                parent: p1,
            },
            Op::GetSubsurface {
                child: c1,
                parent: p2,
            },
        ]
    );
    assert_eq!(surfaces[&c1].subsurface_parent(), Some(p2));
    assert_eq!(surfaces[&p1].z_ordered_children, vec![pos(p1), pos(c2)]);
    assert_eq!(surfaces[&p2].z_ordered_children, vec![pos(p2), pos(c1)]);

    // Removing `c2` from `p1`'s `z_ordered_children` detaches `c2` while
    // keeping its `wl_surface` alive.
    log.borrow_mut().clear();
    populate_subsurfaces_in(
        p1,
        &[pos(p1)],
        &mut surfaces,
        &mut |id| Ok(FakeSurface::new(id, &log)),
        &mut |s, p, c| attach_fake(&log, s, p, c),
    )
    .unwrap();
    assert_eq!(
        *log.borrow(),
        vec![Op::DestroySubsurface {
            child: c2,
            parent: p1,
        }]
    );
    assert_eq!(surfaces[&c2].subsurface_parent(), None);
    assert!(surfaces[&c2].local_surface.is_some());
    assert_eq!(surfaces[&p1].z_ordered_children, vec![pos(p1)]);

    // Direct `role: None` detach removes `c1` from `p2`.
    log.borrow_mut().clear();
    detach_subsurface_in(c1, &mut surfaces);
    assert_eq!(
        *log.borrow(),
        vec![Op::DestroySubsurface {
            child: c1,
            parent: p2,
        }]
    );
    assert_eq!(surfaces[&c1].subsurface_parent(), None);
    assert_eq!(surfaces[&p2].z_ordered_children, vec![pos(p2)]);
}

#[test]
fn test_subsurface_cycles_and_disconnect_drop_order() {
    let log = Rc::new(RefCell::new(Vec::new()));
    let mut surfaces = HashMap::new();
    let a = WlSurfaceId(1);
    let b = WlSurfaceId(2);
    let c = WlSurfaceId(3);
    surfaces.insert(a, FakeSurface::new(a, &log));
    surfaces.insert(b, FakeSurface::new(b, &log));
    surfaces.insert(c, FakeSurface::new(c, &log));

    // Self-parenting is rejected.
    assert!(
        set_subsurface_role_in(
            a,
            a,
            &mut surfaces,
            &mut |id| Ok(FakeSurface::new(id, &log)),
            &mut |s, p, ch| attach_fake(&log, s, p, ch),
        )
        .is_err()
    );

    // `a -> b -> c` succeeds; closing the cycle `c -> a` is rejected without
    // mutating `a` or `c`.
    set_subsurface_role_in(
        a,
        b,
        &mut surfaces,
        &mut |id| Ok(FakeSurface::new(id, &log)),
        &mut |s, p, ch| attach_fake(&log, s, p, ch),
    )
    .unwrap();
    set_subsurface_role_in(
        b,
        c,
        &mut surfaces,
        &mut |id| Ok(FakeSurface::new(id, &log)),
        &mut |s, p, ch| attach_fake(&log, s, p, ch),
    )
    .unwrap();
    assert!(
        set_subsurface_role_in(
            c,
            a,
            &mut surfaces,
            &mut |id| Ok(FakeSurface::new(id, &log)),
            &mut |s, p, ch| attach_fake(&log, s, p, ch),
        )
        .is_err()
    );
    assert_eq!(surfaces[&a].subsurface_parent(), None);
    assert_eq!(surfaces[&b].subsurface_parent(), Some(a));
    assert_eq!(surfaces[&c].subsurface_parent(), Some(b));

    // On client disconnect, detaching all subsurfaces before dropping
    // `surfaces` guarantees every `DestroySubsurface` happens before every
    // `DestroySurface` regardless of `HashMap` drop order.
    log.borrow_mut().clear();
    detach_all_subsurfaces_in(&mut surfaces);
    drop(surfaces);
    let ops = log.borrow();
    let last_sub_destroy = ops
        .iter()
        .rposition(|op| matches!(op, Op::DestroySubsurface { .. }))
        .unwrap();
    let first_surf_destroy = ops
        .iter()
        .position(|op| matches!(op, Op::DestroySurface(_)))
        .unwrap();
    assert!(
        last_sub_destroy < first_surf_destroy,
        "subsurfaces must all be destroyed before any parent surface: {ops:?}"
    );
}

#[test]
fn test_collect_sync_subsurface_commit_order_sync_chains_and_cycle_guard() {
    let s1 = WlSurfaceId(1);
    let s2 = WlSurfaceId(2);
    let s3 = WlSurfaceId(3);
    let s4 = WlSurfaceId(4);
    let s5 = WlSurfaceId(5);

    // Empty updated set produces zero commits.
    assert_eq!(
        collect_sync_subsurface_commit_order(&[], 4, |_| None),
        vec![]
    );

    // Sync chain: s3 (sync) -> s2 (sync) -> s1 (desync); s4 is desync under s1;
    // s5 is an unrelated toplevel.
    let sync_parents = HashMap::from([(s3, s2), (s2, s1)]);
    let lookup = |id: WlSurfaceId| sync_parents.get(&id).copied();

    // Updating only the deepest sync child commits child -> sync parent -> desync root.
    assert_eq!(
        collect_sync_subsurface_commit_order(&[s3], 5, lookup),
        vec![s3, s2, s1]
    );

    // Updating root and child in reverse order still commits bottom-up without duplicates.
    assert_eq!(
        collect_sync_subsurface_commit_order(&[s1, s3, s5, s1], 5, lookup),
        vec![s3, s2, s1, s5]
    );

    // Updating a desync subsurface commits only that subsurface, not its parent.
    assert_eq!(
        collect_sync_subsurface_commit_order(&[s4], 5, lookup),
        vec![s4]
    );

    // Defensive cycle guard terminates cleanly even on cyclic parent links.
    let cyclic = HashMap::from([(s1, s2), (s2, s1)]);
    let cyclic_order =
        collect_sync_subsurface_commit_order(&[s1], 2, |id| cyclic.get(&id).copied());
    assert_eq!(cyclic_order, vec![s1, s2]);
}

#[test]
fn test_commit_sync_children_bottom_up_and_stops_at_desync() {
    let c1 = WlSurfaceId(1);
    let c2 = WlSurfaceId(2);
    let c3 = WlSurfaceId(3);
    let d1 = WlSurfaceId(4);
    let d1_sync = WlSurfaceId(5);

    // `c1 (sync) -> c2 (desync, effectively sync) -> c3 (sync)` commits `c3`, `c2`, `c1`.
    // `d1 (desync) -> d1_sync (sync)` stops at `d1` and never flushes `d1_sync`.
    let tree: HashMap<WlSurfaceId, (bool, bool, Vec<WlSurfaceId>)> = HashMap::from([
        (c1, (true, true, vec![c1, c2])),
        (c2, (false, true, vec![c2, c3])),
        (c3, (true, true, vec![c3])),
        (d1, (false, true, vec![d1, d1_sync])),
        (d1_sync, (true, true, vec![d1_sync])),
    ]);

    let mut drawn = Vec::new();
    let mut visited = HashSet::new();
    let outcome_sync = commit_sync_children_in(
        c1,
        false,
        false,
        &mut visited,
        &mut |id| Ok(tree[&id].clone()),
        &mut |id| {
            drawn.push(id);
            Ok(id == c3)
        },
    )
    .unwrap();
    assert!(outcome_sync.any_committed);
    assert!(outcome_sync.any_attached);
    assert_eq!(drawn, vec![c3, c2, c1]);

    drawn.clear();
    visited.clear();
    let outcome_desync = commit_sync_children_in(
        d1,
        false,
        false,
        &mut visited,
        &mut |id| Ok(tree[&id].clone()),
        &mut |id| {
            drawn.push(id);
            Ok(true)
        },
    )
    .unwrap();
    assert!(!outcome_desync.any_committed);
    assert!(!outcome_desync.any_attached);
    assert!(drawn.is_empty());
}

#[test]
fn test_subsurface_detach_and_parent_unmap_reset_frame_and_emit_unpause() {
    let log = Rc::new(RefCell::new(Vec::new()));
    let mut surfaces = HashMap::new();
    let parent = WlSurfaceId(1);
    let child = WlSurfaceId(2);
    let grandchild = WlSurfaceId(3);

    let mut p = FakeSurface::new(parent, &log);
    p.set_toplevel();
    surfaces.insert(parent, p);
    surfaces.insert(child, FakeSurface::new(child, &log));
    surfaces.insert(grandchild, FakeSurface::new(grandchild, &log));

    set_subsurface_role_in(
        parent,
        child,
        &mut surfaces,
        &mut |id| Ok(FakeSurface::new(id, &log)),
        &mut |s, pr, ch| attach_fake(&log, s, pr, ch),
    )
    .unwrap();
    set_subsurface_role_in(
        child,
        grandchild,
        &mut surfaces,
        &mut |id| Ok(FakeSurface::new(id, &log)),
        &mut |s, pr, ch| attach_fake(&log, s, pr, ch),
    )
    .unwrap();

    // Simulate both child and grandchild having an in-flight frame callback and
    // being marked withheld-paused before the parent unmaps.
    for id in [child, grandchild] {
        let s = surfaces.get_mut(&id).unwrap();
        s.frame_callback_completed = false;
        s.paused_withheld = true;
    }

    let unmap_transitions = reset_descendant_subsurfaces_on_parent_unmap_in(parent, &mut surfaces);
    assert_eq!(unmap_transitions, vec![(child, false), (grandchild, false)]);
    for id in [child, grandchild] {
        assert!(surfaces[&id].frame_callback_completed);
        assert!(!surfaces[&id].paused_withheld);
    }

    // Detaching `child` also resets both `child` and its `grandchild` subtree.
    for id in [child, grandchild] {
        let s = surfaces.get_mut(&id).unwrap();
        s.frame_callback_completed = false;
        s.paused_withheld = true;
    }
    let detach_transitions = detach_subsurface_in(child, &mut surfaces);
    assert_eq!(
        detach_transitions,
        vec![(child, false), (grandchild, false)]
    );
    for id in [child, grandchild] {
        assert!(surfaces[&id].frame_callback_completed);
        assert!(!surfaces[&id].paused_withheld);
    }
}

#[test]
fn test_commit_sync_children_cycle_guard() {
    let r = WlSurfaceId(1);
    let a = WlSurfaceId(2);
    let b = WlSurfaceId(3);
    let c = WlSurfaceId(4);

    let run = |tree: &HashMap<WlSurfaceId, (bool, bool, Vec<WlSurfaceId>)>,
               root: WlSurfaceId,
               child: WlSurfaceId|
     -> Vec<WlSurfaceId> {
        let mut visited = HashSet::from([root]);
        let mut drawn = Vec::new();
        commit_sync_children_in(
            child,
            false,
            false,
            &mut visited,
            &mut |id| Ok(tree[&id].clone()),
            &mut |id| {
                drawn.push(id);
                Ok(true)
            },
        )
        .unwrap();
        drawn
    };

    // 1. 2-node cycle involving root: `r -> a -> r` terminates cleanly without
    // revisiting `r` or overflowing the stack.
    let tree = HashMap::from([(a, (true, true, vec![a, r]))]);
    assert_eq!(run(&tree, r, a), vec![a]);

    // 2. 2-node cycle below root: `r -> a -> b -> a` visits each node once
    // bottom-up (`b` then `a`).
    let tree = HashMap::from([
        (a, (true, true, vec![a, b])),
        (b, (false, true, vec![b, a])),
    ]);
    assert_eq!(run(&tree, r, a), vec![b, a]);

    // 3. 3-node cycle involving root: `r -> a -> b -> r`.
    let tree = HashMap::from([
        (a, (true, true, vec![a, b])),
        (b, (false, true, vec![b, r])),
    ]);
    assert_eq!(run(&tree, r, a), vec![b, a]);

    // 4. 3-node cycle below root: `r -> a -> b -> c -> a` visits each node once
    // bottom-up (`c`, `b`, `a`).
    let tree = HashMap::from([
        (a, (true, true, vec![a, b])),
        (b, (false, true, vec![b, c])),
        (c, (true, true, vec![c, a])),
    ]);
    assert_eq!(run(&tree, r, a), vec![c, b, a]);
}

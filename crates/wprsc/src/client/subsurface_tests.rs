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
    DrawBuffer(WlSurfaceId),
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
    sync: bool,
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
    id: WlSurfaceId,
    log: Rc<RefCell<Vec<Op>>>,
    local_surface: Option<FakeWlSurface>,
    role: Option<FakeRole>,
    z_ordered_children: Vec<SubsurfacePosition>,
}

impl FakeSurface {
    fn new(id: WlSurfaceId, log: &Rc<RefCell<Vec<Op>>>) -> Self {
        log.borrow_mut().push(Op::CreateSurface(id));
        Self {
            id,
            log: Rc::clone(log),
            local_surface: Some(FakeWlSurface {
                id,
                log: Rc::clone(log),
            }),
            role: None,
            z_ordered_children: vec![pos(id)],
        }
    }

    fn set_toplevel(&mut self) {
        let surf = self.local_surface.take().unwrap();
        self.role = Some(FakeRole::Toplevel(surf));
    }

    fn set_sync(&mut self, sync: bool) {
        let Some(FakeRole::SubSurface(sub)) = &mut self.role else {
            panic!("expected subsurface role for {:?}", self.id);
        };
        sub.sync = sync;
    }
}

impl SubSurfaceNode for FakeSurface {
    fn subsurface_parent(&self) -> Option<WlSurfaceId> {
        match &self.role {
            Some(FakeRole::SubSurface(sub)) => Some(sub.parent),
            _ => None,
        }
    }

    fn subsurface_sync(&self) -> Option<bool> {
        match &self.role {
            Some(FakeRole::SubSurface(sub)) => Some(sub.sync),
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

    fn detach_local_subsurface(&mut self) -> Option<WlSurfaceId> {
        if !matches!(self.role, Some(FakeRole::SubSurface(_))) {
            return None;
        }
        let Some(FakeRole::SubSurface(sub)) = self.role.take() else {
            unreachable!();
        };
        let parent = sub.parent;
        self.local_surface = Some(sub.into_surface());
        Some(parent)
    }

    fn draw_buffer(&mut self) -> Result<()> {
        self.log.borrow_mut().push(Op::DrawBuffer(self.id));
        Ok(())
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
        sync: true,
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
fn test_commit_sync_children_cycle_guard() {
    let log = Rc::new(RefCell::new(Vec::new()));
    let mut surfaces = HashMap::new();
    let r = WlSurfaceId(1);
    let a = WlSurfaceId(2);
    let b = WlSurfaceId(3);
    let c = WlSurfaceId(4);

    let mut root = FakeSurface::new(r, &log);
    root.set_toplevel();
    surfaces.insert(r, root);
    surfaces.insert(a, FakeSurface::new(a, &log));
    surfaces.insert(b, FakeSurface::new(b, &log));
    surfaces.insert(c, FakeSurface::new(c, &log));

    set_subsurface_role_in(
        r,
        a,
        &mut surfaces,
        &mut |id| Ok(FakeSurface::new(id, &log)),
        &mut |s, p, ch| attach_fake(&log, s, p, ch),
    )
    .unwrap();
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
    // `a` is sync, `b` is desync (inherits sync from `a`), `c` is sync.
    surfaces.get_mut(&b).unwrap().set_sync(false);

    // 1. 2-node cycle involving root: `r -> a -> r` terminates cleanly without
    // revisiting `r` or overflowing the stack.
    surfaces.get_mut(&a).unwrap().z_ordered_children = vec![pos(a), pos(r)];
    log.borrow_mut().clear();
    commit_sync_children_in(r, &mut surfaces).unwrap();
    assert_eq!(*log.borrow(), vec![Op::DrawBuffer(a)]);

    // 2. 2-node cycle below root: `r -> a -> b -> a` visits each node once.
    surfaces.get_mut(&a).unwrap().z_ordered_children = vec![pos(a), pos(b)];
    surfaces.get_mut(&b).unwrap().z_ordered_children = vec![pos(b), pos(a)];
    log.borrow_mut().clear();
    commit_sync_children_in(r, &mut surfaces).unwrap();
    assert_eq!(*log.borrow(), vec![Op::DrawBuffer(a), Op::DrawBuffer(b)]);

    // 3. 3-node cycle involving root: `r -> a -> b -> r`.
    surfaces.get_mut(&a).unwrap().z_ordered_children = vec![pos(a), pos(b)];
    surfaces.get_mut(&b).unwrap().z_ordered_children = vec![pos(b), pos(r)];
    log.borrow_mut().clear();
    commit_sync_children_in(r, &mut surfaces).unwrap();
    assert_eq!(*log.borrow(), vec![Op::DrawBuffer(a), Op::DrawBuffer(b)]);

    // 4. 3-node cycle below root: `r -> a -> b -> c -> a` visits each node once.
    surfaces.get_mut(&a).unwrap().z_ordered_children = vec![pos(a), pos(b)];
    surfaces.get_mut(&b).unwrap().z_ordered_children = vec![pos(b), pos(c)];
    surfaces.get_mut(&c).unwrap().z_ordered_children = vec![pos(c), pos(a)];
    log.borrow_mut().clear();
    commit_sync_children_in(r, &mut surfaces).unwrap();
    assert_eq!(
        *log.borrow(),
        vec![Op::DrawBuffer(a), Op::DrawBuffer(b), Op::DrawBuffer(c)]
    );

    // 5. Calling `commit_sync_children_in` directly on a sync subsurface
    // returns early without drawing.
    log.borrow_mut().clear();
    commit_sync_children_in(a, &mut surfaces).unwrap();
    assert!(log.borrow().is_empty());
}

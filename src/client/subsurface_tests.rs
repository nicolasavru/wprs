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
fn test_reparent_while_old_parent_alive_and_detach_attach_subsurfaces_lifecycle() {
    let log = Rc::new(RefCell::new(Vec::new()));
    let mut surfaces = HashMap::new();
    let p1 = WlSurfaceId(10);
    let p2 = WlSurfaceId(20);
    let c1 = WlSurfaceId(30);
    let c2 = WlSurfaceId(40);

    surfaces.insert(p1, FakeSurface::new(p1, &log));
    surfaces.insert(p2, FakeSurface::new(p2, &log));
    log.borrow_mut().clear();

    // `detach_stale_subsurfaces_in` + `attach_subsurfaces_in` use
    // `surface_state.z_ordered_children` to create placeholder uncommitted
    // children `c1` and `c2`.
    detach_stale_subsurfaces_in(p1, &[pos(c1), pos(c2), pos(p1)], &mut surfaces).unwrap();
    attach_subsurfaces_in(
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
    detach_stale_subsurfaces_in(p2, &[pos(c1), pos(p2)], &mut surfaces).unwrap();
    attach_subsurfaces_in(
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
    detach_stale_subsurfaces_in(p1, &[pos(p1)], &mut surfaces).unwrap();
    attach_subsurfaces_in(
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
fn test_subsurface_intermediate_destroy_idempotency_role_rejection_and_attach_error() {
    let log = Rc::new(RefCell::new(Vec::new()));
    let mut surfaces = HashMap::new();
    let a = WlSurfaceId(10);
    let b = WlSurfaceId(20);
    let c = WlSurfaceId(30);
    let toplevel = WlSurfaceId(40);
    let bad_child = WlSurfaceId(50);

    surfaces.insert(a, FakeSurface::new(a, &log));
    surfaces.insert(b, FakeSurface::new(b, &log));
    surfaces.insert(c, FakeSurface::new(c, &log));
    let mut tl_surface = FakeSurface::new(toplevel, &log);
    tl_surface.set_toplevel();
    surfaces.insert(toplevel, tl_surface);
    surfaces.insert(bad_child, FakeSurface::new(bad_child, &log));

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

    // Same-parent `set_subsurface_role_in` is idempotent with zero Wayland
    // churn and backfills `parent.z_ordered_children` if missing.
    surfaces.get_mut(&a).unwrap().z_ordered_children = vec![pos(a)];
    log.borrow_mut().clear();
    set_subsurface_role_in(
        a,
        b,
        &mut surfaces,
        &mut |id| Ok(FakeSurface::new(id, &log)),
        &mut |s, p, ch| attach_fake(&log, s, p, ch),
    )
    .unwrap();
    assert!(log.borrow().is_empty());
    assert_eq!(surfaces[&a].z_ordered_children, vec![pos(a), pos(b)]);

    // Rejecting a surface that already has a non-subsurface role leaves both
    // surfaces untouched.
    log.borrow_mut().clear();
    assert!(
        set_subsurface_role_in(
            a,
            toplevel,
            &mut surfaces,
            &mut |id| Ok(FakeSurface::new(id, &log)),
            &mut |s, p, ch| attach_fake(&log, s, p, ch),
        )
        .is_err()
    );
    assert!(log.borrow().is_empty());
    assert!(surfaces[&toplevel].has_non_subsurface_role());
    assert_eq!(surfaces[&a].z_ordered_children, vec![pos(a), pos(b)]);

    // If `attach_subsurface` fails, `parent.z_ordered_children` must not be
    // polluted with the unattached child.
    log.borrow_mut().clear();
    assert!(
        set_subsurface_role_in(
            a,
            bad_child,
            &mut surfaces,
            &mut |id| Ok(FakeSurface::new(id, &log)),
            &mut |_, _, _| bail!("injected attach failure"),
        )
        .is_err()
    );
    assert_eq!(surfaces[&bad_child].subsurface_parent(), None);
    assert_eq!(surfaces[&a].z_ordered_children, vec![pos(a), pos(b)]);

    // Destroying intermediate subsurface `b` in `a -> b -> c` detaches `c`
    // before dropping `b`'s subsurface and surface, prunes `b` from `a`, and
    // keeps `c` alive.
    log.borrow_mut().clear();
    destroy_surface_in(b, &mut surfaces);
    assert_eq!(
        *log.borrow(),
        vec![
            Op::DestroySubsurface {
                child: c,
                parent: b,
            },
            Op::DestroySubsurface {
                child: b,
                parent: a,
            },
            Op::DestroySurface(b),
        ]
    );
    assert!(!surfaces.contains_key(&b));
    assert_eq!(surfaces[&a].z_ordered_children, vec![pos(a)]);
    assert!(surfaces[&c].role.is_none());
    assert!(surfaces[&c].local_surface.is_some());
}

#[test]
fn test_parent_child_subsurface_inversion_both_commit_orders_and_role_none() {
    let apply_commit = |log: &Rc<RefCell<Vec<Op>>>,
                        surfaces: &mut HashMap<WlSurfaceId, FakeSurface>,
                        surface_id: WlSurfaceId,
                        new_parent: Option<WlSurfaceId>,
                        z_ordered_children: &[SubsurfacePosition]|
     -> Result<()> {
        detach_stale_subsurfaces_in(surface_id, z_ordered_children, surfaces)?;
        match new_parent {
            Some(parent_id) => set_subsurface_role_in(
                parent_id,
                surface_id,
                surfaces,
                &mut |id| Ok(FakeSurface::new(id, log)),
                &mut |s, p, c| attach_fake(log, s, p, c),
            )?,
            None => detach_subsurface_in(surface_id, surfaces),
        }
        attach_subsurfaces_in(
            surface_id,
            z_ordered_children,
            surfaces,
            &mut |id| Ok(FakeSurface::new(id, log)),
            &mut |s, p, c| attach_fake(log, s, p, c),
        )
    };

    let make_chain = || {
        let log = Rc::new(RefCell::new(Vec::new()));
        let mut surfaces = HashMap::new();
        let root = WlSurfaceId(1);
        let a = WlSurfaceId(2);
        let b = WlSurfaceId(3);
        let mut root_surf = FakeSurface::new(root, &log);
        root_surf.set_toplevel();
        surfaces.insert(root, root_surf);
        surfaces.insert(a, FakeSurface::new(a, &log));
        surfaces.insert(b, FakeSurface::new(b, &log));
        set_subsurface_role_in(
            root,
            a,
            &mut surfaces,
            &mut |id| Ok(FakeSurface::new(id, &log)),
            &mut |s, p, c| attach_fake(&log, s, p, c),
        )
        .unwrap();
        set_subsurface_role_in(
            a,
            b,
            &mut surfaces,
            &mut |id| Ok(FakeSurface::new(id, &log)),
            &mut |s, p, c| attach_fake(&log, s, p, c),
        )
        .unwrap();
        log.borrow_mut().clear();
        (log, surfaces, root, a, b)
    };

    // 1. Invert `root -> a -> b` into `root -> b -> a` with `Commit(b)` first.
    let (log, mut surfaces, root, a, b) = make_chain();
    apply_commit(&log, &mut surfaces, b, Some(root), &[pos(a), pos(b)]).unwrap();
    assert_eq!(surfaces[&b].subsurface_parent(), Some(root));
    assert_eq!(surfaces[&a].subsurface_parent(), Some(b));
    assert_eq!(surfaces[&root].z_ordered_children, vec![pos(root), pos(b)]);
    assert_eq!(surfaces[&b].z_ordered_children, vec![pos(b), pos(a)]);
    assert_eq!(surfaces[&a].z_ordered_children, vec![pos(a)]);
    // Follow-up `Commit(a)` is idempotent with zero Wayland churn.
    log.borrow_mut().clear();
    apply_commit(&log, &mut surfaces, a, Some(b), &[pos(a)]).unwrap();
    assert!(log.borrow().is_empty());

    // 2. Invert `root -> a -> b` into `root -> b -> a` with `Commit(a)` first.
    let (log, mut surfaces, root, a, b) = make_chain();
    apply_commit(&log, &mut surfaces, a, Some(b), &[pos(a)]).unwrap();
    assert_eq!(surfaces[&b].subsurface_parent(), None);
    assert_eq!(surfaces[&a].subsurface_parent(), Some(b));
    assert_eq!(surfaces[&root].z_ordered_children, vec![pos(root)]);
    apply_commit(&log, &mut surfaces, b, Some(root), &[pos(a), pos(b)]).unwrap();
    assert_eq!(surfaces[&b].subsurface_parent(), Some(root));
    assert_eq!(surfaces[&a].subsurface_parent(), Some(b));
    assert_eq!(surfaces[&root].z_ordered_children, vec![pos(root), pos(b)]);
    assert_eq!(surfaces[&b].z_ordered_children, vec![pos(b), pos(a)]);

    // 3. Invert `root -> a -> b` into parentless `b -> a` (`b` has `role: None`)
    // with `Commit(b)` first.
    let (log, mut surfaces, root, a, b) = make_chain();
    apply_commit(&log, &mut surfaces, b, None, &[pos(a), pos(b)]).unwrap();
    assert_eq!(surfaces[&b].subsurface_parent(), None);
    assert_eq!(surfaces[&a].subsurface_parent(), Some(b));
    assert_eq!(surfaces[&root].z_ordered_children, vec![pos(root)]);
    assert_eq!(surfaces[&b].z_ordered_children, vec![pos(b), pos(a)]);
    assert_eq!(surfaces[&a].z_ordered_children, vec![pos(a)]);
}

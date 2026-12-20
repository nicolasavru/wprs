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

use std::cmp::Reverse;
use std::collections::HashMap;
#[cfg(not(kani))]
use std::collections::HashSet;

use smithay_client_toolkit::compositor::CompositorState;
use smithay_client_toolkit::compositor::Surface;
use smithay_client_toolkit::reexports::client::QueueHandle;
use smithay_client_toolkit::reexports::client::protocol::wl_subcompositor::WlSubcompositor;
use smithay_client_toolkit::reexports::client::protocol::wl_subsurface::WlSubsurface;
use smithay_client_toolkit::reexports::client::protocol::wl_surface::WlSurface;
use smithay_client_toolkit::reexports::protocols::wp::fractional_scale::v1::client::wp_fractional_scale_manager_v1::WpFractionalScaleManagerV1;
use smithay_client_toolkit::shell::WaylandSurface;

#[cfg(kani)]
use self::kani_proofs::KaniSet as HashSet;
use crate::client::ObjectBimap;
use crate::client::RemoteSurface;
use crate::client::Role;
use crate::client::SurfaceFlushContext;
use crate::client::WprsClientState;
use crate::client::ZOrderMove;
use crate::client::smithay_handlers::SubSurfaceData;
use wprs_protocol::fallible_entry::FallibleEntryExt;
use wprs_protocol::prelude::*;
use wprs_protocol::serialization::ClientId;
use wprs_protocol::serialization::geometry::Point;
use wprs_protocol::serialization::wayland::SubSurfaceState;
use wprs_protocol::serialization::wayland::SubsurfacePosition;
use wprs_protocol::serialization::wayland::SurfaceState;
use wprs_protocol::serialization::wayland::WlSurfaceId;

pub trait SubSurfaceNode {
    fn subsurface_parent(&self) -> Option<WlSurfaceId>;
    fn has_non_subsurface_role(&self) -> bool;
    fn z_ordered_children(&self) -> &[SubsurfacePosition];
    fn z_ordered_children_mut(&mut self) -> &mut Vec<SubsurfacePosition>;
    /// Destroys the active `wl_subsurface` while keeping the underlying
    /// `wl_surface` alive. Returns `(previous_parent_id, pause_transition)` if
    /// detached.
    fn detach_local_subsurface(&mut self) -> Option<(WlSurfaceId, Option<bool>)>;
    /// Resets frame-callback and pause-tracker state when an ancestor unmaps,
    /// returning any `Paused(false)` transition to emit.
    fn reset_unmapped_subsurface_pause(&mut self) -> Option<bool>;
}

impl SubSurfaceNode for RemoteSurface {
    fn subsurface_parent(&self) -> Option<WlSurfaceId> {
        self.role
            .as_ref()
            .and_then(Role::as_sub_surface)
            .map(|sub| sub.parent)
    }

    fn has_non_subsurface_role(&self) -> bool {
        self.role
            .as_ref()
            .is_some_and(|role| !matches!(role, Role::SubSurface(_)))
    }

    fn z_ordered_children(&self) -> &[SubsurfacePosition] {
        &self.z_ordered_children
    }

    fn z_ordered_children_mut(&mut self) -> &mut Vec<SubsurfacePosition> {
        &mut self.z_ordered_children
    }

    fn detach_local_subsurface(&mut self) -> Option<(WlSurfaceId, Option<bool>)> {
        if !matches!(self.role, Some(Role::SubSurface(_))) {
            return None;
        }
        let Some(Role::SubSurface(subsurface)) = self.role.take() else {
            unreachable!();
        };
        let parent_id = subsurface.parent;
        self.local_surface = Some(subsurface.into_surface());
        // Detaching a subsurface immediately unmaps it on the host compositor
        // so any outstanding `wl_surface.frame` callback may never fire.
        self.frame_callback_completed = true;
        let pause_transition = self.pause_tracker.on_unmap();
        Some((parent_id, pause_transition))
    }

    fn reset_unmapped_subsurface_pause(&mut self) -> Option<bool> {
        self.frame_callback_completed = true;
        self.pause_tracker.on_unmap()
    }
}

fn is_subsurface_ancestor<S: SubSurfaceNode>(
    ancestor: WlSurfaceId,
    mut node: WlSurfaceId,
    surfaces: &HashMap<WlSurfaceId, S>,
) -> bool {
    for _ in 0..=surfaces.len() {
        if node == ancestor {
            return true;
        }
        let Some(parent) = surfaces
            .get(&node)
            .and_then(SubSurfaceNode::subsurface_parent)
        else {
            return false;
        };
        node = parent;
    }
    false
}

pub fn detach_subsurface_in<S: SubSurfaceNode>(
    surface_id: WlSurfaceId,
    surfaces: &mut HashMap<WlSurfaceId, S>,
) -> Vec<(WlSurfaceId, bool)> {
    let Some((old_parent_id, pause_transition)) = surfaces
        .get_mut(&surface_id)
        .and_then(SubSurfaceNode::detach_local_subsurface)
    else {
        return Vec::new();
    };
    if let Some(parent) = surfaces.get_mut(&old_parent_id) {
        parent
            .z_ordered_children_mut()
            .retain(|child| child.id != surface_id);
    }
    let mut transitions = Vec::new();
    if let Some(paused) = pause_transition {
        transitions.push((surface_id, paused));
    }
    // Detaching `surface_id` also unmaps its entire subsurface subtree.
    transitions.extend(reset_descendant_subsurfaces_on_parent_unmap_in(
        surface_id, surfaces,
    ));
    transitions
}

fn reset_descendant_subsurfaces_on_parent_unmap_in<S: SubSurfaceNode>(
    parent_id: WlSurfaceId,
    surfaces: &mut HashMap<WlSurfaceId, S>,
) -> Vec<(WlSurfaceId, bool)> {
    let mut visited = HashSet::new();
    visited.insert(parent_id);
    let mut stack = vec![parent_id];
    let mut descendants = Vec::new();
    while let Some(cur) = stack.pop() {
        let mut child_ids: Vec<WlSurfaceId> = surfaces
            .iter()
            .filter_map(|(&id, s)| (s.subsurface_parent() == Some(cur)).then_some(id))
            .collect();
        child_ids.sort_unstable_by_key(|id| id.0);
        for child_id in child_ids {
            if visited.insert(child_id) {
                descendants.push(child_id);
                stack.push(child_id);
            }
        }
    }
    let mut transitions = Vec::new();
    for desc_id in descendants {
        if let Some(surface) = surfaces.get_mut(&desc_id)
            && let Some(paused) = surface.reset_unmapped_subsurface_pause()
        {
            transitions.push((desc_id, paused));
        }
    }
    transitions
}

fn detach_children_of_in<S: SubSurfaceNode>(
    parent_id: WlSurfaceId,
    surfaces: &mut HashMap<WlSurfaceId, S>,
) -> Vec<(WlSurfaceId, bool)> {
    let mut child_ids: Vec<WlSurfaceId> = surfaces
        .iter()
        .filter_map(|(&id, surface)| (surface.subsurface_parent() == Some(parent_id)).then_some(id))
        .collect();
    child_ids.sort_unstable_by_key(|id| id.0);
    let mut transitions = Vec::new();
    for child_id in child_ids {
        transitions.extend(detach_subsurface_in(child_id, surfaces));
    }
    transitions
}

fn subsurface_chain_depth_in<S: SubSurfaceNode>(
    surfaces: &HashMap<WlSurfaceId, S>,
    id: WlSurfaceId,
) -> usize {
    let max_depth = surfaces.len();
    let mut depth = 0usize;
    let mut cur = id;
    while depth < max_depth {
        let Some(parent) = surfaces
            .get(&cur)
            .and_then(SubSurfaceNode::subsurface_parent)
        else {
            break;
        };
        depth += 1;
        cur = parent;
    }
    depth
}

pub fn detach_all_subsurfaces_in<S: SubSurfaceNode>(surfaces: &mut HashMap<WlSurfaceId, S>) {
    let mut subsurface_ids: Vec<(usize, WlSurfaceId)> = surfaces
        .iter()
        .filter_map(|(&id, surface)| {
            surface
                .subsurface_parent()
                .map(|_| (subsurface_chain_depth_in(surfaces, id), id))
        })
        .collect();
    subsurface_ids.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.0.cmp(&b.1.0)));
    for (_, surface_id) in subsurface_ids {
        let _ = detach_subsurface_in(surface_id, surfaces);
    }
}

pub fn destroy_surface_in<S: SubSurfaceNode>(
    surface_id: WlSurfaceId,
    surfaces: &mut HashMap<WlSurfaceId, S>,
) -> Vec<(WlSurfaceId, bool)> {
    let Some(surface) = surfaces.remove(&surface_id) else {
        return Vec::new();
    };
    // Detach child subsurfaces while `surface` (and its `wl_surface`) is still
    // alive so every child `wl_subsurface.destroy()` precedes parent
    // `wl_surface.destroy()`.
    let transitions = detach_children_of_in(surface_id, surfaces);
    if let Some(parent_id) = surface.subsurface_parent()
        && let Some(parent) = surfaces.get_mut(&parent_id)
    {
        parent
            .z_ordered_children_mut()
            .retain(|child| child.id != surface_id);
    }
    drop(surface);
    transitions
}

pub fn set_subsurface_role_in<S: SubSurfaceNode>(
    parent_id: WlSurfaceId,
    surface_id: WlSurfaceId,
    surfaces: &mut HashMap<WlSurfaceId, S>,
    create_surface: &mut impl FnMut(WlSurfaceId) -> Result<S>,
    attach_subsurface: &mut impl FnMut(
        &mut HashMap<WlSurfaceId, S>,
        WlSurfaceId,
        WlSurfaceId,
    ) -> Result<()>,
) -> Result<Vec<(WlSurfaceId, bool)>> {
    if parent_id == surface_id || is_subsurface_ancestor(surface_id, parent_id, surfaces) {
        bail!("refusing to create cyclic subsurface {surface_id:?} -> {parent_id:?}");
    }

    let (current_parent, has_non_subsurface_role) = {
        let surface = surfaces.get(&surface_id).location(loc!())?;
        (
            surface.subsurface_parent(),
            surface.has_non_subsurface_role(),
        )
    };
    if has_non_subsurface_role {
        bail!("surface {surface_id:?} already has a non-subsurface role");
    }
    if current_parent == Some(parent_id) {
        if let Some(parent) = surfaces.get_mut(&parent_id)
            && !parent
                .z_ordered_children()
                .iter()
                .any(|child| child.id == surface_id)
        {
            parent.z_ordered_children_mut().push(SubsurfacePosition {
                id: surface_id,
                position: (0, 0).into(),
            });
        }
        return Ok(Vec::new());
    }
    let transitions = if current_parent.is_some() {
        // Destroy the old `wl_subsurface` before creating a new one for the new
        // parent; Wayland forbids calling `get_subsurface` while an existing
        // `wl_subsurface` object is still attached.
        detach_subsurface_in(surface_id, surfaces)
    } else {
        Vec::new()
    };

    // It's possible that on initial sync or before the parent commits, the
    // server sent over a subsurface before the parent surface, so insert a
    // placeholder entry for the parent here if we need to.
    let remote_parent_surface = surfaces
        .entry(parent_id)
        .or_insert_with_result(|| create_surface(parent_id))
        .location(loc!())?;
    if !remote_parent_surface
        .z_ordered_children()
        .iter()
        .any(|child| child.id == surface_id)
    {
        remote_parent_surface
            .z_ordered_children_mut()
            .push(SubsurfacePosition {
                id: surface_id,
                position: (0, 0).into(),
            });
    }

    attach_subsurface(surfaces, parent_id, surface_id).location(loc!())?;
    Ok(transitions)
}

pub fn populate_subsurfaces_in<S: SubSurfaceNode>(
    parent_id: WlSurfaceId,
    new_children: &[SubsurfacePosition],
    surfaces: &mut HashMap<WlSurfaceId, S>,
    create_surface: &mut impl FnMut(WlSurfaceId) -> Result<S>,
    attach_subsurface: &mut impl FnMut(
        &mut HashMap<WlSurfaceId, S>,
        WlSurfaceId,
        WlSurfaceId,
    ) -> Result<()>,
) -> Result<Vec<(WlSurfaceId, bool)>> {
    let new_child_ids: HashSet<WlSurfaceId> = new_children
        .iter()
        .filter(|c| c.id != parent_id)
        .map(|c| c.id)
        .collect();

    let stale_child_ids: Vec<WlSurfaceId> = {
        let parent = surfaces.get_mut(&parent_id).location(loc!())?;
        let stale: Vec<WlSurfaceId> = parent
            .z_ordered_children()
            .iter()
            .filter(|c| c.id != parent_id && !new_child_ids.contains(&c.id))
            .map(|c| c.id)
            .collect();
        parent
            .z_ordered_children_mut()
            .retain(|c| c.id == parent_id || new_child_ids.contains(&c.id));
        stale
    };
    let mut transitions = Vec::new();
    for stale_id in stale_child_ids {
        if surfaces
            .get(&stale_id)
            .and_then(SubSurfaceNode::subsurface_parent)
            == Some(parent_id)
        {
            transitions.extend(detach_subsurface_in(stale_id, surfaces));
        }
    }

    for child in new_children.iter().filter(|c| c.id != parent_id) {
        surfaces
            .entry(child.id)
            .or_insert_with_result(|| create_surface(child.id))
            .location(loc!())?;

        transitions.extend(
            set_subsurface_role_in(
                parent_id,
                child.id,
                surfaces,
                create_surface,
                attach_subsurface,
            )
            .location(loc!())?,
        );
    }
    Ok(transitions)
}

pub(crate) fn detach_subsurface(
    surface_id: WlSurfaceId,
    surfaces: &mut HashMap<WlSurfaceId, RemoteSurface>,
) -> Vec<(WlSurfaceId, bool)> {
    detach_subsurface_in(surface_id, surfaces)
}

pub(crate) fn reset_descendant_subsurfaces_on_parent_unmap(
    parent_id: WlSurfaceId,
    surfaces: &mut HashMap<WlSurfaceId, RemoteSurface>,
) -> Vec<(WlSurfaceId, bool)> {
    reset_descendant_subsurfaces_on_parent_unmap_in(parent_id, surfaces)
}

pub(crate) fn destroy_surface(
    surface_id: WlSurfaceId,
    surfaces: &mut HashMap<WlSurfaceId, RemoteSurface>,
) -> Vec<(WlSurfaceId, bool)> {
    destroy_surface_in(surface_id, surfaces)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn populate_subsurfaces(
    client_id: ClientId,
    parent_id: WlSurfaceId,
    new_children: &[SubsurfacePosition],
    surfaces: &mut HashMap<WlSurfaceId, RemoteSurface>,
    compositor: &CompositorState,
    subcompositor: &WlSubcompositor,
    wp_fractional_scale_manager: Option<&WpFractionalScaleManagerV1>,
    qh: &QueueHandle<WprsClientState>,
    object_bimap: &mut ObjectBimap,
) -> Result<Vec<(WlSurfaceId, bool)>> {
    populate_subsurfaces_in(
        parent_id,
        new_children,
        surfaces,
        &mut |id| {
            RemoteSurface::new(
                client_id,
                id,
                compositor,
                wp_fractional_scale_manager,
                qh,
                object_bimap,
            )
        },
        &mut |surfaces, parent_id, surface_id| {
            RemoteSubSurface::attach(parent_id, surface_id, surfaces, subcompositor, qh)
        },
    )
}

#[derive(Debug, Default, Copy, Clone, Eq, PartialEq)]
pub struct SyncCommitOutcome {
    pub any_committed: bool,
    pub any_attached: bool,
}

impl SyncCommitOutcome {
    fn merge(&mut self, other: Self) {
        self.any_committed |= other.any_committed;
        self.any_attached |= other.any_attached;
    }
}

pub fn commit_sync_children_in<FInspect, FDraw>(
    surface_id: WlSurfaceId,
    parent_is_sync: bool,
    only_dirty: bool,
    visited: &mut HashSet<WlSurfaceId>,
    inspect: &mut FInspect,
    draw: &mut FDraw,
) -> Result<SyncCommitOutcome>
where
    FInspect: FnMut(WlSurfaceId) -> Result<(bool, bool, Vec<WlSurfaceId>)>,
    FDraw: FnMut(WlSurfaceId) -> Result<bool>,
{
    if !visited.insert(surface_id) {
        return Ok(SyncCommitOutcome::default());
    }
    let (surface_is_sync, is_dirty, children) = inspect(surface_id)?;
    let is_sync = parent_is_sync || surface_is_sync;
    if !is_sync {
        return Ok(SyncCommitOutcome::default());
    }

    let mut outcome = SyncCommitOutcome::default();
    for child in children.into_iter().filter(|&id| id != surface_id) {
        outcome.merge(
            commit_sync_children_in(child, is_sync, only_dirty, visited, inspect, draw)
                .location(loc!())?,
        );
    }

    if !only_dirty || is_dirty {
        let attached = draw(surface_id)?;
        outcome.any_committed = true;
        outcome.any_attached |= attached;
    }
    Ok(outcome)
}

fn commit_sync_children_impl(
    surface_id: WlSurfaceId,
    surfaces: &mut HashMap<WlSurfaceId, RemoteSurface>,
    parent_is_sync: bool,
    only_dirty: bool,
    flush_ctx: SurfaceFlushContext<'_>,
    visited: &mut HashSet<WlSurfaceId>,
) -> Result<SyncCommitOutcome> {
    let surfaces_cell = std::cell::RefCell::new(surfaces);
    commit_sync_children_in(
        surface_id,
        parent_is_sync,
        only_dirty,
        visited,
        &mut |id| {
            let surfaces = surfaces_cell.borrow();
            let remote_surface = surfaces.get(&id).location(loc!())?;
            let surface_is_sync = remote_surface
                .role
                .as_ref()
                .location(loc!())?
                .as_sub_surface()
                .location(loc!())?
                .sync;
            let is_dirty = remote_surface.has_dirty_buffer() || remote_surface.has_pending_attrs();
            let children = remote_surface
                .z_ordered_children
                .iter()
                .map(|c| c.id)
                .collect();
            Ok((surface_is_sync, is_dirty, children))
        },
        &mut |id| {
            let mut surfaces = surfaces_cell.borrow_mut();
            let remote_surface = surfaces.get_mut(&id).location(loc!())?;
            remote_surface.draw_buffer(flush_ctx)
        },
    )
}

/// Computes a deterministic bottom-up `wl_surface.commit()` order for surfaces
/// whose double-buffered extension state was freshly materialized (e.g., on
/// dynamic global advertisement or capability activation).
///
/// `sync_parent_of(id)` returns `Some(parent)` only when `id` is a synchronized
/// subsurface whose pending state requires `parent` to commit before taking
/// effect. Every synchronized child precedes its ancestors so one pass flushes
/// arbitrary synchronized subsurface chains without duplicate commits.
pub fn collect_sync_subsurface_commit_order<F>(
    updated: &[WlSurfaceId],
    max_depth: usize,
    sync_parent_of: F,
) -> Vec<WlSurfaceId>
where
    F: Fn(WlSurfaceId) -> Option<WlSurfaceId>,
{
    let mut to_commit = HashSet::new();
    for &id in updated {
        let mut cur = id;
        for _ in 0..=max_depth {
            if !to_commit.insert(cur) {
                break;
            }
            let Some(parent) = sync_parent_of(cur) else {
                break;
            };
            cur = parent;
        }
    }

    let mut ordered: Vec<(usize, WlSurfaceId)> = Vec::with_capacity(to_commit.len());
    for id in to_commit {
        let mut depth = 0usize;
        let mut cur = id;
        while depth < max_depth {
            let Some(parent) = sync_parent_of(cur) else {
                break;
            };
            depth += 1;
            cur = parent;
        }
        ordered.push((depth, id));
    }
    if ordered.len() <= 16 {
        for i in 1..ordered.len() {
            let key = ordered[i];
            let mut j = i;
            while j > 0
                && (Reverse(ordered[j - 1].0), ordered[j - 1].1.0) > (Reverse(key.0), key.1.0)
            {
                ordered[j] = ordered[j - 1];
                j -= 1;
            }
            ordered[j] = key;
        }
    } else {
        #[cfg(not(kani))]
        ordered.sort_unstable_by_key(|&(depth, id)| (Reverse(depth), id.0));
        #[cfg(kani)]
        unreachable!("KaniSet capacity <= 16");
    }
    let mut result = Vec::with_capacity(ordered.len());
    for (_, id) in ordered {
        result.push(id);
    }
    result
}

fn walk_sync_children(
    surface_id: WlSurfaceId,
    surfaces: &mut HashMap<WlSurfaceId, RemoteSurface>,
    only_dirty: bool,
    flush_ctx: SurfaceFlushContext<'_>,
) -> Result<SyncCommitOutcome> {
    let Some(surface) = surfaces.get(&surface_id) else {
        return Ok(SyncCommitOutcome::default());
    };

    // If the current surface is a sync subsurface, then don't process its
    // children and let them be processed when the closest desync ancestor is
    // being processed.
    if let Some(Role::SubSurface(subsurface)) = &surface.role
        && subsurface.sync
    {
        return Ok(SyncCommitOutcome::default());
    }

    let mut visited = HashSet::from([surface_id]);
    let mut outcome = SyncCommitOutcome::default();
    let children = surface.z_ordered_children.clone();
    for child in children.into_iter().filter(|c| c.id != surface_id) {
        outcome.merge(commit_sync_children_impl(
            child.id,
            surfaces,
            false,
            only_dirty,
            flush_ctx,
            &mut visited,
        )?);
    }
    Ok(outcome)
}

pub(crate) fn commit_sync_children(
    surface_id: WlSurfaceId,
    surfaces: &mut HashMap<WlSurfaceId, RemoteSurface>,
    flush_ctx: SurfaceFlushContext<'_>,
) -> Result<bool> {
    Ok(walk_sync_children(surface_id, surfaces, false, flush_ctx)?.any_attached)
}

pub(crate) fn commit_dirty_sync_children(
    surface_id: WlSurfaceId,
    surfaces: &mut HashMap<WlSurfaceId, RemoteSurface>,
    flush_ctx: SurfaceFlushContext<'_>,
) -> Result<SyncCommitOutcome> {
    walk_sync_children(surface_id, surfaces, true, flush_ctx)
}

pub(crate) fn reorder_subsurfaces(
    surface_id: WlSurfaceId,
    surface_state: &SurfaceState,
    surfaces: &mut HashMap<WlSurfaceId, RemoteSurface>,
) -> Result<()> {
    enum ResolvedZOrderMove<'a> {
        PlaceAbove(&'a WlSubsurface, &'a WlSurface),
        PlaceBelow(&'a WlSubsurface, &'a WlSurface),
    }

    let moves = {
        let remote_surface = surfaces.get_mut(&surface_id).location(loc!())?;
        remote_surface.reorder_children(&surface_state.z_ordered_children)
    };

    let moves: Result<Vec<_>> = moves
        .iter()
        .map(|&mv| -> Result<ResolvedZOrderMove<'_>> {
            let (surf_to_move, sibling, above) = match mv {
                ZOrderMove::PlaceAbove { surface, sibling } => (surface, sibling, true),
                ZOrderMove::PlaceBelow { surface, sibling } => (surface, sibling, false),
            };
            let sub = surfaces
                .get(&surf_to_move)
                .location(loc!())?
                .get_role()
                .location(loc!())?
                .as_sub_surface()
                .location(loc!())?;
            if sub.parent != surface_id {
                bail!(
                    "subsurface {surf_to_move:?} has parent {:?}, expected {surface_id:?}",
                    sub.parent
                );
            }
            let sibling_surface = surfaces.get(&sibling).location(loc!())?.wl_surface();
            Ok(if above {
                ResolvedZOrderMove::PlaceAbove(&sub.local_subsurface.0, sibling_surface)
            } else {
                ResolvedZOrderMove::PlaceBelow(&sub.local_subsurface.0, sibling_surface)
            })
        })
        .collect();

    let moves = moves.location(loc!())?;
    let moved = !moves.is_empty();
    for mv in moves {
        match mv {
            ResolvedZOrderMove::PlaceAbove(sub, sibling) => sub.place_above(sibling),
            ResolvedZOrderMove::PlaceBelow(sub, sibling) => sub.place_below(sibling),
        }
    }
    if moved
        && let Some(Role::XdgToplevel(toplevel)) =
            surfaces.get_mut(&surface_id).and_then(|s| s.role.as_mut())
    {
        toplevel.mark_border_z_order_dirty();
    }

    let children = surfaces
        .get(&surface_id)
        .location(loc!())?
        .z_ordered_children
        .clone();

    for child in children.into_iter().filter(|c| c.id != surface_id) {
        let sub = surfaces
            .get_mut(&child.id)
            .location(loc!())?
            .role
            .as_mut()
            .location(loc!())?
            .as_sub_surface_mut()
            .location(loc!())?;
        if sub.parent != surface_id {
            bail!(
                "subsurface {:?} has parent {:?}, expected {surface_id:?}",
                child.id,
                sub.parent
            );
        }
        sub.set_position(child.position);
    }

    Ok(())
}

#[derive(Debug)]
struct OwnedSubSurface(WlSubsurface);

impl Drop for OwnedSubSurface {
    fn drop(&mut self) {
        self.0.destroy();
    }
}

#[derive(Debug)]
pub struct RemoteSubSurface {
    pub(crate) parent: WlSurfaceId,
    pub(crate) sync: bool,
    pub(crate) position: Point<i32>,
    // Declared before `local_surface` so `wl_subsurface` is destroyed before
    // `wl_surface` on drop.
    local_subsurface: OwnedSubSurface,
    pub(crate) local_surface: Surface,
}

impl RemoteSubSurface {
    pub(crate) fn into_surface(self) -> Surface {
        drop(self.local_subsurface);
        self.local_surface
    }

    pub(crate) fn set_position(&mut self, position: Point<i32>) {
        if self.position == position {
            return;
        }
        debug!(
            "Setting subsurface position from {:?} to {:?}.",
            (self.position.x, self.position.y),
            (position.x, position.y)
        );
        self.local_subsurface.0.set_position(position.x, position.y);
        self.position = position;
    }

    fn attach(
        parent_id: WlSurfaceId,
        surface_id: WlSurfaceId,
        surfaces: &mut HashMap<WlSurfaceId, RemoteSurface>,
        subcompositor: &WlSubcompositor,
        qh: &QueueHandle<WprsClientState>,
    ) -> Result<()> {
        let parent = surfaces.get_mut(&parent_id).location(loc!())?;
        if let Some(Role::XdgToplevel(toplevel)) = &mut parent.role {
            toplevel.mark_border_z_order_dirty();
        }
        let parent = parent.wl_surface().clone();
        let surface = surfaces.get_mut(&surface_id).location(loc!())?;
        let local_surface = surface.local_surface.take().location(loc!())?;
        let local_subsurface =
            subcompositor.get_subsurface(local_surface.wl_surface(), &parent, qh, SubSurfaceData);
        surface.role = Some(Role::SubSurface(Self {
            parent: parent_id,
            sync: true,
            position: (0, 0).into(),
            local_subsurface: OwnedSubSurface(local_subsurface),
            local_surface,
        }));
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn set_role(
        client_id: ClientId,
        parent_id: WlSurfaceId,
        surface_id: WlSurfaceId,
        surfaces: &mut HashMap<WlSurfaceId, RemoteSurface>,
        compositor: &CompositorState,
        subcompositor: &WlSubcompositor,
        wp_fractional_scale_manager: Option<&WpFractionalScaleManagerV1>,
        qh: &QueueHandle<WprsClientState>,
        object_bimap: &mut ObjectBimap,
    ) -> Result<Vec<(WlSurfaceId, bool)>> {
        set_subsurface_role_in(
            parent_id,
            surface_id,
            surfaces,
            &mut |id| {
                RemoteSurface::new(
                    client_id,
                    id,
                    compositor,
                    wp_fractional_scale_manager,
                    qh,
                    object_bimap,
                )
            },
            &mut |surfaces, parent_id, surface_id| {
                Self::attach(parent_id, surface_id, surfaces, subcompositor, qh)
            },
        )
    }

    pub fn update(subsurface_state: &SubSurfaceState, surface: &mut RemoteSurface) -> Result<()> {
        let role = &mut surface
            .role
            .as_mut()
            .location(loc!())?
            .as_sub_surface_mut()
            .location(loc!())?;

        role.set_position(subsurface_state.location);

        if role.sync == subsurface_state.sync {
            return Ok(());
        }

        role.sync = subsurface_state.sync;

        if role.sync {
            role.local_subsurface.0.set_sync();
        } else {
            role.local_subsurface.0.set_desync();
        }

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn apply(
        client_id: ClientId,
        surface_state: SurfaceState,
        surface_id: WlSurfaceId,
        surfaces: &mut HashMap<WlSurfaceId, RemoteSurface>,
        compositor: &CompositorState,
        subcompositor: &WlSubcompositor,
        wp_fractional_scale_manager: Option<&WpFractionalScaleManagerV1>,
        qh: &QueueHandle<WprsClientState>,
        object_bimap: &mut ObjectBimap,
    ) -> Result<Vec<(WlSurfaceId, bool)>> {
        let subsurface_state = surface_state
            .role
            .as_ref()
            .location(loc!())?
            .as_sub_surface()
            .location(loc!())?;
        let transitions = Self::set_role(
            client_id,
            subsurface_state.parent,
            surface_id,
            surfaces,
            compositor,
            subcompositor,
            wp_fractional_scale_manager,
            qh,
            object_bimap,
        )
        .location(loc!())?;
        let surface = surfaces.get_mut(&surface_id).location(loc!())?;
        Self::update(subsurface_state, surface).location(loc!())?;
        Ok(transitions)
    }
}

#[cfg(kani)]
#[path = "subsurface_kani.rs"]
mod kani_proofs;

#[cfg(test)]
#[path = "subsurface_tests.rs"]
mod tests;

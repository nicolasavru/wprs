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

//! Pure-Rust surface role, commit-gating, LIFO teardown, and reconnect
//! reconciliation planning for `wprsc`.
//!
//! All functions in this module operate on abstract [`SurfaceLifecycleNode`]
//! graphs with zero Wayland/SCTK dependencies so they can be exercised directly
//! under Miri, Stateright protocol model checking, and Kani formal verification.

use std::collections::BTreeSet;
use std::collections::HashMap;
use std::collections::HashSet;

use wprs_protocol::serialization::wayland::WlSurfaceId;

#[cfg(kani)]
#[path = "surface_lifecycle_kani.rs"]
mod kani_proofs;

#[cfg(test)]
#[path = "surface_lifecycle_tests.rs"]
mod tests;

/// Role category of a remote surface relevant to host Wayland lifecycle rules.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub enum SurfaceRoleKind {
    Cursor,
    SubSurface {
        parent: WlSurfaceId,
        sync: bool,
    },
    XdgToplevel {
        configured: bool,
    },
    XdgPopup {
        parent: WlSurfaceId,
        configured: bool,
    },
}

/// Commit-time action chosen for a surface once its host frame callback is
/// complete.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub enum SurfaceCommitAction {
    /// Synchronized subsurfaces defer buffer commit to their parent's commit.
    SkipSyncSubsurface,
    /// Unconfigured toplevels commit without attaching a buffer or flushing
    /// window geometry until the host delivers the initial `xdg_surface.configure`.
    CommitUnconfiguredToplevel,
    /// Unconfigured popups commit without attaching a buffer until the host
    /// delivers the initial `xdg_surface.configure`.
    CommitUnconfiguredPopup,
    /// Surface is ready to attach/draw its buffer and flush window geometry.
    Draw,
}

/// Minimal read-only view of a surface node required for lifecycle planning.
pub trait SurfaceLifecycleNode {
    fn role_kind(&self) -> Option<SurfaceRoleKind>;
}

/// Ordered teardown plan for all non-preserved surfaces of one remote client.
///
/// Executing the three phases in order guarantees strict Wayland protocol
/// teardown:
/// 1. Detach child `wl_subsurface`s (deepest child first) before any parent
///    surface is destroyed.
/// 2. Destroy `xdg_popup`s strictly deepest-child-first (`NotTheTopmostPopup`).
/// 3. Destroy remaining non-preserved surfaces deterministically.
#[derive(Debug, Default, Clone, Eq, PartialEq, Hash)]
pub struct ClientTeardownPlan {
    pub subsurfaces_to_detach: Vec<WlSurfaceId>,
    pub popups_lifo: Vec<WlSurfaceId>,
    pub remaining_surfaces: Vec<WlSurfaceId>,
}

/// Per-client reconciliation plan executed when `Request::InitialSyncComplete`
/// arrives after a reconnect with preserved host windows.
#[derive(Debug, Default, Clone, Eq, PartialEq, Hash)]
pub struct InitialSyncReconciliationPlan {
    /// Stale preserved subsurfaces that did not receive a commit during initial
    /// sync because they were never dirtied, yet are still referenced in a
    /// surviving configured toplevel's live child tree.
    pub alive_uncommitted_subsurfaces: Vec<WlSurfaceId>,
    /// Stale preserved surfaces that must be destroyed, ordered deepest child
    /// first (popups deepest-first, then subsurfaces deepest-first, then
    /// remaining roots).
    pub to_prune: Vec<WlSurfaceId>,
    /// Surviving (non-pruned) parent surfaces whose pruned child subsurfaces
    /// were detached, requiring a bottom-up commit to make removal visible.
    pub surviving_parents_to_commit: Vec<WlSurfaceId>,
}

/// Returns whether a preserved host surface with `existing` role may be
/// rebound in place to an incoming commit carrying `incoming` role.
#[inline]
pub const fn are_preserved_roles_compatible(
    existing: Option<SurfaceRoleKind>,
    incoming: Option<SurfaceRoleKind>,
) -> bool {
    matches!(
        (existing, incoming),
        (None, _)
            | (
                Some(SurfaceRoleKind::XdgToplevel { .. }),
                Some(SurfaceRoleKind::XdgToplevel { .. })
            )
            | (
                Some(SurfaceRoleKind::SubSurface { .. }),
                Some(SurfaceRoleKind::SubSurface { .. })
            )
    )
}

/// Selects the host Wayland commit action for a surface once its frame
/// callback is ready.
#[inline]
pub const fn plan_surface_commit_action(role: Option<SurfaceRoleKind>) -> SurfaceCommitAction {
    match role {
        Some(SurfaceRoleKind::SubSurface { sync: true, .. }) => {
            SurfaceCommitAction::SkipSyncSubsurface
        },
        Some(SurfaceRoleKind::XdgToplevel { configured: false }) => {
            SurfaceCommitAction::CommitUnconfiguredToplevel
        },
        Some(SurfaceRoleKind::XdgPopup {
            configured: false, ..
        }) => SurfaceCommitAction::CommitUnconfiguredPopup,
        _ => SurfaceCommitAction::Draw,
    }
}

fn chain_depth_in(
    max_depth: usize,
    id: WlSurfaceId,
    next_parent: impl Fn(WlSurfaceId) -> Option<WlSurfaceId>,
) -> usize {
    let mut depth = 0usize;
    let mut cur = id;
    while depth < max_depth {
        let Some(parent) = next_parent(cur) else {
            break;
        };
        depth += 1;
        cur = parent;
    }
    depth
}

/// Returns the nesting depth of `id` in its `xdg_popup` parent chain (`0` if
/// `id` is not an `xdg_popup`), bounded by `surfaces.len()` to guard against
/// malformed cyclic graphs.
pub fn popup_chain_depth<S: SurfaceLifecycleNode>(
    surfaces: &HashMap<WlSurfaceId, S>,
    id: WlSurfaceId,
) -> usize {
    chain_depth_in(surfaces.len(), id, |cur| {
        match surfaces.get(&cur).and_then(SurfaceLifecycleNode::role_kind) {
            Some(SurfaceRoleKind::XdgPopup { parent, .. }) => Some(parent),
            _ => None,
        }
    })
}

/// Returns the nesting depth of `id` in its `wl_subsurface` parent chain (`0`
/// if `id` is not a `wl_subsurface`), bounded by `surfaces.len()` to guard
/// against malformed cyclic graphs.
pub fn subsurface_chain_depth<S: SurfaceLifecycleNode>(
    surfaces: &HashMap<WlSurfaceId, S>,
    id: WlSurfaceId,
) -> usize {
    chain_depth_in(surfaces.len(), id, |cur| {
        match surfaces.get(&cur).and_then(SurfaceLifecycleNode::role_kind) {
            Some(SurfaceRoleKind::SubSurface { parent, .. }) => Some(parent),
            _ => None,
        }
    })
}

fn popup_reaches_ancestor<S: SurfaceLifecycleNode>(
    surfaces: &HashMap<WlSurfaceId, S>,
    popup_id: WlSurfaceId,
    ancestor: WlSurfaceId,
) -> bool {
    let max_depth = surfaces.len();
    let mut cur = popup_id;
    for _ in 0..max_depth {
        let Some(SurfaceRoleKind::XdgPopup { parent, .. }) =
            surfaces.get(&cur).and_then(SurfaceLifecycleNode::role_kind)
        else {
            return false;
        };
        if parent == ancestor {
            return true;
        }
        cur = parent;
    }
    false
}

/// Collects all live `xdg_popup` descendants of `root` in strict deepest-first
/// LIFO teardown order so destroying `root` never violates
/// `xdg_wm_base::Error::NotTheTopmostPopup` or leaves orphaned child popups.
///
/// Tie-breaks equal-depth sibling popups by descending `WlSurfaceId` (LIFO for
/// monotonic IDs). Never includes `root` itself.
pub fn collect_descendant_popups_lifo<S: SurfaceLifecycleNode>(
    surfaces: &HashMap<WlSurfaceId, S>,
    root: WlSurfaceId,
) -> Vec<WlSurfaceId> {
    let mut descendants: Vec<(usize, WlSurfaceId)> = surfaces
        .iter()
        .filter_map(|(&id, surface)| {
            if id == root {
                return None;
            }
            if !matches!(surface.role_kind(), Some(SurfaceRoleKind::XdgPopup { .. })) {
                return None;
            }
            popup_reaches_ancestor(surfaces, id, root)
                .then(|| (popup_chain_depth(surfaces, id), id))
        })
        .collect();
    descendants.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.0.cmp(&a.1.0)));
    descendants.into_iter().map(|(_, id)| id).collect()
}

/// Plans strict Wayland protocol teardown order for all surfaces in `surfaces`
/// where `is_preserved(id)` returns `false`.
pub fn plan_client_teardown<S: SurfaceLifecycleNode>(
    surfaces: &HashMap<WlSurfaceId, S>,
    is_preserved: impl Fn(WlSurfaceId) -> bool,
) -> ClientTeardownPlan {
    let mut subsurfaces: Vec<(usize, WlSurfaceId)> = Vec::new();
    let mut popups: Vec<(usize, WlSurfaceId)> = Vec::new();
    let mut remaining: Vec<WlSurfaceId> = Vec::new();

    for (&id, surface) in surfaces {
        if is_preserved(id) {
            continue;
        }
        match surface.role_kind() {
            Some(SurfaceRoleKind::SubSurface { .. }) => {
                subsurfaces.push((subsurface_chain_depth(surfaces, id), id));
                remaining.push(id);
            },
            Some(SurfaceRoleKind::XdgPopup { .. }) => {
                popups.push((popup_chain_depth(surfaces, id), id));
            },
            _ => {
                remaining.push(id);
            },
        }
    }

    subsurfaces.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.0.cmp(&b.1.0)));
    popups.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.0.cmp(&a.1.0)));
    remaining.sort_unstable_by_key(|id| id.0);

    ClientTeardownPlan {
        subsurfaces_to_detach: subsurfaces.into_iter().map(|(_, id)| id).collect(),
        popups_lifo: popups.into_iter().map(|(_, id)| id).collect(),
        remaining_surfaces: remaining,
    }
}

/// Computes the subset of a client's surfaces eligible for in-place
/// preservation across a transient reconnect: configured `xdg_toplevel`s and
/// any `wl_subsurface` whose ancestor chain reaches a preserved `xdg_toplevel`.
///
/// Popups, cursors, unconfigured toplevels, and orphaned/cyclic subsurfaces are
/// never preserved.
pub fn plan_preserved_surfaces<S: SurfaceLifecycleNode>(
    surfaces: &HashMap<WlSurfaceId, S>,
) -> HashSet<WlSurfaceId> {
    let preserved_roots: HashSet<WlSurfaceId> = surfaces
        .iter()
        .filter_map(|(&id, surface)| match surface.role_kind() {
            Some(SurfaceRoleKind::XdgToplevel { configured: true }) => Some(id),
            _ => None,
        })
        .collect();
    if preserved_roots.is_empty() {
        return HashSet::new();
    }

    let mut preserved = preserved_roots.clone();
    let max_depth = surfaces.len();
    for (&id, surface) in surfaces {
        let Some(SurfaceRoleKind::SubSurface { mut parent, .. }) = surface.role_kind() else {
            continue;
        };
        for _ in 0..max_depth {
            if preserved_roots.contains(&parent) {
                preserved.insert(id);
                break;
            }
            match surfaces
                .get(&parent)
                .and_then(SurfaceLifecycleNode::role_kind)
            {
                Some(SurfaceRoleKind::SubSurface { parent: next, .. }) => parent = next,
                _ => break,
            }
        }
    }
    preserved
}

fn is_live_uncommitted_subsurface<S: SurfaceLifecycleNode>(
    surface_id: WlSurfaceId,
    surfaces: &HashMap<WlSurfaceId, S>,
    stale: &HashSet<WlSurfaceId>,
    live_children: &HashSet<WlSurfaceId>,
) -> bool {
    if !live_children.contains(&surface_id) {
        return false;
    }
    let Some(SurfaceRoleKind::SubSurface { parent, .. }) = surfaces
        .get(&surface_id)
        .and_then(SurfaceLifecycleNode::role_kind)
    else {
        return false;
    };
    let max_depth = surfaces.len();
    let mut cur = parent;
    for _ in 0..max_depth {
        let Some(role) = surfaces.get(&cur).and_then(SurfaceLifecycleNode::role_kind) else {
            return false;
        };
        match role {
            SurfaceRoleKind::XdgToplevel { configured } => {
                return configured && !stale.contains(&cur);
            },
            SurfaceRoleKind::SubSurface { parent: next, .. } => {
                if stale.contains(&cur) && !live_children.contains(&cur) {
                    return false;
                }
                cur = next;
            },
            _ => return false,
        }
    }
    false
}

/// Plans per-client stale surface pruning and uncommitted-subsurface retention
/// when `Request::InitialSyncComplete` arrives after reconnect.
pub fn plan_initial_sync_reconciliation<S: SurfaceLifecycleNode>(
    surfaces: &HashMap<WlSurfaceId, S>,
    stale: &HashSet<WlSurfaceId>,
    live_children: &HashSet<WlSurfaceId>,
) -> InitialSyncReconciliationPlan {
    let mut alive_uncommitted_subsurfaces = Vec::new();
    // Sort tuple: (tier: 2 = popup, 1 = subsurface, 0 = other; depth; id).
    let mut to_prune_ranked: Vec<(u8, usize, WlSurfaceId)> = Vec::new();

    for &surface_id in stale {
        if is_live_uncommitted_subsurface(surface_id, surfaces, stale, live_children) {
            alive_uncommitted_subsurfaces.push(surface_id);
        } else {
            let (tier, depth) = match surfaces
                .get(&surface_id)
                .and_then(SurfaceLifecycleNode::role_kind)
            {
                Some(SurfaceRoleKind::XdgPopup { .. }) => {
                    (2, popup_chain_depth(surfaces, surface_id))
                },
                Some(SurfaceRoleKind::SubSurface { .. }) => {
                    (1, subsurface_chain_depth(surfaces, surface_id))
                },
                _ => (0, 0),
            };
            to_prune_ranked.push((tier, depth, surface_id));
        }
    }

    alive_uncommitted_subsurfaces.sort_unstable_by_key(|id| id.0);
    to_prune_ranked.sort_unstable_by(|a, b| {
        b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)).then_with(|| {
            if a.0 == 2 {
                b.2.0.cmp(&a.2.0)
            } else {
                a.2.0.cmp(&b.2.0)
            }
        })
    });

    let prune_set: HashSet<WlSurfaceId> = to_prune_ranked.iter().map(|&(_, _, id)| id).collect();
    let mut surviving_parents = BTreeSet::new();
    for &(_, _, surface_id) in &to_prune_ranked {
        if let Some(SurfaceRoleKind::SubSurface { parent, .. }) = surfaces
            .get(&surface_id)
            .and_then(SurfaceLifecycleNode::role_kind)
            && !prune_set.contains(&parent)
        {
            surviving_parents.insert(parent);
        }
    }

    InitialSyncReconciliationPlan {
        alive_uncommitted_subsurfaces,
        to_prune: to_prune_ranked.into_iter().map(|(_, _, id)| id).collect(),
        surviving_parents_to_commit: surviving_parents.into_iter().collect(),
    }
}

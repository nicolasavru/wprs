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

//! Server-side synchronized subsurface dirty/deferred-ancestor tracking for
//! `wprsd`.

use std::collections::HashSet;

use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
use smithay::wayland::compositor;

use crate::serialization::wayland::WlSurfaceId;
use crate::server::FrameBackpressure;
use crate::server::proto_conv::WlSurfaceIdExt;

/// Synchronized-subsurface dirty marks drained from a desynchronized ancestor's
/// subtree before attempting a parent commit.
///
/// If the parent commit fails before reaching the wire, pass this back to
/// [`SyncTreeTracker::restore_dirty`] so the already-applied synchronized
/// children remain marked until a subsequent parent commit flushes them.
#[derive(Debug, Default, Eq, PartialEq)]
#[must_use = "check whether dirty sync children were drained and restore on commit error"]
pub(crate) struct DrainedDirtySync(Vec<WlSurfaceId>);

impl DrainedDirtySync {
    #[inline]
    pub(crate) const fn empty() -> Self {
        Self(Vec::new())
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    #[cfg(test)]
    pub(crate) fn into_vec(self) -> Vec<WlSurfaceId> {
        self.0
    }
}

/// Tracks dirty synchronized subsurfaces and deferred desynchronized ancestors
/// for the active `wprsc` session.
///
/// Owned by [`crate::server::ClientSession`] so disconnect/reconnect resets
/// both sets atomically, and pruned on surface destruction via
/// [`Self::remove_surface`].
#[derive(Debug, Default)]
pub(crate) struct SyncTreeTracker {
    /// Synchronized subsurfaces that sent a `Commit` to `wprsc` since their
    /// desynchronized ancestor last committed, so a bufferless parent commit
    /// still forwards `Commit(parent)` to flush them on `wprsc`.
    dirty_sync: HashSet<WlSurfaceId>,
    /// Desynchronized ancestors that committed while one or more of their
    /// effectively-synchronized descendants were deferred under backpressure,
    /// so a bufferless parent `Commit` is emitted once those descendants flush.
    deferred_ancestors: HashSet<WlSurfaceId>,
}

impl SyncTreeTracker {
    fn drain_dirty_descendants_rec<N>(
        &mut self,
        surface: &N,
        children: &impl Fn(&N) -> Vec<N>,
        is_sync: &impl Fn(&N) -> bool,
        id: &impl Fn(&N) -> WlSurfaceId,
        taken: &mut Vec<WlSurfaceId>,
    ) {
        for child in children(surface) {
            let child_sync = is_sync(&child);
            let child_id = id(&child);
            let child_was_dirty = self.dirty_sync.remove(&child_id);
            if child_was_dirty {
                taken.push(child_id);
            }
            if child_sync || child_was_dirty {
                self.drain_dirty_descendants_rec(&child, children, is_sync, id, taken);
            }
        }
    }

    pub(crate) fn drain_dirty_descendants_in<N>(
        &mut self,
        surface: &N,
        children: &impl Fn(&N) -> Vec<N>,
        is_sync: &impl Fn(&N) -> bool,
        id: &impl Fn(&N) -> WlSurfaceId,
    ) -> DrainedDirtySync {
        if self.dirty_sync.is_empty() {
            return DrainedDirtySync::empty();
        }
        let mut taken = Vec::new();
        self.drain_dirty_descendants_rec(surface, children, is_sync, id, &mut taken);
        DrainedDirtySync(taken)
    }

    pub(crate) fn has_deferred_sync_descendant_in<N>(
        surface: &N,
        children: &impl Fn(&N) -> Vec<N>,
        is_sync: &impl Fn(&N) -> bool,
        is_deferred: &impl Fn(&N) -> bool,
    ) -> bool {
        for child in children(surface) {
            if !is_sync(&child) {
                continue;
            }
            if is_deferred(&child)
                || Self::has_deferred_sync_descendant_in(&child, children, is_sync, is_deferred)
            {
                return true;
            }
        }
        false
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn is_dirty_sync(&self, surface_id: WlSurfaceId) -> bool {
        self.dirty_sync.contains(&surface_id)
    }

    #[inline]
    pub(crate) fn mark_dirty_sync(&mut self, surface_id: WlSurfaceId) {
        self.dirty_sync.insert(surface_id);
    }

    #[inline]
    pub(crate) fn clear_dirty_sync(&mut self, surface_id: WlSurfaceId) {
        self.dirty_sync.remove(&surface_id);
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn is_deferred_ancestor(&self, surface_id: WlSurfaceId) -> bool {
        self.deferred_ancestors.contains(&surface_id)
    }

    #[inline]
    pub(crate) fn mark_deferred_ancestor(&mut self, surface_id: WlSurfaceId) {
        self.deferred_ancestors.insert(surface_id);
    }

    #[inline]
    pub(crate) fn clear_deferred_ancestor(&mut self, surface_id: WlSurfaceId) {
        self.deferred_ancestors.remove(&surface_id);
    }

    /// Removes `surface_id` from both dirty-sync and deferred-ancestor sets.
    pub(crate) fn remove_surface(&mut self, surface_id: WlSurfaceId) {
        self.dirty_sync.remove(&surface_id);
        self.deferred_ancestors.remove(&surface_id);
    }

    /// Restores previously drained dirty-sync marks after a failed parent
    /// commit.
    pub(crate) fn restore_dirty(&mut self, drained: DrainedDirtySync) {
        self.dirty_sync.extend(drained.0);
    }

    /// Drains all dirty marks on effectively-synchronized descendants of
    /// `surface` (including direct children that flipped from sync to desync
    /// while dirty).
    pub(crate) fn drain_dirty_descendants(&mut self, surface: &WlSurface) -> DrainedDirtySync {
        self.drain_dirty_descendants_in(
            surface,
            &compositor::get_children,
            &compositor::is_sync_subsurface,
            &WlSurfaceId::from_surface,
        )
    }

    /// Returns whether any effectively-synchronized descendant of `surface` is
    /// currently deferred in `frame_backpressure`.
    pub(crate) fn has_deferred_sync_descendant(
        surface: &WlSurface,
        frame_backpressure: &FrameBackpressure,
    ) -> bool {
        if frame_backpressure.deferred_len() == 0 {
            return false;
        }
        Self::has_deferred_sync_descendant_in(
            surface,
            &compositor::get_children,
            &compositor::is_sync_subsurface,
            &|child| frame_backpressure.is_deferred(WlSurfaceId::from_surface(child)),
        )
    }

    /// Updates dirty-sync and deferred-ancestor tracking after a commit
    /// completes without error.
    pub(crate) fn record_commit_outcome(
        &mut self,
        surface_id: WlSurfaceId,
        sync: bool,
        sent: bool,
        has_deferred_descendant: bool,
    ) {
        if sync {
            if sent {
                self.mark_dirty_sync(surface_id);
            }
        } else {
            self.clear_dirty_sync(surface_id);
            if has_deferred_descendant {
                self.mark_deferred_ancestor(surface_id);
            } else {
                self.clear_deferred_ancestor(surface_id);
            }
        }
    }

    /// Updates dirty-sync and deferred-ancestor tracking after a Wayland
    /// surface commit (live or deferred flush) completes without error.
    pub(crate) fn record_commit(
        &mut self,
        surface: &WlSurface,
        surface_id: WlSurfaceId,
        sync: bool,
        sent: bool,
        connected: bool,
        frame_backpressure: &FrameBackpressure,
    ) {
        let has_deferred_descendant =
            !sync && connected && Self::has_deferred_sync_descendant(surface, frame_backpressure);
        self.record_commit_outcome(surface_id, sync, sent, has_deferred_descendant);
    }

    /// Marks `root` as a deferred sync ancestor after initial tree sync if it
    /// is desynchronized and any effectively-synchronized descendant deferred.
    pub(crate) fn mark_tree_root_if_deferred_sync_descendant(
        &mut self,
        root: &WlSurface,
        frame_backpressure: &FrameBackpressure,
    ) {
        if !compositor::is_sync_subsurface(root)
            && Self::has_deferred_sync_descendant(root, frame_backpressure)
        {
            self.mark_deferred_ancestor(WlSurfaceId::from_surface(root));
        }
    }

    #[cfg(feature = "dmabuf")]
    fn nearest_desync_ancestor_in<N>(
        mut ancestor: Option<N>,
        parent_of: &impl Fn(&N) -> Option<N>,
        is_sync: &impl Fn(&N) -> bool,
        id: &impl Fn(&N) -> WlSurfaceId,
    ) -> Option<WlSurfaceId> {
        while let Some(cur) = ancestor {
            if !is_sync(&cur) {
                return Some(id(&cur));
            }
            ancestor = parent_of(&cur);
        }
        None
    }

    #[cfg(feature = "dmabuf")]
    fn mark_sync_refresh_in<N>(
        &mut self,
        surface_id: WlSurfaceId,
        parent: Option<N>,
        parent_of: &impl Fn(&N) -> Option<N>,
        is_sync: &impl Fn(&N) -> bool,
        id: &impl Fn(&N) -> WlSurfaceId,
    ) -> bool {
        self.mark_dirty_sync(surface_id);
        if let Some(ancestor_id) = Self::nearest_desync_ancestor_in(parent, parent_of, is_sync, id)
        {
            self.mark_deferred_ancestor(ancestor_id);
            true
        } else {
            false
        }
    }

    /// Marks an asynchronously updated synchronized subsurface dirty and queues
    /// its nearest desynchronized ancestor for flushing, returning `true` if
    /// such an ancestor exists.
    #[cfg(feature = "dmabuf")]
    pub(crate) fn mark_sync_refresh(
        &mut self,
        surface_id: WlSurfaceId,
        parent: Option<WlSurface>,
    ) -> bool {
        self.mark_sync_refresh_in(
            surface_id,
            parent,
            &compositor::get_parent,
            &compositor::is_sync_subsurface,
            &WlSurfaceId::from_surface,
        )
    }

    /// Returns a deterministic snapshot of tracked deferred sync ancestors in
    /// `O(|deferred_ancestors| log |deferred_ancestors|)` time (and `O(1)`
    /// without allocating when empty).
    pub(crate) fn deferred_ancestor_candidates(&self) -> Vec<WlSurfaceId> {
        if self.deferred_ancestors.is_empty() {
            return Vec::new();
        }
        let mut ids: Vec<WlSurfaceId> = self.deferred_ancestors.iter().copied().collect();
        ids.sort_unstable_by_key(|id| id.0);
        ids
    }

    pub(crate) fn try_drain_ready_ancestor_in<N>(
        &mut self,
        ancestor: &N,
        ancestor_id: WlSurfaceId,
        has_any_deferred: bool,
        children: &impl Fn(&N) -> Vec<N>,
        is_sync: &impl Fn(&N) -> bool,
        id: &impl Fn(&N) -> WlSurfaceId,
        is_deferred: &impl Fn(&N) -> bool,
    ) -> Option<DrainedDirtySync> {
        if has_any_deferred
            && Self::has_deferred_sync_descendant_in(ancestor, children, is_sync, is_deferred)
        {
            return None;
        }
        self.clear_deferred_ancestor(ancestor_id);
        let taken = self.drain_dirty_descendants_in(ancestor, children, is_sync, id);
        (!taken.is_empty()).then_some(taken)
    }

    /// If `ancestor` has no remaining deferred effectively-synchronized
    /// descendants, clears its deferred-ancestor mark and drains its dirty
    /// sync descendants.
    ///
    /// Returns `None` if `ancestor` is still waiting on a deferred sync
    /// descendant or if no dirty sync descendants remain to flush.
    pub(crate) fn try_drain_ready_ancestor(
        &mut self,
        ancestor: &WlSurface,
        ancestor_id: WlSurfaceId,
        frame_backpressure: &FrameBackpressure,
    ) -> Option<DrainedDirtySync> {
        self.try_drain_ready_ancestor_in(
            ancestor,
            ancestor_id,
            frame_backpressure.deferred_len() > 0,
            &compositor::get_children,
            &compositor::is_sync_subsurface,
            &WlSurfaceId::from_surface,
            &|child| frame_backpressure.is_deferred(WlSurfaceId::from_surface(child)),
        )
    }
}

#[cfg(test)]
#[path = "sync_tree_tests.rs"]
mod tests;

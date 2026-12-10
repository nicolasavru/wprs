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

//! Server-side synchronized subsurface dirty tracking for `wprsd`.

use std::collections::HashSet;

use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
use smithay::wayland::compositor;

use crate::serialization::wayland::WlSurfaceId;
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

/// Tracks dirty synchronized subsurfaces for the active `wprsc` session.
///
/// Owned by [`crate::server::ClientSession`] so disconnect/reconnect resets
/// dirty marks atomically, and pruned on surface destruction via
/// [`Self::remove_surface`].
#[derive(Debug, Default)]
pub(crate) struct SyncTreeTracker {
    /// Synchronized subsurfaces that sent a `Commit` to `wprsc` since their
    /// desynchronized ancestor last committed, so a bufferless parent commit
    /// still forwards `Commit(parent)` to flush them on `wprsc`.
    dirty_sync: HashSet<WlSurfaceId>,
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

    /// Removes `surface_id` from dirty-sync tracking.
    pub(crate) fn remove_surface(&mut self, surface_id: WlSurfaceId) {
        self.dirty_sync.remove(&surface_id);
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

    /// Updates dirty-sync tracking after a commit completes without error.
    pub(crate) fn record_commit_outcome(
        &mut self,
        surface_id: WlSurfaceId,
        sync: bool,
        sent: bool,
    ) {
        if sync {
            if sent {
                self.mark_dirty_sync(surface_id);
            }
        } else {
            self.clear_dirty_sync(surface_id);
        }
    }
}

#[cfg(test)]
#[path = "sync_tree_tests.rs"]
mod tests;

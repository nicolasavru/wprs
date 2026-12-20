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

//! Pure-Rust 1:1 drag-and-drop grab lifecycle state machine for `wprsd`.
//!
//! Coordinates the active remote-initiated `wl_data_source` drag, the active
//! same-client internal `start_drag(None)` drag, the active host-to-remote
//! incoming drag target, and the single `ProxyDndGrab` pointer grab across
//! `StartDrag`, `StartInternalDrag`, `DnDEnter`/`Motion`/`Leave`/`Drop`,
//! `DnDDropPerformed`/`DnDFinished`/`DnDCancelled`, source/target surface
//! destruction, session lock, and client disconnect.
//!
//! Invariant maintained across every transition:
//! `is_proxy_grab_active() == (has_undropped_source() || active_incoming().is_some() || is_internal_drag_active())`.

#[cfg(kani)]
#[path = "dnd_lifecycle_kani.rs"]
mod kani_proofs;

#[cfg(test)]
#[path = "dnd_lifecycle_tests.rs"]
mod tests;

/// Active remote-initiated DnD source tracked by [`ServerDndGrabState`].
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub struct ActiveDndSourceState {
    pub source_id: u64,
    pub dropped: bool,
}

/// Active incoming host-to-remote DnD target tracked by [`ServerDndGrabState`].
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub struct ActiveIncomingDndState<S> {
    pub offer_id: u64,
    pub surface: S,
}

/// Decision returned by [`ServerDndGrabState::on_start_drag`].
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub enum StartDragDecision {
    /// Denied because the session is locked; caller cancels the new source.
    DeniedLocked,
    /// Accepted; caller tears down any `replaced_source_id`, installs
    /// `ProxyDndGrab` when `install_grab` is `true`, and forwards `StartDrag`.
    Started {
        replaced_source_id: Option<u64>,
        install_grab: bool,
    },
}

/// Decision returned by [`ServerDndGrabState::on_start_internal_drag`].
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub enum StartInternalDragDecision<S> {
    /// Denied because the session is locked.
    DeniedLocked,
    /// Accepted; caller leaves any `left_previous`, installs `ProxyDndGrab`
    /// when `install_grab` is `true`, and forwards `StartInternalDrag`.
    Started {
        left_previous: Option<ActiveIncomingDndState<S>>,
        install_grab: bool,
    },
}

/// Decision returned by [`ServerDndGrabState::on_finish_internal_drag`].
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub struct FinishInternalDragDecision {
    pub was_active: bool,
    pub release_grab: bool,
}

/// Decision returned by [`ServerDndGrabState::on_dnd_enter`].
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub enum DndEnterDecision<S> {
    /// Ignored because the session is locked.
    IgnoredLocked,
    /// Entered; caller leaves any `left_previous`, installs `ProxyDndGrab`
    /// when `install_grab` is `true`, and sends `wl_data_device.enter`.
    Entered {
        left_previous: Option<ActiveIncomingDndState<S>>,
        install_grab: bool,
    },
}

/// Decision returned by [`ServerDndGrabState::on_dnd_leave`].
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub struct DndLeaveDecision<S> {
    pub left: Option<ActiveIncomingDndState<S>>,
    pub release_grab: bool,
}

/// Decision returned by [`ServerDndGrabState::on_dnd_drop`].
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub struct DndDropDecision<S> {
    pub dropped: Option<ActiveIncomingDndState<S>>,
    pub release_grab: bool,
}

/// Decision returned by [`ServerDndGrabState::on_source_drop_performed`],
/// [`ServerDndGrabState::on_source_finished_or_cancelled`], and
/// [`ServerDndGrabState::on_source_destroyed`].
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub struct SourceLifecycleDecision {
    pub matched: bool,
    pub release_grab: bool,
}

/// Decision returned by [`ServerDndGrabState::on_incoming_surface_destroyed`].
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub struct IncomingSurfaceDestroyedDecision {
    pub cleared_offer_id: Option<u64>,
    pub release_grab: bool,
}

/// Decision returned by [`ServerDndGrabState::on_session_locked`].
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub struct LockDndDecision<S> {
    pub cancelled_undropped_source_id: Option<u64>,
    pub cancelled_internal_drag: bool,
    pub left_incoming: Option<ActiveIncomingDndState<S>>,
    pub release_grab: bool,
}

/// Decision returned by [`ServerDndGrabState::on_disconnect`].
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub struct DisconnectDndDecision<S> {
    pub cancelled_source_id: Option<u64>,
    pub cancelled_internal_drag: bool,
    pub left_incoming: Option<ActiveIncomingDndState<S>>,
    pub release_grab: bool,
}

/// Pure-Rust 1:1 DnD grab lifecycle tracker for `wprsd`.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub struct ServerDndGrabState<S> {
    active_source: Option<ActiveDndSourceState>,
    active_incoming: Option<ActiveIncomingDndState<S>>,
    internal_drag_active: bool,
    proxy_grab_active: bool,
}

impl<S> Default for ServerDndGrabState<S> {
    fn default() -> Self {
        Self {
            active_source: None,
            active_incoming: None,
            internal_drag_active: false,
            proxy_grab_active: false,
        }
    }
}

impl<S: Copy + Eq> ServerDndGrabState<S> {
    pub const fn new() -> Self {
        Self {
            active_source: None,
            active_incoming: None,
            internal_drag_active: false,
            proxy_grab_active: false,
        }
    }

    #[inline]
    pub fn is_proxy_grab_active(&self) -> bool {
        self.proxy_grab_active
    }

    #[inline]
    pub fn active_source(&self) -> Option<ActiveDndSourceState> {
        self.active_source
    }

    #[inline]
    pub fn active_incoming(&self) -> Option<ActiveIncomingDndState<S>> {
        self.active_incoming
    }

    #[inline]
    pub fn is_internal_drag_active(&self) -> bool {
        self.internal_drag_active
    }

    #[inline]
    pub fn has_undropped_source(&self) -> bool {
        self.active_source.is_some_and(|src| !src.dropped)
    }

    #[inline]
    pub fn is_idle(&self) -> bool {
        self.active_source.is_none()
            && self.active_incoming.is_none()
            && !self.internal_drag_active
            && !self.proxy_grab_active
    }

    /// Checks whether the core grab invariant holds:
    /// `proxy_grab_active == (has_undropped_source() || active_incoming.is_some() || internal_drag_active)`.
    #[inline]
    pub fn check_invariant(&self) -> bool {
        self.proxy_grab_active
            == (self.has_undropped_source()
                || self.active_incoming.is_some()
                || self.internal_drag_active)
    }

    fn sync_grab_release(&mut self) -> bool {
        let should_hold = self.has_undropped_source()
            || self.active_incoming.is_some()
            || self.internal_drag_active;
        if self.proxy_grab_active && !should_hold {
            self.proxy_grab_active = false;
            true
        } else {
            false
        }
    }

    /// Processes a remote client's `wl_data_device.start_drag(Some(source))`.
    pub fn on_start_drag(&mut self, source_id: u64, session_locked: bool) -> StartDragDecision {
        if session_locked {
            return StartDragDecision::DeniedLocked;
        }
        let replaced_source_id = self
            .active_source
            .replace(ActiveDndSourceState {
                source_id,
                dropped: false,
            })
            .map(|old| old.source_id);
        let install_grab = !self.proxy_grab_active;
        self.proxy_grab_active = true;
        StartDragDecision::Started {
            replaced_source_id,
            install_grab,
        }
    }

    /// Processes a remote client's same-client `wl_data_device.start_drag(None)`.
    pub fn on_start_internal_drag(&mut self, session_locked: bool) -> StartInternalDragDecision<S> {
        if session_locked {
            return StartInternalDragDecision::DeniedLocked;
        }
        let left_previous = self.active_incoming.take();
        self.internal_drag_active = true;
        let install_grab = !self.proxy_grab_active;
        self.proxy_grab_active = true;
        StartInternalDragDecision::Started {
            left_previous,
            install_grab,
        }
    }

    /// Finishes an active same-client `start_drag(None)` drag, releasing
    /// `ProxyDndGrab` when no other drag holds it.
    pub fn on_finish_internal_drag(&mut self) -> FinishInternalDragDecision {
        let was_active = std::mem::replace(&mut self.internal_drag_active, false);
        let release_grab = self.sync_grab_release();
        FinishInternalDragDecision {
            was_active,
            release_grab,
        }
    }

    /// Processes an incoming host `DnDEnter` targeting `surface`.
    pub fn on_dnd_enter(
        &mut self,
        offer_id: u64,
        surface: S,
        session_locked: bool,
    ) -> DndEnterDecision<S> {
        if session_locked {
            return DndEnterDecision::IgnoredLocked;
        }
        let left_previous = self
            .active_incoming
            .replace(ActiveIncomingDndState { offer_id, surface });
        let install_grab = !self.proxy_grab_active;
        self.proxy_grab_active = true;
        DndEnterDecision::Entered {
            left_previous,
            install_grab,
        }
    }

    /// Validates an incoming `DnDMotion`, returning the target surface iff
    /// `offer_id` matches the active incoming drag.
    #[inline]
    pub fn on_dnd_motion(&self, offer_id: u64) -> Option<S> {
        self.active_incoming
            .filter(|active| active.offer_id == offer_id)
            .map(|active| active.surface)
    }

    /// Processes an incoming host `DnDLeave`.
    pub fn on_dnd_leave(&mut self, offer_id: u64) -> DndLeaveDecision<S> {
        let left = self
            .active_incoming
            .take_if(|active| active.offer_id == offer_id);
        if left.is_none() {
            return DndLeaveDecision {
                left: None,
                release_grab: false,
            };
        }
        let release_grab = self.sync_grab_release();
        DndLeaveDecision { left, release_grab }
    }

    /// Processes an incoming host `DnDDrop`.
    pub fn on_dnd_drop(&mut self, offer_id: u64) -> DndDropDecision<S> {
        let dropped = self
            .active_incoming
            .take_if(|active| active.offer_id == offer_id);
        if dropped.is_none() {
            return DndDropDecision {
                dropped: None,
                release_grab: false,
            };
        }
        if let Some(source) = self.active_source.as_mut() {
            source.dropped = true;
        }
        let release_grab = self.sync_grab_release();
        DndDropDecision {
            dropped,
            release_grab,
        }
    }

    /// Processes host `DnDDropPerformed` for `source_id`.
    pub fn on_source_drop_performed(&mut self, source_id: u64) -> SourceLifecycleDecision {
        let Some(source) = self.active_source.as_mut() else {
            return SourceLifecycleDecision {
                matched: false,
                release_grab: false,
            };
        };
        if source.source_id != source_id {
            return SourceLifecycleDecision {
                matched: false,
                release_grab: false,
            };
        }
        source.dropped = true;
        let release_grab = self.sync_grab_release();
        SourceLifecycleDecision {
            matched: true,
            release_grab,
        }
    }

    /// Processes host `DnDFinished` or `DnDCancelled` for `source_id`.
    pub fn on_source_finished_or_cancelled(&mut self, source_id: u64) -> SourceLifecycleDecision {
        let matched = self
            .active_source
            .take_if(|src| src.source_id == source_id)
            .is_some();
        if !matched {
            return SourceLifecycleDecision {
                matched: false,
                release_grab: false,
            };
        }
        let release_grab = self.sync_grab_release();
        SourceLifecycleDecision {
            matched: true,
            release_grab,
        }
    }

    /// Processes destruction of a remote client's `wl_data_source`.
    pub fn on_source_destroyed(&mut self, source_id: u64) -> SourceLifecycleDecision {
        self.on_source_finished_or_cancelled(source_id)
    }

    /// Cleans up an active incoming drag when its target `wl_surface` is
    /// destroyed, releasing `ProxyDndGrab` when no undropped remote source or
    /// internal drag remains active.
    pub fn on_incoming_surface_destroyed(
        &mut self,
        surface: S,
    ) -> IncomingSurfaceDestroyedDecision {
        let cleared_offer_id = self
            .active_incoming
            .take_if(|active| active.surface == surface)
            .map(|active| active.offer_id);
        if cleared_offer_id.is_none() {
            return IncomingSurfaceDestroyedDecision {
                cleared_offer_id: None,
                release_grab: false,
            };
        }
        let release_grab = self.sync_grab_release();
        IncomingSurfaceDestroyedDecision {
            cleared_offer_id,
            release_grab,
        }
    }

    /// Tears down all live DnD grabs on `SessionLocked(true)`: cancels any
    /// undropped remote source, ends any internal drag, leaves any active
    /// incoming drag, and releases `ProxyDndGrab` unconditionally.
    pub fn on_session_locked(&mut self) -> LockDndDecision<S> {
        let cancelled_undropped_source_id = self
            .active_source
            .take_if(|src| !src.dropped)
            .map(|src| src.source_id);
        let cancelled_internal_drag = std::mem::replace(&mut self.internal_drag_active, false);
        let left_incoming = self.active_incoming.take();
        let release_grab = self.sync_grab_release();
        LockDndDecision {
            cancelled_undropped_source_id,
            cancelled_internal_drag,
            left_incoming,
            release_grab,
        }
    }

    /// Tears down all DnD state unconditionally on `wprsc` disconnect.
    pub fn on_disconnect(&mut self) -> DisconnectDndDecision<S> {
        let cancelled_source_id = self.active_source.take().map(|src| src.source_id);
        let cancelled_internal_drag = std::mem::replace(&mut self.internal_drag_active, false);
        let left_incoming = self.active_incoming.take();
        let release_grab = self.sync_grab_release();
        DisconnectDndDecision {
            cancelled_source_id,
            cancelled_internal_drag,
            left_incoming,
            release_grab,
        }
    }
}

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

//! Host `zwp_relative_pointer_v1` client wrappers, per-pointer frame ordering
//! state, and Wayland dispatch handlers for `wprsc`.

use std::mem;
use std::time::Duration;
use std::time::Instant;

use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::Dispatch;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::QueueHandle;
use smithay_client_toolkit::reexports::client::backend::ObjectId as SctkObjectId;
use smithay_client_toolkit::reexports::client::globals::GlobalList;
use smithay_client_toolkit::reexports::client::protocol::wl_pointer::WlPointer;
use smithay_client_toolkit::reexports::protocols::wp::relative_pointer::zv1::client::zwp_relative_pointer_manager_v1::ZwpRelativePointerManagerV1;
use smithay_client_toolkit::reexports::protocols::wp::relative_pointer::zv1::client::zwp_relative_pointer_v1;
use smithay_client_toolkit::reexports::protocols::wp::relative_pointer::zv1::client::zwp_relative_pointer_v1::ZwpRelativePointerV1;
use smithay_client_toolkit::registry::RegistryHandler;
use smithay_client_toolkit::registry::RegistryState;

use crate::client::WprsClientState;
use wprs_protocol::prelude::*;
use wprs_protocol::serialization::ClientId;
use wprs_protocol::serialization::wayland::PointerRelativeMotionEvent;
use wprs_protocol::serialization::wayland::WlSurfaceId;
use wprs_protocol::time::BootTime;

/// Upper bound on `zwp_relative_pointer_v1.relative_motion` events buffered
/// while waiting for an in-progress `wl_pointer` enter/button frame to close.
pub(crate) const MAX_PENDING_RELATIVE_MOTION: usize = 64;

/// Zero-delay-leading-edge batching window (`1 ms`) collapsing high-rate
/// `> 1 kHz` standalone `zwp_relative_pointer_v1.relative_motion` events while
/// transmitting the first event immediately.
pub(crate) const RELATIVE_MOTION_BATCH_INTERVAL: Duration = Duration::from_millis(1);

/// Per-host-`wl_pointer` ordering state aligning `zwp_relative_pointer_v1`
/// events with SCTK's `wl_pointer.frame` dispatch boundary.
///
/// SCTK buffers `wl_pointer` events in `PointerData` until `wl_pointer.frame`,
/// while `zwp_relative_pointer_v1.relative_motion` dispatches immediately.
/// When a host compositor emits `wl_pointer.enter` (or `wl_pointer.button`)
/// followed by `relative_motion` and `wl_pointer.frame` in the same batch,
/// `PointerData`'s `latest_enter_serial()` / `latest_button_serial()` advances
/// ahead of the last dispatched frame, so this state buffers the
/// `relative_motion` until `PointerHandler::pointer_frame` flushes it right
/// after `Event::PointerFrame`. Standalone `relative_motion` events without an
/// open `wl_pointer` enter/button barrier (e.g., locked pointer without
/// `wl_pointer.frame`) forward immediately.
#[derive(Debug, Default, Clone, PartialEq)]
pub(crate) struct RelativePointerFrameState {
    entered_surface: Option<(ClientId, WlSurfaceId)>,
    last_dispatched_enter_serial: Option<u32>,
    last_dispatched_button_serial: Option<u32>,
    pending_frame_events: Vec<PointerRelativeMotionEvent>,
    last_rel_send: Option<Instant>,
    pending_rel: Option<PointerRelativeMotionEvent>,
}

impl RelativePointerFrameState {
    pub(crate) fn entered_surface(&self) -> Option<(ClientId, WlSurfaceId)> {
        self.entered_surface
    }

    pub(crate) fn set_entered_surface(&mut self, target: (ClientId, WlSurfaceId)) {
        self.entered_surface = Some(target);
    }

    #[cfg(test)]
    pub(crate) fn pending_len(&self) -> usize {
        self.pending_frame_events.len()
    }

    #[inline]
    pub(crate) fn is_enter_barrier_open(&self, latest_enter_serial: Option<u32>) -> bool {
        latest_enter_serial != self.last_dispatched_enter_serial
    }

    pub(crate) fn on_relative_motion(
        &mut self,
        event: PointerRelativeMotionEvent,
        latest_enter_serial: Option<u32>,
        latest_button_serial: Option<u32>,
        suppressed: bool,
        now: Instant,
    ) -> (Option<PointerRelativeMotionEvent>, Option<Instant>) {
        if suppressed {
            self.pending_frame_events.clear();
            self.pending_rel = None;
            self.last_rel_send = None;
            return (None, None);
        }
        if !event.has_finite_floats() {
            warn!(
                dx = event.dx,
                dy = event.dy,
                dx_unaccel = event.dx_unaccel,
                dy_unaccel = event.dy_unaccel,
                "Ignoring host relative pointer motion with non-finite delta.",
            );
            return (None, self.pending_batch_deadline());
        }

        let frame_barrier_open = latest_enter_serial != self.last_dispatched_enter_serial
            || latest_button_serial != self.last_dispatched_button_serial;
        if frame_barrier_open {
            // Flush any pre-barrier coalesced standalone delta before buffering
            // the post-barrier delta behind `wl_pointer.frame`.
            let pre_barrier = self.pending_rel.take();
            if self.pending_frame_events.len() < MAX_PENDING_RELATIVE_MOTION {
                self.pending_frame_events.push(event);
            } else if let Some(last) = self.pending_frame_events.last_mut()
                && let Some(merged) = last.try_merge(event)
            {
                *last = merged;
            } else {
                warn!(
                    limit = MAX_PENDING_RELATIVE_MOTION,
                    "Dropping excess buffered relative pointer motion awaiting wl_pointer.frame.",
                );
            }
            return (pre_barrier, None);
        }

        if self.entered_surface.is_none() {
            return (None, None);
        }

        let interval_elapsed = self
            .last_rel_send
            .is_none_or(|t| now.saturating_duration_since(t) >= RELATIVE_MOTION_BATCH_INTERVAL);
        if let Some(prev) = self.pending_rel.take() {
            if let Some(merged) = prev.try_merge(event) {
                if interval_elapsed {
                    self.last_rel_send = Some(now);
                    return (Some(merged), None);
                }
                self.pending_rel = Some(merged);
                return (None, self.pending_batch_deadline());
            }
            self.last_rel_send = Some(now);
            self.pending_rel = Some(event);
            return (Some(prev), self.pending_batch_deadline());
        }

        if interval_elapsed {
            self.last_rel_send = Some(now);
            (Some(event), None)
        } else {
            self.pending_rel = Some(event);
            (None, self.pending_batch_deadline())
        }
    }

    #[inline]
    pub(crate) fn pending_batch_deadline(&self) -> Option<Instant> {
        if self.pending_rel.is_some() {
            self.last_rel_send
                .map(|t| t + RELATIVE_MOTION_BATCH_INTERVAL)
        } else {
            None
        }
    }

    pub(crate) fn flush_pending_batch(
        &mut self,
        now: Instant,
    ) -> Option<PointerRelativeMotionEvent> {
        let pending = self.pending_rel.take()?;
        self.last_rel_send = Some(now);
        Some(pending)
    }

    pub(crate) fn flush_pending_batch_if_due(
        &mut self,
        now: Instant,
    ) -> Option<PointerRelativeMotionEvent> {
        let deadline = self.pending_batch_deadline()?;
        if now < deadline {
            return None;
        }
        self.flush_pending_batch(now)
    }

    pub(crate) fn on_pointer_frame(
        &mut self,
        focus_update: Option<Option<(ClientId, WlSurfaceId)>>,
        latest_enter_serial: Option<u32>,
        latest_button_serial: Option<u32>,
        suppressed: bool,
    ) -> Vec<PointerRelativeMotionEvent> {
        let barrier = focus_update.is_some()
            || latest_enter_serial != self.last_dispatched_enter_serial
            || latest_button_serial != self.last_dispatched_button_serial;
        self.last_dispatched_enter_serial = latest_enter_serial;
        self.last_dispatched_button_serial = latest_button_serial;
        if let Some(new_focus) = focus_update {
            self.entered_surface = new_focus;
        }
        if barrier || suppressed {
            self.last_rel_send = None;
        }
        let pending = mem::take(&mut self.pending_frame_events);
        if suppressed || self.entered_surface.is_none() {
            self.pending_rel = None;
            Vec::new()
        } else {
            pending
        }
    }

    pub(crate) fn clear_pending(&mut self) {
        self.pending_frame_events.clear();
        self.pending_rel = None;
        self.last_rel_send = None;
    }

    /// Clears active remote surface focus and buffered relative motion on
    /// transport disconnect while keeping `last_dispatched_*_serial` aligned
    /// with SCTK's live host `PointerData`.
    pub(crate) fn clear_focus_for_disconnect(&mut self) {
        self.entered_surface = None;
        self.pending_frame_events.clear();
    }

    pub(crate) fn clear_for_surface(&mut self, client_id: ClientId, surface_id: WlSurfaceId) {
        if self.entered_surface == Some((client_id, surface_id)) {
            self.entered_surface = None;
            self.pending_frame_events.clear();
            self.pending_rel = None;
            self.last_rel_send = None;
        }
    }

    pub(crate) fn clear_for_client(&mut self, client_id: ClientId) {
        if self
            .entered_surface
            .is_some_and(|(cid, _)| cid == client_id)
        {
            self.entered_surface = None;
            self.pending_frame_events.clear();
            self.pending_rel = None;
            self.last_rel_send = None;
        }
    }
}

/// User data attached to host `zwp_relative_pointer_v1` proxies, identifying
/// the owning host `wl_pointer`.
#[derive(Debug, Clone, Eq, PartialEq)]
pub(crate) struct RelativePointerProxyData {
    pub(crate) pointer_id: SctkObjectId,
}

/// Per-`wl_pointer` RAII holder for a host `zwp_relative_pointer_v1` object.
///
/// Stored ahead of the underlying `wl_pointer` in [`crate::client::HostPointer`]
/// so `Drop` sends `zwp_relative_pointer_v1.destroy` strictly before
/// `wl_pointer.release()`.
#[derive(Debug)]
pub(crate) struct HostRelativePointer {
    relative_pointer: ZwpRelativePointerV1,
}

impl HostRelativePointer {
    pub(crate) fn matches(&self, proxy: &ZwpRelativePointerV1) -> bool {
        &self.relative_pointer == proxy
    }
}

impl Drop for HostRelativePointer {
    fn drop(&mut self) {
        self.relative_pointer.destroy();
    }
}

/// Bound host `zwp_relative_pointer_manager_v1` (v1) global with RAII
/// `destroy()` on drop.
#[derive(Debug)]
pub(crate) struct HostRelativePointerManager {
    global_name: u32,
    manager: ZwpRelativePointerManagerV1,
}

impl HostRelativePointerManager {
    pub(crate) fn bind(globals: &GlobalList, qh: &QueueHandle<WprsClientState>) -> Option<Self> {
        let global_name = globals.contents().with_list(|list| {
            list.iter()
                .find(|g| g.interface == ZwpRelativePointerManagerV1::interface().name)
                .map(|g| g.name)
        });
        let Some(global_name) = global_name else {
            warn!("zwp_relative_pointer_manager_v1 is not available.");
            return None;
        };
        match globals.bind::<ZwpRelativePointerManagerV1, _, _>(qh, 1..=1, ()) {
            Ok(manager) => Some(Self {
                global_name,
                manager,
            }),
            Err(err) => {
                warn!("zwp_relative_pointer_manager_v1 is not available: {err}");
                None
            },
        }
    }

    pub(crate) fn bind_runtime(
        registry: &RegistryState,
        qh: &QueueHandle<WprsClientState>,
        name: u32,
    ) -> Option<Self> {
        match registry.bind_specific::<ZwpRelativePointerManagerV1, _, _>(qh, name, 1..=1, ()) {
            Ok(manager) => Some(Self {
                global_name: name,
                manager,
            }),
            Err(err) => {
                warn!(
                    name,
                    "Failed to bind runtime zwp_relative_pointer_manager_v1: {err}"
                );
                None
            },
        }
    }

    pub(crate) fn global_name(&self) -> u32 {
        self.global_name
    }

    pub(crate) fn create_relative_pointer(
        &self,
        pointer: &WlPointer,
        qh: &QueueHandle<WprsClientState>,
    ) -> HostRelativePointer {
        let data = RelativePointerProxyData {
            pointer_id: pointer.id(),
        };
        let relative_pointer = self.manager.get_relative_pointer(pointer, qh, data);
        HostRelativePointer { relative_pointer }
    }
}

impl Drop for HostRelativePointerManager {
    fn drop(&mut self) {
        self.manager.destroy();
    }
}

impl RegistryHandler<WprsClientState> for HostRelativePointerManager {
    fn new_global(
        data: &mut WprsClientState,
        _conn: &Connection,
        qh: &QueueHandle<WprsClientState>,
        name: u32,
        interface: &str,
        _version: u32,
    ) {
        if interface == ZwpRelativePointerManagerV1::interface().name {
            data.on_relative_pointer_global_added(qh, name);
        }
    }

    fn remove_global(
        data: &mut WprsClientState,
        _conn: &Connection,
        _qh: &QueueHandle<WprsClientState>,
        name: u32,
        interface: &str,
    ) {
        if interface == ZwpRelativePointerManagerV1::interface().name {
            data.on_relative_pointer_global_removed(name);
        }
    }
}

impl Dispatch<ZwpRelativePointerV1, RelativePointerProxyData> for WprsClientState {
    #[instrument(skip_all, level = "debug")]
    fn event(
        state: &mut Self,
        proxy: &ZwpRelativePointerV1,
        event: zwp_relative_pointer_v1::Event,
        data: &RelativePointerProxyData,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        let zwp_relative_pointer_v1::Event::RelativeMotion {
            utime_hi,
            utime_lo,
            dx,
            dy,
            dx_unaccel,
            dy_unaccel,
        } = event
        else {
            return;
        };

        let now = Instant::now();
        let mut suppressed = state.is_input_suppressed(BootTime::now());
        if !suppressed
            && let Some(entered) = state
                .input
                .host_pointer_for_mut(&data.pointer_id)
                .filter(|hp| hp.relative_pointer().is_some_and(|rp| rp.matches(proxy)))
                .and_then(|hp| hp.entered_surface())
            && state.is_surface_detached(entered.0, entered.1)
        {
            suppressed = true;
        }
        if suppressed {
            state.clear_pending_pointer_events();
        }
        let Some(host_pointer) = state
            .input
            .host_pointer_for_mut(&data.pointer_id)
            .filter(|hp| hp.relative_pointer().is_some_and(|rp| rp.matches(proxy)))
        else {
            return;
        };
        let rel_event = PointerRelativeMotionEvent::from_parts(
            utime_hi, utime_lo, dx, dy, dx_unaccel, dy_unaccel,
        );
        let (to_send, flush_at) = host_pointer.on_relative_motion(rel_event, suppressed, now);
        if let Some(to_send) = to_send {
            state.send_pointer_relative_motion(to_send);
        }
        if let Some(deadline) = flush_at {
            state.arm_pointer_flush_timer(deadline, now);
        }
    }
}

#[cfg(test)]
#[path = "relative_pointer_tests.rs"]
mod tests;

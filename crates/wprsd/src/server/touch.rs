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

//! Server-side `wl_touch` state tracking and Wayland event dispatch for `wprsd`.

use std::collections::HashMap;
use std::mem;

use smithay::reexports::wayland_server::Client;
use smithay::reexports::wayland_server::Resource;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
use smithay::reexports::wayland_server::protocol::wl_touch;
use smithay::reexports::wayland_server::protocol::wl_touch::WlTouch;
use smithay::utils::SERIAL_COUNTER;
use wprs_protocol::prelude::*;
use wprs_protocol::serialization::ClientId;
use wprs_protocol::serialization::wayland::TouchEvent;
use wprs_protocol::serialization::wayland::WlSurfaceId;

use crate::proto_conv::ClientIdExt;
use crate::serial_map::SerialKind;
use crate::server::WprsServerState;
use crate::server::client_handlers::UnknownSurfaceErr;

/// Returns whether a bound `wl_touch` at `version` supports the v6 `shape`
/// event.
#[inline]
pub(crate) const fn supports_touch_shape(version: u32) -> bool {
    version >= wl_touch::EVT_SHAPE_SINCE
}

/// Returns whether a bound `wl_touch` at `version` supports the v6
/// `orientation` event.
#[inline]
pub(crate) const fn supports_touch_orientation(version: u32) -> bool {
    version >= wl_touch::EVT_ORIENTATION_SINCE
}

/// Active remote touch point owned by a single client surface.
#[derive(Debug, Clone, PartialEq)]
pub struct ActiveTouchSlot<C, S> {
    pub client: C,
    pub surface_id: WlSurfaceId,
    pub surface: S,
    pub down_serial: u32,
    pub location: (f64, f64),
}

/// Pure-Rust per-session multi-touch slot and frame-dirty tracker for `wprsd`.
///
/// Tracks per-slot target surfaces independently (preserving multi-surface and
/// multi-client multi-touch) and records the exact set of `wl_touch` resources
/// that received at least one event since the last `frame` or `cancel`.
#[derive(Debug, Clone, PartialEq)]
pub struct ServerTouchTracker<C, S, T> {
    active_slots: HashMap<i32, ActiveTouchSlot<C, S>>,
    pending_frame_touches: Vec<(C, T)>,
}

impl<C, S, T> Default for ServerTouchTracker<C, S, T> {
    fn default() -> Self {
        Self {
            active_slots: HashMap::new(),
            pending_frame_touches: Vec::new(),
        }
    }
}

impl<C: PartialEq + Clone, S, T: PartialEq> ServerTouchTracker<C, S, T> {
    pub fn is_empty(&self) -> bool {
        self.active_slots.is_empty() && self.pending_frame_touches.is_empty()
    }

    pub fn active_slot_count(&self) -> usize {
        self.active_slots.len()
    }

    pub fn active_slots_sorted(&self) -> Vec<(i32, WlSurfaceId)> {
        let mut out: Vec<_> = self
            .active_slots
            .iter()
            .map(|(&id, slot)| (id, slot.surface_id))
            .collect();
        out.sort_unstable_by_key(|(id, _)| *id);
        out
    }

    pub fn client_has_active_slot(&self, client: &C, is_alive: impl Fn(&S) -> bool) -> bool {
        self.active_slots
            .values()
            .any(|slot| slot.client == *client && is_alive(&slot.surface))
    }

    /// Inserts a newly pressed touch slot, returning `false` without mutating
    /// existing state if `id` is already active.
    pub fn record_down(
        &mut self,
        id: i32,
        client: C,
        surface_id: WlSurfaceId,
        surface: S,
        down_serial: u32,
        location: (f64, f64),
    ) -> bool {
        if self.active_slots.contains_key(&id) {
            return false;
        }
        self.active_slots.insert(
            id,
            ActiveTouchSlot {
                client,
                surface_id,
                surface,
                down_serial,
                location,
            },
        );
        true
    }

    pub fn record_motion(
        &mut self,
        id: i32,
        location: (f64, f64),
    ) -> Option<&ActiveTouchSlot<C, S>> {
        let slot = self.active_slots.get_mut(&id)?;
        slot.location = location;
        Some(slot)
    }

    pub fn get_slot(&self, id: i32) -> Option<&ActiveTouchSlot<C, S>> {
        self.active_slots.get(&id)
    }

    pub fn take_up(&mut self, id: i32) -> Option<ActiveTouchSlot<C, S>> {
        self.active_slots.remove(&id)
    }

    pub fn mark_touch_dirty(&mut self, client: C, touch: T) {
        if !self.pending_frame_touches.iter().any(|(_, t)| *t == touch) {
            self.pending_frame_touches.push((client, touch));
        }
    }

    pub fn take_pending_frame_touches(&mut self) -> Vec<T> {
        self.pending_frame_touches
            .drain(..)
            .map(|(_, touch)| touch)
            .collect()
    }

    pub fn clear_pending_frame_touch(&mut self, touch: &T) {
        self.pending_frame_touches.retain(|(_, t)| t != touch);
    }

    /// Clears all active slots and pending frame markers, returning the
    /// deduplicated list of affected clients in deterministic order.
    pub fn clear_all_for_cancel(&mut self) -> Vec<C> {
        let mut slot_entries: Vec<(i32, ActiveTouchSlot<C, S>)> =
            self.active_slots.drain().collect();
        slot_entries.sort_unstable_by_key(|(id, _)| *id);

        let mut clients = Vec::new();
        for (_, slot) in slot_entries {
            if !clients.contains(&slot.client) {
                clients.push(slot.client);
            }
        }
        for (client, _) in self.pending_frame_touches.drain(..) {
            if !clients.contains(&client) {
                clients.push(client);
            }
        }
        clients
    }

    /// Removes all active slots targeting `surface_id`, returned sorted by
    /// slot ID.
    pub fn remove_surface_slots(
        &mut self,
        surface_id: WlSurfaceId,
    ) -> Vec<(i32, ActiveTouchSlot<C, S>)> {
        let mut ids: Vec<i32> = self
            .active_slots
            .iter()
            .filter_map(|(&id, slot)| (slot.surface_id == surface_id).then_some(id))
            .collect();
        ids.sort_unstable();
        ids.into_iter()
            .filter_map(|id| self.active_slots.remove(&id).map(|slot| (id, slot)))
            .collect()
    }

    /// Returns the last surface-local coordinates of an active touch slot on
    /// `matches_surface` whose `down_serial` matches `serial` (for
    /// touch-initiated `wl_data_device.start_drag`).
    pub fn grab_location_for_serial(
        &self,
        serial: u32,
        matches_surface: impl Fn(&S) -> bool,
    ) -> Option<(f64, f64)> {
        self.active_slots.values().find_map(|slot| {
            (slot.down_serial == serial && matches_surface(&slot.surface)).then_some(slot.location)
        })
    }
}

pub(crate) type ServerTouchState = ServerTouchTracker<Client, WlSurface, WlTouch>;

// TODO: Route `wl_touch` forwarding through Smithay's `TouchHandle` /
// `TouchTarget` once upstream Smithay fixes:
// 1. `TouchInternal::cancel` silently no-oping when `pending_frame` is `None`
//    (the normal state after `frame()`) and skipping unmodified slots,
// 2. `TouchDownGrab` ignoring per-slot focus on secondary fingers and routing
//    all simultaneous fingers onto the first finger's focus surface,
// 3. `WlSurface`'s `TouchTarget::{shape,orientation}` omitting `wl_touch` v6
//    version checks (`EVT_SHAPE_SINCE` / `EVT_ORIENTATION_SINCE`).
impl WprsServerState {
    pub(crate) fn cancel_touch_tracker(&mut self, mut tracker: ServerTouchState) {
        let affected_clients = tracker.clear_all_for_cancel();
        if affected_clients.is_empty() {
            return;
        }
        let Some(touch_handle) = self.seat.get_touch() else {
            return;
        };
        for client in affected_clients {
            for touch in touch_handle.client_touch(&client) {
                touch.cancel();
            }
        }
    }

    pub(crate) fn cancel_all_touches(&mut self) {
        let Some(tracker) = self
            .session
            .as_mut()
            .map(|session| mem::take(&mut session.touch))
        else {
            return;
        };
        self.cancel_touch_tracker(tracker);
    }

    pub(crate) fn on_touch_surface_destroyed(&mut self, surface_id: WlSurfaceId) {
        let removed = self
            .session
            .as_mut()
            .map(|session| session.touch.remove_surface_slots(surface_id))
            .unwrap_or_default();
        if removed.is_empty() {
            return;
        }
        let Some(touch_handle) = self.seat.get_touch() else {
            return;
        };
        let time = self.start_time.elapsed().as_millis() as u32;
        let mut dirty_touches: Vec<WlTouch> = Vec::new();
        for (slot_id, slot) in removed {
            let serial = SERIAL_COUNTER.next_serial();
            for touch in touch_handle.client_touch(&slot.client) {
                touch.up(serial.into(), time, slot_id);
                if !dirty_touches.contains(&touch) {
                    dirty_touches.push(touch);
                }
            }
        }
        for touch in dirty_touches {
            if touch.is_alive() {
                touch.frame();
            }
            if let Some(session) = self.session.as_mut() {
                session.touch.clear_pending_frame_touch(&touch);
            }
        }
    }

    #[instrument(skip_all, level = "debug")]
    pub(crate) fn handle_touch_event(&mut self, event: TouchEvent) -> Result<()> {
        if !event.has_finite_floats() {
            warn!("Ignoring touch event with non-finite floats.");
            return Ok(());
        }

        match event {
            TouchEvent::Capability(enabled) => {
                if enabled {
                    if self.seat.get_touch().is_none() {
                        self.seat.add_touch();
                    }
                } else {
                    self.cancel_all_touches();
                    self.seat.remove_touch();
                }
            },
            TouchEvent::Down {
                serial,
                time,
                surface_id,
                id,
                position,
            } => {
                if self.session_ref().session_locked {
                    return Ok(());
                }
                let Some(touch_handle) = self.seat.get_touch() else {
                    return Ok(());
                };
                let res = self
                    .object_client_surface_from_id(&surface_id)
                    .map_err(|err| match err {
                        UnknownSurfaceErr::ObjectId(surface_id) => {
                            anyhow!("Ignoring touch down event for unknown object {surface_id:?}.")
                        },
                        UnknownSurfaceErr::Client(object_id) => {
                            anyhow!("Ignoring touch down event for unknown client {object_id:?}.")
                        },
                        UnknownSurfaceErr::Surface(client) => {
                            anyhow!("Ignoring touch down event for unknown surface {client:?}.")
                        },
                    })
                    .warn(loc!());
                let Ok((_, client, surface)) = res else {
                    return Ok(());
                };
                if !surface.is_alive() {
                    return Ok(());
                }
                if self.session_ref().touch.get_slot(id).is_some() {
                    warn!(
                        id,
                        surface = surface_id.0,
                        "Ignoring duplicate touch down for already-active slot.",
                    );
                    return Ok(());
                }

                let server_serial = self.session_mut().serial_map.insert(
                    ClientId::from_client(&client),
                    SerialKind::TouchDown,
                    serial,
                );
                let inserted = self.session_mut().touch.record_down(
                    id,
                    client.clone(),
                    surface_id,
                    surface.clone(),
                    u32::from(server_serial),
                    (position.x, position.y),
                );
                assert!(inserted, "checked slot absence before record_down");

                let touches: Vec<WlTouch> = touch_handle.client_touch(&client).collect();
                for touch in touches {
                    touch.down(
                        server_serial.into(),
                        time,
                        &surface,
                        id,
                        position.x,
                        position.y,
                    );
                    self.session_mut()
                        .touch
                        .mark_touch_dirty(client.clone(), touch);
                }
            },
            TouchEvent::Motion { time, id, position } => {
                if self.session_ref().session_locked {
                    return Ok(());
                }
                let Some(touch_handle) = self.seat.get_touch() else {
                    return Ok(());
                };
                let Some(client) = self
                    .session_mut()
                    .touch
                    .record_motion(id, (position.x, position.y))
                    .filter(|slot| slot.surface.is_alive())
                    .map(|slot| slot.client.clone())
                else {
                    return Ok(());
                };

                let touches: Vec<WlTouch> = touch_handle.client_touch(&client).collect();
                for touch in touches {
                    touch.motion(time, id, position.x, position.y);
                    self.session_mut()
                        .touch
                        .mark_touch_dirty(client.clone(), touch);
                }
            },
            TouchEvent::Shape { id, major, minor } => {
                if self.session_ref().session_locked {
                    return Ok(());
                }
                let Some(touch_handle) = self.seat.get_touch() else {
                    return Ok(());
                };
                let Some(client) = self
                    .session_ref()
                    .touch
                    .get_slot(id)
                    .filter(|slot| slot.surface.is_alive())
                    .map(|slot| slot.client.clone())
                else {
                    return Ok(());
                };

                let touches: Vec<WlTouch> = touch_handle.client_touch(&client).collect();
                for touch in touches {
                    if supports_touch_shape(touch.version()) {
                        touch.shape(id, major, minor);
                        self.session_mut()
                            .touch
                            .mark_touch_dirty(client.clone(), touch);
                    }
                }
            },
            TouchEvent::Orientation { id, orientation } => {
                if self.session_ref().session_locked {
                    return Ok(());
                }
                let Some(touch_handle) = self.seat.get_touch() else {
                    return Ok(());
                };
                let Some(client) = self
                    .session_ref()
                    .touch
                    .get_slot(id)
                    .filter(|slot| slot.surface.is_alive())
                    .map(|slot| slot.client.clone())
                else {
                    return Ok(());
                };

                let touches: Vec<WlTouch> = touch_handle.client_touch(&client).collect();
                for touch in touches {
                    if supports_touch_orientation(touch.version()) {
                        touch.orientation(id, orientation);
                        self.session_mut()
                            .touch
                            .mark_touch_dirty(client.clone(), touch);
                    }
                }
            },
            TouchEvent::Up { serial, time, id } => {
                let Some(slot) = self.session_mut().touch.take_up(id) else {
                    return Ok(());
                };
                let Some(touch_handle) = self.seat.get_touch() else {
                    return Ok(());
                };
                let server_serial = self.session_mut().serial_map.insert(
                    ClientId::from_client(&slot.client),
                    SerialKind::TouchUp,
                    serial,
                );
                let touches: Vec<WlTouch> = touch_handle.client_touch(&slot.client).collect();
                for touch in touches {
                    touch.up(server_serial.into(), time, id);
                    self.session_mut()
                        .touch
                        .mark_touch_dirty(slot.client.clone(), touch);
                }
            },
            TouchEvent::Frame => {
                let touches = self.session_mut().touch.take_pending_frame_touches();
                for touch in touches {
                    if touch.is_alive() {
                        touch.frame();
                    }
                }
            },
            TouchEvent::Cancel => {
                self.cancel_all_touches();
            },
        }

        Ok(())
    }
}

#[cfg(test)]
#[path = "touch_tests.rs"]
mod tests;

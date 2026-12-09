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

//! Host `wl_touch` RAII wrapper, multi-touch slot tracker, and Wayland
//! dispatch handler for `wprsc`.

use std::collections::HashMap;
use std::collections::HashSet;
use std::hash::Hash;

use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::Dispatch;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::QueueHandle;
use smithay_client_toolkit::reexports::client::protocol::wl_seat::WlSeat;
use smithay_client_toolkit::reexports::client::protocol::wl_touch;
use smithay_client_toolkit::reexports::client::protocol::wl_touch::WlTouch;
use wprs_proto::prelude::*;
use wprs_proto::serialization::ClientId;
use wprs_proto::serialization::Event;
use wprs_proto::serialization::SendType;
use wprs_proto::serialization::geometry::Point;
use wprs_proto::serialization::wayland::ClientSurface;
use wprs_proto::serialization::wayland::DataEvent;
use wprs_proto::serialization::wayland::DataSourceEvent;
use wprs_proto::serialization::wayland::TouchEvent;
use wprs_proto::serialization::wayland::WlSurfaceId;
use wprs_proto::time::BootTime;

use crate::client::WprsClientState;

/// Returns whether a bound `wl_touch` at `version` supports the v3 `release`
/// destructor request.
#[inline]
pub(crate) const fn supports_touch_release(version: u32) -> bool {
    version >= wl_touch::REQ_RELEASE_SINCE
}

/// Per-proxy user data for a host `wl_touch` created directly from `wl_seat`.
#[derive(Debug)]
pub(crate) struct HostTouchData;

// TODO: Switch `HostTouch` to `SeatState::get_touch` / `TouchHandler` once
// upstream `smithay-client-toolkit` adds a `frame` callback (or framed batch
// delivery matching `PointerHandler::pointer_frame`), stops draining events
// early on last-point `up` before `wl_touch.frame`, and stops holding
// `TouchDataInner`'s mutex across handler callbacks.
/// Bound host `wl_touch` proxy with RAII `wl_touch.release()` on drop (v3+).
#[derive(Debug)]
pub(crate) struct HostTouch {
    touch: WlTouch,
}

impl HostTouch {
    pub(crate) fn new(seat: &WlSeat, qh: &QueueHandle<WprsClientState>) -> Self {
        Self {
            touch: seat.get_touch(qh, HostTouchData),
        }
    }

    pub(crate) fn touch(&self) -> &WlTouch {
        &self.touch
    }
}

impl Drop for HostTouch {
    fn drop(&mut self) {
        if supports_touch_release(self.touch.version()) && self.touch.is_alive() {
            self.touch.release();
        }
    }
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
struct TrackedTouchSlot {
    client_id: ClientId,
    surface_id: WlSurfaceId,
    remote_id: i32,
}

#[derive(Debug, Default, Clone, Eq, PartialEq)]
struct TouchProxySlots {
    slots: HashMap<i32, TrackedTouchSlot>,
    frame_dirty: bool,
}

/// Tracks active forwarded touch points per host `wl_touch` proxy in `wprsc`.
///
/// Filters non-remote surfaces, drops orphan updates/ends and empty frames,
/// remaps multi-seat host slot collisions onto unique remote slot IDs while
/// passing single-seat IDs through 1:1, and synthesizes `TouchEvent::Cancel`
/// on lock, stale-input suppression, or host touch/seat removal.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct TouchTracker<T: Eq + Hash> {
    proxies: HashMap<T, TouchProxySlots>,
    used_remote_ids: HashSet<i32>,
}

impl<T: Eq + Hash> Default for TouchTracker<T> {
    fn default() -> Self {
        Self {
            proxies: HashMap::new(),
            used_remote_ids: HashSet::new(),
        }
    }
}

impl<T: Eq + Hash + Clone> TouchTracker<T> {
    pub fn is_empty(&self) -> bool {
        self.proxies.is_empty() && self.used_remote_ids.is_empty()
    }

    pub fn has_active_slots(&self) -> bool {
        !self.used_remote_ids.is_empty()
    }

    pub fn active_remote_ids_sorted(&self) -> Vec<i32> {
        let mut ids: Vec<i32> = self.used_remote_ids.iter().copied().collect();
        ids.sort_unstable();
        ids
    }

    fn allocate_remote_id(&mut self, host_id: i32) -> i32 {
        if self.used_remote_ids.insert(host_id) {
            return host_id;
        }
        let mut candidate = 0i32;
        loop {
            if self.used_remote_ids.insert(candidate) {
                return candidate;
            }
            candidate = candidate.wrapping_add(1);
        }
    }

    /// Cancels all tracked remote touch points and pending frames across every
    /// host `wl_touch` proxy, returning `Some(TouchEvent::Cancel)` iff at least
    /// one active remote slot or unframed event existed.
    pub fn cancel_all(&mut self) -> Option<TouchEvent> {
        let had_any = self
            .proxies
            .values()
            .any(|proxy| !proxy.slots.is_empty() || proxy.frame_dirty);
        self.proxies.clear();
        self.used_remote_ids.clear();
        had_any.then_some(TouchEvent::Cancel)
    }

    pub fn on_down(
        &mut self,
        touch: T,
        target: Option<ClientSurface>,
        serial: u32,
        time: u32,
        host_id: i32,
        position: Point<f64>,
        suppressed: bool,
    ) -> Vec<TouchEvent> {
        if suppressed {
            return self.cancel_all().into_iter().collect();
        }
        if !position.x.is_finite() || !position.y.is_finite() {
            warn!(
                host_id,
                x = position.x,
                y = position.y,
                "Ignoring host wl_touch.down with non-finite coordinates.",
            );
            return Vec::new();
        }

        let mut events = Vec::new();
        if self
            .proxies
            .get(&touch)
            .is_some_and(|proxy| proxy.slots.contains_key(&host_id))
        {
            warn!(
                host_id,
                "Host wl_touch.down reused active touch slot without up; cancelling stale touches.",
            );
            if let Some(cancel) = self.cancel_all() {
                events.push(cancel);
            }
        }

        let Some(ClientSurface {
            client: client_id,
            surface: surface_id,
        }) = target
        else {
            return events;
        };

        let remote_id = self.allocate_remote_id(host_id);
        let proxy = self.proxies.entry(touch).or_default();
        proxy.slots.insert(
            host_id,
            TrackedTouchSlot {
                client_id,
                surface_id,
                remote_id,
            },
        );
        proxy.frame_dirty = true;
        events.push(TouchEvent::Down {
            serial,
            time,
            surface_id,
            id: remote_id,
            position,
        });
        events
    }

    pub fn on_motion(
        &mut self,
        touch: &T,
        time: u32,
        host_id: i32,
        position: Point<f64>,
        suppressed: bool,
    ) -> Option<TouchEvent> {
        if suppressed {
            return self.cancel_all();
        }
        if !position.x.is_finite() || !position.y.is_finite() {
            warn!(
                host_id,
                x = position.x,
                y = position.y,
                "Ignoring host wl_touch.motion with non-finite coordinates.",
            );
            return None;
        }
        let proxy = self.proxies.get_mut(touch)?;
        let slot = proxy.slots.get(&host_id)?;
        proxy.frame_dirty = true;
        Some(TouchEvent::Motion {
            time,
            id: slot.remote_id,
            position,
        })
    }

    pub(crate) fn on_shape(
        &mut self,
        touch: &T,
        host_id: i32,
        major: f64,
        minor: f64,
        suppressed: bool,
    ) -> Option<TouchEvent> {
        if suppressed {
            return self.cancel_all();
        }
        if !major.is_finite() || !minor.is_finite() {
            warn!(
                host_id,
                major, minor, "Ignoring host wl_touch.shape with non-finite dimensions.",
            );
            return None;
        }
        let proxy = self.proxies.get_mut(touch)?;
        let slot = proxy.slots.get(&host_id)?;
        proxy.frame_dirty = true;
        Some(TouchEvent::Shape {
            id: slot.remote_id,
            major,
            minor,
        })
    }

    pub(crate) fn on_orientation(
        &mut self,
        touch: &T,
        host_id: i32,
        orientation: f64,
        suppressed: bool,
    ) -> Option<TouchEvent> {
        if suppressed {
            return self.cancel_all();
        }
        if !orientation.is_finite() {
            warn!(
                host_id,
                orientation, "Ignoring host wl_touch.orientation with non-finite angle.",
            );
            return None;
        }
        let proxy = self.proxies.get_mut(touch)?;
        let slot = proxy.slots.get(&host_id)?;
        proxy.frame_dirty = true;
        Some(TouchEvent::Orientation {
            id: slot.remote_id,
            orientation,
        })
    }

    pub fn on_up(
        &mut self,
        touch: &T,
        serial: u32,
        time: u32,
        host_id: i32,
        suppressed: bool,
    ) -> Option<TouchEvent> {
        if suppressed {
            return self.cancel_all();
        }
        let proxy = self.proxies.get_mut(touch)?;
        let slot = proxy.slots.remove(&host_id)?;
        self.used_remote_ids.remove(&slot.remote_id);
        proxy.frame_dirty = true;
        Some(TouchEvent::Up {
            serial,
            time,
            id: slot.remote_id,
        })
    }

    pub fn on_frame(&mut self, touch: &T, suppressed: bool) -> Option<TouchEvent> {
        if suppressed {
            return self.cancel_all();
        }
        let proxy = self.proxies.get_mut(touch)?;
        if !proxy.frame_dirty {
            return None;
        }
        proxy.frame_dirty = false;
        if proxy.slots.is_empty() {
            self.proxies.remove(touch);
        }
        Some(TouchEvent::Frame)
    }

    pub fn on_cancel(&mut self, touch: &T) -> Option<TouchEvent> {
        let had_proxy_state = self
            .proxies
            .get(touch)
            .is_some_and(|proxy| !proxy.slots.is_empty() || proxy.frame_dirty);
        if !had_proxy_state {
            self.proxies.remove(touch);
            return None;
        }
        // `wprsd` exposes a single `wl_seat`, so `TouchEvent::Cancel` cancels
        // all remote touch slots; clear all host proxies to stay synchronized.
        self.cancel_all()
    }

    pub fn on_touch_removed(&mut self, touch: &T) -> Option<TouchEvent> {
        self.on_cancel(touch)
    }

    fn prune_matching(&mut self, mut predicate: impl FnMut(&TrackedTouchSlot) -> bool) {
        let used = &mut self.used_remote_ids;
        self.proxies.retain(|_, proxy| {
            proxy.slots.retain(|_, slot| {
                if predicate(slot) {
                    used.remove(&slot.remote_id);
                    false
                } else {
                    true
                }
            });
            !proxy.slots.is_empty() || proxy.frame_dirty
        });
    }

    pub fn on_surface_destroyed(&mut self, client_id: ClientId, surface_id: WlSurfaceId) {
        self.prune_matching(|slot| slot.client_id == client_id && slot.surface_id == surface_id);
    }

    pub fn on_client_disconnected(&mut self, client_id: ClientId) {
        self.prune_matching(|slot| slot.client_id == client_id);
    }
}

impl Dispatch<WlTouch, HostTouchData> for WprsClientState {
    #[instrument(skip_all, level = "debug")]
    fn event(
        state: &mut Self,
        proxy: &WlTouch,
        event: wl_touch::Event,
        _data: &HostTouchData,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if !state.is_live_host_touch(proxy) {
            return;
        }
        let suppress = state.is_input_suppressed(BootTime::now());
        let proxy_id = proxy.id();

        match event {
            wl_touch::Event::Down {
                serial,
                time,
                surface,
                id,
                x,
                y,
            } => {
                let target = state
                    .object_bimap
                    .get_by_right(&surface.id())
                    .copied()
                    .filter(|cs| !state.is_surface_detached(cs.client, cs.surface));
                if !suppress && target.is_some() && x.is_finite() && y.is_finite() {
                    state.input.last_implicit_grab_serial = Some(serial);
                }
                let events = state.input.touch.on_down(
                    proxy_id,
                    target,
                    serial,
                    time,
                    id,
                    Point { x, y },
                    suppress,
                );
                for touch_event in events {
                    state.send_touch_event(touch_event);
                }
            },
            wl_touch::Event::Up { serial, time, id } => {
                if let Some(touch_event) = state
                    .input
                    .touch
                    .on_up(&proxy_id, serial, time, id, suppress)
                {
                    state.send_touch_event(touch_event);
                }
                // A host compositor accepting touch-initiated `start_drag`
                // sends `wl_touch.cancel` rather than `wl_touch.up`. Seeing all
                // touch slots lift while `dnd_source` is undropped means the
                // host denied `start_drag`.
                if !state.transport_closed
                    && !state.input.touch.has_active_slots()
                    && state.input.pressed_buttons.is_empty()
                    && let Some(source_id) = state.selection.take_undropped_dnd_source()
                {
                    state.serializer.writer().send(SendType::Object(Event::Data(
                        DataEvent::SourceEvent(DataSourceEvent::DnDCancelled { source_id }),
                    )));
                }
            },
            wl_touch::Event::Motion { time, id, x, y } => {
                if let Some(touch_event) =
                    state
                        .input
                        .touch
                        .on_motion(&proxy_id, time, id, Point { x, y }, suppress)
                {
                    state.send_touch_event(touch_event);
                }
            },
            wl_touch::Event::Frame => {
                if let Some(touch_event) = state.input.touch.on_frame(&proxy_id, suppress) {
                    state.send_touch_event(touch_event);
                }
            },
            wl_touch::Event::Cancel => {
                if let Some(touch_event) = state.input.touch.on_cancel(&proxy_id) {
                    state.send_touch_event(touch_event);
                }
            },
            wl_touch::Event::Shape { id, major, minor } => {
                if let Some(touch_event) = state
                    .input
                    .touch
                    .on_shape(&proxy_id, id, major, minor, suppress)
                {
                    state.send_touch_event(touch_event);
                }
            },
            wl_touch::Event::Orientation { id, orientation } => {
                if let Some(touch_event) =
                    state
                        .input
                        .touch
                        .on_orientation(&proxy_id, id, orientation, suppress)
                {
                    state.send_touch_event(touch_event);
                }
            },
            _ => {},
        }
    }
}

#[cfg(test)]
#[path = "touch_tests.rs"]
mod tests;

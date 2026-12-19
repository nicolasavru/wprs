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

//! Host `zwp_pointer_gestures_v1` client wrappers, active-gesture state
//! tracker, and Wayland dispatch handlers for `wprsc`.

use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::Dispatch;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::QueueHandle;
use smithay_client_toolkit::reexports::client::backend::ObjectId as SctkObjectId;
use smithay_client_toolkit::reexports::client::globals::GlobalList;
use smithay_client_toolkit::reexports::client::protocol::wl_pointer::WlPointer;
use smithay_client_toolkit::reexports::protocols::wp::pointer_gestures::zv1::client::zwp_pointer_gesture_hold_v1;
use smithay_client_toolkit::reexports::protocols::wp::pointer_gestures::zv1::client::zwp_pointer_gesture_hold_v1::ZwpPointerGestureHoldV1;
use smithay_client_toolkit::reexports::protocols::wp::pointer_gestures::zv1::client::zwp_pointer_gesture_pinch_v1;
use smithay_client_toolkit::reexports::protocols::wp::pointer_gestures::zv1::client::zwp_pointer_gesture_pinch_v1::ZwpPointerGesturePinchV1;
use smithay_client_toolkit::reexports::protocols::wp::pointer_gestures::zv1::client::zwp_pointer_gesture_swipe_v1;
use smithay_client_toolkit::reexports::protocols::wp::pointer_gestures::zv1::client::zwp_pointer_gesture_swipe_v1::ZwpPointerGestureSwipeV1;
use smithay_client_toolkit::reexports::protocols::wp::pointer_gestures::zv1::client::zwp_pointer_gestures_v1;
use smithay_client_toolkit::reexports::protocols::wp::pointer_gestures::zv1::client::zwp_pointer_gestures_v1::ZwpPointerGesturesV1;
use smithay_client_toolkit::registry::RegistryHandler;
use smithay_client_toolkit::registry::RegistryState;

use crate::client::WprsClientState;
use wprs_protocol::prelude::*;
use wprs_protocol::serialization::ClientId;
use wprs_protocol::serialization::wayland::PointerGestureEvent;
use wprs_protocol::serialization::wayland::PointerGestureEventKind;
use wprs_protocol::serialization::wayland::PointerGestureKind;
use wprs_protocol::serialization::wayland::WlSurfaceId;
use wprs_protocol::time::BootTime;

/// Returns whether a bound `zwp_pointer_gestures_v1` at `version` supports the
/// v2 `release` destructor request.
#[inline]
pub(crate) const fn supports_manager_release(version: u32) -> bool {
    version >= zwp_pointer_gestures_v1::REQ_RELEASE_SINCE
}

/// Returns whether a bound `zwp_pointer_gestures_v1` at `version` supports the
/// v3 `get_hold_gesture` request.
#[inline]
pub(crate) const fn supports_hold_gesture(version: u32) -> bool {
    version >= zwp_pointer_gestures_v1::REQ_GET_HOLD_GESTURE_SINCE
}

/// Metadata for a forwarded gesture currently in progress on a host pointer.
#[derive(Debug, Clone, Eq, PartialEq)]
pub(crate) struct ActivePointerGesture<P> {
    pub(crate) pointer: P,
    pub(crate) client_id: ClientId,
    pub(crate) surface_id: WlSurfaceId,
    pub(crate) last_time: u32,
}

/// Tracks active forwarded swipe, pinch, and hold gestures in `wprsc`,
/// rejecting orphan updates/ends and synthesizing cancelled `end` events on
/// input suppression, pointer churn, or surface teardown.
#[derive(Debug, Clone, Eq, PartialEq)]
pub(crate) struct PointerGestureTracker<P> {
    swipe: Option<ActivePointerGesture<P>>,
    pinch: Option<ActivePointerGesture<P>>,
    hold: Option<ActivePointerGesture<P>>,
}

impl<P> Default for PointerGestureTracker<P> {
    fn default() -> Self {
        Self {
            swipe: None,
            pinch: None,
            hold: None,
        }
    }
}

impl<P: Eq> PointerGestureTracker<P> {
    #[cfg(test)]
    pub(crate) fn is_empty(&self) -> bool {
        self.swipe.is_none() && self.pinch.is_none() && self.hold.is_none()
    }

    fn slot(&self, kind: PointerGestureKind) -> &Option<ActivePointerGesture<P>> {
        match kind {
            PointerGestureKind::Swipe => &self.swipe,
            PointerGestureKind::Pinch => &self.pinch,
            PointerGestureKind::Hold => &self.hold,
        }
    }

    fn slot_mut(&mut self, kind: PointerGestureKind) -> &mut Option<ActivePointerGesture<P>> {
        match kind {
            PointerGestureKind::Swipe => &mut self.swipe,
            PointerGestureKind::Pinch => &mut self.pinch,
            PointerGestureKind::Hold => &mut self.hold,
        }
    }

    fn cancel_matching(
        &mut self,
        mut predicate: impl FnMut(&ActivePointerGesture<P>) -> bool,
    ) -> Vec<PointerGestureEvent> {
        let mut events = Vec::new();
        for kind in PointerGestureKind::ALL {
            if let Some(active) = self.slot_mut(kind).take_if(|active| predicate(active)) {
                events.push(PointerGestureEvent::end(
                    kind,
                    active.surface_id,
                    None,
                    active.last_time,
                    true,
                ));
            }
        }
        events
    }

    pub(crate) fn cancel_all(&mut self) -> Vec<PointerGestureEvent> {
        self.cancel_matching(|_| true)
    }

    pub(crate) fn cancel_for_pointer(&mut self, pointer: &P) -> Vec<PointerGestureEvent> {
        self.cancel_matching(|active| &active.pointer == pointer)
    }

    pub(crate) fn cancel_for_surface(
        &mut self,
        client_id: ClientId,
        surface_id: WlSurfaceId,
    ) -> Vec<PointerGestureEvent> {
        self.cancel_matching(|active| {
            active.client_id == client_id && active.surface_id == surface_id
        })
    }

    pub(crate) fn cancel_for_surface_id(
        &mut self,
        surface_id: WlSurfaceId,
    ) -> Vec<PointerGestureEvent> {
        self.cancel_matching(|active| active.surface_id == surface_id)
    }

    pub(crate) fn cancel_for_client(&mut self, client_id: ClientId) -> Vec<PointerGestureEvent> {
        self.cancel_matching(|active| active.client_id == client_id)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn on_begin(
        &mut self,
        kind: PointerGestureKind,
        pointer: P,
        target: Option<(ClientId, WlSurfaceId)>,
        serial: u32,
        time: u32,
        fingers: u32,
        suppressed: bool,
    ) -> Vec<PointerGestureEvent> {
        if suppressed {
            return self.cancel_all();
        }
        let Some((client_id, surface_id)) = target else {
            return self.cancel_for_pointer(&pointer);
        };
        // Wayland forbids simultaneous swipe, pinch, and hold gestures on a
        // seat, so cancel any lingering prior gesture before starting the new
        // one.
        let mut events = self.cancel_all();
        *self.slot_mut(kind) = Some(ActivePointerGesture {
            pointer,
            client_id,
            surface_id,
            last_time: time,
        });
        events.push(PointerGestureEvent::begin(
            kind, surface_id, serial, time, fingers,
        ));
        events
    }

    pub(crate) fn on_swipe_update(
        &mut self,
        pointer: &P,
        time: u32,
        dx: f64,
        dy: f64,
        suppressed: bool,
    ) -> Vec<PointerGestureEvent> {
        if suppressed {
            return self.cancel_all();
        }
        if !dx.is_finite() || !dy.is_finite() {
            warn!(
                dx,
                dy, "Ignoring host swipe gesture update with non-finite delta."
            );
            return Vec::new();
        }
        let Some(active) = self.swipe.as_mut() else {
            return Vec::new();
        };
        if &active.pointer != pointer {
            return Vec::new();
        }
        active.last_time = time;
        vec![PointerGestureEvent {
            surface_id: active.surface_id,
            time,
            kind: PointerGestureEventKind::SwipeUpdate { dx, dy },
        }]
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn on_pinch_update(
        &mut self,
        pointer: &P,
        time: u32,
        dx: f64,
        dy: f64,
        scale: f64,
        rotation: f64,
        suppressed: bool,
    ) -> Vec<PointerGestureEvent> {
        if suppressed {
            return self.cancel_all();
        }
        if !dx.is_finite() || !dy.is_finite() || !scale.is_finite() || !rotation.is_finite() {
            warn!(
                dx,
                dy, scale, rotation, "Ignoring host pinch gesture update with non-finite values.",
            );
            return Vec::new();
        }
        let Some(active) = self.pinch.as_mut() else {
            return Vec::new();
        };
        if &active.pointer != pointer {
            return Vec::new();
        }
        active.last_time = time;
        vec![PointerGestureEvent {
            surface_id: active.surface_id,
            time,
            kind: PointerGestureEventKind::PinchUpdate {
                dx,
                dy,
                scale,
                rotation,
            },
        }]
    }

    pub(crate) fn on_end(
        &mut self,
        kind: PointerGestureKind,
        pointer: &P,
        serial: u32,
        time: u32,
        cancelled: bool,
        suppressed: bool,
    ) -> Vec<PointerGestureEvent> {
        let mut events = Vec::new();
        if self
            .slot(kind)
            .as_ref()
            .is_some_and(|active| &active.pointer == pointer)
        {
            let active = self.slot_mut(kind).take().unwrap();
            events.push(PointerGestureEvent::end(
                kind,
                active.surface_id,
                Some(serial),
                time,
                cancelled || suppressed,
            ));
        }
        if suppressed {
            events.extend(self.cancel_all());
        }
        events
    }
}

/// User data attached to host `zwp_pointer_gesture_{swipe,pinch,hold}_v1`
/// proxies, identifying the owning host `wl_pointer`.
#[derive(Debug, Clone, Eq, PartialEq)]
pub(crate) struct PointerGestureProxyData {
    pub(crate) pointer_id: SctkObjectId,
}

/// Per-`wl_pointer` RAII holder for host `zwp_pointer_gesture_*_v1` objects.
///
/// Stored ahead of the underlying `wl_pointer` in [`crate::client::HostPointer`]
/// so `Drop` sends `destroy` on every gesture object strictly before
/// `wl_pointer.release()`.
#[derive(Debug)]
pub(crate) struct HostPointerGestures {
    swipe: ZwpPointerGestureSwipeV1,
    pinch: ZwpPointerGesturePinchV1,
    hold: Option<ZwpPointerGestureHoldV1>,
}

impl HostPointerGestures {
    pub(crate) fn matches_swipe(&self, proxy: &ZwpPointerGestureSwipeV1) -> bool {
        &self.swipe == proxy
    }

    pub(crate) fn matches_pinch(&self, proxy: &ZwpPointerGesturePinchV1) -> bool {
        &self.pinch == proxy
    }

    pub(crate) fn matches_hold(&self, proxy: &ZwpPointerGestureHoldV1) -> bool {
        self.hold.as_ref() == Some(proxy)
    }
}

impl Drop for HostPointerGestures {
    fn drop(&mut self) {
        self.swipe.destroy();
        self.pinch.destroy();
        if let Some(hold) = &self.hold {
            hold.destroy();
        }
    }
}

/// Bound host `zwp_pointer_gestures_v1` global with version-gated RAII
/// `release()` on drop.
#[derive(Debug)]
pub(crate) struct HostPointerGesturesManager {
    global_name: u32,
    manager: ZwpPointerGesturesV1,
}

impl HostPointerGesturesManager {
    pub(crate) fn bind(globals: &GlobalList, qh: &QueueHandle<WprsClientState>) -> Option<Self> {
        let global_name = globals.contents().with_list(|list| {
            list.iter()
                .find(|g| g.interface == ZwpPointerGesturesV1::interface().name)
                .map(|g| g.name)
        });
        let Some(global_name) = global_name else {
            warn!("zwp_pointer_gestures_v1 is not available.");
            return None;
        };
        match globals.bind::<ZwpPointerGesturesV1, _, _>(qh, 1..=3, ()) {
            Ok(manager) => Some(Self {
                global_name,
                manager,
            }),
            Err(err) => {
                warn!("zwp_pointer_gestures_v1 is not available: {err}");
                None
            },
        }
    }

    pub(crate) fn bind_runtime(
        registry: &RegistryState,
        qh: &QueueHandle<WprsClientState>,
        name: u32,
    ) -> Option<Self> {
        match registry.bind_specific::<ZwpPointerGesturesV1, _, _>(qh, name, 1..=3, ()) {
            Ok(manager) => Some(Self {
                global_name: name,
                manager,
            }),
            Err(err) => {
                warn!(
                    name,
                    "Failed to bind runtime zwp_pointer_gestures_v1: {err}"
                );
                None
            },
        }
    }

    pub(crate) fn global_name(&self) -> u32 {
        self.global_name
    }

    pub(crate) fn create_gestures(
        &self,
        pointer: &WlPointer,
        qh: &QueueHandle<WprsClientState>,
    ) -> HostPointerGestures {
        let data = PointerGestureProxyData {
            pointer_id: pointer.id(),
        };
        let swipe = self.manager.get_swipe_gesture(pointer, qh, data.clone());
        let pinch = self.manager.get_pinch_gesture(pointer, qh, data.clone());
        let hold = supports_hold_gesture(self.manager.version())
            .then(|| self.manager.get_hold_gesture(pointer, qh, data));
        HostPointerGestures { swipe, pinch, hold }
    }
}

impl Drop for HostPointerGesturesManager {
    fn drop(&mut self) {
        if supports_manager_release(self.manager.version()) {
            self.manager.release();
        }
    }
}

impl RegistryHandler<WprsClientState> for HostPointerGesturesManager {
    fn new_global(
        data: &mut WprsClientState,
        _conn: &Connection,
        qh: &QueueHandle<WprsClientState>,
        name: u32,
        interface: &str,
        _version: u32,
    ) {
        if interface == ZwpPointerGesturesV1::interface().name {
            data.on_pointer_gestures_global_added(qh, name);
        }
    }

    fn remove_global(
        data: &mut WprsClientState,
        _conn: &Connection,
        _qh: &QueueHandle<WprsClientState>,
        name: u32,
        interface: &str,
    ) {
        if interface == ZwpPointerGesturesV1::interface().name {
            data.on_pointer_gestures_global_removed(name);
        }
    }
}

impl Dispatch<ZwpPointerGestureSwipeV1, PointerGestureProxyData> for WprsClientState {
    #[instrument(skip_all, level = "debug")]
    fn event(
        state: &mut Self,
        proxy: &ZwpPointerGestureSwipeV1,
        event: zwp_pointer_gesture_swipe_v1::Event,
        data: &PointerGestureProxyData,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if !state.matches_live_swipe_gesture(&data.pointer_id, proxy) {
            return;
        }
        let suppressed = state.is_input_suppressed(BootTime::now());
        let events = match event {
            zwp_pointer_gesture_swipe_v1::Event::Begin {
                serial,
                time,
                surface,
                fingers,
            } => {
                let target = state
                    .object_bimap
                    .get_by_right(&surface.id())
                    .copied()
                    .filter(|cs| !state.is_surface_detached(cs.client, cs.surface))
                    .map(|cs| (cs.client, cs.surface));
                state.input.pointer_gestures.on_begin(
                    PointerGestureKind::Swipe,
                    data.pointer_id.clone(),
                    target,
                    serial,
                    time,
                    fingers,
                    suppressed,
                )
            },
            zwp_pointer_gesture_swipe_v1::Event::Update { time, dx, dy } => state
                .input
                .pointer_gestures
                .on_swipe_update(&data.pointer_id, time, dx, dy, suppressed),
            zwp_pointer_gesture_swipe_v1::Event::End {
                serial,
                time,
                cancelled,
            } => state.input.pointer_gestures.on_end(
                PointerGestureKind::Swipe,
                &data.pointer_id,
                serial,
                time,
                cancelled != 0,
                suppressed,
            ),
            _ => return,
        };
        state.send_pointer_gesture_events(events);
    }
}

impl Dispatch<ZwpPointerGesturePinchV1, PointerGestureProxyData> for WprsClientState {
    #[instrument(skip_all, level = "debug")]
    fn event(
        state: &mut Self,
        proxy: &ZwpPointerGesturePinchV1,
        event: zwp_pointer_gesture_pinch_v1::Event,
        data: &PointerGestureProxyData,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if !state.matches_live_pinch_gesture(&data.pointer_id, proxy) {
            return;
        }
        let suppressed = state.is_input_suppressed(BootTime::now());
        let events = match event {
            zwp_pointer_gesture_pinch_v1::Event::Begin {
                serial,
                time,
                surface,
                fingers,
            } => {
                let target = state
                    .object_bimap
                    .get_by_right(&surface.id())
                    .copied()
                    .filter(|cs| !state.is_surface_detached(cs.client, cs.surface))
                    .map(|cs| (cs.client, cs.surface));
                state.input.pointer_gestures.on_begin(
                    PointerGestureKind::Pinch,
                    data.pointer_id.clone(),
                    target,
                    serial,
                    time,
                    fingers,
                    suppressed,
                )
            },
            zwp_pointer_gesture_pinch_v1::Event::Update {
                time,
                dx,
                dy,
                scale,
                rotation,
            } => state.input.pointer_gestures.on_pinch_update(
                &data.pointer_id,
                time,
                dx,
                dy,
                scale,
                rotation,
                suppressed,
            ),
            zwp_pointer_gesture_pinch_v1::Event::End {
                serial,
                time,
                cancelled,
            } => state.input.pointer_gestures.on_end(
                PointerGestureKind::Pinch,
                &data.pointer_id,
                serial,
                time,
                cancelled != 0,
                suppressed,
            ),
            _ => return,
        };
        state.send_pointer_gesture_events(events);
    }
}

impl Dispatch<ZwpPointerGestureHoldV1, PointerGestureProxyData> for WprsClientState {
    #[instrument(skip_all, level = "debug")]
    fn event(
        state: &mut Self,
        proxy: &ZwpPointerGestureHoldV1,
        event: zwp_pointer_gesture_hold_v1::Event,
        data: &PointerGestureProxyData,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if !state.matches_live_hold_gesture(&data.pointer_id, proxy) {
            return;
        }
        let suppressed = state.is_input_suppressed(BootTime::now());
        let events = match event {
            zwp_pointer_gesture_hold_v1::Event::Begin {
                serial,
                time,
                surface,
                fingers,
            } => {
                let target = state
                    .object_bimap
                    .get_by_right(&surface.id())
                    .copied()
                    .filter(|cs| !state.is_surface_detached(cs.client, cs.surface))
                    .map(|cs| (cs.client, cs.surface));
                state.input.pointer_gestures.on_begin(
                    PointerGestureKind::Hold,
                    data.pointer_id.clone(),
                    target,
                    serial,
                    time,
                    fingers,
                    suppressed,
                )
            },
            zwp_pointer_gesture_hold_v1::Event::End {
                serial,
                time,
                cancelled,
            } => state.input.pointer_gestures.on_end(
                PointerGestureKind::Hold,
                &data.pointer_id,
                serial,
                time,
                cancelled != 0,
                suppressed,
            ),
            _ => return,
        };
        state.send_pointer_gesture_events(events);
    }
}

#[cfg(test)]
#[path = "pointer_gestures_tests.rs"]
mod tests;

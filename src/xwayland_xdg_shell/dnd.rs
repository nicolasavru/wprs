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

//! Bidirectional XWayland XDND (`X11 <-> Wayland`) drag-and-drop bridge for
//! `xwayland-xdg-shell`.

use std::borrow::Cow;
use std::fmt;
use std::os::fd::OwnedFd;
use std::sync::Arc;
use std::sync::Mutex;
use std::time::Duration;
use std::time::Instant;

use calloop::LoopHandle;
use calloop::RegistrationToken;
use calloop::channel;
use calloop::timer::TimeoutAction;
use calloop::timer::Timer;
use smithay::backend::input::ButtonState;
use smithay::backend::input::InputTime;
use smithay::desktop::WindowSurfaceType;
use smithay::input::Seat;
use smithay::input::dnd::DndAction as SmithayDndAction;
use smithay::input::dnd::DndFocus;
use smithay::input::dnd::OfferData;
use smithay::input::dnd::Source;
use smithay::input::dnd::SourceMetadata;
use smithay::input::pointer::AxisFrame;
use smithay::input::pointer::ButtonEvent;
use smithay::input::pointer::ClickGrab;
use smithay::input::pointer::GestureHoldBeginEvent;
use smithay::input::pointer::GestureHoldEndEvent;
use smithay::input::pointer::GesturePinchBeginEvent;
use smithay::input::pointer::GesturePinchEndEvent;
use smithay::input::pointer::GesturePinchUpdateEvent;
use smithay::input::pointer::GestureSwipeBeginEvent;
use smithay::input::pointer::GestureSwipeEndEvent;
use smithay::input::pointer::GestureSwipeUpdateEvent;
use smithay::input::pointer::MotionEvent;
use smithay::input::pointer::PointerTarget;
use smithay::input::pointer::RelativeMotionEvent;
use smithay::input::touch::DownEvent as TouchDownEvent;
use smithay::input::touch::FrameMarker;
use smithay::input::touch::MotionEvent as TouchMotionEvent;
use smithay::input::touch::OrientationEvent as TouchOrientationEvent;
use smithay::input::touch::ShapeEvent as TouchShapeEvent;
use smithay::input::touch::TouchTarget;
use smithay::input::touch::UpEvent as TouchUpEvent;
use smithay::reexports::wayland_server::DisplayHandle;
use smithay::reexports::wayland_server::backend::ObjectId as CompositorObjectId;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface as CompositorWlSurface;
use smithay::utils::IsAlive;
use smithay::utils::Logical;
use smithay::utils::Point as SmithayPoint;
use smithay::utils::SERIAL_COUNTER;
use smithay::utils::Serial;
use smithay::wayland::seat::WaylandFocus;
use smithay::xwayland::X11Surface;
use smithay::xwayland::xwm::WmWindowType;
use smithay::xwayland::xwm::XwmOfferData;
use smithay_client_toolkit::data_device_manager::WritePipe;
use smithay_client_toolkit::data_device_manager::data_offer;
use smithay_client_toolkit::data_device_manager::data_offer::DragOffer;
use smithay_client_toolkit::data_device_manager::data_source::DragSource;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::protocol::wl_data_device::WlDataDevice;
use smithay_client_toolkit::reexports::client::protocol::wl_data_device_manager::DndAction as SctkDndAction;
use smithay_client_toolkit::reexports::client::protocol::wl_data_source::WlDataSource;
use smithay_client_toolkit::reexports::client::protocol::wl_seat::WlSeat;
use smithay_client_toolkit::reexports::client::protocol::wl_surface::WlSurface as ClientWlSurface;
use smithay_client_toolkit::seat::pointer::BTN_LEFT;
use smithay_client_toolkit::shell::WaylandSurface;

use crate::pipe_pump;
use crate::prelude::*;
use crate::xwayland_xdg_shell::WprsState;
use crate::xwayland_xdg_shell::client::pointer_global_location;
use crate::xwayland_xdg_shell::sanitize_wayland_mime;
use crate::xwayland_xdg_shell::sanitize_wayland_mimes;

const OUTGOING_POLL_INTERVAL: Duration = Duration::from_millis(10);
const OUTGOING_ACTIONS_FALLBACK_DELAY: Duration = Duration::from_millis(50);
const OUTGOING_MAX_POLL_ATTEMPTS: u32 = 25;

pub(crate) fn smithay_action_to_sctk(action: SmithayDndAction) -> SctkDndAction {
    match action {
        SmithayDndAction::None => SctkDndAction::empty(),
        SmithayDndAction::Copy => SctkDndAction::Copy,
        SmithayDndAction::Move => SctkDndAction::Move,
        SmithayDndAction::Ask => SctkDndAction::Ask,
    }
}

pub(crate) fn smithay_actions_to_sctk(actions: &[SmithayDndAction]) -> SctkDndAction {
    let mut mask = SctkDndAction::empty();
    for &action in actions {
        mask |= smithay_action_to_sctk(action);
    }
    mask
}

pub(crate) fn sctk_single_action_to_smithay(action: SctkDndAction) -> SmithayDndAction {
    if action.contains(SctkDndAction::Move) {
        SmithayDndAction::Move
    } else if action.contains(SctkDndAction::Copy) {
        SmithayDndAction::Copy
    } else if action.contains(SctkDndAction::Ask) {
        SmithayDndAction::Ask
    } else {
        SmithayDndAction::None
    }
}

fn set_metadata_actions(metadata: &mut SourceMetadata, actions: SctkDndAction) {
    metadata.dnd_actions.clear();
    if actions.contains(SctkDndAction::Copy) {
        metadata.dnd_actions.push(SmithayDndAction::Copy);
    }
    if actions.contains(SctkDndAction::Move) {
        metadata.dnd_actions.push(SmithayDndAction::Move);
    }
    if actions.contains(SctkDndAction::Ask) {
        metadata.dnd_actions.push(SmithayDndAction::Ask);
    }
}

pub(crate) fn sctk_actions_to_source_metadata(
    mime_types: Vec<String>,
    actions: SctkDndAction,
    offer_version: u32,
) -> SourceMetadata {
    let mut metadata = SourceMetadata {
        mime_types,
        ..SourceMetadata::default()
    };
    if offer_version < 3 {
        metadata.dnd_actions.push(SmithayDndAction::Copy);
        return metadata;
    }
    set_metadata_actions(&mut metadata, actions);
    metadata
}

/// Computes the `(accept_mime, dnd_actions, preferred_action)` response to send
/// back on an outer Wayland `wl_data_offer` given inner X11 DnD state.
///
/// Prefers explicit acceptance from `Source::accepted` when available and falls
/// back to `XwmOfferData::validated()` for Smithay's `XWmDnd::handle_status`.
pub(crate) fn resolve_incoming_offer_response(
    explicit_accepted: Option<Option<&str>>,
    validated: bool,
    chosen_action: SmithayDndAction,
    first_mime: Option<&str>,
) -> (Option<String>, SctkDndAction, SctkDndAction) {
    let accepted_mime = match explicit_accepted {
        Some(mime) => mime.map(str::to_owned),
        None => validated.then(|| first_mime.map(str::to_owned)).flatten(),
    };
    let sctk_action = smithay_action_to_sctk(chosen_action);
    if accepted_mime.is_some() && !sctk_action.is_empty() {
        (accepted_mime, sctk_action, sctk_action)
    } else {
        (None, SctkDndAction::empty(), SctkDndAction::empty())
    }
}

/// Computes the effective DnD action to report to the inner X11 drag source
/// from the outer Wayland `wl_data_source.target` and `wl_data_source.action`
/// events.
pub(crate) fn effective_outgoing_action(
    accepted_mime: Option<&str>,
    outer_action: SmithayDndAction,
    ddm_version: u32,
) -> SmithayDndAction {
    if accepted_mime.is_none() {
        return SmithayDndAction::None;
    }
    if ddm_version < 3 {
        SmithayDndAction::Copy
    } else {
        outer_action
    }
}

/// Resolves outer `wl_data_source.set_actions` mask for an X11 drag source,
/// returning `None` while waiting for the first `XdndPosition` to populate
/// actions (unless `allow_copy_fallback` is set for legacy XDND v1 sources).
pub(crate) fn resolve_outgoing_start_actions(
    actions: &[SmithayDndAction],
    allow_copy_fallback: bool,
) -> Option<SctkDndAction> {
    let mask = smithay_actions_to_sctk(actions);
    if !mask.is_empty() {
        Some(mask)
    } else if allow_copy_fallback {
        Some(SctkDndAction::Copy)
    } else {
        None
    }
}

/// Returns whether calling `wl_data_offer.finish()` is protocol-valid without
/// triggering `wl_data_offer::Error::InvalidFinish`.
pub(crate) fn can_finish_outer_offer(offer_version: u32, selected_action: SctkDndAction) -> bool {
    offer_version >= 3
        && (selected_action == SctkDndAction::Copy || selected_action == SctkDndAction::Move)
}

/// Clamps a surface-local pointer or DnD coordinate into `[0, size - 1]` so
/// fractional-scale boundary rounding never spuriously fails `surface_under`.
pub(crate) fn clamp_probe_point(
    position: (f64, f64),
    size: (i32, i32),
) -> SmithayPoint<f64, Logical> {
    let max_x = f64::from((size.0 - 1).max(0));
    let max_y = f64::from((size.1 - 1).max(0));
    (position.0.clamp(0.0, max_x), position.1.clamp(0.0, max_y)).into()
}

/// Returns whether `PointerEventKind::Leave` should preserve pressed buttons
/// and inner pointer focus because an active outer Wayland drag grab caused
/// the host compositor to send `wl_pointer.leave`.
pub(crate) fn should_suppress_leave_button_release(outgoing_drag_started: bool) -> bool {
    outgoing_drag_started
}

/// Returns whether `x11_surface` should accept pointer or DnD input at
/// surface-local `position`, filtering out `_NET_WM_WINDOW_TYPE_DND` drag
/// icons and override-redirect windows suppressed by `X11Surface::surface_under`
/// during an active XDND operation.
pub(crate) fn x11_surface_accepts_input(x11_surface: &X11Surface, position: (f64, f64)) -> bool {
    if x11_surface.window_type() == Some(WmWindowType::Dnd) {
        return false;
    }
    if x11_surface.is_override_redirect() {
        let size = crate::xwayland_xdg_shell::x11_root_geometry(x11_surface).size;
        let probe = clamp_probe_point(position, (size.w, size.h));
        return x11_surface
            .surface_under(probe, (0, 0), WindowSurfaceType::TOPLEVEL)
            .is_some();
    }
    true
}

/// Same as [`x11_surface_accepts_input`], except non-DnD override-redirect
/// surfaces presenting a proxied DMA-BUF return `true` because Smithay's
/// `X11Surface::surface_under` yields `None` for custom `wl_buffer` user data
/// whose `RendererSurfaceState` has no `surface_view`.
pub(crate) fn surface_accepts_input(
    x11_surface: &X11Surface,
    position: (f64, f64),
    has_dmabuf: bool,
) -> bool {
    if x11_surface.window_type() == Some(WmWindowType::Dnd) {
        return false;
    }
    if x11_surface.is_override_redirect() && has_dmabuf {
        return true;
    }
    x11_surface_accepts_input(x11_surface, position)
}

/// Deferred events emitted by [`OuterWaylandDndSource`] so Smithay `Source`
/// callbacks run without re-entering `XwmOfferState`'s lock or needing
/// `&mut WprsState`.
#[derive(Debug)]
pub(crate) enum OuterSourceEvent {
    Accepted {
        offer_id: u64,
        mime_type: Option<String>,
    },
    ChooseAction {
        offer_id: u64,
        action: SmithayDndAction,
    },
    Send {
        offer_id: u64,
        mime_type: String,
        fd: OwnedFd,
    },
    DropPerformed {
        offer_id: u64,
    },
    Finished {
        offer_id: u64,
    },
    Cancelled {
        offer_id: u64,
    },
    CancelInnerGrab,
}

#[derive(Debug)]
struct OuterWaylandDndSourceInner {
    alive: bool,
    metadata: SourceMetadata,
}

/// Smithay [`Source`] backed by an outer Wayland [`DragOffer`].
#[derive(Debug)]
pub(crate) struct OuterWaylandDndSource {
    offer_id: u64,
    inner: Mutex<OuterWaylandDndSourceInner>,
    events_tx: channel::Sender<OuterSourceEvent>,
}

impl OuterWaylandDndSource {
    pub(crate) fn new(
        offer_id: u64,
        metadata: SourceMetadata,
        events_tx: channel::Sender<OuterSourceEvent>,
    ) -> Self {
        Self {
            offer_id,
            inner: Mutex::new(OuterWaylandDndSourceInner {
                alive: true,
                metadata,
            }),
            events_tx,
        }
    }

    pub(crate) fn first_mime_type(&self) -> Option<String> {
        self.inner
            .lock()
            .unwrap()
            .metadata
            .mime_types
            .first()
            .cloned()
    }

    pub(crate) fn update_source_actions(&self, actions: SctkDndAction) {
        let mut inner = self.inner.lock().unwrap();
        set_metadata_actions(&mut inner.metadata, actions);
    }

    pub(crate) fn mark_dead(&self) {
        self.inner.lock().unwrap().alive = false;
    }
}

impl IsAlive for OuterWaylandDndSource {
    fn alive(&self) -> bool {
        self.inner.lock().unwrap().alive
    }
}

impl Source for OuterWaylandDndSource {
    fn metadata(&self) -> Option<SourceMetadata> {
        Some(self.inner.lock().unwrap().metadata.clone())
    }

    fn accepted(&self, mime_type: Option<String>) {
        let _ = self.events_tx.send(OuterSourceEvent::Accepted {
            offer_id: self.offer_id,
            mime_type,
        });
    }

    fn choose_action(&self, action: SmithayDndAction) {
        let _ = self.events_tx.send(OuterSourceEvent::ChooseAction {
            offer_id: self.offer_id,
            action,
        });
    }

    fn send(&self, mime_type: &str, fd: OwnedFd) {
        let _ = self.events_tx.send(OuterSourceEvent::Send {
            offer_id: self.offer_id,
            mime_type: mime_type.to_owned(),
            fd,
        });
    }

    fn drop_performed(&self) {
        let _ = self.events_tx.send(OuterSourceEvent::DropPerformed {
            offer_id: self.offer_id,
        });
    }

    fn cancel(&self) {
        self.mark_dead();
        let _ = self.events_tx.send(OuterSourceEvent::Cancelled {
            offer_id: self.offer_id,
        });
    }

    fn finished(&self) {
        self.mark_dead();
        let _ = self.events_tx.send(OuterSourceEvent::Finished {
            offer_id: self.offer_id,
        });
    }
}

#[derive(Debug)]
struct OuterBridgeOfferState {
    active: bool,
    dropped: bool,
    validated: bool,
}

/// [`OfferData`] returned when Smithay's XWM [`DnDGrab`](smithay::input::dnd::DnDGrab)
/// focuses [`XWaylandPointerFocus::OuterBridge`].
#[derive(Debug, Clone)]
pub struct OuterBridgeOfferData {
    state: Arc<Mutex<OuterBridgeOfferState>>,
}

impl OuterBridgeOfferData {
    fn new() -> Self {
        Self {
            state: Arc::new(Mutex::new(OuterBridgeOfferState {
                active: true,
                dropped: false,
                validated: false,
            })),
        }
    }

    fn set_validated(&self, validated: bool) {
        self.state.lock().unwrap().validated = validated;
    }
}

impl OfferData for OuterBridgeOfferData {
    fn disable(&self) {
        self.state.lock().unwrap().active = false;
    }

    fn drop(&self) {
        self.state.lock().unwrap().dropped = true;
    }

    fn validated(&self) -> bool {
        let state = self.state.lock().unwrap();
        state.active && state.validated
    }
}

/// [`OfferData`] for [`XWaylandPointerFocus`].
#[derive(Debug)]
pub enum XWaylandDndOfferData<S: Source> {
    X11(XwmOfferData<S>),
    OuterBridge(OuterBridgeOfferData),
}

impl<S: Source> XWaylandDndOfferData<S> {
    fn as_x11_mut(&mut self) -> Option<&mut XwmOfferData<S>> {
        match self {
            Self::X11(offer) => Some(offer),
            Self::OuterBridge(_) => None,
        }
    }

    fn as_outer_bridge_mut(&mut self) -> Option<&mut OuterBridgeOfferData> {
        match self {
            Self::X11(_) => None,
            Self::OuterBridge(offer) => Some(offer),
        }
    }
}

impl<S: Source> OfferData for XWaylandDndOfferData<S> {
    fn disable(&self) {
        match self {
            Self::X11(offer) => offer.disable(),
            Self::OuterBridge(offer) => offer.disable(),
        }
    }

    fn drop(&self) {
        match self {
            Self::X11(offer) => offer.drop(),
            Self::OuterBridge(offer) => offer.drop(),
        }
    }

    fn validated(&self) -> bool {
        match self {
            Self::X11(offer) => offer.validated(),
            Self::OuterBridge(offer) => offer.validated(),
        }
    }
}

/// Pointer/touch/DnD focus target for `xwayland-xdg-shell`'s internal Smithay
/// seat.
///
/// `OuterBridge` is a synthetic `DndFocus` target used to capture Smithay's
/// internal XWM `XwmDndSource` and bridge X11-initiated drags out onto the
/// host Wayland compositor.
// TODO: Replace the `OuterBridge` `DndFocus` capture and pointer-motion nudge
// once upstream Smithay exposes an XWM drag-started hook and sends `XdndStatus`
// directly from `XwmDndSource::choose_action` / `accepted`.
#[derive(Debug, Clone, PartialEq)]
pub enum XWaylandPointerFocus {
    X11(X11Surface),
    OuterBridge,
}

impl IsAlive for XWaylandPointerFocus {
    fn alive(&self) -> bool {
        match self {
            Self::X11(surface) => surface.alive(),
            Self::OuterBridge => true,
        }
    }
}

impl WaylandFocus for XWaylandPointerFocus {
    fn wl_surface(&self) -> Option<Cow<'_, CompositorWlSurface>> {
        match self {
            Self::X11(surface) => WaylandFocus::wl_surface(surface),
            Self::OuterBridge => None,
        }
    }
}

impl PointerTarget<WprsState> for XWaylandPointerFocus {
    fn enter(&self, seat: &Seat<WprsState>, data: &mut WprsState, event: &MotionEvent) {
        if let Self::X11(surface) = self {
            PointerTarget::enter(surface, seat, data, event);
        }
    }

    fn motion(&self, seat: &Seat<WprsState>, data: &mut WprsState, event: &MotionEvent) {
        if let Self::X11(surface) = self {
            PointerTarget::motion(surface, seat, data, event);
        }
    }

    fn relative_motion(
        &self,
        seat: &Seat<WprsState>,
        data: &mut WprsState,
        event: &RelativeMotionEvent,
    ) {
        if let Self::X11(surface) = self {
            PointerTarget::relative_motion(surface, seat, data, event);
        }
    }

    fn button(&self, seat: &Seat<WprsState>, data: &mut WprsState, event: &ButtonEvent) {
        if let Self::X11(surface) = self {
            PointerTarget::button(surface, seat, data, event);
        }
    }

    fn axis(&self, seat: &Seat<WprsState>, data: &mut WprsState, frame: AxisFrame) {
        if let Self::X11(surface) = self {
            PointerTarget::axis(surface, seat, data, frame);
        }
    }

    fn frame(&self, seat: &Seat<WprsState>, data: &mut WprsState) {
        if let Self::X11(surface) = self {
            PointerTarget::frame(surface, seat, data);
        }
    }

    fn gesture_swipe_begin(
        &self,
        seat: &Seat<WprsState>,
        data: &mut WprsState,
        event: &GestureSwipeBeginEvent,
    ) {
        if let Self::X11(surface) = self {
            PointerTarget::gesture_swipe_begin(surface, seat, data, event);
        }
    }

    fn gesture_swipe_update(
        &self,
        seat: &Seat<WprsState>,
        data: &mut WprsState,
        event: &GestureSwipeUpdateEvent,
    ) {
        if let Self::X11(surface) = self {
            PointerTarget::gesture_swipe_update(surface, seat, data, event);
        }
    }

    fn gesture_swipe_end(
        &self,
        seat: &Seat<WprsState>,
        data: &mut WprsState,
        event: &GestureSwipeEndEvent,
    ) {
        if let Self::X11(surface) = self {
            PointerTarget::gesture_swipe_end(surface, seat, data, event);
        }
    }

    fn gesture_pinch_begin(
        &self,
        seat: &Seat<WprsState>,
        data: &mut WprsState,
        event: &GesturePinchBeginEvent,
    ) {
        if let Self::X11(surface) = self {
            PointerTarget::gesture_pinch_begin(surface, seat, data, event);
        }
    }

    fn gesture_pinch_update(
        &self,
        seat: &Seat<WprsState>,
        data: &mut WprsState,
        event: &GesturePinchUpdateEvent,
    ) {
        if let Self::X11(surface) = self {
            PointerTarget::gesture_pinch_update(surface, seat, data, event);
        }
    }

    fn gesture_pinch_end(
        &self,
        seat: &Seat<WprsState>,
        data: &mut WprsState,
        event: &GesturePinchEndEvent,
    ) {
        if let Self::X11(surface) = self {
            PointerTarget::gesture_pinch_end(surface, seat, data, event);
        }
    }

    fn gesture_hold_begin(
        &self,
        seat: &Seat<WprsState>,
        data: &mut WprsState,
        event: &GestureHoldBeginEvent,
    ) {
        if let Self::X11(surface) = self {
            PointerTarget::gesture_hold_begin(surface, seat, data, event);
        }
    }

    fn gesture_hold_end(
        &self,
        seat: &Seat<WprsState>,
        data: &mut WprsState,
        event: &GestureHoldEndEvent,
    ) {
        if let Self::X11(surface) = self {
            PointerTarget::gesture_hold_end(surface, seat, data, event);
        }
    }

    fn leave(&self, seat: &Seat<WprsState>, data: &mut WprsState, serial: Serial, time: InputTime) {
        if let Self::X11(surface) = self {
            PointerTarget::leave(surface, seat, data, serial, time);
        }
    }
}

impl TouchTarget<WprsState> for XWaylandPointerFocus {
    fn down(&self, seat: &Seat<WprsState>, data: &mut WprsState, event: &TouchDownEvent) {
        if let Self::X11(surface) = self {
            TouchTarget::down(surface, seat, data, event);
        }
    }

    fn up(&self, seat: &Seat<WprsState>, data: &mut WprsState, event: &TouchUpEvent) {
        if let Self::X11(surface) = self {
            TouchTarget::up(surface, seat, data, event);
        }
    }

    fn motion(&self, seat: &Seat<WprsState>, data: &mut WprsState, event: &TouchMotionEvent) {
        if let Self::X11(surface) = self {
            TouchTarget::motion(surface, seat, data, event);
        }
    }

    fn frame(&self, seat: &Seat<WprsState>, data: &mut WprsState, marker: FrameMarker) {
        if let Self::X11(surface) = self {
            TouchTarget::frame(surface, seat, data, marker);
        }
    }

    fn cancel(&self, seat: &Seat<WprsState>, data: &mut WprsState, marker: FrameMarker) {
        if let Self::X11(surface) = self {
            TouchTarget::cancel(surface, seat, data, marker);
        }
    }

    fn shape(&self, seat: &Seat<WprsState>, data: &mut WprsState, event: &TouchShapeEvent) {
        if let Self::X11(surface) = self {
            TouchTarget::shape(surface, seat, data, event);
        }
    }

    fn orientation(
        &self,
        seat: &Seat<WprsState>,
        data: &mut WprsState,
        event: &TouchOrientationEvent,
    ) {
        if let Self::X11(surface) = self {
            TouchTarget::orientation(surface, seat, data, event);
        }
    }

    fn last_frame(&self, seat: &Seat<WprsState>, data: &mut WprsState) -> Option<FrameMarker> {
        match self {
            Self::X11(surface) => TouchTarget::last_frame(surface, seat, data),
            Self::OuterBridge => None,
        }
    }
}

impl DndFocus<WprsState> for XWaylandPointerFocus {
    type OfferData<S>
        = XWaylandDndOfferData<S>
    where
        S: Source;

    fn enter<S: Source>(
        &self,
        data: &mut WprsState,
        dh: &DisplayHandle,
        source: Arc<S>,
        seat: &Seat<WprsState>,
        location: SmithayPoint<f64, Logical>,
        serial: &Serial,
    ) -> Option<Self::OfferData<S>> {
        match self {
            Self::X11(surface) => {
                DndFocus::enter(surface, data, dh, source, seat, location, serial)
                    .map(XWaylandDndOfferData::X11)
            },
            Self::OuterBridge => data
                .on_outer_bridge_enter(source)
                .map(XWaylandDndOfferData::OuterBridge),
        }
    }

    fn motion<S: Source>(
        &self,
        data: &mut WprsState,
        offer: Option<&mut Self::OfferData<S>>,
        seat: &Seat<WprsState>,
        location: SmithayPoint<f64, Logical>,
        time: InputTime,
    ) {
        match self {
            Self::X11(surface) => DndFocus::motion(
                surface,
                data,
                offer.and_then(XWaylandDndOfferData::as_x11_mut),
                seat,
                location,
                time,
            ),
            Self::OuterBridge => {
                let _ = offer.and_then(XWaylandDndOfferData::as_outer_bridge_mut);
                data.on_outer_bridge_motion();
            },
        }
    }

    fn leave<S: Source>(
        &self,
        data: &mut WprsState,
        offer: Option<&mut Self::OfferData<S>>,
        seat: &Seat<WprsState>,
    ) {
        match self {
            Self::X11(surface) => DndFocus::leave(
                surface,
                data,
                offer.and_then(XWaylandDndOfferData::as_x11_mut),
                seat,
            ),
            Self::OuterBridge => {
                let _ = offer.and_then(XWaylandDndOfferData::as_outer_bridge_mut);
            },
        }
    }

    fn drop<S: Source>(
        &self,
        data: &mut WprsState,
        offer: Option<&mut Self::OfferData<S>>,
        seat: &Seat<WprsState>,
    ) {
        match self {
            Self::X11(surface) => DndFocus::drop(
                surface,
                data,
                offer.and_then(XWaylandDndOfferData::as_x11_mut),
                seat,
            ),
            Self::OuterBridge => {
                let _ = offer.and_then(XWaylandDndOfferData::as_outer_bridge_mut);
            },
        }
    }
}

struct IncomingX11Dnd {
    offer_id: u64,
    compositor_surface_id: CompositorObjectId,
    x11_surface: X11Surface,
    seat: WlSeat,
    drag_offer: DragOffer,
    source: Arc<OuterWaylandDndSource>,
    offer_data: XwmOfferData<OuterWaylandDndSource>,
    explicit_accepted: Option<Option<String>>,
    last_chosen_action: SmithayDndAction,
    last_sent_mime: Option<Option<String>>,
    last_sent_action: SctkDndAction,
}

impl fmt::Debug for IncomingX11Dnd {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("IncomingX11Dnd")
            .field("offer_id", &self.offer_id)
            .field("compositor_surface_id", &self.compositor_surface_id)
            .field("last_chosen_action", &self.last_chosen_action)
            .field("last_sent_action", &self.last_sent_action)
            .finish_non_exhaustive()
    }
}

struct PendingOutgoingX11Drag {
    xwm_source: Arc<dyn Source>,
    offer_data: OuterBridgeOfferData,
    started_at: Instant,
}

impl fmt::Debug for PendingOutgoingX11Drag {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PendingOutgoingX11Drag")
            .field("started_at", &self.started_at)
            .finish_non_exhaustive()
    }
}

struct LocalX11DndTarget {
    compositor_surface_id: CompositorObjectId,
    x11_surface: X11Surface,
    drag_offer: DragOffer,
}

impl fmt::Debug for LocalX11DndTarget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LocalX11DndTarget")
            .field("compositor_surface_id", &self.compositor_surface_id)
            .finish_non_exhaustive()
    }
}

struct OutgoingX11Drag {
    drag_source: DragSource,
    xwm_source: Arc<dyn Source>,
    seat: WlSeat,
    origin_surface_id: CompositorObjectId,
    offer_data: OuterBridgeOfferData,
    accepted_mime: Option<String>,
    outer_selected_action: SmithayDndAction,
    effective_action: SmithayDndAction,
    local_target: Option<LocalX11DndTarget>,
    dropped_on_outer: bool,
    dropped_locally: bool,
}

impl fmt::Debug for OutgoingX11Drag {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OutgoingX11Drag")
            .field("origin_surface_id", &self.origin_surface_id)
            .field("accepted_mime", &self.accepted_mime)
            .field("outer_selected_action", &self.outer_selected_action)
            .field("effective_action", &self.effective_action)
            .field("local_target", &self.local_target)
            .field("dropped_on_outer", &self.dropped_on_outer)
            .field("dropped_locally", &self.dropped_locally)
            .finish_non_exhaustive()
    }
}

/// Active XWayland <-> outer Wayland drag-and-drop bridge state.
#[derive(Debug)]
pub(crate) struct XWaylandDndState {
    next_offer_id: u64,
    events_tx: channel::Sender<OuterSourceEvent>,
    active_incoming: Option<IncomingX11Dnd>,
    dropped_incoming: Option<IncomingX11Dnd>,
    pending_outgoing: Option<PendingOutgoingX11Drag>,
    outgoing: Option<OutgoingX11Drag>,
    retry_timer_token: Option<RegistrationToken>,
    wiggle_sign: i32,
    pub(crate) last_global_pointer_loc: SmithayPoint<f64, Logical>,
}

impl XWaylandDndState {
    pub(crate) fn new(
        event_loop_handle: &LoopHandle<'static, WprsState>,
        registration_tokens: &mut Vec<RegistrationToken>,
    ) -> Result<Self> {
        let (events_tx, events_rx) = channel::channel();
        let token = event_loop_handle
            .insert_source(events_rx, |event, _, state| {
                if let channel::Event::Msg(msg) = event {
                    state.on_outer_source_event(msg);
                }
            })
            .map_err(|err| anyhow!("failed to register xwayland dnd channel: {err}"))
            .location(loc!())?;
        registration_tokens.push(token);

        Ok(Self {
            next_offer_id: 1,
            events_tx,
            active_incoming: None,
            dropped_incoming: None,
            pending_outgoing: None,
            outgoing: None,
            retry_timer_token: None,
            wiggle_sign: 1,
            last_global_pointer_loc: (0.0, 0.0).into(),
        })
    }

    fn allocate_offer_id(&mut self) -> u64 {
        let id = self.next_offer_id;
        self.next_offer_id = self
            .next_offer_id
            .checked_add(1)
            .expect("dnd offer ID counter overflowed u64");
        id
    }
}

fn finish_and_destroy_outer_offer(offer: &DragOffer) {
    if !offer.inner().is_alive() {
        return;
    }
    if can_finish_outer_offer(offer.inner().version(), offer.selected_action) {
        offer.finish();
    }
    offer.destroy();
}

fn cancel_and_destroy_outer_offer(offer: &DragOffer) {
    if offer.inner().is_alive() {
        offer.destroy();
    }
}

impl WprsState {
    fn now_input_time(&self) -> InputTime {
        InputTime::from_millis(self.compositor_state.start_time.elapsed().as_millis() as u32)
    }

    pub(crate) fn is_inner_x11_dnd_grab_active(&self) -> bool {
        let Some(pointer) = self.compositor_state.seat.get_pointer() else {
            return false;
        };
        pointer
            .with_grab(|_, grab| grab.downcast_ref::<ClickGrab<Self>>().is_none())
            .unwrap_or(false)
    }

    pub(crate) fn has_active_outer_drag(&self) -> bool {
        self.client_state()
            .is_some_and(|client_state| client_state.dnd.outgoing.is_some())
    }

    fn disarm_outgoing_retry_timer(&mut self) {
        if let Some(token) = self
            .client_state_mut()
            .and_then(|client_state| client_state.dnd.retry_timer_token.take())
        {
            self.event_loop_handle.remove(token);
        }
    }

    fn arm_outgoing_retry_timer(&mut self) {
        let Some(client_state) = self.client_state() else {
            return;
        };
        if client_state.dnd.retry_timer_token.is_some() {
            return;
        }
        let mut remaining_attempts = OUTGOING_MAX_POLL_ATTEMPTS;
        match self.event_loop_handle.insert_source(
            Timer::from_duration(OUTGOING_POLL_INTERVAL),
            move |_, _, state| {
                if state.outer.is_none()
                    || state.has_active_outer_drag()
                    || !state.is_inner_x11_dnd_grab_active()
                {
                    if let Some(client_state) = state.client_state_mut() {
                        client_state.dnd.retry_timer_token = None;
                    }
                    return TimeoutAction::Drop;
                }
                if state.try_flush_pending_outgoing_drag(false) {
                    if let Some(client_state) = state.client_state_mut() {
                        client_state.dnd.retry_timer_token = None;
                    }
                    return TimeoutAction::Drop;
                }
                remaining_attempts = remaining_attempts.saturating_sub(1);
                if remaining_attempts == 0 {
                    let _ = state.try_flush_pending_outgoing_drag(true);
                    if let Some(client_state) = state.client_state_mut() {
                        client_state.dnd.retry_timer_token = None;
                    }
                    return TimeoutAction::Drop;
                }
                state.nudge_xwayland_dnd_motion();
                TimeoutAction::ToDuration(OUTGOING_POLL_INTERVAL)
            },
        ) {
            Ok(token) => {
                if let Some(client_state) = self.client_state_mut() {
                    client_state.dnd.retry_timer_token = Some(token);
                }
            },
            Err(err) => {
                warn!("Failed to arm XWayland DnD startup retry timer: {err}");
            },
        }
    }

    /// Nudges Xwayland pointer motion over the active `OuterBridge` target by
    /// 1 logical pixel so the X11 drag source sends `XdndPosition` to Smithay's
    /// proxy window and receives the updated `XdndStatus`.
    fn nudge_xwayland_dnd_motion(&mut self) {
        let Some(pointer) = self.compositor_state.seat.get_pointer() else {
            return;
        };
        if !self.is_inner_x11_dnd_grab_active() {
            return;
        }
        let Some((sign, base)) = self.client_state_mut().map(|client_state| {
            let sign = client_state.dnd.wiggle_sign;
            client_state.dnd.wiggle_sign = -sign;
            (sign, client_state.dnd.last_global_pointer_loc)
        }) else {
            return;
        };
        let nudged: SmithayPoint<f64, Logical> = (base.x + f64::from(sign), base.y).into();
        let time = self.now_input_time();
        pointer.motion(
            self,
            Some((XWaylandPointerFocus::OuterBridge, (0.0, 0.0).into())),
            &MotionEvent {
                location: nudged,
                serial: SERIAL_COUNTER.next_serial(),
                time,
            },
        );
        pointer.frame(self);
    }

    pub(crate) fn release_inner_dnd_grab_and_buttons(&mut self) {
        let Some(pointer) = self.compositor_state.seat.get_pointer() else {
            return;
        };
        let time = self.now_input_time();
        let serial = SERIAL_COUNTER.next_serial();
        if self.compositor_state.pressed_buttons.remove(&BTN_LEFT) {
            pointer.button(
                self,
                &ButtonEvent {
                    time,
                    button: BTN_LEFT,
                    serial,
                    state: ButtonState::Released,
                },
            );
            pointer.frame(self);
        }
        if self.is_inner_x11_dnd_grab_active() {
            pointer.unset_grab(self, SERIAL_COUNTER.next_serial(), time);
        }
    }

    /// Intercepts pointer motion while Smithay's XWM `DnDGrab` is active before
    /// the outer Wayland drag has started, driving `OuterBridge` so X11 MIME
    /// types and actions materialize without prematurely unmapping Smithay's
    /// XDND proxy window.
    #[instrument(skip(self), level = "debug")]
    pub(crate) fn on_inner_dnd_probe_motion(
        &mut self,
        global_loc: SmithayPoint<f64, Logical>,
        serial: Serial,
        time: InputTime,
    ) -> bool {
        if !self.is_inner_x11_dnd_grab_active() || self.has_active_outer_drag() {
            return false;
        }
        let Some(pointer) = self.compositor_state.seat.get_pointer() else {
            return false;
        };
        pointer.motion(
            self,
            Some((XWaylandPointerFocus::OuterBridge, (0.0, 0.0).into())),
            &MotionEvent {
                location: global_loc,
                serial,
                time,
            },
        );
        if !self.has_active_outer_drag() {
            self.arm_outgoing_retry_timer();
        }
        true
    }

    fn start_outer_wayland_drag(
        &mut self,
        xwm_source: Arc<dyn Source>,
        offer_data: OuterBridgeOfferData,
        allow_copy_fallback: bool,
    ) -> bool {
        if self.outer.is_none() {
            xwm_source.cancel();
            return true;
        }
        let Some(metadata) = xwm_source.metadata() else {
            return false;
        };
        if metadata.mime_types.is_empty() {
            return false;
        }
        // TODO: Drop the `XdndPosition` wait once upstream Smithay fixes
        // `XWmDnd::handle_drop` / `handle_position` to pass `*drag.target`
        // (not `drag.owner`) to `convert_selection` when `last_timestamp` is
        // not yet set.
        let Some(sctk_actions) =
            resolve_outgoing_start_actions(&metadata.dnd_actions, allow_copy_fallback)
        else {
            return false;
        };

        let client_state = self.expect_client_state();
        let Some((seat, press_serial)) = client_state.last_pointer_press.clone() else {
            warn!("Cancelling X11-initiated drag without a recorded outer pointer press serial.");
            xwm_source.cancel();
            let _ = client_state
                .dnd
                .events_tx
                .send(OuterSourceEvent::CancelInnerGrab);
            return true;
        };

        let Some(origin_surface_id) = client_state
            .last_pointer_press_surface
            .clone()
            .or_else(|| client_state.last_pointer_surface.clone())
        else {
            warn!("Cancelling X11-initiated drag without an origin outer surface.");
            xwm_source.cancel();
            let _ = client_state
                .dnd
                .events_tx
                .send(OuterSourceEvent::CancelInnerGrab);
            return true;
        };

        let Some(origin_outer_surface) = self
            .surfaces
            .get(&origin_surface_id)
            .filter(|surface| surface.has_client_surface())
            .map(|surface| surface.wl_surface().clone())
        else {
            warn!("Cancelling X11-initiated drag because origin surface no longer exists.");
            xwm_source.cancel();
            let _ = client_state
                .dnd
                .events_tx
                .send(OuterSourceEvent::CancelInnerGrab);
            return true;
        };

        let Some(seat_obj) = client_state.seat_objects.iter().find(|s| s.seat == seat) else {
            warn!("Cancelling X11-initiated drag because seat is no longer present.");
            xwm_source.cancel();
            let _ = client_state
                .dnd
                .events_tx
                .send(OuterSourceEvent::CancelInnerGrab);
            return true;
        };

        let sanitized_mimes =
            sanitize_wayland_mimes(metadata.mime_types.iter().map(String::as_str));
        let drag_source = client_state
            .data_device_manager_state
            .create_drag_and_drop_source(
                &client_state.qh,
                sanitized_mimes.iter().map(String::as_str),
                sctk_actions,
            );
        drag_source.start_drag(
            &seat_obj.data_device,
            &origin_outer_surface,
            None,
            press_serial,
        );
        let _ = client_state.conn.flush();
        self.disarm_outgoing_retry_timer();

        debug!(
            ?origin_surface_id,
            mime_count = metadata.mime_types.len(),
            ?sctk_actions,
            press_serial,
            "Started outer Wayland drag for X11 XDND source."
        );
        self.expect_client_state_mut().dnd.outgoing = Some(OutgoingX11Drag {
            drag_source,
            xwm_source,
            seat,
            origin_surface_id,
            offer_data,
            accepted_mime: None,
            outer_selected_action: SmithayDndAction::None,
            effective_action: SmithayDndAction::None,
            local_target: None,
            dropped_on_outer: false,
            dropped_locally: false,
        });
        true
    }

    pub(crate) fn try_flush_pending_outgoing_drag(&mut self, force_fallback: bool) -> bool {
        if self.has_active_outer_drag() {
            return true;
        }
        let Some(pending) = self
            .client_state_mut()
            .and_then(|client_state| client_state.dnd.pending_outgoing.take())
        else {
            return false;
        };
        let allow_copy_fallback =
            force_fallback || pending.started_at.elapsed() >= OUTGOING_ACTIONS_FALLBACK_DELAY;
        if self.start_outer_wayland_drag(
            Arc::clone(&pending.xwm_source),
            pending.offer_data.clone(),
            allow_copy_fallback,
        ) {
            self.has_active_outer_drag()
        } else {
            if let Some(client_state) = self.client_state_mut() {
                client_state.dnd.pending_outgoing = Some(pending);
            }
            false
        }
    }

    #[instrument(skip(self, source), level = "debug")]
    fn on_outer_bridge_enter<S: Source>(&mut self, source: Arc<S>) -> Option<OuterBridgeOfferData> {
        let Some(client_state) = self.client_state_mut() else {
            source.cancel();
            return None;
        };
        if let Some(outgoing) = &mut client_state.dnd.outgoing {
            let offer_data = OuterBridgeOfferData::new();
            offer_data.set_validated(
                outgoing.dropped_on_outer
                    || (outgoing.accepted_mime.is_some()
                        && outgoing.effective_action != SmithayDndAction::None),
            );
            outgoing.offer_data = offer_data.clone();
            return Some(offer_data);
        }

        let offer_data = OuterBridgeOfferData::new();
        let xwm_source: Arc<dyn Source> = source;
        if self.start_outer_wayland_drag(Arc::clone(&xwm_source), offer_data.clone(), false) {
            return self.has_active_outer_drag().then_some(offer_data);
        }

        if let Some(client_state) = self.client_state_mut() {
            client_state.dnd.pending_outgoing = Some(PendingOutgoingX11Drag {
                xwm_source,
                offer_data: offer_data.clone(),
                started_at: Instant::now(),
            });
        }
        Some(offer_data)
    }

    fn on_outer_bridge_motion(&mut self) {
        if self
            .client_state()
            .is_some_and(|client_state| client_state.dnd.pending_outgoing.is_some())
        {
            let _ = self.try_flush_pending_outgoing_drag(false);
        }
    }

    #[instrument(skip(self), level = "debug")]
    pub(crate) fn on_inner_dnd_grab_dropped(&mut self) {
        self.disarm_outgoing_retry_timer();
        let Some(client_state) = self.client_state_mut() else {
            return;
        };
        client_state.dnd.pending_outgoing = None;
        if let Some(outgoing) = &client_state.dnd.outgoing
            && !outgoing.dropped_on_outer
            && !outgoing.dropped_locally
        {
            client_state.dnd.outgoing = None;
        }
    }

    #[instrument(skip(self), level = "debug")]
    pub(crate) fn on_inner_dnd_grab_cancelled(&mut self) {
        self.disarm_outgoing_retry_timer();
        let Some(client_state) = self.client_state_mut() else {
            return;
        };
        if let Some(pending) = client_state.dnd.pending_outgoing.take() {
            pending.xwm_source.cancel();
        }
        if let Some(outgoing) = &client_state.dnd.outgoing
            && !outgoing.dropped_on_outer
            && !outgoing.dropped_locally
        {
            client_state.dnd.outgoing = None;
        }
    }

    fn leave_active_incoming_dnd(&mut self) {
        let Some(mut incoming) = self
            .client_state_mut()
            .and_then(|client_state| client_state.dnd.active_incoming.take())
        else {
            return;
        };
        incoming.source.mark_dead();
        let seat = self.compositor_state.seat.clone();
        DndFocus::leave(
            &incoming.x11_surface,
            self,
            Some(&mut incoming.offer_data),
            &seat,
        );
        incoming.offer_data.disable();
    }

    fn sync_incoming_offer_response(&mut self, offer_id: u64) {
        let Some(client_state) = self.client_state_mut() else {
            return;
        };
        let Some(incoming) = &mut client_state.dnd.active_incoming else {
            return;
        };
        if incoming.offer_id != offer_id {
            return;
        }
        // TODO: Relay acceptance directly from `Source::accepted` once upstream
        // Smithay calls `Source::accepted` in `XWmDnd::handle_status` instead
        // of calling `choose_action(Copy)` when `client_accepts` is false.
        let validated = incoming.offer_data.validated();
        let first_mime = incoming.source.first_mime_type();
        let (mime, actions, preferred) = resolve_incoming_offer_response(
            incoming.explicit_accepted.as_ref().map(Option::as_deref),
            validated,
            incoming.last_chosen_action,
            first_mime.as_deref(),
        );
        let mime = mime.and_then(|m| sanitize_wayland_mime(&m));
        if incoming.last_sent_mime.as_ref() == Some(&mime) && incoming.last_sent_action == preferred
        {
            return;
        }
        incoming.last_sent_mime = Some(mime.clone());
        incoming.last_sent_action = preferred;
        incoming
            .drag_offer
            .accept_mime_type(incoming.drag_offer.serial, mime);
        incoming.drag_offer.set_actions(actions, preferred);
        let _ = client_state.conn.flush();
    }

    #[instrument(skip(self), level = "debug")]
    fn on_outer_source_event(&mut self, event: OuterSourceEvent) {
        if self.outer.is_none() {
            if matches!(event, OuterSourceEvent::CancelInnerGrab) {
                self.release_inner_dnd_grab_and_buttons();
            }
            return;
        }
        match event {
            OuterSourceEvent::Accepted {
                offer_id,
                mime_type,
            } => {
                if let Some(incoming) = &mut self.expect_client_state_mut().dnd.active_incoming
                    && incoming.offer_id == offer_id
                {
                    incoming.explicit_accepted = Some(mime_type);
                    self.sync_incoming_offer_response(offer_id);
                }
            },
            OuterSourceEvent::ChooseAction { offer_id, action } => {
                if let Some(incoming) = &mut self.expect_client_state_mut().dnd.active_incoming
                    && incoming.offer_id == offer_id
                {
                    incoming.last_chosen_action = action;
                    self.sync_incoming_offer_response(offer_id);
                }
            },
            OuterSourceEvent::Send {
                offer_id,
                mime_type,
                fd,
            } => {
                let drag_offer = {
                    let client_state = self.expect_client_state();
                    client_state
                        .dnd
                        .active_incoming
                        .as_ref()
                        .filter(|inc| inc.offer_id == offer_id)
                        .or_else(|| {
                            client_state
                                .dnd
                                .dropped_incoming
                                .as_ref()
                                .filter(|inc| inc.offer_id == offer_id)
                        })
                        .map(|inc| inc.drag_offer.clone())
                };
                let Some(drag_offer) = drag_offer else {
                    debug!(offer_id, %mime_type, "Ignoring XDND transfer for stale offer.");
                    return;
                };
                if !drag_offer.inner().is_alive() {
                    return;
                }
                match data_offer::receive(drag_offer.inner(), mime_type.clone()) {
                    Ok(read_pipe) => {
                        let _ = self.expect_client_state().conn.flush();
                        debug!(offer_id, %mime_type, "Starting non-blocking Wayland->X11 XDND pipe relay.");
                        self.pipe_pump.start_relay(OwnedFd::from(read_pipe), fd);
                    },
                    Err(err) => {
                        warn!(offer_id, %mime_type, "Failed to create Wayland->X11 XDND pipe: {err}");
                    },
                }
            },
            OuterSourceEvent::DropPerformed { offer_id } => {
                debug!(offer_id, "X11 target received XdndDrop.");
            },
            OuterSourceEvent::Finished { offer_id } => {
                let client_state = self.expect_client_state_mut();
                if client_state
                    .dnd
                    .dropped_incoming
                    .as_ref()
                    .is_some_and(|inc| inc.offer_id == offer_id)
                    && let Some(dropped) = client_state.dnd.dropped_incoming.take()
                {
                    finish_and_destroy_outer_offer(&dropped.drag_offer);
                    let _ = client_state.conn.flush();
                }
            },
            OuterSourceEvent::Cancelled { offer_id } => {
                let client_state = self.expect_client_state_mut();
                if client_state
                    .dnd
                    .dropped_incoming
                    .as_ref()
                    .is_some_and(|inc| inc.offer_id == offer_id)
                    && let Some(dropped) = client_state.dnd.dropped_incoming.take()
                {
                    cancel_and_destroy_outer_offer(&dropped.drag_offer);
                    let _ = client_state.conn.flush();
                }
            },
            OuterSourceEvent::CancelInnerGrab => {
                self.release_inner_dnd_grab_and_buttons();
            },
        }
    }

    fn on_outgoing_drag_enter_local(
        &mut self,
        drag_offer: DragOffer,
        x: f64,
        y: f64,
        wl_surface: &ClientWlSurface,
    ) {
        let Some(compositor_surface_id) =
            self.surface_bimap.get_by_right(&wl_surface.id()).cloned()
        else {
            drag_offer.accept_mime_type(drag_offer.serial, None);
            drag_offer.set_actions(SctkDndAction::empty(), SctkDndAction::empty());
            let _ = self.expect_client_state().conn.flush();
            self.leave_outgoing_local_target();
            return;
        };
        let Some(x11_surface) = self
            .surfaces
            .get(&compositor_surface_id)
            .and_then(|s| s.x11_surface.clone())
        else {
            drag_offer.accept_mime_type(drag_offer.serial, None);
            drag_offer.set_actions(SctkDndAction::empty(), SctkDndAction::empty());
            let _ = self.expect_client_state().conn.flush();
            self.leave_outgoing_local_target();
            return;
        };
        let has_dmabuf = self
            .surfaces
            .get(&compositor_surface_id)
            .is_some_and(crate::xwayland_xdg_shell::XWaylandSurface::has_dmabuf);
        if !surface_accepts_input(&x11_surface, (x, y), has_dmabuf) {
            drag_offer.accept_mime_type(drag_offer.serial, None);
            drag_offer.set_actions(SctkDndAction::empty(), SctkDndAction::empty());
            let _ = self.expect_client_state().conn.flush();
            self.leave_outgoing_local_target();
            return;
        }

        let first_mime =
            drag_offer.with_mime_types(|mimes| mimes.iter().find_map(|m| sanitize_wayland_mime(m)));
        let supported = if drag_offer.source_actions.is_empty() {
            SctkDndAction::Copy
        } else {
            drag_offer.source_actions
        };
        let preferred = if supported.contains(SctkDndAction::Copy) {
            SctkDndAction::Copy
        } else if supported.contains(SctkDndAction::Move) {
            SctkDndAction::Move
        } else {
            SctkDndAction::Ask
        };
        drag_offer.accept_mime_type(drag_offer.serial, first_mime);
        drag_offer.set_actions(supported, preferred);
        let _ = self.expect_client_state().conn.flush();

        let surface_loc = crate::xwayland_xdg_shell::x11_root_geometry(&x11_surface).loc;
        let global_loc = pointer_global_location(surface_loc, (x, y));
        {
            let client_state = self.expect_client_state_mut();
            client_state.dnd.last_global_pointer_loc = global_loc;
            if let Some(outgoing) = &mut client_state.dnd.outgoing {
                outgoing.local_target = Some(LocalX11DndTarget {
                    compositor_surface_id,
                    x11_surface: x11_surface.clone(),
                    drag_offer,
                });
            }
        }

        if let Some(pointer) = self.compositor_state.seat.get_pointer() {
            pointer.motion(
                self,
                Some((XWaylandPointerFocus::X11(x11_surface), surface_loc.to_f64())),
                &MotionEvent {
                    location: global_loc,
                    serial: SERIAL_COUNTER.next_serial(),
                    time: self.now_input_time(),
                },
            );
            pointer.frame(self);
        }
    }

    fn leave_outgoing_local_target(&mut self) {
        let Some((dropped_locally, loc)) = self.client_state_mut().and_then(|client_state| {
            let outgoing = client_state.dnd.outgoing.as_mut()?;
            let _target = outgoing.local_target.take()?;
            Some((
                outgoing.dropped_locally,
                client_state.dnd.last_global_pointer_loc,
            ))
        }) else {
            return;
        };
        if dropped_locally {
            return;
        }
        if let Some(pointer) = self.compositor_state.seat.get_pointer() {
            pointer.motion(
                self,
                Some((XWaylandPointerFocus::OuterBridge, (0.0, 0.0).into())),
                &MotionEvent {
                    location: loc,
                    serial: SERIAL_COUNTER.next_serial(),
                    time: self.now_input_time(),
                },
            );
            pointer.frame(self);
        }
        // TODO: Drop this flush workaround once upstream Smithay calls
        // `xwm.conn.flush()` after remapping `*active_drag.target` in
        // `<X11Surface as DndFocus>::leave`.
        if let Some(xwm) = &mut self.compositor_state.xwm {
            let _ = xwm.update_stacking_order_upwards(std::iter::empty::<&X11Surface>());
        }
        self.nudge_xwayland_dnd_motion();
    }

    #[instrument(skip(self, data_device, wl_surface), level = "debug")]
    pub(crate) fn on_outer_data_device_enter(
        &mut self,
        data_device: &WlDataDevice,
        x: f64,
        y: f64,
        wl_surface: &ClientWlSurface,
    ) {
        let Some((seat, drag_offer)) = self
            .expect_client_state()
            .seat_objects
            .iter()
            .find(|seat| seat.data_device.inner() == data_device)
            .and_then(|seat| {
                seat.data_device
                    .data()
                    .drag_offer()
                    .map(|offer| (seat.seat.clone(), offer))
            })
        else {
            return;
        };

        if self.has_active_outer_drag() {
            self.on_outgoing_drag_enter_local(drag_offer, x, y, wl_surface);
            return;
        }

        // SCTK destroys any previous `drag_offer` when handling `Event::Enter`.
        self.leave_active_incoming_dnd();
        self.expect_client_state_mut().dnd.dropped_incoming = None;

        let Some(compositor_surface_id) =
            self.surface_bimap.get_by_right(&wl_surface.id()).cloned()
        else {
            drag_offer.accept_mime_type(drag_offer.serial, None);
            drag_offer.set_actions(SctkDndAction::empty(), SctkDndAction::empty());
            let _ = self.expect_client_state().conn.flush();
            return;
        };

        let Some(x11_surface) = self
            .surfaces
            .get(&compositor_surface_id)
            .and_then(|s| s.x11_surface.clone())
        else {
            drag_offer.accept_mime_type(drag_offer.serial, None);
            drag_offer.set_actions(SctkDndAction::empty(), SctkDndAction::empty());
            let _ = self.expect_client_state().conn.flush();
            return;
        };

        let has_dmabuf = self
            .surfaces
            .get(&compositor_surface_id)
            .is_some_and(crate::xwayland_xdg_shell::XWaylandSurface::has_dmabuf);
        if !surface_accepts_input(&x11_surface, (x, y), has_dmabuf) {
            drag_offer.accept_mime_type(drag_offer.serial, None);
            drag_offer.set_actions(SctkDndAction::empty(), SctkDndAction::empty());
            let _ = self.expect_client_state().conn.flush();
            return;
        }

        let mime_types = drag_offer
            .with_mime_types(|mimes| sanitize_wayland_mimes(mimes.iter().map(String::as_str)));
        let metadata = sctk_actions_to_source_metadata(
            mime_types,
            drag_offer.source_actions,
            drag_offer.inner().version(),
        );
        let (offer_id, events_tx) = {
            let client_state = self.expect_client_state_mut();
            (
                client_state.dnd.allocate_offer_id(),
                client_state.dnd.events_tx.clone(),
            )
        };
        let source = Arc::new(OuterWaylandDndSource::new(offer_id, metadata, events_tx));
        let dh = self.compositor_state.dh.clone();
        let inner_seat = self.compositor_state.seat.clone();
        let serial = SERIAL_COUNTER.next_serial();

        let Some(offer_data) = DndFocus::enter(
            &x11_surface,
            self,
            &dh,
            Arc::clone(&source),
            &inner_seat,
            SmithayPoint::from((x, y)),
            &serial,
        ) else {
            drag_offer.accept_mime_type(drag_offer.serial, None);
            drag_offer.set_actions(SctkDndAction::empty(), SctkDndAction::empty());
            let _ = self.expect_client_state().conn.flush();
            return;
        };

        self.expect_client_state_mut().dnd.active_incoming = Some(IncomingX11Dnd {
            offer_id,
            compositor_surface_id,
            x11_surface,
            seat,
            drag_offer,
            source,
            offer_data,
            explicit_accepted: None,
            last_chosen_action: SmithayDndAction::None,
            last_sent_mime: None,
            last_sent_action: SctkDndAction::empty(),
        });
    }

    #[instrument(skip(self, _data_device), level = "debug")]
    pub(crate) fn on_outer_data_device_motion(
        &mut self,
        _data_device: &WlDataDevice,
        x: f64,
        y: f64,
    ) {
        if let Some(outgoing) = &self.expect_client_state().dnd.outgoing {
            if let Some(target) = &outgoing.local_target {
                let x11_surface = target.x11_surface.clone();
                let has_dmabuf = self
                    .surfaces
                    .get(&target.compositor_surface_id)
                    .is_some_and(crate::xwayland_xdg_shell::XWaylandSurface::has_dmabuf);
                if !surface_accepts_input(&x11_surface, (x, y), has_dmabuf) {
                    return;
                }
                let surface_loc = crate::xwayland_xdg_shell::x11_root_geometry(&x11_surface).loc;
                let global_loc = pointer_global_location(surface_loc, (x, y));
                self.expect_client_state_mut().dnd.last_global_pointer_loc = global_loc;
                if let Some(pointer) = self.compositor_state.seat.get_pointer() {
                    pointer.motion(
                        self,
                        Some((XWaylandPointerFocus::X11(x11_surface), surface_loc.to_f64())),
                        &MotionEvent {
                            location: global_loc,
                            serial: SERIAL_COUNTER.next_serial(),
                            time: self.now_input_time(),
                        },
                    );
                    pointer.frame(self);
                }
            }
            return;
        }

        let Some(mut incoming) = self.expect_client_state_mut().dnd.active_incoming.take() else {
            return;
        };
        let seat = self.compositor_state.seat.clone();
        let time = self.now_input_time();
        DndFocus::motion(
            &incoming.x11_surface,
            self,
            Some(&mut incoming.offer_data),
            &seat,
            SmithayPoint::from((x, y)),
            time,
        );
        self.expect_client_state_mut().dnd.active_incoming = Some(incoming);
    }

    #[instrument(skip(self, _data_device), level = "debug")]
    pub(crate) fn on_outer_data_device_leave(&mut self, _data_device: &WlDataDevice) {
        if self.has_active_outer_drag() {
            self.leave_outgoing_local_target();
            return;
        }
        self.leave_active_incoming_dnd();
    }

    #[instrument(skip(self, data_device), level = "debug")]
    pub(crate) fn on_outer_data_device_drop_performed(&mut self, data_device: &WlDataDevice) {
        if self.has_active_outer_drag() {
            let (refreshed, target) = {
                let client_state = self.expect_client_state_mut();
                let refreshed = client_state
                    .seat_objects
                    .iter()
                    .find(|seat| seat.data_device.inner() == data_device)
                    .and_then(|seat| seat.data_device.data().drag_offer());
                let target = client_state.dnd.outgoing.as_mut().and_then(|outgoing| {
                    let target = outgoing.local_target.take()?;
                    outgoing.dropped_locally = true;
                    Some(target)
                });
                (refreshed, target)
            };
            if let Some(target) = target {
                self.release_inner_dnd_grab_and_buttons();
                let tracked_selected = target.drag_offer.selected_action;
                let mut offer = refreshed.unwrap_or(target.drag_offer);
                if offer.selected_action.is_empty() {
                    offer.selected_action = tracked_selected;
                }
                finish_and_destroy_outer_offer(&offer);
                let _ = self.expect_client_state().conn.flush();
            }
            return;
        }

        let (mut incoming, updated) = {
            let client_state = self.expect_client_state_mut();
            let Some(incoming) = client_state.dnd.active_incoming.take() else {
                return;
            };
            let updated = client_state
                .seat_objects
                .iter()
                .find(|seat| seat.data_device.inner() == data_device)
                .and_then(|seat| seat.data_device.data().drag_offer());
            (incoming, updated)
        };
        if let Some(mut updated) = updated {
            if updated.selected_action.is_empty() {
                updated.selected_action = incoming.drag_offer.selected_action;
            }
            incoming.drag_offer = updated;
        } else {
            incoming.drag_offer.dropped = true;
        }

        let seat = self.compositor_state.seat.clone();
        DndFocus::drop(
            &incoming.x11_surface,
            self,
            Some(&mut incoming.offer_data),
            &seat,
        );
        self.expect_client_state_mut().dnd.dropped_incoming = Some(incoming);
    }

    #[instrument(skip(self, offer), level = "debug")]
    pub(crate) fn on_outer_data_offer_source_actions(
        &mut self,
        offer: &DragOffer,
        actions: SctkDndAction,
    ) {
        if let Some(incoming) = &mut self.expect_client_state_mut().dnd.active_incoming
            && incoming.drag_offer == *offer
        {
            incoming.drag_offer.source_actions = actions;
            incoming.source.update_source_actions(actions);
        }
    }

    #[instrument(skip(self, offer), level = "debug")]
    pub(crate) fn on_outer_data_offer_selected_action(
        &mut self,
        offer: &DragOffer,
        action: SctkDndAction,
    ) {
        let client_state = self.expect_client_state_mut();
        if let Some(incoming) = &mut client_state.dnd.active_incoming
            && incoming.drag_offer == *offer
        {
            incoming.drag_offer.selected_action = action;
            return;
        }
        if let Some(dropped) = &mut client_state.dnd.dropped_incoming
            && dropped.drag_offer == *offer
        {
            dropped.drag_offer.selected_action = action;
            return;
        }
        if let Some(outgoing) = &mut client_state.dnd.outgoing
            && let Some(target) = &mut outgoing.local_target
            && target.drag_offer == *offer
        {
            target.drag_offer.selected_action = action;
        }
    }

    fn update_outgoing_effective_action(&mut self) {
        let should_nudge = {
            let Some(client_state) = self.client_state_mut() else {
                return;
            };
            let ddm_version = client_state
                .data_device_manager_state
                .data_device_manager()
                .version();
            if let Some(outgoing) = &mut client_state.dnd.outgoing {
                if outgoing.local_target.is_some() || outgoing.dropped_locally {
                    return;
                }
                let effective = effective_outgoing_action(
                    outgoing.accepted_mime.as_deref(),
                    outgoing.outer_selected_action,
                    ddm_version,
                );
                outgoing.offer_data.set_validated(
                    outgoing.dropped_on_outer || effective != SmithayDndAction::None,
                );
                if outgoing.effective_action != effective {
                    outgoing.effective_action = effective;
                    outgoing.xwm_source.choose_action(effective);
                    true
                } else {
                    false
                }
            } else {
                false
            }
        };
        if should_nudge {
            self.nudge_xwayland_dnd_motion();
        }
    }

    #[instrument(skip(self, source), level = "debug")]
    pub(crate) fn on_outer_data_source_accept_mime(
        &mut self,
        source: &WlDataSource,
        mime: Option<String>,
    ) {
        if let Some(outgoing) = &mut self.expect_client_state_mut().dnd.outgoing
            && outgoing.drag_source.inner() == source
        {
            if outgoing.local_target.is_some() || outgoing.dropped_locally {
                return;
            }
            outgoing.accepted_mime = mime.clone();
            outgoing.xwm_source.accepted(mime);
            self.update_outgoing_effective_action();
        }
    }

    #[instrument(skip(self, source), level = "debug")]
    pub(crate) fn on_outer_data_source_action(
        &mut self,
        source: &WlDataSource,
        action: SctkDndAction,
    ) {
        if let Some(outgoing) = &mut self.expect_client_state_mut().dnd.outgoing
            && outgoing.drag_source.inner() == source
        {
            if outgoing.local_target.is_some() || outgoing.dropped_locally {
                return;
            }
            outgoing.outer_selected_action = sctk_single_action_to_smithay(action);
            self.update_outgoing_effective_action();
        }
    }

    #[instrument(skip(self, source, write_pipe), level = "debug")]
    pub(crate) fn on_outer_data_source_send_request(
        &mut self,
        source: &WlDataSource,
        mime: &str,
        write_pipe: &mut Option<WritePipe>,
    ) -> bool {
        let Some(xwm_source) = self
            .expect_client_state()
            .dnd
            .outgoing
            .as_ref()
            .filter(|outgoing| outgoing.drag_source.inner() == source)
            .map(|outgoing| Arc::clone(&outgoing.xwm_source))
        else {
            return false;
        };
        let Some(write_pipe) = write_pipe.take() else {
            return true;
        };
        match pipe_pump::create_nonblocking_read_pipe() {
            Ok((relay_read, relay_write)) => {
                debug!(%mime, "Starting non-blocking X11->Wayland XDND pipe relay.");
                xwm_source.send(mime, relay_write);
                self.pipe_pump
                    .start_relay(relay_read, OwnedFd::from(write_pipe));
            },
            Err(err) => {
                warn!(%mime, "Failed to create X11->Wayland XDND relay pipe: {err}");
            },
        }
        true
    }

    #[instrument(skip(self, source), level = "debug")]
    pub(crate) fn on_outer_data_source_dnd_dropped(&mut self, source: &WlDataSource) {
        let should_release = if let Some(outgoing) =
            &mut self.expect_client_state_mut().dnd.outgoing
            && outgoing.drag_source.inner() == source
        {
            if outgoing.dropped_locally || outgoing.local_target.is_some() {
                outgoing.dropped_locally = true;
                return;
            }
            outgoing.dropped_on_outer = true;
            outgoing.offer_data.set_validated(true);
            outgoing.xwm_source.drop_performed();
            true
        } else {
            false
        };
        if should_release {
            self.release_inner_dnd_grab_and_buttons();
        }
    }

    #[instrument(skip(self, source), level = "debug")]
    pub(crate) fn on_outer_data_source_dnd_finished(&mut self, source: &WlDataSource) {
        let client_state = self.expect_client_state_mut();
        if client_state
            .dnd
            .outgoing
            .as_ref()
            .is_some_and(|o| o.drag_source.inner() == source)
            && let Some(outgoing) = client_state.dnd.outgoing.take()
        {
            if !outgoing.dropped_locally {
                outgoing.xwm_source.finished();
            }
            drop(outgoing);
            let _ = client_state.conn.flush();
        }
    }

    #[instrument(skip(self, source), level = "debug")]
    pub(crate) fn on_outer_data_source_cancelled(&mut self, source: &WlDataSource) -> bool {
        let outgoing = {
            let client_state = self.expect_client_state_mut();
            if client_state
                .dnd
                .outgoing
                .as_ref()
                .is_some_and(|o| o.drag_source.inner() == source)
            {
                client_state.dnd.outgoing.take()
            } else {
                return false;
            }
        };
        if let Some(outgoing) = outgoing {
            outgoing.offer_data.set_validated(false);
            if !outgoing.dropped_locally {
                outgoing.xwm_source.cancel();
            }
            if !outgoing.dropped_on_outer && !outgoing.dropped_locally {
                self.release_inner_dnd_grab_and_buttons();
            }
            drop(outgoing);
            let _ = self.expect_client_state().conn.flush();
        }
        true
    }

    #[instrument(skip(self), level = "debug")]
    pub(crate) fn on_dnd_surface_removed(&mut self, surface_id: &CompositorObjectId) {
        if self.outer.is_none() {
            return;
        }
        let active_incoming = self.client_state_mut().and_then(|client_state| {
            if client_state
                .dnd
                .active_incoming
                .as_ref()
                .is_some_and(|inc| inc.compositor_surface_id == *surface_id)
            {
                client_state.dnd.active_incoming.take()
            } else {
                None
            }
        });
        if let Some(mut incoming) = active_incoming {
            incoming.source.mark_dead();
            let seat = self.compositor_state.seat.clone();
            DndFocus::leave(
                &incoming.x11_surface,
                self,
                Some(&mut incoming.offer_data),
                &seat,
            );
            incoming.offer_data.disable();
            incoming
                .drag_offer
                .accept_mime_type(incoming.drag_offer.serial, None);
            incoming
                .drag_offer
                .set_actions(SctkDndAction::empty(), SctkDndAction::empty());
            if let Some(client_state) = self.client_state() {
                let _ = client_state.conn.flush();
            }
        }

        if let Some(client_state) = self.client_state_mut()
            && client_state
                .dnd
                .dropped_incoming
                .as_ref()
                .is_some_and(|inc| inc.compositor_surface_id == *surface_id)
            && let Some(dropped) = client_state.dnd.dropped_incoming.take()
        {
            dropped.source.mark_dead();
            cancel_and_destroy_outer_offer(&dropped.drag_offer);
            let _ = client_state.conn.flush();
        }

        let local_target_removed = self
            .client_state()
            .and_then(|client_state| client_state.dnd.outgoing.as_ref())
            .and_then(|o| o.local_target.as_ref())
            .is_some_and(|t| t.compositor_surface_id == *surface_id);
        if local_target_removed {
            self.leave_outgoing_local_target();
        }

        let origin_removed = self.client_state_mut().and_then(|client_state| {
            let matches = client_state.dnd.outgoing.as_ref().is_some_and(|o| {
                o.origin_surface_id == *surface_id
                    && ((!o.dropped_on_outer && !o.dropped_locally) || !o.xwm_source.alive())
            });
            matches.then(|| client_state.dnd.outgoing.take()).flatten()
        });
        if let Some(outgoing) = origin_removed {
            outgoing.offer_data.set_validated(false);
            if !outgoing.dropped_locally {
                outgoing.xwm_source.cancel();
            }
            if !outgoing.dropped_on_outer && !outgoing.dropped_locally {
                self.release_inner_dnd_grab_and_buttons();
            }
            drop(outgoing);
            if let Some(client_state) = self.client_state() {
                let _ = client_state.conn.flush();
            }
        }
    }

    #[instrument(skip(self, seat), level = "debug")]
    pub(crate) fn on_dnd_seat_removed(&mut self, seat: &WlSeat) {
        if self.outer.is_none() {
            return;
        }
        let active_incoming = self.client_state_mut().and_then(|client_state| {
            if client_state
                .dnd
                .active_incoming
                .as_ref()
                .is_some_and(|inc| inc.seat == *seat)
            {
                client_state.dnd.active_incoming.take()
            } else {
                None
            }
        });
        if let Some(mut incoming) = active_incoming {
            incoming.source.mark_dead();
            let inner_seat = self.compositor_state.seat.clone();
            DndFocus::leave(
                &incoming.x11_surface,
                self,
                Some(&mut incoming.offer_data),
                &inner_seat,
            );
            incoming.offer_data.disable();
            cancel_and_destroy_outer_offer(&incoming.drag_offer);
        }

        if let Some(client_state) = self.client_state_mut()
            && client_state
                .dnd
                .dropped_incoming
                .as_ref()
                .is_some_and(|inc| inc.seat == *seat)
            && let Some(dropped) = client_state.dnd.dropped_incoming.take()
        {
            dropped.source.mark_dead();
            cancel_and_destroy_outer_offer(&dropped.drag_offer);
        }

        let outgoing = self.client_state_mut().and_then(|client_state| {
            if client_state
                .dnd
                .outgoing
                .as_ref()
                .is_some_and(|o| o.seat == *seat)
            {
                client_state.dnd.outgoing.take()
            } else {
                None
            }
        });
        if let Some(outgoing) = outgoing {
            self.disarm_outgoing_retry_timer();
            outgoing.offer_data.set_validated(false);
            if !outgoing.dropped_locally {
                outgoing.xwm_source.cancel();
            }
            if !outgoing.dropped_on_outer && !outgoing.dropped_locally {
                self.release_inner_dnd_grab_and_buttons();
            }
            drop(outgoing);
        }
    }

    /// Destroys all active outer DnD proxies (`wl_data_source` /
    /// `wl_data_offer`) strictly before outer `wl_data_device.release()`,
    /// `wl_seat.release()`, and `HostRegistryTeardown`.
    pub(crate) fn teardown_dnd(&mut self) {
        if self.outer.is_none() {
            return;
        }
        self.disarm_outgoing_retry_timer();
        let (pending, outgoing, active_incoming, dropped_incoming) = {
            let client_state = self.expect_client_state_mut();
            (
                client_state.dnd.pending_outgoing.take(),
                client_state.dnd.outgoing.take(),
                client_state.dnd.active_incoming.take(),
                client_state.dnd.dropped_incoming.take(),
            )
        };
        if let Some(pending) = pending {
            pending.xwm_source.cancel();
        }
        if let Some(outgoing) = outgoing {
            outgoing.offer_data.set_validated(false);
            if !outgoing.dropped_locally {
                outgoing.xwm_source.cancel();
            }
            if let Some(local) = outgoing.local_target {
                cancel_and_destroy_outer_offer(&local.drag_offer);
            }
            drop(outgoing.drag_source);
        }
        if let Some(mut incoming) = active_incoming {
            incoming.source.mark_dead();
            let seat = self.compositor_state.seat.clone();
            DndFocus::leave(
                &incoming.x11_surface,
                self,
                Some(&mut incoming.offer_data),
                &seat,
            );
            incoming.offer_data.disable();
            cancel_and_destroy_outer_offer(&incoming.drag_offer);
        }
        if let Some(dropped) = dropped_incoming {
            dropped.source.mark_dead();
            cancel_and_destroy_outer_offer(&dropped.drag_offer);
        }
        // Release any active inner X11 `DnDGrab` on `Drop`: Smithay's `DnDGrab`
        // holds a strong `Seat<WprsState>`, which otherwise forms a
        // `Seat -> PointerHandle -> DnDGrab -> Seat` reference cycle that leaks
        // the seat and keyboard state on teardown.
        if let Some(pointer) = self.compositor_state.seat.get_pointer()
            && self.is_inner_x11_dnd_grab_active()
        {
            let time = self.now_input_time();
            pointer.unset_grab(self, SERIAL_COUNTER.next_serial(), time);
        }
    }
}

#[cfg(test)]
#[path = "dnd_tests.rs"]
mod tests;

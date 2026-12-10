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

/// `wl_data_device_manager` v3 implementation for `wprsd` supporting clipboard
/// selection and transparent 1:1 proxied Wayland drag-and-drop through `wprsc`
/// and the host compositor.
use std::collections::HashMap;
use std::mem;
use std::os::fd::AsFd;
use std::os::fd::OwnedFd;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;

use smithay::backend::input::ButtonState;
use smithay::backend::input::InputTime;
use smithay::input::Seat;
use smithay::input::SeatHandler;
use smithay::input::pointer::AxisFrame;
use smithay::input::pointer::ButtonEvent;
use smithay::input::pointer::ClickGrab;
use smithay::input::pointer::Focus;
use smithay::input::pointer::GestureHoldBeginEvent;
use smithay::input::pointer::GestureHoldEndEvent;
use smithay::input::pointer::GesturePinchBeginEvent;
use smithay::input::pointer::GesturePinchEndEvent;
use smithay::input::pointer::GesturePinchUpdateEvent;
use smithay::input::pointer::GestureSwipeBeginEvent;
use smithay::input::pointer::GestureSwipeEndEvent;
use smithay::input::pointer::GestureSwipeUpdateEvent;
use smithay::input::pointer::GrabStartData;
use smithay::input::pointer::MotionEvent;
use smithay::input::pointer::PointerGrab;
use smithay::input::pointer::PointerInnerHandle;
use smithay::input::pointer::RelativeMotionEvent;
use smithay::reexports::wayland_server::Client;
use smithay::reexports::wayland_server::DataInit;
use smithay::reexports::wayland_server::Dispatch;
use smithay::reexports::wayland_server::DisplayHandle;
use smithay::reexports::wayland_server::GlobalDispatch;
use smithay::reexports::wayland_server::New;
use smithay::reexports::wayland_server::Resource;
use smithay::reexports::wayland_server::WEnum;
use smithay::reexports::wayland_server::Weak;
use smithay::reexports::wayland_server::backend::ClientId;
use smithay::reexports::wayland_server::backend::GlobalId;
use smithay::reexports::wayland_server::backend::Handle;
use smithay::reexports::wayland_server::backend::ObjectData;
use smithay::reexports::wayland_server::backend::ObjectId;
use smithay::reexports::wayland_server::backend::protocol::Message;
use smithay::reexports::wayland_server::protocol::wl_data_device;
use smithay::reexports::wayland_server::protocol::wl_data_device::WlDataDevice;
use smithay::reexports::wayland_server::protocol::wl_data_device_manager;
use smithay::reexports::wayland_server::protocol::wl_data_device_manager::DndAction;
use smithay::reexports::wayland_server::protocol::wl_data_device_manager::WlDataDeviceManager;
use smithay::reexports::wayland_server::protocol::wl_data_offer;
use smithay::reexports::wayland_server::protocol::wl_data_offer::WlDataOffer;
use smithay::reexports::wayland_server::protocol::wl_data_source;
use smithay::reexports::wayland_server::protocol::wl_data_source::WlDataSource;
use smithay::reexports::wayland_server::protocol::wl_seat::WlSeat;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
use smithay::utils::IsAlive;
use smithay::utils::Logical;
use smithay::utils::Point;
use smithay::utils::SERIAL_COUNTER;
use smithay::utils::Serial;
use smithay::wayland::compositor;
use smithay::wayland::selection::data_device::DND_ICON_ROLE;

use crate::prelude::*;
use crate::serialization::Request;
use crate::serialization::SendType;
use crate::serialization::wayland::ClientSurface;
use crate::serialization::wayland::DataDestinationRequest;
use crate::serialization::wayland::DataRequest;
use crate::serialization::wayland::DataSource;
use crate::serialization::wayland::DataSourceRequest;
use crate::serialization::wayland::DataTransferTarget;
use crate::serialization::wayland::DragEnter;
use crate::serialization::wayland::SourceMetadata;
use crate::serialization::wayland::StartDrag;
use crate::server::WprsServerState;
use crate::server::proto_conv::ClientSurfaceExt;
use crate::server::proto_conv::IntoSmithay;

#[derive(Debug)]
struct DataSourceInner {
    mime_types: Vec<String>,
    dnd_actions: DndAction,
}

#[derive(Debug)]
pub struct DataSourceUserData {
    inner: Mutex<DataSourceInner>,
    alive: AtomicBool,
}

impl DataSourceUserData {
    fn new() -> Self {
        Self {
            inner: Mutex::new(DataSourceInner {
                mime_types: Vec::new(),
                dnd_actions: DndAction::None,
            }),
            alive: AtomicBool::new(true),
        }
    }
}

#[derive(Debug)]
pub struct DataDeviceUserData {
    wl_seat: WlSeat,
}

fn source_is_alive(source: &WlDataSource) -> bool {
    source
        .data::<DataSourceUserData>()
        .is_some_and(|data| data.alive.load(Ordering::Acquire))
}

fn source_metadata(source: &WlDataSource) -> SourceMetadata {
    source
        .data::<DataSourceUserData>()
        .map(|data| {
            let guard = data.inner.lock().unwrap();
            let dnd_actions = if source.version() < wl_data_source::REQ_SET_ACTIONS_SINCE {
                DndAction::Copy
            } else {
                guard.dnd_actions
            };
            SourceMetadata {
                mime_types: guard.mime_types.clone(),
                dnd_actions: dnd_actions.into(),
            }
        })
        .unwrap_or_else(|| SourceMetadata::from_mime_types(Vec::new()))
}

fn source_contains_mime(source: &WlDataSource, mime_type: &str) -> bool {
    source.data::<DataSourceUserData>().is_some_and(|data| {
        data.inner
            .lock()
            .unwrap()
            .mime_types
            .iter()
            .any(|m| m == mime_type)
    })
}

fn is_single_dnd_action(action: DndAction) -> bool {
    matches!(
        action,
        DndAction::None | DndAction::Copy | DndAction::Move | DndAction::Ask
    )
}

fn choose_dnd_action(available: DndAction, preferred: DndAction) -> DndAction {
    if matches!(
        preferred,
        DndAction::Copy | DndAction::Move | DndAction::Ask
    ) && available.contains(preferred)
    {
        preferred
    } else if available.contains(DndAction::Copy) {
        DndAction::Copy
    } else if available.contains(DndAction::Move) {
        DndAction::Move
    } else if available.contains(DndAction::Ask) {
        DndAction::Ask
    } else {
        DndAction::None
    }
}

#[derive(Debug, Clone)]
enum ClipboardSelection {
    Client(WlDataSource),
    Host(Vec<String>),
}

impl ClipboardSelection {
    fn mime_types(&self) -> Vec<String> {
        match self {
            Self::Client(source) => source_metadata(source).mime_types,
            Self::Host(mime_types) => mime_types.clone(),
        }
    }

    fn contains_mime(&self, mime_type: &str) -> bool {
        match self {
            Self::Client(source) => source_contains_mime(source, mime_type),
            Self::Host(mime_types) => mime_types.iter().any(|m| m == mime_type),
        }
    }
}

struct ClipboardOfferData {
    selection: ClipboardSelection,
}

impl ObjectData<WprsServerState> for ClipboardOfferData {
    fn request(
        self: Arc<Self>,
        dh: &Handle,
        state: &mut WprsServerState,
        _client_id: ClientId,
        msg: Message<ObjectId, OwnedFd>,
    ) -> Option<Arc<dyn ObjectData<WprsServerState>>> {
        let dh = DisplayHandle::from(dh.clone());
        let Ok((_offer, wl_data_offer::Request::Receive { mime_type, fd })) =
            WlDataOffer::parse_request(&dh, msg)
        else {
            return None;
        };

        if !self.selection.contains_mime(&mime_type) {
            debug!("Denying wl_data_offer.receive for unknown clipboard mime type {mime_type:?}");
            return None;
        }

        match &self.selection {
            ClipboardSelection::Client(source) => {
                if source_is_alive(source) {
                    source.send(mime_type, fd.as_fd());
                }
            },
            ClipboardSelection::Host(_) => {
                state.request_host_data_transfer(DataTransferTarget::Selection, mime_type, fd);
            },
        }
        None
    }

    fn destroyed(
        self: Arc<Self>,
        _handle: &Handle,
        _data: &mut WprsServerState,
        _client_id: ClientId,
        _object_id: ObjectId,
    ) {
    }
}

#[derive(Debug)]
struct ActiveDndSource {
    id: u64,
    source: WlDataSource,
}

#[derive(Debug)]
struct DndOfferState {
    offer_id: u64,
    mime_types: Vec<String>,
    source_actions: DndAction,
    host_selected_action: DndAction,
    destination_actions: DndAction,
    preferred_action: DndAction,
    post_drop_actions_pending: bool,
    supports_v3_actions: bool,
    active: bool,
    dropped: bool,
    dropped_with_ask: bool,
    accepted: bool,
    finished: bool,
    live_offer_count: usize,
}

impl DndOfferState {
    fn effective_action(&self) -> DndAction {
        if !self.post_drop_actions_pending {
            self.host_selected_action
        } else {
            choose_dnd_action(
                self.source_actions & self.destination_actions,
                self.preferred_action,
            )
        }
    }
}

#[derive(Debug)]
struct ActiveIncomingDnd {
    offer_id: u64,
    surface: WlSurface,
    offer_state: Arc<Mutex<DndOfferState>>,
    offers: Vec<WlDataOffer>,
    entered_devices: Vec<Weak<WlDataDevice>>,
}

impl ActiveIncomingDnd {
    fn for_entered_devices(&self, mut f: impl FnMut(&WlDataDevice)) {
        for weak in &self.entered_devices {
            if let Ok(device) = weak.upgrade() {
                f(&device);
            }
        }
    }
}

#[derive(Debug)]
struct DroppedDndOffer {
    offer_state: Arc<Mutex<DndOfferState>>,
    offers: Vec<WlDataOffer>,
}

struct DndOfferObjectData {
    offer_state: Arc<Mutex<DndOfferState>>,
    destroyed: AtomicBool,
}

impl DndOfferObjectData {
    fn on_destroy(&self, state: &mut WprsServerState) {
        if self.destroyed.swap(true, Ordering::AcqRel) {
            return;
        }
        let destroy_req = {
            let mut offer_state = self.offer_state.lock().unwrap();
            offer_state.live_offer_count = offer_state.live_offer_count.saturating_sub(1);
            if offer_state.live_offer_count == 0
                && offer_state.dropped
                && !offer_state.finished
                && offer_state.active
            {
                offer_state.active = false;
                let offer_id = offer_state.offer_id;
                let effective_action = offer_state.effective_action();
                let req = if !offer_state.supports_v3_actions
                    && offer_state.accepted
                    && !effective_action.is_empty()
                    && effective_action != DndAction::Ask
                {
                    offer_state.finished = true;
                    DataDestinationRequest::DnDFinish { offer_id }
                } else {
                    DataDestinationRequest::DnDCancel { offer_id }
                };
                Some((offer_id, req))
            } else {
                None
            }
        };
        if let Some((offer_id, req)) = destroy_req {
            state.data_device_state.dropped_dnd_offers.remove(&offer_id);
            state
                .serializer
                .writer()
                .send(SendType::Object(Request::Data(
                    DataRequest::DestinationRequest(req),
                )));
        }
    }
}

impl ObjectData<WprsServerState> for DndOfferObjectData {
    fn request(
        self: Arc<Self>,
        dh: &Handle,
        state: &mut WprsServerState,
        _client_id: ClientId,
        msg: Message<ObjectId, OwnedFd>,
    ) -> Option<Arc<dyn ObjectData<WprsServerState>>> {
        let dh = DisplayHandle::from(dh.clone());
        let Ok((offer, request)) = WlDataOffer::parse_request(&dh, msg) else {
            return None;
        };

        match request {
            wl_data_offer::Request::Accept { mime_type, .. } => {
                let reqs = {
                    let mut offer_state = self.offer_state.lock().unwrap();
                    if offer_state.finished {
                        offer.post_error(
                            wl_data_offer::Error::InvalidFinish,
                            "Accept request after finish.",
                        );
                        return None;
                    }
                    // Late pre-drop `accept` crossing a non-`Ask` drop in
                    // flight must be ignored so it cannot clear acceptance or
                    // flip v1/v2 actions before `finish()`/`destroy()`,
                    // matching `wprsc`.
                    if offer_state.dropped && !offer_state.dropped_with_ask {
                        return None;
                    }
                    let accepted_mime = mime_type.filter(|m| offer_state.mime_types.contains(m));
                    offer_state.accepted = accepted_mime.is_some();
                    let synthetic_actions = if !offer_state.supports_v3_actions {
                        let action = if offer_state.accepted {
                            DndAction::Copy
                        } else {
                            DndAction::None
                        };
                        offer_state.destination_actions = action;
                        offer_state.preferred_action = action;
                        if offer_state.dropped_with_ask {
                            offer_state.post_drop_actions_pending = true;
                        }
                        Some(DataDestinationRequest::DnDSetDestinationActions {
                            offer_id: offer_state.offer_id,
                            dnd_actions: action.into(),
                            preferred_action: action.into(),
                        })
                    } else {
                        None
                    };
                    if offer_state.active {
                        Some((
                            DataDestinationRequest::DnDAcceptMimeType {
                                offer_id: offer_state.offer_id,
                                mime_type: accepted_mime,
                            },
                            synthetic_actions,
                        ))
                    } else {
                        None
                    }
                };
                if let Some((accept_req, actions_req)) = reqs {
                    let writer = state.serializer.writer();
                    writer.send(SendType::Object(Request::Data(
                        DataRequest::DestinationRequest(accept_req),
                    )));
                    if let Some(actions_req) = actions_req {
                        writer.send(SendType::Object(Request::Data(
                            DataRequest::DestinationRequest(actions_req),
                        )));
                    }
                }
            },
            wl_data_offer::Request::Receive { mime_type, fd } => {
                let offer_id = {
                    let offer_state = self.offer_state.lock().unwrap();
                    if offer_state.finished {
                        offer.post_error(
                            wl_data_offer::Error::InvalidFinish,
                            "Receive request after finish.",
                        );
                        return None;
                    }
                    (offer_state.active && offer_state.mime_types.contains(&mime_type))
                        .then_some(offer_state.offer_id)
                };
                if let Some(offer_id) = offer_id {
                    state.request_host_data_transfer(
                        DataTransferTarget::DnD(offer_id),
                        mime_type,
                        fd,
                    );
                }
            },
            wl_data_offer::Request::Destroy => {
                self.on_destroy(state);
            },
            wl_data_offer::Request::Finish => {
                let finish_offer_id = {
                    let mut offer_state = self.offer_state.lock().unwrap();
                    if offer_state.finished {
                        offer.post_error(
                            wl_data_offer::Error::InvalidFinish,
                            "Cannot finish a data offer that was already finished.",
                        );
                        return None;
                    }
                    if !offer_state.dropped {
                        offer.post_error(
                            wl_data_offer::Error::InvalidFinish,
                            "Cannot finish a data offer that has not been dropped.",
                        );
                        return None;
                    }
                    if !offer_state.accepted {
                        offer.post_error(
                            wl_data_offer::Error::InvalidFinish,
                            "Cannot finish a data offer that has not been accepted.",
                        );
                        return None;
                    }
                    let effective_action = offer_state.effective_action();
                    if effective_action.is_empty() || effective_action == DndAction::Ask {
                        offer.post_error(
                            wl_data_offer::Error::InvalidFinish,
                            "Cannot finish a data offer with no valid action.",
                        );
                        return None;
                    }
                    offer_state.finished = true;
                    // If `wprsc` disconnected or reconnected between drop and
                    // `finish()`, ignore the finish silently rather than killing
                    // the compliant remote destination client.
                    if !offer_state.active {
                        return None;
                    }
                    offer_state.active = false;
                    offer_state.offer_id
                };
                state
                    .data_device_state
                    .dropped_dnd_offers
                    .remove(&finish_offer_id);
                state
                    .serializer
                    .writer()
                    .send(SendType::Object(Request::Data(
                        DataRequest::DestinationRequest(DataDestinationRequest::DnDFinish {
                            offer_id: finish_offer_id,
                        }),
                    )));
            },
            wl_data_offer::Request::SetActions {
                dnd_actions,
                preferred_action,
            } => {
                let Ok(dnd_actions) = dnd_actions.into_result() else {
                    offer.post_error(
                        wl_data_offer::Error::InvalidActionMask,
                        "Invalid dnd_actions mask.",
                    );
                    return None;
                };
                let Ok(preferred_action) = preferred_action.into_result() else {
                    offer.post_error(
                        wl_data_offer::Error::InvalidAction,
                        "Invalid preferred action.",
                    );
                    return None;
                };
                if !is_single_dnd_action(preferred_action)
                    || (!preferred_action.is_empty() && !dnd_actions.contains(preferred_action))
                {
                    offer.post_error(
                        wl_data_offer::Error::InvalidAction,
                        "Invalid preferred action.",
                    );
                    return None;
                }
                let req = {
                    let mut offer_state = self.offer_state.lock().unwrap();
                    if offer_state.finished {
                        offer.post_error(
                            wl_data_offer::Error::InvalidFinish,
                            "SetActions request after finish.",
                        );
                        return None;
                    }
                    // Late pre-drop `set_actions` crossing a non-`Ask` drop in
                    // flight must be ignored so it cannot overwrite actions or
                    // stall `post_drop_actions_pending`, matching `wprsc`.
                    if offer_state.dropped && !offer_state.dropped_with_ask {
                        return None;
                    }
                    // Across the async proxy pipeline, `wprsd` cannot
                    // distinguish late pre-drop `set_actions` from post-drop
                    // `Ask` resolution. Silently ignore `preferred_action`
                    // outside `source_actions` or equal to `Ask` to match
                    // `wprsc` without disconnecting compliant clients;
                    // `finish()` still posts `InvalidFinish` if the offer
                    // remains unresolved.
                    if offer_state.dropped_with_ask
                        && !preferred_action.is_empty()
                        && (!offer_state.source_actions.contains(preferred_action)
                            || preferred_action == DndAction::Ask)
                    {
                        return None;
                    }
                    offer_state.destination_actions = dnd_actions;
                    offer_state.preferred_action = preferred_action;
                    if offer_state.dropped_with_ask {
                        offer_state.post_drop_actions_pending = true;
                    }
                    if offer_state.active {
                        Some(DataDestinationRequest::DnDSetDestinationActions {
                            offer_id: offer_state.offer_id,
                            dnd_actions: dnd_actions.into(),
                            preferred_action: preferred_action.into(),
                        })
                    } else {
                        None
                    }
                };
                if let Some(req) = req {
                    state
                        .serializer
                        .writer()
                        .send(SendType::Object(Request::Data(
                            DataRequest::DestinationRequest(req),
                        )));
                }
            },
            _ => unreachable!(),
        }

        None
    }

    fn destroyed(
        self: Arc<Self>,
        _handle: &Handle,
        state: &mut WprsServerState,
        _client_id: ClientId,
        _object_id: ObjectId,
    ) {
        self.on_destroy(state);
    }
}

/// Pointer grab held while a proxied drag-and-drop session (remote-initiated or
/// host-initiated) is active on the host compositor. Blocks regular pointer
/// delivery without emitting unsolicited `wl_data_source.cancelled` on unset.
struct ProxyDndGrab {
    start_data: GrabStartData<WprsServerState>,
    /// Mirrors Smithay's private `PointerInternal::pending_focus` (the surface
    /// `post_unset_grab` restores) solely so grab release can detect a
    /// destroyed restore target. Update only via `PointerGrab::{motion,
    /// relative_motion}` (never mutate independently of `PointerHandle::motion`).
    pending_focus: Option<WlSurface>,
}

impl ProxyDndGrab {
    fn new(start_data: GrabStartData<WprsServerState>, pending_focus: Option<WlSurface>) -> Self {
        Self {
            start_data,
            pending_focus,
        }
    }
}

impl PointerGrab<WprsServerState> for ProxyDndGrab {
    fn start_data(&self) -> &GrabStartData<WprsServerState> {
        &self.start_data
    }

    fn motion(
        &mut self,
        data: &mut WprsServerState,
        handle: &mut PointerInnerHandle<'_, WprsServerState>,
        focus: Option<(
            <WprsServerState as SeatHandler>::PointerFocus,
            Point<f64, Logical>,
        )>,
        event: &MotionEvent,
    ) {
        self.pending_focus = focus.map(|(surface, _)| surface);
        handle.motion(data, None, event);
    }

    fn relative_motion(
        &mut self,
        _data: &mut WprsServerState,
        _handle: &mut PointerInnerHandle<'_, WprsServerState>,
        focus: Option<(
            <WprsServerState as SeatHandler>::PointerFocus,
            Point<f64, Logical>,
        )>,
        _event: &RelativeMotionEvent,
    ) {
        self.pending_focus = focus.map(|(surface, _)| surface);
    }

    fn button(
        &mut self,
        _data: &mut WprsServerState,
        _handle: &mut PointerInnerHandle<'_, WprsServerState>,
        _event: &ButtonEvent,
    ) {
    }

    fn axis(
        &mut self,
        _data: &mut WprsServerState,
        _handle: &mut PointerInnerHandle<'_, WprsServerState>,
        _details: AxisFrame,
    ) {
    }

    fn frame(
        &mut self,
        _data: &mut WprsServerState,
        _handle: &mut PointerInnerHandle<'_, WprsServerState>,
    ) {
    }

    fn gesture_swipe_begin(
        &mut self,
        _data: &mut WprsServerState,
        _handle: &mut PointerInnerHandle<'_, WprsServerState>,
        _event: &GestureSwipeBeginEvent,
    ) {
    }

    fn gesture_swipe_update(
        &mut self,
        _data: &mut WprsServerState,
        _handle: &mut PointerInnerHandle<'_, WprsServerState>,
        _event: &GestureSwipeUpdateEvent,
    ) {
    }

    fn gesture_swipe_end(
        &mut self,
        _data: &mut WprsServerState,
        _handle: &mut PointerInnerHandle<'_, WprsServerState>,
        _event: &GestureSwipeEndEvent,
    ) {
    }

    fn gesture_pinch_begin(
        &mut self,
        _data: &mut WprsServerState,
        _handle: &mut PointerInnerHandle<'_, WprsServerState>,
        _event: &GesturePinchBeginEvent,
    ) {
    }

    fn gesture_pinch_update(
        &mut self,
        _data: &mut WprsServerState,
        _handle: &mut PointerInnerHandle<'_, WprsServerState>,
        _event: &GesturePinchUpdateEvent,
    ) {
    }

    fn gesture_pinch_end(
        &mut self,
        _data: &mut WprsServerState,
        _handle: &mut PointerInnerHandle<'_, WprsServerState>,
        _event: &GesturePinchEndEvent,
    ) {
    }

    fn gesture_hold_begin(
        &mut self,
        _data: &mut WprsServerState,
        _handle: &mut PointerInnerHandle<'_, WprsServerState>,
        _event: &GestureHoldBeginEvent,
    ) {
    }

    fn gesture_hold_end(
        &mut self,
        _data: &mut WprsServerState,
        _handle: &mut PointerInnerHandle<'_, WprsServerState>,
        _event: &GestureHoldEndEvent,
    ) {
    }

    fn unset(&mut self, data: &mut WprsServerState) {
        data.data_device_state.proxy_dnd_grab_active = false;
    }
}

/// Local pointer grab for internal same-client drags (`start_drag(NULL, ...)`),
/// which are restricted to surfaces of the originating client and emit
/// `wl_data_device.drop` + `leave` upon release.
struct InternalDndGrab {
    start_data: GrabStartData<WprsServerState>,
    origin: WlSurface,
    current_focus: Option<WlSurface>,
}

impl InternalDndGrab {
    fn new(start_data: GrabStartData<WprsServerState>, origin: WlSurface) -> Self {
        Self {
            start_data,
            origin,
            current_focus: None,
        }
    }
}

impl PointerGrab<WprsServerState> for InternalDndGrab {
    fn start_data(&self) -> &GrabStartData<WprsServerState> {
        &self.start_data
    }

    fn motion(
        &mut self,
        data: &mut WprsServerState,
        handle: &mut PointerInnerHandle<'_, WprsServerState>,
        focus: Option<(
            <WprsServerState as SeatHandler>::PointerFocus,
            Point<f64, Logical>,
        )>,
        event: &MotionEvent,
    ) {
        handle.motion(data, None, event);

        let new_surface = focus.as_ref().map(|(s, _)| s);
        if new_surface != self.current_focus.as_ref()
            && let Some(old) = self.current_focus.take()
        {
            data.data_device_state
                .for_client_devices(&old.id(), WlDataDevice::leave);
        }

        if let Some((surface, surface_loc)) = focus
            && self.origin.id().same_client_as(&surface.id())
        {
            let (x, y) = (event.location - surface_loc).into();
            if self.current_focus.is_none() {
                let enter_serial: u32 = SERIAL_COUNTER.next_serial().into();
                data.data_device_state
                    .for_client_devices(&surface.id(), |device| {
                        device.enter(enter_serial, &surface, x, y, None);
                    });
                self.current_focus = Some(surface);
            } else {
                data.data_device_state
                    .for_client_devices(&surface.id(), |device| {
                        device.motion(event.time.millis(), x, y);
                    });
            }
        }
    }

    fn relative_motion(
        &mut self,
        data: &mut WprsServerState,
        handle: &mut PointerInnerHandle<'_, WprsServerState>,
        focus: Option<(
            <WprsServerState as SeatHandler>::PointerFocus,
            Point<f64, Logical>,
        )>,
        event: &RelativeMotionEvent,
    ) {
        handle.relative_motion(data, focus, event);
    }

    fn button(
        &mut self,
        data: &mut WprsServerState,
        handle: &mut PointerInnerHandle<'_, WprsServerState>,
        event: &ButtonEvent,
    ) {
        if handle.current_pressed().is_empty() {
            if let Some(surface) = self.current_focus.take() {
                data.data_device_state
                    .for_client_devices(&surface.id(), |device| {
                        device.drop();
                        device.leave();
                    });
            }
            handle.unset_grab(self, data, event.serial, event.time, true);
            handle.frame(data);
        }
    }

    fn axis(
        &mut self,
        data: &mut WprsServerState,
        handle: &mut PointerInnerHandle<'_, WprsServerState>,
        details: AxisFrame,
    ) {
        handle.axis(data, details);
    }

    fn frame(
        &mut self,
        data: &mut WprsServerState,
        handle: &mut PointerInnerHandle<'_, WprsServerState>,
    ) {
        handle.frame(data);
    }

    fn gesture_swipe_begin(
        &mut self,
        data: &mut WprsServerState,
        handle: &mut PointerInnerHandle<'_, WprsServerState>,
        event: &GestureSwipeBeginEvent,
    ) {
        handle.gesture_swipe_begin(data, event);
    }

    fn gesture_swipe_update(
        &mut self,
        data: &mut WprsServerState,
        handle: &mut PointerInnerHandle<'_, WprsServerState>,
        event: &GestureSwipeUpdateEvent,
    ) {
        handle.gesture_swipe_update(data, event);
    }

    fn gesture_swipe_end(
        &mut self,
        data: &mut WprsServerState,
        handle: &mut PointerInnerHandle<'_, WprsServerState>,
        event: &GestureSwipeEndEvent,
    ) {
        handle.gesture_swipe_end(data, event);
    }

    fn gesture_pinch_begin(
        &mut self,
        data: &mut WprsServerState,
        handle: &mut PointerInnerHandle<'_, WprsServerState>,
        event: &GesturePinchBeginEvent,
    ) {
        handle.gesture_pinch_begin(data, event);
    }

    fn gesture_pinch_update(
        &mut self,
        data: &mut WprsServerState,
        handle: &mut PointerInnerHandle<'_, WprsServerState>,
        event: &GesturePinchUpdateEvent,
    ) {
        handle.gesture_pinch_update(data, event);
    }

    fn gesture_pinch_end(
        &mut self,
        data: &mut WprsServerState,
        handle: &mut PointerInnerHandle<'_, WprsServerState>,
        event: &GesturePinchEndEvent,
    ) {
        handle.gesture_pinch_end(data, event);
    }

    fn gesture_hold_begin(
        &mut self,
        data: &mut WprsServerState,
        handle: &mut PointerInnerHandle<'_, WprsServerState>,
        event: &GestureHoldBeginEvent,
    ) {
        handle.gesture_hold_begin(data, event);
    }

    fn gesture_hold_end(
        &mut self,
        data: &mut WprsServerState,
        handle: &mut PointerInnerHandle<'_, WprsServerState>,
        event: &GestureHoldEndEvent,
    ) {
        handle.gesture_hold_end(data, event);
    }

    fn unset(&mut self, data: &mut WprsServerState) {
        if let Some(surface) = self.current_focus.take() {
            data.data_device_state
                .for_client_devices(&surface.id(), WlDataDevice::leave);
        }
    }
}

pub struct WprsDataDeviceState {
    _manager_global: GlobalId,
    devices: Vec<Weak<WlDataDevice>>,
    clipboard_focus: Option<Client>,
    clipboard_selection: Option<ClipboardSelection>,
    next_source_id: u64,
    active_dnd_source: Option<ActiveDndSource>,
    dropped_dnd_sources: HashMap<u64, WlDataSource>,
    active_incoming_dnd: Option<ActiveIncomingDnd>,
    dropped_dnd_offers: HashMap<u64, DroppedDndOffer>,
    proxy_dnd_grab_active: bool,
}

impl WprsDataDeviceState {
    pub fn new(dh: &DisplayHandle) -> Self {
        let manager_global = dh.create_global::<WprsServerState, WlDataDeviceManager, _>(3, ());
        Self {
            _manager_global: manager_global,
            devices: Vec::new(),
            clipboard_focus: None,
            clipboard_selection: None,
            next_source_id: 1,
            active_dnd_source: None,
            dropped_dnd_sources: HashMap::new(),
            active_incoming_dnd: None,
            dropped_dnd_offers: HashMap::new(),
            proxy_dnd_grab_active: false,
        }
    }

    pub fn is_proxy_dnd_grab_active(&self) -> bool {
        self.proxy_dnd_grab_active
    }

    fn allocate_source_id(&mut self) -> u64 {
        let id = self.next_source_id;
        self.next_source_id += 1;
        id
    }

    fn for_client_devices(&mut self, id: &ObjectId, mut f: impl FnMut(&WlDataDevice)) {
        self.devices.retain(|weak| {
            let Ok(device) = weak.upgrade() else {
                return false;
            };
            if device.id().same_client_as(id) {
                f(&device);
            }
            true
        });
    }

    fn send_clipboard_to_device(
        dh: &DisplayHandle,
        device: &WlDataDevice,
        client_id: &ClientId,
        selection: Option<&ClipboardSelection>,
    ) {
        let Some(selection) = selection else {
            device.selection(None);
            return;
        };
        let Ok(offer_id) = dh.backend_handle().create_object::<WprsServerState>(
            client_id.clone(),
            WlDataOffer::interface(),
            device.version(),
            Arc::new(ClipboardOfferData {
                selection: selection.clone(),
            }),
        ) else {
            return;
        };
        let Ok(offer) = WlDataOffer::from_id(dh, offer_id) else {
            return;
        };
        device.data_offer(&offer);
        for mime_type in selection.mime_types() {
            offer.offer(mime_type);
        }
        device.selection(Some(&offer));
    }

    fn send_clipboard_to_focused_client(&mut self, dh: &DisplayHandle) {
        if matches!(
            &self.clipboard_selection,
            Some(ClipboardSelection::Client(source)) if !source_is_alive(source)
        ) {
            self.clipboard_selection = None;
        }
        let Some(focused_client) = self.clipboard_focus.clone() else {
            return;
        };
        let focused_id = focused_client.id();
        let selection = self.clipboard_selection.clone();
        self.devices.retain(|weak| {
            let Ok(device) = weak.upgrade() else {
                return false;
            };
            if dh
                .get_client(device.id())
                .is_ok_and(|c| c.id() == focused_id)
            {
                Self::send_clipboard_to_device(dh, &device, &focused_id, selection.as_ref());
            }
            true
        });
    }

    pub fn set_clipboard_focus(&mut self, dh: &DisplayHandle, client: Option<Client>) {
        if self.clipboard_focus != client {
            self.clipboard_focus = client;
            self.send_clipboard_to_focused_client(dh);
        }
    }

    pub fn set_host_clipboard_selection(&mut self, dh: &DisplayHandle, mime_types: Vec<String>) {
        if let Some(ClipboardSelection::Client(old)) = self.clipboard_selection.take()
            && source_is_alive(&old)
        {
            old.cancelled();
        }
        self.clipboard_selection = Some(ClipboardSelection::Host(mime_types));
        self.send_clipboard_to_focused_client(dh);
    }

    pub fn request_client_clipboard(&self, mime_type: String, fd: OwnedFd) -> Result<()> {
        match &self.clipboard_selection {
            Some(ClipboardSelection::Client(source)) => {
                if !source_is_alive(source) {
                    bail!("active clipboard data source is no longer alive");
                }
                if !source_contains_mime(source, &mime_type) {
                    bail!("requested clipboard mime type {mime_type:?} is not available");
                }
                source.send(mime_type, fd.as_fd());
                Ok(())
            },
            Some(ClipboardSelection::Host(_)) => bail!("current clipboard selection is host-owned"),
            None => bail!("no active clipboard selection"),
        }
    }

    fn dnd_source_by_id(&self, source_id: u64) -> Option<&WlDataSource> {
        if let Some(active) = &self.active_dnd_source
            && active.id == source_id
        {
            return Some(&active.source);
        }
        self.dropped_dnd_sources.get(&source_id)
    }

    pub fn request_client_dnd_send(
        &self,
        source_id: u64,
        mime_type: String,
        fd: OwnedFd,
    ) -> Result<()> {
        let Some(source) = self.dnd_source_by_id(source_id) else {
            bail!("no DnD source for id {source_id}");
        };
        if !source_is_alive(source) {
            bail!("DnD source {source_id} is no longer alive");
        }
        if !source_contains_mime(source, &mime_type) {
            bail!("requested DnD mime type {mime_type:?} is not available");
        }
        source.send(mime_type, fd.as_fd());
        Ok(())
    }

    fn offers_for_id(&self, offer_id: u64) -> Option<(&Arc<Mutex<DndOfferState>>, &[WlDataOffer])> {
        if let Some(active) = &self.active_incoming_dnd
            && active.offer_id == offer_id
        {
            return Some((&active.offer_state, &active.offers));
        }
        self.dropped_dnd_offers
            .get(&offer_id)
            .map(|dropped| (&dropped.offer_state, dropped.offers.as_slice()))
    }
}

/// Returns whether `surface` has been destroyed: `Resource::is_alive()` turns
/// `false` first on client disconnect, while `IsAlive::alive()` turns `false`
/// first during synchronous destruction hooks.
fn is_surface_destroyed(surface: &WlSurface) -> bool {
    !surface.is_alive() || !surface.alive()
}

impl WprsServerState {
    pub(crate) fn is_internal_dnd_grab_active(&self) -> bool {
        self.seat.get_pointer().is_some_and(|pointer| {
            pointer
                .with_grab(|_, grab| grab.is::<InternalDndGrab>())
                .unwrap_or(false)
        })
    }

    fn install_proxy_dnd_grab(
        &mut self,
        start_data: GrabStartData<Self>,
        pending_focus: Option<WlSurface>,
    ) {
        let Some(pointer) = self.seat.get_pointer() else {
            return;
        };
        pointer.set_grab(
            self,
            ProxyDndGrab::new(start_data, pending_focus),
            SERIAL_COUNTER.next_serial(),
            Focus::Clear,
        );
        self.data_device_state.proxy_dnd_grab_active = true;
    }

    fn release_pressed_buttons_and_unset_dnd_grab(&mut self) {
        if !self.data_device_state.proxy_dnd_grab_active {
            return;
        }
        let Some(pointer) = self.seat.get_pointer() else {
            self.data_device_state.proxy_dnd_grab_active = false;
            if let Some(session) = self.session.as_mut() {
                session.pressed_buttons.clear();
            }
            return;
        };
        let time = InputTime::from_millis(self.start_time.elapsed().as_millis() as u32);
        let pressed_buttons = self
            .session
            .as_mut()
            .map(|session| mem::take(&mut session.pressed_buttons))
            .unwrap_or_default();
        // Check `ProxyDndGrab::pending_focus` (our mirror of Smithay's private
        // `PointerInternal::pending_focus`) before releasing pressed buttons,
        // because `pointer.button` can auto-evict `ProxyDndGrab` when
        // `start_data.focus` is dead during synchronous surface destruction.
        // Clear Smithay's `PointerInternal::pending_focus` via
        // `pointer.motion(None)` only when the mirrored target is dead,
        // preventing `post_unset_grab` from focusing a dead surface and
        // emitting an orphan `wl_pointer.frame`. Host-initiated drags already
        // cleared it in `handle_dnd_enter` and host-accepted drags cleared it
        // via `wl_pointer.leave`, while denied/rejected drags on a live origin
        // need `unset_grab` to restore focus (`WlPointerHandle::enter` omits
        // `wl_pointer.frame`, so commit it explicitly afterward).
        let has_dead_pending_focus = pointer
            .with_grab(|_, grab| {
                grab.downcast_ref::<ProxyDndGrab>().is_some_and(|dnd_grab| {
                    dnd_grab
                        .pending_focus
                        .as_ref()
                        .is_some_and(is_surface_destroyed)
                })
            })
            .unwrap_or(false);
        if has_dead_pending_focus {
            pointer.motion(
                self,
                None,
                &MotionEvent {
                    location: pointer.current_location(),
                    serial: SERIAL_COUNTER.next_serial(),
                    time,
                },
            );
        }
        // `ProxyDndGrab` is installed with `Focus::Clear` and ignores button
        // events (and even if evicted above, focus is cleared), so releasing
        // pressed buttons here never leaks to clients.
        for button in pressed_buttons {
            pointer.button(
                self,
                &ButtonEvent {
                    time,
                    button,
                    serial: SERIAL_COUNTER.next_serial(),
                    state: ButtonState::Released,
                },
            );
        }
        pointer.unset_grab(self, SERIAL_COUNTER.next_serial(), time);
        pointer.frame(self);
        self.data_device_state.proxy_dnd_grab_active = false;
    }

    fn leave_active_incoming_dnd(&mut self) {
        if let Some(active) = self.data_device_state.active_incoming_dnd.take() {
            active.offer_state.lock().unwrap().active = false;
            active.for_entered_devices(WlDataDevice::leave);
        }
    }

    pub(crate) fn on_dnd_surface_destroyed(&mut self, surface: &WlSurface) {
        if self
            .data_device_state
            .active_incoming_dnd
            .as_ref()
            .is_some_and(|active| active.surface == *surface)
        {
            self.leave_active_incoming_dnd();
            if self.data_device_state.active_dnd_source.is_none() {
                self.release_pressed_buttons_and_unset_dnd_grab();
            }
        }
        // If a remote drag's origin surface dies mid-drag, re-install
        // `ProxyDndGrab` with `focus: None` before Smithay's next pointer
        // dispatch auto-evicts the grab due to dead `start_data.focus`.
        if self.data_device_state.proxy_dnd_grab_active
            && let Some(pointer) = self.seat.get_pointer()
            && let Some((mut start_data, pending_focus)) = pointer
                .with_grab(|_, grab| {
                    let dnd_grab = grab.downcast_ref::<ProxyDndGrab>()?;
                    let needs_clear = dnd_grab
                        .start_data
                        .focus
                        .as_ref()
                        .is_some_and(|(focus, _)| is_surface_destroyed(focus));
                    needs_clear
                        .then(|| (dnd_grab.start_data.clone(), dnd_grab.pending_focus.clone()))
                })
                .flatten()
        {
            start_data.focus = None;
            self.install_proxy_dnd_grab(start_data, pending_focus);
        }
    }

    fn on_data_source_destroyed(&mut self, source: &WlDataSource) {
        if let Some(active) = self
            .data_device_state
            .active_dnd_source
            .take_if(|active| active.source == *source)
        {
            self.serializer
                .writer()
                .send(SendType::Object(Request::Data(DataRequest::SourceRequest(
                    DataSourceRequest::CancelDrag(active.id),
                ))));
            if self.data_device_state.active_incoming_dnd.is_none() {
                self.release_pressed_buttons_and_unset_dnd_grab();
            }
        }

        let destroyed_dropped_ids: Vec<u64> = self
            .data_device_state
            .dropped_dnd_sources
            .iter()
            .filter_map(|(&id, dropped)| (*dropped == *source).then_some(id))
            .collect();
        for id in destroyed_dropped_ids {
            self.data_device_state.dropped_dnd_sources.remove(&id);
            self.serializer
                .writer()
                .send(SendType::Object(Request::Data(DataRequest::SourceRequest(
                    DataSourceRequest::CancelDrag(id),
                ))));
        }

        if matches!(
            &self.data_device_state.clipboard_selection,
            Some(ClipboardSelection::Client(current)) if current == source
        ) {
            self.data_device_state.clipboard_selection = None;
            self.data_device_state
                .send_clipboard_to_focused_client(&self.dh);
        }
    }

    fn set_client_clipboard_selection(&mut self, new_source: Option<WlDataSource>) {
        if let Some(ClipboardSelection::Client(old)) = &self.data_device_state.clipboard_selection
            && new_source.as_ref() != Some(old)
            && source_is_alive(old)
        {
            old.cancelled();
        }
        if let Some(source) = &new_source {
            let metadata = SourceMetadata::from_mime_types(source_metadata(source).mime_types);
            self.serializer
                .writer()
                .send(SendType::Object(Request::Data(DataRequest::SourceRequest(
                    DataSourceRequest::SetSelection(DataSource::Selection, metadata),
                ))));
        }
        self.data_device_state.clipboard_selection = new_source.map(ClipboardSelection::Client);
        self.data_device_state
            .send_clipboard_to_focused_client(&self.dh);
    }

    fn handle_start_drag(
        &mut self,
        device: &WlDataDevice,
        source: Option<WlDataSource>,
        origin: WlSurface,
        icon: Option<WlSurface>,
        serial: Serial,
    ) {
        let Some(pointer) = self.seat.get_pointer() else {
            if let Some(source) = source {
                source.cancelled();
            }
            return;
        };

        let has_valid_click_grab = pointer
            .with_grab(|grab_serial, grab| {
                grab_serial == serial
                    && grab.is::<ClickGrab<Self>>()
                    && grab
                        .start_data()
                        .focus
                        .as_ref()
                        .is_some_and(|(focus, _)| focus.id().same_client_as(&origin.id()))
            })
            .unwrap_or(false);
        if !has_valid_click_grab {
            debug!(
                ?serial,
                "denying drag from client without matching click grab"
            );
            if let Some(source) = source {
                source.cancelled();
            }
            return;
        }

        if let Some(icon) = &icon
            && compositor::give_role(icon, DND_ICON_ROLE).is_err()
        {
            device.post_error(
                wl_data_device::Error::Role,
                "Given surface already has another role.",
            );
            return;
        }

        let Some(source) = source else {
            let start_data = pointer.grab_start_data().unwrap();
            pointer.set_grab(
                self,
                InternalDndGrab::new(start_data, origin),
                SERIAL_COUNTER.next_serial(),
                Focus::Clear,
            );
            return;
        };

        if !self.is_connected() {
            debug!("denying drag while disconnected from wprsc");
            source.cancelled();
            return;
        }

        let Some(host_serial) = self
            .active_session()
            .and_then(|session| session.serial_map.get(serial))
        else {
            warn!("denying drag with unknown serial {serial:?}");
            source.cancelled();
            return;
        };

        let Ok(origin_surface) = ClientSurface::from_surface(&origin).log(loc!()) else {
            source.cancelled();
            return;
        };

        let icon_surface = icon.as_ref().and_then(|surface| {
            let client_surface = ClientSurface::from_surface(surface).log(loc!()).ok()?;
            self.insert_surface(surface).log(loc!()).ok()?;
            self.sync_surface_if_unsynced(surface);
            Some(client_surface)
        });

        let metadata = source_metadata(&source);
        if let Some(old) = self.data_device_state.active_dnd_source.take() {
            if old.source != source && source_is_alive(&old.source) {
                old.source.cancelled();
            }
            self.serializer
                .writer()
                .send(SendType::Object(Request::Data(DataRequest::SourceRequest(
                    DataSourceRequest::CancelDrag(old.id),
                ))));
        }

        let source_id = self.data_device_state.allocate_source_id();
        self.data_device_state.active_dnd_source = Some(ActiveDndSource {
            id: source_id,
            source,
        });

        let start_data = pointer.grab_start_data().unwrap();
        let pending_focus = pointer.current_focus();
        self.install_proxy_dnd_grab(start_data, pending_focus);

        debug!("START DRAG: id={source_id}, metadata={metadata:?}");
        self.serializer
            .writer()
            .send(SendType::Object(Request::Data(DataRequest::SourceRequest(
                DataSourceRequest::StartDrag(StartDrag {
                    source_id,
                    source: metadata,
                    origin: origin_surface,
                    icon: icon_surface,
                    serial: host_serial,
                }),
            ))));
    }

    pub(crate) fn handle_dnd_enter(
        &mut self,
        drag_enter: DragEnter,
        surface: WlSurface,
    ) -> Result<()> {
        let source_actions: DndAction = drag_enter
            .source_actions
            .try_into()
            .map_err(|()| anyhow!("invalid dnd source actions"))
            .location(loc!())?;
        let selected_action: DndAction = drag_enter
            .selected_action
            .try_into()
            .map_err(|()| anyhow!("invalid dnd selected action"))
            .location(loc!())?;
        if !is_single_dnd_action(selected_action) {
            bail!("dnd selected action {selected_action:?} must be a single action");
        }

        let Ok(client) = self.dh.get_client(surface.id()) else {
            return Ok(());
        };

        // Never send two overlapping `wl_data_device.enter` events without an
        // intervening `leave`.
        self.leave_active_incoming_dnd();

        let serial = self.session_mut().serial_map.insert(drag_enter.serial);
        if !self.data_device_state.proxy_dnd_grab_active {
            // Host-initiated drags must not grant `wl_pointer.set_cursor` to
            // destination surfaces or tie grab lifetime to the first hovered
            // surface, and must clear any prior `pending_focus` so grab unset
            // never restores a stale or dead pre-drag focus.
            let location = drag_enter.loc.into_smithay();
            let start_data = GrabStartData {
                focus: None,
                button: 0,
                location,
            };
            self.install_proxy_dnd_grab(start_data, None);
            if let Some(pointer) = self.seat.get_pointer() {
                let time = InputTime::from_millis(self.start_time.elapsed().as_millis() as u32);
                pointer.motion(
                    self,
                    None,
                    &MotionEvent {
                        location,
                        serial: SERIAL_COUNTER.next_serial(),
                        time,
                    },
                );
            }
        }

        let offer_state = Arc::new(Mutex::new(DndOfferState {
            offer_id: drag_enter.offer_id,
            mime_types: drag_enter.mime_types.clone(),
            source_actions,
            host_selected_action: selected_action,
            destination_actions: DndAction::None,
            preferred_action: DndAction::None,
            post_drop_actions_pending: false,
            supports_v3_actions: false,
            active: true,
            dropped: false,
            dropped_with_ask: false,
            accepted: false,
            finished: false,
            live_offer_count: 0,
        }));

        let mut offers = Vec::new();
        let mut entered_devices = Vec::new();
        let dh = self.dh.clone();
        self.data_device_state
            .for_client_devices(&surface.id(), |device| {
                let Ok(offer_obj_id) = dh.backend_handle().create_object::<Self>(
                    client.id(),
                    WlDataOffer::interface(),
                    device.version(),
                    Arc::new(DndOfferObjectData {
                        offer_state: Arc::clone(&offer_state),
                        destroyed: AtomicBool::new(false),
                    }),
                ) else {
                    return;
                };
                let Ok(offer) = WlDataOffer::from_id(&dh, offer_obj_id) else {
                    return;
                };

                device.data_offer(&offer);
                for mime_type in &drag_enter.mime_types {
                    offer.offer(mime_type.clone());
                }
                if offer.version() >= wl_data_offer::EVT_SOURCE_ACTIONS_SINCE {
                    offer.source_actions(source_actions);
                }
                device.enter(
                    serial.into(),
                    &surface,
                    drag_enter.loc.x,
                    drag_enter.loc.y,
                    Some(&offer),
                );
                if !selected_action.is_empty() && offer.version() >= wl_data_offer::EVT_ACTION_SINCE
                {
                    offer.action(selected_action);
                }
                offers.push(offer);
                entered_devices.push(device.downgrade());
            });

        let supports_v3_actions = offers
            .iter()
            .any(|o| o.version() >= wl_data_offer::REQ_SET_ACTIONS_SINCE);
        {
            let mut state = offer_state.lock().unwrap();
            state.live_offer_count = offers.len();
            state.supports_v3_actions = supports_v3_actions;
        }
        self.data_device_state.active_incoming_dnd = Some(ActiveIncomingDnd {
            offer_id: drag_enter.offer_id,
            surface,
            offer_state,
            offers,
            entered_devices,
        });
        Ok(())
    }

    pub(crate) fn handle_dnd_motion(&mut self, offer_id: u64, x: f64, y: f64) {
        let Some(active) = &self.data_device_state.active_incoming_dnd else {
            return;
        };
        if active.offer_id != offer_id {
            return;
        }
        let time = self.start_time.elapsed().as_millis() as u32;
        active.for_entered_devices(|device| device.motion(time, x, y));
    }

    pub(crate) fn handle_dnd_leave(&mut self, offer_id: u64) {
        let matches_active = self
            .data_device_state
            .active_incoming_dnd
            .as_ref()
            .is_some_and(|active| active.offer_id == offer_id);
        if !matches_active {
            return;
        }
        self.leave_active_incoming_dnd();
        // Only release the pointer grab if no remote-initiated source drag is
        // still in flight (e.g., dragging off a remote window onto a host app).
        if self.data_device_state.active_dnd_source.is_none() {
            self.release_pressed_buttons_and_unset_dnd_grab();
        }
    }

    pub(crate) fn handle_dnd_drop(&mut self, offer_id: u64) {
        let matches_active = self
            .data_device_state
            .active_incoming_dnd
            .as_ref()
            .is_some_and(|active| active.offer_id == offer_id);
        if !matches_active {
            if !self
                .data_device_state
                .dropped_dnd_offers
                .contains_key(&offer_id)
            {
                self.serializer
                    .writer()
                    .send(SendType::Object(Request::Data(
                        DataRequest::DestinationRequest(DataDestinationRequest::DnDCancel {
                            offer_id,
                        }),
                    )));
            }
            return;
        }
        let active = self.data_device_state.active_incoming_dnd.take().unwrap();
        let has_live_offers = {
            let mut offer_state = active.offer_state.lock().unwrap();
            offer_state.dropped = true;
            offer_state.dropped_with_ask = offer_state.host_selected_action == DndAction::Ask;
            if offer_state.live_offer_count > 0 {
                true
            } else {
                offer_state.active = false;
                false
            }
        };

        if has_live_offers {
            active.for_entered_devices(|device| {
                device.drop();
                device.leave();
            });
            self.data_device_state.dropped_dnd_offers.insert(
                offer_id,
                DroppedDndOffer {
                    offer_state: active.offer_state,
                    offers: active.offers,
                },
            );
        } else {
            active.for_entered_devices(WlDataDevice::leave);
            self.serializer
                .writer()
                .send(SendType::Object(Request::Data(
                    DataRequest::DestinationRequest(DataDestinationRequest::DnDCancel { offer_id }),
                )));
        }

        if let Some(active_source) = self.data_device_state.active_dnd_source.take() {
            self.data_device_state
                .dropped_dnd_sources
                .insert(active_source.id, active_source.source);
        }
        self.release_pressed_buttons_and_unset_dnd_grab();
    }

    pub(crate) fn handle_dnd_offer_source_actions(
        &mut self,
        offer_id: u64,
        actions: u32,
    ) -> Result<()> {
        let actions: DndAction = actions
            .try_into()
            .map_err(|()| anyhow!("invalid dnd source actions"))
            .location(loc!())?;
        let Some((offer_state, offers)) = self.data_device_state.offers_for_id(offer_id) else {
            return Ok(());
        };
        offer_state.lock().unwrap().source_actions = actions;
        for offer in offers {
            if offer.version() >= wl_data_offer::EVT_SOURCE_ACTIONS_SINCE {
                offer.source_actions(actions);
            }
        }
        Ok(())
    }

    pub(crate) fn handle_dnd_offer_selected_action(
        &mut self,
        offer_id: u64,
        action: u32,
    ) -> Result<()> {
        let action: DndAction = action
            .try_into()
            .map_err(|()| anyhow!("invalid dnd selected action"))
            .location(loc!())?;
        if !is_single_dnd_action(action) {
            bail!("dnd selected action {action:?} must be a single action");
        }
        let Some((offer_state, offers)) = self.data_device_state.offers_for_id(offer_id) else {
            return Ok(());
        };
        let dropped = {
            let mut offer_state = offer_state.lock().unwrap();
            offer_state.host_selected_action = action;
            offer_state.post_drop_actions_pending = false;
            offer_state.dropped
        };
        // Per wayland.xml, `wl_data_offer.action` must not be emitted after
        // `wl_data_device.drop`.
        if !dropped {
            for offer in offers {
                if offer.version() >= wl_data_offer::EVT_ACTION_SINCE {
                    offer.action(action);
                }
            }
        }
        Ok(())
    }

    pub(crate) fn handle_dnd_source_target(&self, source_id: u64, mime_type: Option<String>) {
        if let Some(source) = self.data_device_state.dnd_source_by_id(source_id)
            && source_is_alive(source)
        {
            source.target(mime_type);
        }
    }

    pub(crate) fn handle_dnd_source_action(&self, source_id: u64, action: u32) -> Result<()> {
        let action: DndAction = action
            .try_into()
            .map_err(|()| anyhow!("invalid dnd source action"))
            .location(loc!())?;
        if !is_single_dnd_action(action) {
            bail!("dnd source action {action:?} must be a single action");
        }
        if let Some(source) = self.data_device_state.dnd_source_by_id(source_id)
            && source_is_alive(source)
            && source.version() >= wl_data_source::EVT_ACTION_SINCE
        {
            source.action(action);
        }
        Ok(())
    }

    pub(crate) fn handle_dnd_source_drop_performed(&mut self, source_id: u64) {
        if let Some(active) = self
            .data_device_state
            .active_dnd_source
            .take_if(|active| active.id == source_id)
        {
            if source_is_alive(&active.source)
                && active.source.version() >= wl_data_source::EVT_DND_DROP_PERFORMED_SINCE
            {
                active.source.dnd_drop_performed();
            }
            self.data_device_state
                .dropped_dnd_sources
                .insert(active.id, active.source);
            if self.data_device_state.active_incoming_dnd.is_none() {
                self.release_pressed_buttons_and_unset_dnd_grab();
            }
        } else if let Some(source) = self.data_device_state.dropped_dnd_sources.get(&source_id)
            && source_is_alive(source)
            && source.version() >= wl_data_source::EVT_DND_DROP_PERFORMED_SINCE
        {
            source.dnd_drop_performed();
        }
    }

    pub(crate) fn handle_dnd_source_finished_or_cancelled(
        &mut self,
        source_id: u64,
        finished: bool,
    ) {
        let (source, was_undropped) = if let Some(active) = self
            .data_device_state
            .active_dnd_source
            .take_if(|active| active.id == source_id)
        {
            (active.source, true)
        } else if let Some(source) = self
            .data_device_state
            .dropped_dnd_sources
            .remove(&source_id)
        {
            (source, false)
        } else {
            return;
        };

        if source_is_alive(&source) {
            if finished {
                if source.version() >= wl_data_source::EVT_DND_FINISHED_SINCE {
                    source.dnd_finished();
                }
            } else {
                source.cancelled();
            }
        }
        if was_undropped && self.data_device_state.active_incoming_dnd.is_none() {
            self.release_pressed_buttons_and_unset_dnd_grab();
        }
    }

    pub(crate) fn reset_dnd_state(&mut self) {
        if let Some(active) = self.data_device_state.active_dnd_source.take()
            && source_is_alive(&active.source)
        {
            active.source.cancelled();
        }
        for (_, source) in self.data_device_state.dropped_dnd_sources.drain() {
            if source_is_alive(&source) {
                source.cancelled();
            }
        }
        self.leave_active_incoming_dnd();
        for (_, dropped) in self.data_device_state.dropped_dnd_offers.drain() {
            dropped.offer_state.lock().unwrap().active = false;
        }
        // Clear `pending_focus` before unsetting either DnD grab so disconnect
        // or reconnect racing ahead of a host `Leave` does not synthesize a
        // spurious `wl_pointer.enter`.
        let internal_dnd_grab_active = self.is_internal_dnd_grab_active();
        if (internal_dnd_grab_active || self.data_device_state.proxy_dnd_grab_active)
            && let Some(pointer) = self.seat.get_pointer()
        {
            let time = InputTime::from_millis(self.start_time.elapsed().as_millis() as u32);
            pointer.motion(
                self,
                None,
                &MotionEvent {
                    location: pointer.current_location(),
                    serial: SERIAL_COUNTER.next_serial(),
                    time,
                },
            );
            if internal_dnd_grab_active {
                pointer.unset_grab(self, SERIAL_COUNTER.next_serial(), time);
            }
        }
        self.release_pressed_buttons_and_unset_dnd_grab();
        if let Some(session) = self.session.as_mut() {
            session.pending_receive_pipes.clear();
        }
    }
}

impl GlobalDispatch<WlDataDeviceManager, ()> for WprsServerState {
    fn bind(
        _state: &mut Self,
        _handle: &DisplayHandle,
        _client: &Client,
        resource: New<WlDataDeviceManager>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl Dispatch<WlDataDeviceManager, ()> for WprsServerState {
    fn request(
        state: &mut Self,
        client: &Client,
        _resource: &WlDataDeviceManager,
        request: wl_data_device_manager::Request,
        _data: &(),
        dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            wl_data_device_manager::Request::CreateDataSource { id } => {
                data_init.init(id, DataSourceUserData::new());
            },
            wl_data_device_manager::Request::GetDataDevice { id, seat: wl_seat } => {
                let device = data_init.init(
                    id,
                    DataDeviceUserData {
                        wl_seat: wl_seat.clone(),
                    },
                );
                if Seat::<Self>::from_resource(&wl_seat).is_some_and(|s| s == state.seat) {
                    state.data_device_state.devices.push(device.downgrade());
                    if state.data_device_state.clipboard_focus.as_ref() == Some(client) {
                        if matches!(
                            &state.data_device_state.clipboard_selection,
                            Some(ClipboardSelection::Client(source)) if !source_is_alive(source)
                        ) {
                            state.data_device_state.clipboard_selection = None;
                        }
                        WprsDataDeviceState::send_clipboard_to_device(
                            dh,
                            &device,
                            &client.id(),
                            state.data_device_state.clipboard_selection.as_ref(),
                        );
                    }
                } else {
                    error!(
                        ?client,
                        ?device,
                        "Unmanaged seat given to a wl_data_device."
                    );
                }
            },
            _ => unreachable!(),
        }
    }
}

impl Dispatch<WlDataSource, DataSourceUserData> for WprsServerState {
    fn request(
        state: &mut Self,
        _client: &Client,
        resource: &WlDataSource,
        request: wl_data_source::Request,
        data: &DataSourceUserData,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            wl_data_source::Request::Offer { mime_type } => {
                data.inner.lock().unwrap().mime_types.push(mime_type);
            },
            wl_data_source::Request::SetActions { dnd_actions } => match dnd_actions {
                WEnum::Value(dnd_actions) => {
                    data.inner.lock().unwrap().dnd_actions = dnd_actions;
                },
                WEnum::Unknown(action) => {
                    error!("Unknown dnd_action: {action:?}");
                },
            },
            wl_data_source::Request::Destroy => {
                data.alive.store(false, Ordering::Release);
                state.on_data_source_destroyed(resource);
            },
            _ => unreachable!(),
        }
    }

    fn destroyed(
        state: &mut Self,
        _client: ClientId,
        resource: &WlDataSource,
        data: &DataSourceUserData,
    ) {
        data.alive.store(false, Ordering::Release);
        state.on_data_source_destroyed(resource);
    }
}

impl Dispatch<WlDataDevice, DataDeviceUserData> for WprsServerState {
    fn request(
        state: &mut Self,
        client: &Client,
        resource: &WlDataDevice,
        request: wl_data_device::Request,
        data: &DataDeviceUserData,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        if Seat::<Self>::from_resource(&data.wl_seat).is_none_or(|s| s != state.seat) {
            return;
        }

        match request {
            wl_data_device::Request::StartDrag {
                source,
                origin,
                icon,
                serial,
            } => {
                state.handle_start_drag(resource, source, origin, icon, Serial::from(serial));
            },
            wl_data_device::Request::SetSelection { source, .. } => {
                let has_focus = state
                    .seat
                    .get_keyboard()
                    .is_some_and(|kbd| kbd.client_of_object_has_focus(&resource.id()));
                if !has_focus {
                    debug!(?client, "denying setting selection by a non-focused client");
                    return;
                }
                state.set_client_clipboard_selection(source);
            },
            wl_data_device::Request::Release => {
                state
                    .data_device_state
                    .devices
                    .retain(|weak| weak.id() != resource.id());
            },
            _ => unreachable!(),
        }
    }

    fn destroyed(
        state: &mut Self,
        _client: ClientId,
        resource: &WlDataDevice,
        _data: &DataDeviceUserData,
    ) {
        state
            .data_device_state
            .devices
            .retain(|weak| weak.id() != resource.id());
    }
}

#[cfg(test)]
#[path = "data_device_tests.rs"]
mod tests;

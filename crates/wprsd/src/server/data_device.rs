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

/// `wl_data_device_manager` v3, `zwp_primary_selection_device_manager_v1`,
/// `ext_data_control_manager_v1`, and `zwlr_data_control_manager_v1`
/// implementation for `wprsd` supporting unified clipboard/primary selection
/// and transparent 1:1 proxied Wayland drag-and-drop through `wprsc` and the
/// host compositor.
use std::collections::HashMap;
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
use smithay::input::pointer::PointerHandle;
use smithay::input::pointer::PointerInnerHandle;
use smithay::input::pointer::RelativeMotionEvent;
use smithay::reexports::wayland_protocols::ext::data_control::v1::server::ext_data_control_device_v1;
use smithay::reexports::wayland_protocols::ext::data_control::v1::server::ext_data_control_device_v1::ExtDataControlDeviceV1;
use smithay::reexports::wayland_protocols::ext::data_control::v1::server::ext_data_control_manager_v1;
use smithay::reexports::wayland_protocols::ext::data_control::v1::server::ext_data_control_manager_v1::ExtDataControlManagerV1;
use smithay::reexports::wayland_protocols::ext::data_control::v1::server::ext_data_control_offer_v1;
use smithay::reexports::wayland_protocols::ext::data_control::v1::server::ext_data_control_offer_v1::ExtDataControlOfferV1;
use smithay::reexports::wayland_protocols::ext::data_control::v1::server::ext_data_control_source_v1;
use smithay::reexports::wayland_protocols::ext::data_control::v1::server::ext_data_control_source_v1::ExtDataControlSourceV1;
use smithay::reexports::wayland_protocols::wp::primary_selection::zv1::server::zwp_primary_selection_device_manager_v1;
use smithay::reexports::wayland_protocols::wp::primary_selection::zv1::server::zwp_primary_selection_device_manager_v1::ZwpPrimarySelectionDeviceManagerV1;
use smithay::reexports::wayland_protocols::wp::primary_selection::zv1::server::zwp_primary_selection_device_v1;
use smithay::reexports::wayland_protocols::wp::primary_selection::zv1::server::zwp_primary_selection_device_v1::ZwpPrimarySelectionDeviceV1;
use smithay::reexports::wayland_protocols::wp::primary_selection::zv1::server::zwp_primary_selection_offer_v1;
use smithay::reexports::wayland_protocols::wp::primary_selection::zv1::server::zwp_primary_selection_offer_v1::ZwpPrimarySelectionOfferV1;
use smithay::reexports::wayland_protocols::wp::primary_selection::zv1::server::zwp_primary_selection_source_v1;
use smithay::reexports::wayland_protocols::wp::primary_selection::zv1::server::zwp_primary_selection_source_v1::ZwpPrimarySelectionSourceV1;
use smithay::reexports::wayland_protocols::xdg::toplevel_drag::v1::server::xdg_toplevel_drag_manager_v1;
use smithay::reexports::wayland_protocols::xdg::toplevel_drag::v1::server::xdg_toplevel_drag_manager_v1::XdgToplevelDragManagerV1;
use smithay::reexports::wayland_protocols_wlr::data_control::v1::server::zwlr_data_control_device_v1;
use smithay::reexports::wayland_protocols_wlr::data_control::v1::server::zwlr_data_control_device_v1::ZwlrDataControlDeviceV1;
use smithay::reexports::wayland_protocols_wlr::data_control::v1::server::zwlr_data_control_manager_v1;
use smithay::reexports::wayland_protocols_wlr::data_control::v1::server::zwlr_data_control_manager_v1::ZwlrDataControlManagerV1;
use smithay::reexports::wayland_protocols_wlr::data_control::v1::server::zwlr_data_control_offer_v1;
use smithay::reexports::wayland_protocols_wlr::data_control::v1::server::zwlr_data_control_offer_v1::ZwlrDataControlOfferV1;
use smithay::reexports::wayland_protocols_wlr::data_control::v1::server::zwlr_data_control_source_v1;
use smithay::reexports::wayland_protocols_wlr::data_control::v1::server::zwlr_data_control_source_v1::ZwlrDataControlSourceV1;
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
use smithay::utils::Logical;
use smithay::utils::Point;
use smithay::utils::SERIAL_COUNTER;
use smithay::utils::Serial;
use smithay::wayland::compositor;
use smithay::wayland::selection::data_device::DND_ICON_ROLE;
use smithay::wayland::selection::data_device::default_action_chooser;

use wprs_protocol::file_dnd;
use wprs_protocol::prelude::*;
use wprs_protocol::selection::ApplyPeerOutcome;
use wprs_protocol::selection::ClearOutcome;
use wprs_protocol::selection::SelectionCoordinator;
use wprs_protocol::selection::SelectionOwner;
use wprs_protocol::selection::SetLocalOutcome;
use wprs_protocol::serialization::Request;
use wprs_protocol::serialization::SendType;
use wprs_protocol::serialization::wayland::ClientSurface;
use wprs_protocol::serialization::wayland::DataDestinationRequest;
use wprs_protocol::serialization::wayland::DataRequest;
use wprs_protocol::serialization::wayland::DataSourceRequest;
use wprs_protocol::serialization::wayland::DragEnter;
use wprs_protocol::serialization::wayland::SelectionId;
use wprs_protocol::serialization::wayland::SelectionKind;
use wprs_protocol::serialization::wayland::SourceMetadata;
use wprs_protocol::serialization::wayland::StartDrag;
use wprs_protocol::serialization::wayland::WlSurfaceId;
use wprs_protocol::selection;
use wprs_protocol::serialization::ClientId as WireClientId;
use crate::server::WprsServerState;
use crate::server::dnd_lifecycle::DndEnterDecision;
use crate::server::dnd_lifecycle::ServerDndGrabState;
use crate::server::dnd_lifecycle::StartDragDecision;
use crate::server::dnd_lifecycle::StartInternalDragDecision;
use crate::proto_conv::ClientSurfaceExt;
use crate::proto_conv::IntoSmithay;
use crate::proto_conv::ClientIdExt;
use crate::serial_map::SerialKind;

#[derive(Debug)]
struct DataSourceInner {
    mime_types: Vec<String>,
    dnd_actions: DndAction,
    actions_set: bool,
    used_for_selection: bool,
    used_for_drag: bool,
    toplevel_drag_manager: Option<Weak<XdgToplevelDragManagerV1>>,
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
                actions_set: false,
                used_for_selection: false,
                used_for_drag: false,
                toplevel_drag_manager: None,
            }),
            alive: AtomicBool::new(true),
        }
    }
}

#[derive(Debug)]
pub struct PrimarySourceUserData {
    mime_types: Mutex<Vec<String>>,
    alive: AtomicBool,
}

impl PrimarySourceUserData {
    fn new() -> Self {
        Self {
            mime_types: Mutex::new(Vec::new()),
            alive: AtomicBool::new(true),
        }
    }
}

#[derive(Debug)]
struct DataControlSourceInner {
    mime_types: Vec<String>,
    used: bool,
}

#[derive(Debug)]
pub struct DataControlSourceUserData {
    inner: Mutex<DataControlSourceInner>,
    alive: AtomicBool,
}

impl DataControlSourceUserData {
    fn new() -> Self {
        Self {
            inner: Mutex::new(DataControlSourceInner {
                mime_types: Vec::new(),
                used: false,
            }),
            alive: AtomicBool::new(true),
        }
    }

    fn is_alive(&self) -> bool {
        self.alive.load(Ordering::Acquire)
    }

    fn mark_used(&self) -> bool {
        let mut guard = self.inner.lock().unwrap();
        if guard.used {
            false
        } else {
            guard.used = true;
            true
        }
    }

    fn mime_types(&self) -> Vec<String> {
        self.inner.lock().unwrap().mime_types.clone()
    }

    fn contains_mime(&self, mime_type: &str) -> bool {
        self.inner
            .lock()
            .unwrap()
            .mime_types
            .iter()
            .any(|m| m == mime_type)
    }
}

#[derive(Debug)]
pub struct DataDeviceUserData {
    wl_seat: WlSeat,
}

#[derive(Debug)]
pub struct PrimaryDeviceUserData {
    wl_seat: WlSeat,
}

#[derive(Debug)]
pub struct DataControlDeviceUserData {
    wl_seat: WlSeat,
}

fn source_is_alive(source: &WlDataSource) -> bool {
    source
        .data::<DataSourceUserData>()
        .is_some_and(|data| data.alive.load(Ordering::Acquire))
}

pub(crate) fn data_source_is_alive(source: &WlDataSource) -> bool {
    source_is_alive(source)
}

/// Claims `source` for `xdg_toplevel_drag_v1` if it has not already been used
/// for selection, drag-and-drop, or another toplevel drag.
pub(crate) fn claim_data_source_for_toplevel_drag(
    source: &WlDataSource,
    manager: &XdgToplevelDragManagerV1,
) -> bool {
    let Some(data) = source.data::<DataSourceUserData>() else {
        return false;
    };
    let mut guard = data.inner.lock().unwrap();
    if guard.used_for_selection || guard.used_for_drag || guard.toplevel_drag_manager.is_some() {
        return false;
    }
    guard.toplevel_drag_manager = Some(manager.downgrade());
    true
}

enum SelectionSourceClaimError {
    ToplevelDrag(Option<XdgToplevelDragManagerV1>),
    InvalidSource,
}

fn mark_data_source_used_for_selection(
    source: &WlDataSource,
) -> std::result::Result<(), SelectionSourceClaimError> {
    let Some(data) = source.data::<DataSourceUserData>() else {
        return Ok(());
    };
    let mut guard = data.inner.lock().unwrap();
    if let Some(manager) = &guard.toplevel_drag_manager {
        return Err(SelectionSourceClaimError::ToplevelDrag(
            manager.upgrade().ok().filter(Resource::is_alive),
        ));
    }
    if guard.actions_set || guard.used_for_drag {
        return Err(SelectionSourceClaimError::InvalidSource);
    }
    guard.used_for_selection = true;
    Ok(())
}

fn mark_data_source_used_for_drag(source: &WlDataSource) -> bool {
    let Some(data) = source.data::<DataSourceUserData>() else {
        return true;
    };
    let mut guard = data.inner.lock().unwrap();
    if guard.used_for_drag || guard.used_for_selection {
        return false;
    }
    guard.used_for_drag = true;
    true
}

fn primary_source_is_alive(source: &ZwpPrimarySelectionSourceV1) -> bool {
    source
        .data::<PrimarySourceUserData>()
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

fn primary_source_mime_types(source: &ZwpPrimarySelectionSourceV1) -> Vec<String> {
    source
        .data::<PrimarySourceUserData>()
        .map(|data| data.mime_types.lock().unwrap().clone())
        .unwrap_or_default()
}

fn primary_source_contains_mime(source: &ZwpPrimarySelectionSourceV1, mime_type: &str) -> bool {
    source.data::<PrimarySourceUserData>().is_some_and(|data| {
        data.mime_types
            .lock()
            .unwrap()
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

/// Remote Wayland client selection source handle for either clipboard or
/// primary selection.
#[derive(Debug, Clone, Eq, PartialEq)]
pub(crate) enum ClientSelectionSource {
    Clipboard(WlDataSource),
    Primary(ZwpPrimarySelectionSourceV1),
    ExtDataControl(ExtDataControlSourceV1),
    WlrDataControl(ZwlrDataControlSourceV1),
}

impl ClientSelectionSource {
    pub(crate) fn is_alive(&self) -> bool {
        match self {
            Self::Clipboard(source) => source_is_alive(source),
            Self::Primary(source) => primary_source_is_alive(source),
            Self::ExtDataControl(source) => source
                .data::<DataControlSourceUserData>()
                .is_some_and(DataControlSourceUserData::is_alive),
            Self::WlrDataControl(source) => source
                .data::<DataControlSourceUserData>()
                .is_some_and(DataControlSourceUserData::is_alive),
        }
    }

    pub(crate) fn mime_types(&self) -> Vec<String> {
        match self {
            Self::Clipboard(source) => source_metadata(source).mime_types,
            Self::Primary(source) => primary_source_mime_types(source),
            Self::ExtDataControl(source) => source
                .data::<DataControlSourceUserData>()
                .map(DataControlSourceUserData::mime_types)
                .unwrap_or_default(),
            Self::WlrDataControl(source) => source
                .data::<DataControlSourceUserData>()
                .map(DataControlSourceUserData::mime_types)
                .unwrap_or_default(),
        }
    }

    fn contains_mime(&self, mime_type: &str) -> bool {
        match self {
            Self::Clipboard(source) => source_contains_mime(source, mime_type),
            Self::Primary(source) => primary_source_contains_mime(source, mime_type),
            Self::ExtDataControl(source) => source
                .data::<DataControlSourceUserData>()
                .is_some_and(|data| data.contains_mime(mime_type)),
            Self::WlrDataControl(source) => source
                .data::<DataControlSourceUserData>()
                .is_some_and(|data| data.contains_mime(mime_type)),
        }
    }

    pub(crate) fn send(&self, mime_type: String, fd: OwnedFd) {
        match self {
            Self::Clipboard(source) => source.send(mime_type, fd.as_fd()),
            Self::Primary(source) => source.send(mime_type, fd.as_fd()),
            Self::ExtDataControl(source) => source.send(mime_type, fd.as_fd()),
            Self::WlrDataControl(source) => source.send(mime_type, fd.as_fd()),
        }
    }

    fn cancelled(&self) {
        match self {
            Self::Clipboard(source) => source.cancelled(),
            Self::Primary(source) => source.cancelled(),
            Self::ExtDataControl(source) => source.cancelled(),
            Self::WlrDataControl(source) => source.cancelled(),
        }
    }
}

#[derive(Debug, Clone)]
enum SelectionOfferSource {
    Client(ClientSelectionSource),
    Peer {
        selection_id: SelectionId,
        mime_types: Vec<String>,
    },
}

impl SelectionOfferSource {
    fn mime_types(&self) -> Vec<String> {
        match self {
            Self::Client(source) => source.mime_types(),
            Self::Peer { mime_types, .. } => mime_types.clone(),
        }
    }

    fn contains_mime(&self, mime_type: &str) -> bool {
        match self {
            Self::Client(source) => source.contains_mime(mime_type),
            Self::Peer { mime_types, .. } => mime_types.iter().any(|m| m == mime_type),
        }
    }
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
enum SelectionOfferProtocol {
    DataOffer,
    PrimarySelection,
    ExtDataControl,
    WlrDataControl,
}

struct SelectionOfferData {
    protocol: SelectionOfferProtocol,
    kind: SelectionKind,
    source: SelectionOfferSource,
}

impl ObjectData<WprsServerState> for SelectionOfferData {
    #[instrument(skip_all, level = "debug")]
    fn request(
        self: Arc<Self>,
        dh: &Handle,
        state: &mut WprsServerState,
        client_id: ClientId,
        msg: Message<ObjectId, OwnedFd>,
    ) -> Option<Arc<dyn ObjectData<WprsServerState>>> {
        let dh = DisplayHandle::from(dh.clone());
        let (mime_type, fd) = match self.protocol {
            SelectionOfferProtocol::DataOffer => {
                let Ok((_offer, wl_data_offer::Request::Receive { mime_type, fd })) =
                    WlDataOffer::parse_request(&dh, msg)
                else {
                    return None;
                };
                (mime_type, fd)
            },
            SelectionOfferProtocol::PrimarySelection => {
                let Ok((
                    _offer,
                    zwp_primary_selection_offer_v1::Request::Receive { mime_type, fd },
                )) = ZwpPrimarySelectionOfferV1::parse_request(&dh, msg)
                else {
                    return None;
                };
                (mime_type, fd)
            },
            SelectionOfferProtocol::ExtDataControl => {
                let Ok((_offer, ext_data_control_offer_v1::Request::Receive { mime_type, fd })) =
                    ExtDataControlOfferV1::parse_request(&dh, msg)
                else {
                    return None;
                };
                (mime_type, fd)
            },
            SelectionOfferProtocol::WlrDataControl => {
                let Ok((_offer, zwlr_data_control_offer_v1::Request::Receive { mime_type, fd })) =
                    ZwlrDataControlOfferV1::parse_request(&dh, msg)
                else {
                    return None;
                };
                (mime_type, fd)
            },
        };

        let is_data_control = matches!(
            self.protocol,
            SelectionOfferProtocol::ExtDataControl | SelectionOfferProtocol::WlrDataControl
        );
        if !is_data_control
            && state
                .data_device_state
                .selection_focus
                .as_ref()
                .map(Client::id)
                != Some(client_id)
        {
            debug!(
                "Denying {:?} offer receive from unfocused client.",
                self.kind
            );
            return None;
        }

        if !self.source.contains_mime(&mime_type) {
            debug!(
                "Denying {:?} offer receive for unknown mime type {mime_type:?}.",
                self.kind
            );
            return None;
        }

        match &self.source {
            SelectionOfferSource::Client(source) => {
                let is_active = matches!(
                    state.data_device_state.selection.slot(self.kind),
                    SelectionOwner::Local { handle, .. } if handle == source
                );
                if is_active && source.is_alive() {
                    source.send(mime_type, fd);
                }
            },
            SelectionOfferSource::Peer { selection_id, .. } => {
                state.request_host_selection_read(self.kind, *selection_id, mime_type, fd);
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
    mime_types: Vec<String>,
    /// Set once `DnDDropPerformed` arrives and the pointer drag grab has ended.
    dropped: bool,
    has_file_uri_mime: bool,
}

/// Bounded per-MIME staging slot for pre-drop `wl_data_offer.receive` pipes
/// requested during hover (e.g., Chromium/Electron Ozone-Wayland `OnDragEnter`
/// prefetch) when `--allow-file-dnd` is enabled. Holds at most one `OwnedFd`
/// per [`file_dnd::FileDropMimeKind`] so zero host files are read or disclosed
/// before an explicit `wl_data_device.drop`.
#[derive(Debug, Default)]
struct PendingPreDropFileReceives {
    uri_list: Option<OwnedFd>,
    gnome_copied_files: Option<OwnedFd>,
}

impl PendingPreDropFileReceives {
    fn stage(&mut self, kind: file_dnd::FileDropMimeKind, fd: OwnedFd) -> bool {
        let slot = match kind {
            file_dnd::FileDropMimeKind::UriList => &mut self.uri_list,
            file_dnd::FileDropMimeKind::GnomeCopiedFiles => &mut self.gnome_copied_files,
        };
        slot.replace(fd).is_some()
    }

    fn take_all(&mut self) -> Vec<(&'static str, OwnedFd)> {
        let mut out = Vec::new();
        if let Some(fd) = self.uri_list.take() {
            out.push((file_dnd::MIME_URI_LIST, fd));
        }
        if let Some(fd) = self.gnome_copied_files.take() {
            out.push((file_dnd::MIME_GNOME_COPIED_FILES, fd));
        }
        out
    }

    fn clear(&mut self) {
        self.uri_list = None;
        self.gnome_copied_files = None;
    }
}

#[derive(Debug)]
struct DndOfferState {
    offer_id: u64,
    local_source_id: Option<u64>,
    mime_types: Vec<String>,
    source_actions: DndAction,
    host_selected_action: DndAction,
    destination_actions: DndAction,
    preferred_action: DndAction,
    destination_actions_pending: bool,
    active: bool,
    dropped: bool,
    accepted: bool,
    finished: bool,
    live_offer_count: usize,
    pending_pre_drop_file_receives: PendingPreDropFileReceives,
}

#[derive(Debug)]
struct ActiveIncomingDnd {
    offer_id: u64,
    surface: WlSurface,
    offer_state: Arc<Mutex<DndOfferState>>,
    offers: Vec<WlDataOffer>,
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
        let cancel_offer_id = {
            let mut offer_state = self.offer_state.lock().unwrap();
            offer_state.live_offer_count = offer_state.live_offer_count.saturating_sub(1);
            if offer_state.live_offer_count == 0 {
                offer_state.pending_pre_drop_file_receives.clear();
            }
            if offer_state.live_offer_count == 0
                && offer_state.dropped
                && !offer_state.finished
                && offer_state.active
            {
                offer_state.active = false;
                Some(offer_state.offer_id)
            } else {
                None
            }
        };
        if let Some(offer_id) = cancel_offer_id {
            state.data_device_state.dropped_dnd_offers.remove(&offer_id);
            state
                .serializer
                .writer()
                .send(SendType::Object(Request::Data(
                    DataRequest::DestinationRequest(DataDestinationRequest::DnDCancel { offer_id }),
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
                let req = {
                    let mut offer_state = self.offer_state.lock().unwrap();
                    if !offer_state.active {
                        None
                    } else {
                        let accepted_mime =
                            mime_type.filter(|m| offer_state.mime_types.contains(m));
                        offer_state.accepted = accepted_mime.is_some();
                        Some(DataDestinationRequest::DnDAcceptMimeType {
                            offer_id: offer_state.offer_id,
                            mime_type: accepted_mime,
                        })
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
            wl_data_offer::Request::Receive { mime_type, fd } => {
                let file_dnd_enabled = state
                    .session
                    .as_ref()
                    .is_some_and(|session| session.file_dnd_enabled);
                let file_mime_kind = file_dnd_enabled
                    .then(|| file_dnd::file_dnd_mime_kind(&mime_type))
                    .flatten();
                let active_local_source_id = state
                    .data_device_state
                    .active_dnd_source
                    .as_ref()
                    .filter(|active| {
                        source_is_alive(&active.source) && active.mime_types.contains(&mime_type)
                    })
                    .map(|active| active.id);
                let mut fd = Some(fd);
                let target = {
                    let mut offer_state = self.offer_state.lock().unwrap();
                    if offer_state.active && offer_state.mime_types.contains(&mime_type) {
                        let same_host_short_circuit = offer_state.local_source_id.is_some()
                            && offer_state.local_source_id == active_local_source_id;
                        if !same_host_short_circuit
                            && let Some(mime_kind) = file_mime_kind
                            && !offer_state.dropped
                        {
                            let replaced = offer_state
                                .pending_pre_drop_file_receives
                                .stage(mime_kind, fd.take().expect("fd present"));
                            debug!(
                                offer_id = offer_state.offer_id,
                                %mime_type,
                                replaced,
                                "Deferring pre-drop file-URI wl_data_offer.receive until drop."
                            );
                            None
                        } else {
                            Some((offer_state.offer_id, same_host_short_circuit))
                        }
                    } else {
                        None
                    }
                };
                if let (Some((offer_id, same_host_short_circuit)), Some(fd)) = (target, fd) {
                    if same_host_short_circuit
                        && let Some(active) = &state.data_device_state.active_dnd_source
                    {
                        active.source.send(mime_type, fd.as_fd());
                    } else {
                        state.request_host_dnd_transfer(offer_id, mime_type, fd);
                    }
                }
            },
            wl_data_offer::Request::Destroy => {
                self.on_destroy(state);
            },
            wl_data_offer::Request::Finish => {
                let finish_offer_id = {
                    let mut offer_state = self.offer_state.lock().unwrap();
                    if !offer_state.active {
                        offer.post_error(
                            wl_data_offer::Error::InvalidFinish,
                            "Cannot finish a data offer that is no longer active.",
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
                    // Allow synchronous post-drop `set_actions(Move/Copy)` +
                    // `finish()` in a single client flush (e.g., Dolphin `Ask`
                    // popup) before the host compositor's `DnDActionSelected`
                    // reply completes its round trip, while still rejecting
                    // post-drop `set_actions(None, None)` + `finish()`.
                    let effective_action = if !offer_state.destination_actions_pending
                        && !offer_state.host_selected_action.is_empty()
                    {
                        offer_state.host_selected_action
                    } else {
                        default_action_chooser(
                            offer_state.source_actions & offer_state.destination_actions,
                            offer_state.preferred_action,
                        )
                    };
                    if effective_action.is_empty() || effective_action == DndAction::Ask {
                        offer.post_error(
                            wl_data_offer::Error::InvalidFinish,
                            "Cannot finish a data offer with no valid action.",
                        );
                        return None;
                    }
                    offer_state.finished = true;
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
                if !is_single_dnd_action(preferred_action) {
                    offer.post_error(
                        wl_data_offer::Error::InvalidAction,
                        "Invalid preferred action.",
                    );
                    return None;
                }
                let req = {
                    let mut offer_state = self.offer_state.lock().unwrap();
                    if !offer_state.active {
                        None
                    } else {
                        offer_state.destination_actions = dnd_actions;
                        offer_state.preferred_action = preferred_action;
                        offer_state.destination_actions_pending = true;
                        Some(DataDestinationRequest::DnDSetDestinationActions {
                            offer_id: offer_state.offer_id,
                            dnd_actions: dnd_actions.into(),
                            preferred_action: preferred_action.into(),
                        })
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
}

impl ProxyDndGrab {
    fn new(start_data: GrabStartData<WprsServerState>) -> Self {
        Self { start_data }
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
        _focus: Option<(
            <WprsServerState as SeatHandler>::PointerFocus,
            Point<f64, Logical>,
        )>,
        event: &MotionEvent,
    ) {
        handle.motion(data, None, event);
    }

    fn relative_motion(
        &mut self,
        _data: &mut WprsServerState,
        _handle: &mut PointerInnerHandle<'_, WprsServerState>,
        _focus: Option<(
            <WprsServerState as SeatHandler>::PointerFocus,
            Point<f64, Logical>,
        )>,
        _event: &RelativeMotionEvent,
    ) {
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

    fn unset(&mut self, _data: &mut WprsServerState) {
        // Grab lifetime is tracked strictly by `WprsDataDeviceState::dnd_grab`
        // so replacing an existing `ProxyDndGrab` during a new `start_drag`
        // cannot prematurely clear the active grab bit.
    }
}

pub struct WprsDataDeviceState {
    _manager_global: GlobalId,
    _primary_manager_global: GlobalId,
    _ext_data_control_manager_global: GlobalId,
    _wlr_data_control_manager_global: GlobalId,
    devices: Vec<Weak<WlDataDevice>>,
    primary_devices: Vec<Weak<ZwpPrimarySelectionDeviceV1>>,
    ext_data_control_devices: Vec<Weak<ExtDataControlDeviceV1>>,
    wlr_data_control_devices: Vec<Weak<ZwlrDataControlDeviceV1>>,
    selection_focus: Option<Client>,
    pub(crate) selection: SelectionCoordinator<ClientSelectionSource, ()>,
    next_source_id: u64,
    active_dnd_source: Option<ActiveDndSource>,
    active_incoming_dnd: Option<ActiveIncomingDnd>,
    active_internal_dnd_client: Option<Client>,
    active_internal_dnd_surface: Option<WlSurface>,
    dropped_dnd_offers: HashMap<u64, DroppedDndOffer>,
    dnd_grab: ServerDndGrabState<WlSurfaceId>,
}

impl WprsDataDeviceState {
    pub fn new(dh: &DisplayHandle) -> Self {
        let manager_global = dh.create_global::<WprsServerState, WlDataDeviceManager, _>(3, ());
        let primary_manager_global =
            dh.create_global::<WprsServerState, ZwpPrimarySelectionDeviceManagerV1, _>(1, ());
        let ext_data_control_manager_global =
            dh.create_global::<WprsServerState, ExtDataControlManagerV1, _>(1, ());
        let wlr_data_control_manager_global =
            dh.create_global::<WprsServerState, ZwlrDataControlManagerV1, _>(2, ());
        Self {
            _manager_global: manager_global,
            _primary_manager_global: primary_manager_global,
            _ext_data_control_manager_global: ext_data_control_manager_global,
            _wlr_data_control_manager_global: wlr_data_control_manager_global,
            devices: Vec::new(),
            primary_devices: Vec::new(),
            ext_data_control_devices: Vec::new(),
            wlr_data_control_devices: Vec::new(),
            selection_focus: None,
            selection: SelectionCoordinator::new(),
            next_source_id: 1,
            active_dnd_source: None,
            active_incoming_dnd: None,
            active_internal_dnd_client: None,
            active_internal_dnd_surface: None,
            dropped_dnd_offers: HashMap::new(),
            dnd_grab: ServerDndGrabState::new(),
        }
    }

    pub fn is_proxy_dnd_grab_active(&self) -> bool {
        self.dnd_grab.is_proxy_grab_active()
    }

    pub(crate) fn has_untargeted_internal_dnd(&self) -> bool {
        self.active_internal_dnd_client.is_some() && self.active_internal_dnd_surface.is_none()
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

    fn prune_dead_local_selection(&mut self, kind: SelectionKind) {
        let is_dead = matches!(
            self.selection.slot(kind),
            SelectionOwner::Local { handle, .. } if !handle.is_alive()
        );
        if is_dead {
            *self.selection.slot_mut(kind) = SelectionOwner::Empty;
        }
    }

    fn offer_source_for(&self, kind: SelectionKind) -> Option<SelectionOfferSource> {
        match self.selection.slot(kind) {
            SelectionOwner::Empty => None,
            SelectionOwner::Local { handle, .. } => {
                Some(SelectionOfferSource::Client(handle.clone()))
            },
            SelectionOwner::Peer {
                selection_id,
                mime_types,
                ..
            } => Some(SelectionOfferSource::Peer {
                selection_id: *selection_id,
                mime_types: mime_types.clone(),
            }),
        }
    }

    fn send_clipboard_to_device(
        dh: &DisplayHandle,
        device: &WlDataDevice,
        client_id: &ClientId,
        source: Option<&SelectionOfferSource>,
    ) {
        let Some(source) = source else {
            device.selection(None);
            return;
        };
        let Ok(offer_id) = dh.backend_handle().create_object::<WprsServerState>(
            client_id.clone(),
            WlDataOffer::interface(),
            device.version(),
            Arc::new(SelectionOfferData {
                protocol: SelectionOfferProtocol::DataOffer,
                kind: SelectionKind::Clipboard,
                source: source.clone(),
            }),
        ) else {
            return;
        };
        let Ok(offer) = WlDataOffer::from_id(dh, offer_id) else {
            return;
        };
        device.data_offer(&offer);
        for mime_type in source.mime_types() {
            offer.offer(mime_type);
        }
        device.selection(Some(&offer));
    }

    fn send_primary_to_device(
        dh: &DisplayHandle,
        device: &ZwpPrimarySelectionDeviceV1,
        client_id: &ClientId,
        source: Option<&SelectionOfferSource>,
    ) {
        let Some(source) = source else {
            device.selection(None);
            return;
        };
        let Ok(offer_id) = dh.backend_handle().create_object::<WprsServerState>(
            client_id.clone(),
            ZwpPrimarySelectionOfferV1::interface(),
            device.version(),
            Arc::new(SelectionOfferData {
                protocol: SelectionOfferProtocol::PrimarySelection,
                kind: SelectionKind::Primary,
                source: source.clone(),
            }),
        ) else {
            return;
        };
        let Ok(offer) = ZwpPrimarySelectionOfferV1::from_id(dh, offer_id) else {
            return;
        };
        device.data_offer(&offer);
        for mime_type in source.mime_types() {
            offer.offer(mime_type);
        }
        device.selection(Some(&offer));
    }

    fn send_ext_data_control_to_device(
        dh: &DisplayHandle,
        device: &ExtDataControlDeviceV1,
        client_id: &ClientId,
        kind: SelectionKind,
        source: Option<&SelectionOfferSource>,
    ) {
        let Some(source) = source else {
            match kind {
                SelectionKind::Clipboard => device.selection(None),
                SelectionKind::Primary => device.primary_selection(None),
            }
            return;
        };
        let Ok(offer_id) = dh.backend_handle().create_object::<WprsServerState>(
            client_id.clone(),
            ExtDataControlOfferV1::interface(),
            1,
            Arc::new(SelectionOfferData {
                protocol: SelectionOfferProtocol::ExtDataControl,
                kind,
                source: source.clone(),
            }),
        ) else {
            return;
        };
        let Ok(offer) = ExtDataControlOfferV1::from_id(dh, offer_id) else {
            return;
        };
        device.data_offer(&offer);
        for mime_type in source.mime_types() {
            offer.offer(mime_type);
        }
        match kind {
            SelectionKind::Clipboard => device.selection(Some(&offer)),
            SelectionKind::Primary => device.primary_selection(Some(&offer)),
        }
    }

    fn send_wlr_data_control_to_device(
        dh: &DisplayHandle,
        device: &ZwlrDataControlDeviceV1,
        client_id: &ClientId,
        kind: SelectionKind,
        source: Option<&SelectionOfferSource>,
    ) {
        if kind == SelectionKind::Primary
            && device.version() < zwlr_data_control_device_v1::EVT_PRIMARY_SELECTION_SINCE
        {
            return;
        }
        let Some(source) = source else {
            match kind {
                SelectionKind::Clipboard => device.selection(None),
                SelectionKind::Primary => device.primary_selection(None),
            }
            return;
        };
        let Ok(offer_id) = dh.backend_handle().create_object::<WprsServerState>(
            client_id.clone(),
            ZwlrDataControlOfferV1::interface(),
            1,
            Arc::new(SelectionOfferData {
                protocol: SelectionOfferProtocol::WlrDataControl,
                kind,
                source: source.clone(),
            }),
        ) else {
            return;
        };
        let Ok(offer) = ZwlrDataControlOfferV1::from_id(dh, offer_id) else {
            return;
        };
        device.data_offer(&offer);
        for mime_type in source.mime_types() {
            offer.offer(mime_type);
        }
        match kind {
            SelectionKind::Clipboard => device.selection(Some(&offer)),
            SelectionKind::Primary => device.primary_selection(Some(&offer)),
        }
    }

    fn send_selection_to_client_with_source(
        &mut self,
        dh: &DisplayHandle,
        target_id: &ClientId,
        kind: SelectionKind,
        source: Option<&SelectionOfferSource>,
    ) {
        match kind {
            SelectionKind::Clipboard => {
                self.devices.retain(|weak| {
                    let Ok(device) = weak.upgrade() else {
                        return false;
                    };
                    if dh
                        .get_client(device.id())
                        .is_ok_and(|c| c.id() == *target_id)
                    {
                        Self::send_clipboard_to_device(dh, &device, target_id, source);
                    }
                    true
                });
            },
            SelectionKind::Primary => {
                self.primary_devices.retain(|weak| {
                    let Ok(device) = weak.upgrade() else {
                        return false;
                    };
                    if dh
                        .get_client(device.id())
                        .is_ok_and(|c| c.id() == *target_id)
                    {
                        Self::send_primary_to_device(dh, &device, target_id, source);
                    }
                    true
                });
            },
        }
    }

    fn send_selection_to_focused_client_with_source(
        &mut self,
        dh: &DisplayHandle,
        kind: SelectionKind,
        source: Option<&SelectionOfferSource>,
    ) {
        let Some(focused_client) = self.selection_focus.clone() else {
            return;
        };
        self.send_selection_to_client_with_source(dh, &focused_client.id(), kind, source);
    }

    pub(crate) fn send_selection_to_focused_client(
        &mut self,
        dh: &DisplayHandle,
        kind: SelectionKind,
    ) {
        self.prune_dead_local_selection(kind);
        let source = self.offer_source_for(kind);
        self.send_selection_to_focused_client_with_source(dh, kind, source.as_ref());
    }

    #[instrument(skip_all, level = "debug")]
    pub(crate) fn broadcast_selection(&mut self, dh: &DisplayHandle, kind: SelectionKind) {
        self.prune_dead_local_selection(kind);
        let source = self.offer_source_for(kind);
        self.send_selection_to_focused_client_with_source(dh, kind, source.as_ref());

        self.ext_data_control_devices.retain(|weak| {
            let Ok(device) = weak.upgrade() else {
                return false;
            };
            if let Ok(client) = dh.get_client(device.id()) {
                Self::send_ext_data_control_to_device(
                    dh,
                    &device,
                    &client.id(),
                    kind,
                    source.as_ref(),
                );
            }
            true
        });
        self.wlr_data_control_devices.retain(|weak| {
            let Ok(device) = weak.upgrade() else {
                return false;
            };
            if let Ok(client) = dh.get_client(device.id()) {
                Self::send_wlr_data_control_to_device(
                    dh,
                    &device,
                    &client.id(),
                    kind,
                    source.as_ref(),
                );
            }
            true
        });
    }

    pub fn set_selection_focus(&mut self, dh: &DisplayHandle, client: Option<Client>) {
        if self.selection_focus != client {
            if let Some(previous) = self.selection_focus.take() {
                let previous_id = previous.id();
                for kind in SelectionKind::ALL {
                    self.send_selection_to_client_with_source(dh, &previous_id, kind, None);
                }
            }
            self.selection_focus = client;
            for kind in SelectionKind::ALL {
                self.send_selection_to_focused_client(dh, kind);
            }
        }
    }

    pub fn is_active_dnd_source_dropped(&self, source_id: u64) -> bool {
        self.active_dnd_source
            .as_ref()
            .is_some_and(|active| active.id == source_id && active.dropped)
    }

    pub fn active_dnd_source_client(&self, source_id: u64) -> Option<Client> {
        self.active_dnd_source
            .as_ref()
            .filter(|active| active.id == source_id)
            .and_then(|active| active.source.client())
    }

    pub fn request_client_dnd_send(
        &self,
        source_id: u64,
        mime_type: String,
        fd: OwnedFd,
    ) -> Result<()> {
        let Some(active) = &self.active_dnd_source else {
            bail!("no active DnD source for id {source_id}");
        };
        if active.id != source_id {
            bail!(
                "stale DnD send request for source {source_id} (active is {})",
                active.id
            );
        }
        if !source_is_alive(&active.source) {
            bail!("active DnD source {source_id} is no longer alive");
        }
        active.source.send(mime_type, fd.as_fd());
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

impl WprsServerState {
    fn install_proxy_dnd_grab(&mut self, start_data: GrabStartData<Self>, serial: Serial) {
        let Some(pointer) = self.seat.get_pointer() else {
            return;
        };
        pointer.set_grab(self, ProxyDndGrab::new(start_data), serial, Focus::Clear);
    }

    fn release_dnd_grab_with_buttons(&mut self, pressed_buttons: Vec<u32>) {
        let Some(pointer) = self.seat.get_pointer() else {
            return;
        };
        let time = InputTime::from_millis(self.start_time.elapsed().as_millis() as u32);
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
        pointer.motion(
            self,
            None,
            &MotionEvent {
                location: pointer.current_location(),
                serial: SERIAL_COUNTER.next_serial(),
                time,
            },
        );
        pointer.unset_grab(self, SERIAL_COUNTER.next_serial(), time);
    }

    fn release_pressed_buttons_and_unset_dnd_grab(&mut self) {
        let pressed_buttons = self
            .session
            .as_mut()
            .map(|session| session.seat_focus.take_pressed_buttons())
            .unwrap_or_default();
        self.release_dnd_grab_with_buttons(pressed_buttons);
    }

    fn leave_active_incoming_dnd(&mut self) {
        if let Some(active) = self.data_device_state.active_incoming_dnd.take() {
            {
                let mut offer_state = active.offer_state.lock().unwrap();
                offer_state.active = false;
                offer_state.pending_pre_drop_file_receives.clear();
            }
            self.data_device_state
                .for_client_devices(&active.surface.id(), WlDataDevice::leave);
        }
        if let Some(surface) = self.data_device_state.active_internal_dnd_surface.take() {
            self.data_device_state
                .for_client_devices(&surface.id(), WlDataDevice::leave);
        }
    }

    pub(crate) fn finish_internal_dnd(&mut self) {
        let decision = self.data_device_state.dnd_grab.on_finish_internal_drag();
        self.data_device_state.active_internal_dnd_client = None;
        if let Some(surface) = self.data_device_state.active_internal_dnd_surface.take() {
            self.data_device_state
                .for_client_devices(&surface.id(), WlDataDevice::leave);
        }
        if decision.release_grab {
            self.release_pressed_buttons_and_unset_dnd_grab();
        }
    }

    pub(crate) fn handle_internal_dnd_enter(&mut self, surface: WlSurface, x: f64, y: f64) {
        if self.is_session_locked() {
            return;
        }
        self.leave_active_incoming_dnd();
        let Some(client) = surface.client() else {
            return;
        };
        if self.data_device_state.active_internal_dnd_client.as_ref() != Some(&client) {
            return;
        }
        let serial = SERIAL_COUNTER.next_serial();
        self.data_device_state
            .for_client_devices(&surface.id(), |device| {
                device.enter(serial.into(), &surface, x, y, None);
            });
        self.data_device_state.active_internal_dnd_surface = Some(surface);
    }

    pub(crate) fn handle_internal_dnd_motion(&mut self, x: f64, y: f64) {
        let Some(surface_id) = self
            .data_device_state
            .active_internal_dnd_surface
            .as_ref()
            .map(Resource::id)
        else {
            return;
        };
        let time = self.start_time.elapsed().as_millis() as u32;
        self.data_device_state
            .for_client_devices(&surface_id, |device| device.motion(time, x, y));
    }

    pub(crate) fn handle_internal_dnd_drop(&mut self) {
        if let Some(surface) = self.data_device_state.active_internal_dnd_surface.take() {
            self.data_device_state
                .for_client_devices(&surface.id(), |device| {
                    device.drop();
                    device.leave();
                });
        }
        self.finish_internal_dnd();
    }

    pub(crate) fn handle_internal_dnd_leave(&mut self) {
        if let Some(surface) = self.data_device_state.active_internal_dnd_surface.take() {
            self.data_device_state
                .for_client_devices(&surface.id(), WlDataDevice::leave);
        }
    }

    fn is_foreign_or_non_activation_serial(&self, client: &Client, serial: Serial) -> bool {
        let client_id = WireClientId::from_client(client);
        self.active_session()
            .and_then(|session| session.serial_map.get_entry(serial))
            .is_some_and(|entry| entry.client != client_id || !entry.kind.is_activation_input())
    }

    pub(crate) fn on_dnd_surface_destroyed(
        &mut self,
        surface: &WlSurface,
        surface_id: WlSurfaceId,
    ) {
        let decision = self
            .data_device_state
            .dnd_grab
            .on_incoming_surface_destroyed(surface_id);
        if self
            .data_device_state
            .active_incoming_dnd
            .as_ref()
            .is_some_and(|active| active.surface == *surface)
            && let Some(active) = self.data_device_state.active_incoming_dnd.take()
        {
            active.offer_state.lock().unwrap().active = false;
        }
        if decision.release_grab {
            self.release_pressed_buttons_and_unset_dnd_grab();
        }
        if self
            .data_device_state
            .active_internal_dnd_surface
            .as_ref()
            .is_some_and(|active| *active == *surface)
        {
            self.data_device_state.active_internal_dnd_surface = None;
        }
    }

    fn on_client_selection_source_destroyed(
        &mut self,
        kind: SelectionKind,
        source: &ClientSelectionSource,
    ) {
        let suppressed = !self.is_connected() || self.is_session_locked();
        if let ClearOutcome::Cleared { outbound_offer, .. } = self
            .data_device_state
            .selection
            .clear_local_if(kind, suppressed, |current| current == source)
        {
            if let Some(msg) = outbound_offer {
                self.serializer
                    .writer()
                    .send(SendType::Object(Request::Selection(msg)));
            }
            self.data_device_state.broadcast_selection(&self.dh, kind);
        }
    }

    fn on_data_control_source_destroyed(&mut self, source: &ClientSelectionSource) {
        for kind in SelectionKind::ALL {
            self.on_client_selection_source_destroyed(kind, source);
        }
    }

    fn on_data_source_destroyed(&mut self, source: &WlDataSource) {
        self.on_xdg_toplevel_drag_ended(source);
        if self
            .data_device_state
            .active_dnd_source
            .as_ref()
            .is_some_and(|active| active.source == *source)
            && let Some(active) = self.data_device_state.active_dnd_source.take()
        {
            let decision = self
                .data_device_state
                .dnd_grab
                .on_source_destroyed(active.id);
            self.serializer
                .writer()
                .send(SendType::Object(Request::Data(DataRequest::SourceRequest(
                    DataSourceRequest::CancelDrag(active.id),
                ))));
            if decision.release_grab {
                self.release_pressed_buttons_and_unset_dnd_grab();
            }
        }

        self.on_client_selection_source_destroyed(
            SelectionKind::Clipboard,
            &ClientSelectionSource::Clipboard(source.clone()),
        );
    }

    #[instrument(skip_all, level = "debug")]
    fn set_client_selection(
        &mut self,
        kind: SelectionKind,
        new_source: Option<ClientSelectionSource>,
        client: Option<&Client>,
        client_serial: Option<Serial>,
    ) {
        let host_serial = client.zip(client_serial).and_then(|(client, serial)| {
            self.active_session()
                .and_then(|session| {
                    session
                        .serial_map
                        .get_for_client(serial, WireClientId::from_client(client))
                })
                .filter(|entry| entry.kind.is_activation_input())
                .map(|entry| entry.host_serial)
        });
        let suppressed = !self.is_connected() || self.is_session_locked();

        match new_source {
            Some(source) => {
                let mime_types = source.mime_types();
                if let SetLocalOutcome::Updated {
                    previous,
                    outbound_offer,
                } = self.data_device_state.selection.set_local(
                    kind,
                    mime_types,
                    host_serial,
                    source.clone(),
                    suppressed,
                ) {
                    if let SelectionOwner::Local { handle: old, .. } = previous
                        && old != source
                        && old.is_alive()
                    {
                        old.cancelled();
                    }
                    if let Some(msg) = outbound_offer {
                        self.serializer
                            .writer()
                            .send(SendType::Object(Request::Selection(msg)));
                    }
                    self.data_device_state.broadcast_selection(&self.dh, kind);
                }
            },
            None => {
                if let ClearOutcome::Cleared {
                    previous,
                    outbound_offer,
                } =
                    self.data_device_state
                        .selection
                        .clear_selection(kind, host_serial, suppressed)
                {
                    if let SelectionOwner::Local { handle: old, .. } = previous
                        && old.is_alive()
                    {
                        old.cancelled();
                    }
                    if let Some(msg) = outbound_offer {
                        self.serializer
                            .writer()
                            .send(SendType::Object(Request::Selection(msg)));
                    }
                    self.data_device_state.broadcast_selection(&self.dh, kind);
                }
            },
        }
    }

    #[instrument(skip_all, level = "debug")]
    pub(crate) fn apply_host_selection_offer(
        &mut self,
        kind: SelectionKind,
        selection_id: SelectionId,
        mime_types: Vec<String>,
    ) {
        let locked = self.is_session_locked();
        match self.data_device_state.selection.apply_peer_offer(
            kind,
            selection_id,
            mime_types,
            locked,
            |_| Some(()),
        ) {
            ApplyPeerOutcome::Applied {
                previous,
                outbound_clear,
            } => {
                if let SelectionOwner::Local { handle: old, .. } = previous
                    && old.is_alive()
                {
                    old.cancelled();
                }
                if let Some(clear_msg) = outbound_clear {
                    self.serializer
                        .writer()
                        .send(SendType::Object(Request::Selection(clear_msg)));
                }
                self.data_device_state.broadcast_selection(&self.dh, kind);
            },
            ApplyPeerOutcome::ClearedPeer { .. } => {
                self.data_device_state.broadcast_selection(&self.dh, kind);
            },
            ApplyPeerOutcome::IgnoredLocked => {
                debug!("Ignoring peer SelectionMessage::Offer({kind:?}) while session is locked.");
            },
            ApplyPeerOutcome::IgnoredStale => {
                debug!(
                    selection_id = selection_id.0,
                    "Ignoring stale peer SelectionMessage::Offer({kind:?}).",
                );
            },
            ApplyPeerOutcome::NoChange | ApplyPeerOutcome::BackendUnavailable => {},
        }
    }

    /// Clears every host-proxied selection (clipboard and primary) without
    /// clobbering any remote-app-owned selection.
    #[instrument(skip_all, level = "debug")]
    pub(crate) fn clear_host_selections(&mut self) {
        for (kind, ()) in self.data_device_state.selection.clear_all_peer() {
            self.data_device_state.broadcast_selection(&self.dh, kind);
        }
    }

    fn handle_start_drag(
        &mut self,
        device: &WlDataDevice,
        source: Option<WlDataSource>,
        origin: WlSurface,
        icon: Option<WlSurface>,
        serial: Serial,
    ) {
        if let Some(source) = &source
            && !mark_data_source_used_for_drag(source)
        {
            device.post_error(
                wl_data_device::Error::UsedSource,
                "Given wl_data_source has already been used.",
            );
            return;
        }

        let pointer = self.seat.get_pointer();
        let pointer_grab_start = pointer
            .as_ref()
            .filter(|p| p.has_grab(serial))
            .and_then(PointerHandle::grab_start_data);
        let touch_grab_loc = if pointer_grab_start.is_none() {
            self.active_session()
                .and_then(|session| {
                    session
                        .touch
                        .grab_location_for_serial(u32::from(serial), |surface| surface == &origin)
                })
                .or_else(|| {
                    self.tablet_manager_state
                        .grab_location_for_serial(u32::from(serial), |surface| surface == &origin)
                })
        } else {
            None
        };

        if pointer_grab_start.is_none() && touch_grab_loc.is_none() {
            debug!(?serial, "denying drag from client without implicit grab");
            if let Some(source) = source {
                self.on_xdg_toplevel_drag_ended(&source);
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

        let cancel_source = |state: &mut Self, source: Option<WlDataSource>| {
            if let Some(source) = source {
                state.on_xdg_toplevel_drag_ended(&source);
                source.cancelled();
            }
        };

        let Some(session) = self.active_session() else {
            debug!("denying drag while disconnected from wprsc");
            cancel_source(self, source);
            return;
        };

        if session.session_locked {
            debug!("denying drag while session is locked");
            cancel_source(self, source);
            return;
        }

        let Some(origin_client) = origin.client() else {
            cancel_source(self, source);
            return;
        };
        let Some(host_serial) = session
            .serial_map
            .get_for_client(serial, WireClientId::from_client(&origin_client))
            .filter(|entry| entry.kind.is_interactive_grab())
            .map(|entry| entry.host_serial)
        else {
            warn!("denying drag with unknown serial {serial:?}");
            cancel_source(self, source);
            return;
        };

        let Ok(origin_surface) = ClientSurface::from_surface(&origin).log(loc!()) else {
            cancel_source(self, source);
            return;
        };

        let icon_surface = icon.as_ref().and_then(|surface| {
            let client_surface = ClientSurface::from_surface(surface).log(loc!()).ok()?;
            self.insert_surface(surface).log(loc!()).ok()?;
            self.sync_surface_if_unsynced(surface);
            Some(client_surface)
        });

        let Some(source) = source else {
            if pointer.is_some() || touch_grab_loc.is_some() {
                let StartInternalDragDecision::Started {
                    left_previous,
                    install_grab,
                } = self
                    .data_device_state
                    .dnd_grab
                    .on_start_internal_drag(false)
                else {
                    unreachable!("session_locked was already checked above");
                };
                if left_previous.is_some()
                    || self.data_device_state.active_internal_dnd_surface.is_some()
                {
                    self.leave_active_incoming_dnd();
                }
                self.data_device_state.active_internal_dnd_client = Some(origin_client);
                if install_grab {
                    let start_data = pointer_grab_start.unwrap_or_else(|| GrabStartData {
                        focus: Some((origin.clone(), (0.0, 0.0).into())),
                        button: 0,
                        location: touch_grab_loc
                            .expect("either pointer or touch grab must exist")
                            .into(),
                    });
                    self.install_proxy_dnd_grab(start_data, serial);
                }
                self.serializer
                    .writer()
                    .send(SendType::Object(Request::Data(DataRequest::SourceRequest(
                        DataSourceRequest::StartInternalDrag {
                            origin: origin_surface,
                            icon: icon_surface,
                            serial: host_serial,
                        },
                    ))));
            }
            return;
        };

        let mut metadata = source_metadata(&source);
        let has_file_uri_mime = file_dnd::mime_list_has_file_dnd(&metadata.mime_types);
        if self
            .session
            .as_ref()
            .is_some_and(|session| session.file_dnd_enabled)
            && has_file_uri_mime
        {
            metadata.dnd_actions = file_dnd::clamp_file_dnd_actions(metadata.dnd_actions);
        }
        let source_id = self.data_device_state.allocate_source_id();
        let StartDragDecision::Started { .. } = self
            .data_device_state
            .dnd_grab
            .on_start_drag(source_id, false)
        else {
            unreachable!("session_locked was already checked above");
        };
        if let Some(old) = self.data_device_state.active_dnd_source.take() {
            self.on_xdg_toplevel_drag_ended_by_source_id(old.id);
            if old.source != source && source_is_alive(&old.source) {
                old.source.cancelled();
            }
            self.serializer
                .writer()
                .send(SendType::Object(Request::Data(DataRequest::SourceRequest(
                    DataSourceRequest::CancelDrag(old.id),
                ))));
        }

        let toplevel_drag = self.on_xdg_toplevel_drag_started(&source, source_id);
        self.data_device_state.active_dnd_source = Some(ActiveDndSource {
            id: source_id,
            source,
            mime_types: metadata.mime_types.clone(),
            dropped: false,
            has_file_uri_mime,
        });

        let start_data = pointer_grab_start.unwrap_or_else(|| GrabStartData {
            focus: Some((origin.clone(), (0.0, 0.0).into())),
            button: 0,
            location: touch_grab_loc
                .expect("either pointer or touch grab must exist")
                .into(),
        });
        self.install_proxy_dnd_grab(start_data, serial);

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
                    toplevel_drag,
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

        let Ok(client) = self.dh.get_client(surface.id()) else {
            return Ok(());
        };
        let session_locked = self.is_session_locked();
        let (left_previous, install_grab) = match self.data_device_state.dnd_grab.on_dnd_enter(
            drag_enter.offer_id,
            drag_enter.surface,
            session_locked,
        ) {
            DndEnterDecision::IgnoredLocked => return Ok(()),
            DndEnterDecision::Entered {
                left_previous,
                install_grab,
            } => (left_previous, install_grab),
        };

        // Never send two overlapping `wl_data_device.enter` events without an
        // intervening `leave`.
        if left_previous.is_some() || self.data_device_state.active_internal_dnd_surface.is_some() {
            self.leave_active_incoming_dnd();
        }

        let serial = self.session_mut().serial_map.insert(
            WireClientId::from_client(&client),
            SerialKind::DataDeviceEnter,
            drag_enter.serial,
        );
        let mime_types = selection::sanitize_mime_types(drag_enter.mime_types);
        if install_grab {
            let start_data = GrabStartData {
                focus: Some((surface.clone(), (0.0, 0.0).into())),
                button: 0,
                location: drag_enter.loc.into_smithay(),
            };
            self.install_proxy_dnd_grab(start_data, serial);
        }

        let offer_state = Arc::new(Mutex::new(DndOfferState {
            offer_id: drag_enter.offer_id,
            local_source_id: drag_enter.local_source_id,
            mime_types: mime_types.clone(),
            source_actions,
            host_selected_action: selected_action,
            destination_actions: DndAction::None,
            preferred_action: DndAction::None,
            destination_actions_pending: false,
            active: true,
            dropped: false,
            accepted: false,
            finished: false,
            live_offer_count: 0,
            pending_pre_drop_file_receives: PendingPreDropFileReceives::default(),
        }));

        let mut offers = Vec::new();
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
                for mime_type in &mime_types {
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
            });

        offer_state.lock().unwrap().live_offer_count = offers.len();
        self.data_device_state.active_incoming_dnd = Some(ActiveIncomingDnd {
            offer_id: drag_enter.offer_id,
            surface,
            offer_state,
            offers,
        });
        Ok(())
    }

    pub(crate) fn handle_dnd_motion(&mut self, offer_id: u64, x: f64, y: f64) {
        if self
            .data_device_state
            .dnd_grab
            .on_dnd_motion(offer_id)
            .is_none()
        {
            return;
        }
        let Some(active) = &self.data_device_state.active_incoming_dnd else {
            return;
        };
        let surface_id = active.surface.id();
        let time = self.start_time.elapsed().as_millis() as u32;
        self.data_device_state
            .for_client_devices(&surface_id, |device| device.motion(time, x, y));
    }

    pub(crate) fn handle_dnd_leave(&mut self, offer_id: u64) {
        let decision = self.data_device_state.dnd_grab.on_dnd_leave(offer_id);
        if decision.left.is_none() {
            return;
        }
        self.leave_active_incoming_dnd();
        if decision.release_grab {
            self.release_pressed_buttons_and_unset_dnd_grab();
        }
    }

    pub(crate) fn handle_dnd_drop(&mut self, offer_id: u64) {
        let decision = self.data_device_state.dnd_grab.on_dnd_drop(offer_id);
        if decision.dropped.is_none() {
            return;
        }
        let Some(active) = self.data_device_state.active_incoming_dnd.take() else {
            if decision.release_grab {
                self.release_pressed_buttons_and_unset_dnd_grab();
            }
            return;
        };
        let pending_receives = {
            let mut offer_state = active.offer_state.lock().unwrap();
            offer_state.dropped = true;
            offer_state.pending_pre_drop_file_receives.take_all()
        };

        self.data_device_state
            .for_client_devices(&active.surface.id(), |device| {
                device.drop();
                device.leave();
            });

        if !active.offers.is_empty() {
            self.data_device_state.dropped_dnd_offers.insert(
                offer_id,
                DroppedDndOffer {
                    offer_state: active.offer_state,
                    offers: active.offers,
                },
            );
        }
        if let Some(active_source) = &mut self.data_device_state.active_dnd_source {
            active_source.dropped = true;
        }
        if decision.release_grab {
            self.release_pressed_buttons_and_unset_dnd_grab();
        }

        for (mime_type, fd) in pending_receives {
            debug!(
                offer_id,
                %mime_type,
                "Fulfilling deferred pre-drop file-URI wl_data_offer.receive after drop."
            );
            self.request_host_dnd_transfer(offer_id, mime_type.to_string(), fd);
        }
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
        let Some((offer_state, offers)) = self.data_device_state.offers_for_id(offer_id) else {
            return Ok(());
        };
        {
            let mut offer_state = offer_state.lock().unwrap();
            offer_state.host_selected_action = action;
            offer_state.destination_actions_pending = false;
        }
        for offer in offers {
            if offer.version() >= wl_data_offer::EVT_ACTION_SINCE {
                offer.action(action);
            }
        }
        Ok(())
    }

    pub(crate) fn handle_dnd_source_target(&self, source_id: u64, mime_type: Option<String>) {
        let mime_type = mime_type.filter(|m| selection::is_valid_mime_type(m));
        if let Some(active) = &self.data_device_state.active_dnd_source
            && active.id == source_id
            && source_is_alive(&active.source)
        {
            active.source.target(mime_type);
        }
    }

    pub(crate) fn handle_dnd_source_action(&self, source_id: u64, action: u32) -> Result<()> {
        let action: DndAction = action
            .try_into()
            .map_err(|()| anyhow!("invalid dnd source action"))
            .location(loc!())?;
        if let Some(active) = &self.data_device_state.active_dnd_source
            && active.id == source_id
            && source_is_alive(&active.source)
            && active.source.version() >= wl_data_source::EVT_ACTION_SINCE
        {
            let action = if self
                .session
                .as_ref()
                .is_some_and(|session| session.file_dnd_enabled)
                && active.has_file_uri_mime
            {
                DndAction::try_from(file_dnd::clamp_file_dnd_actions(action.into()))
                    .expect("clamped DndAction bitmask is valid")
            } else {
                action
            };
            active.source.action(action);
        }
        Ok(())
    }

    pub(crate) fn handle_dnd_source_drop_performed(&mut self, source_id: u64) {
        let decision = self
            .data_device_state
            .dnd_grab
            .on_source_drop_performed(source_id);
        if !decision.matched {
            return;
        }
        if let Some(active) = &mut self.data_device_state.active_dnd_source
            && active.id == source_id
        {
            active.dropped = true;
            if source_is_alive(&active.source)
                && active.source.version() >= wl_data_source::EVT_DND_DROP_PERFORMED_SINCE
            {
                active.source.dnd_drop_performed();
            }
            self.on_xdg_toplevel_drag_ended_by_source_id(source_id);
        }
        if decision.release_grab {
            self.release_pressed_buttons_and_unset_dnd_grab();
        }
    }

    pub(crate) fn handle_dnd_source_finished_or_cancelled(
        &mut self,
        source_id: u64,
        finished: bool,
    ) {
        let decision = self
            .data_device_state
            .dnd_grab
            .on_source_finished_or_cancelled(source_id);
        if !decision.matched {
            return;
        }
        if let Some(active) = self.data_device_state.active_dnd_source.take() {
            if source_is_alive(&active.source) {
                if finished {
                    if active.source.version() >= wl_data_source::EVT_DND_FINISHED_SINCE {
                        active.source.dnd_finished();
                    }
                } else {
                    active.source.cancelled();
                }
            }
            self.on_xdg_toplevel_drag_ended_by_source_id(source_id);
        }
        if decision.release_grab {
            self.release_pressed_buttons_and_unset_dnd_grab();
        }
    }

    pub(crate) fn cancel_dnd_for_lock(&mut self) {
        let decision = self.data_device_state.dnd_grab.on_session_locked();
        if decision.cancelled_undropped_source_id.is_some()
            && let Some(active) = self
                .data_device_state
                .active_dnd_source
                .take_if(|active| !active.dropped)
        {
            if source_is_alive(&active.source) {
                active.source.cancelled();
            }
            self.on_xdg_toplevel_drag_ended_by_source_id(active.id);
        }
        self.data_device_state.active_internal_dnd_client = None;
        if decision.left_incoming.is_some()
            || self.data_device_state.active_internal_dnd_surface.is_some()
        {
            self.leave_active_incoming_dnd();
        }
        if decision.release_grab {
            self.release_pressed_buttons_and_unset_dnd_grab();
        }
    }

    /// Resets all DnD state on client disconnect, returning `true` if
    /// `pressed_buttons` were already released while tearing down an active
    /// `ProxyDndGrab`.
    pub(crate) fn reset_dnd_state(&mut self, pressed_buttons: Vec<u32>) -> bool {
        let decision = self.data_device_state.dnd_grab.on_disconnect();
        if let Some(active) = self.data_device_state.active_dnd_source.take() {
            if source_is_alive(&active.source) {
                active.source.cancelled();
            }
            self.on_xdg_toplevel_drag_ended_by_source_id(active.id);
        }
        self.data_device_state.active_internal_dnd_client = None;
        self.leave_active_incoming_dnd();
        for (_, dropped) in self.data_device_state.dropped_dnd_offers.drain() {
            let mut offer_state = dropped.offer_state.lock().unwrap();
            offer_state.active = false;
            offer_state.pending_pre_drop_file_receives.clear();
        }
        if decision.release_grab {
            self.release_dnd_grab_with_buttons(pressed_buttons);
            true
        } else {
            false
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
                    if state.data_device_state.selection_focus.as_ref() == Some(client) {
                        state
                            .data_device_state
                            .prune_dead_local_selection(SelectionKind::Clipboard);
                        let source = state
                            .data_device_state
                            .offer_source_for(SelectionKind::Clipboard);
                        WprsDataDeviceState::send_clipboard_to_device(
                            dh,
                            &device,
                            &client.id(),
                            source.as_ref(),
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
                selection::push_mime_type(&mut data.inner.lock().unwrap().mime_types, mime_type);
            },
            wl_data_source::Request::SetActions { dnd_actions } => match dnd_actions {
                WEnum::Value(dnd_actions) => {
                    let mut guard = data.inner.lock().unwrap();
                    if guard.used_for_selection || guard.used_for_drag || guard.actions_set {
                        resource.post_error(
                            wl_data_source::Error::InvalidSource,
                            "wl_data_source.set_actions may only be called once before starting a drag.",
                        );
                        return;
                    }
                    guard.dnd_actions = dnd_actions;
                    guard.actions_set = true;
                },
                WEnum::Unknown(action) => {
                    error!("Unknown dnd_action: {action:?}");
                    resource.post_error(
                        wl_data_source::Error::InvalidActionMask,
                        "Action mask contains invalid values.",
                    );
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
            match request {
                wl_data_device::Request::SetSelection {
                    source: Some(source),
                    ..
                }
                | wl_data_device::Request::StartDrag {
                    source: Some(source),
                    ..
                } => source.cancelled(),
                _ => {},
            }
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
            wl_data_device::Request::SetSelection { source, serial } => {
                if let Some(data_source) = &source
                    && let Err(err) = mark_data_source_used_for_selection(data_source)
                {
                    match err {
                        SelectionSourceClaimError::ToplevelDrag(Some(manager)) => {
                            manager.post_error(
                                xdg_toplevel_drag_manager_v1::Error::InvalidSource,
                                "Cannot use a wl_data_source associated with an xdg_toplevel_drag_v1 for selection.",
                            );
                        },
                        SelectionSourceClaimError::ToplevelDrag(None) => {
                            warn!(
                                ?client,
                                "Rejecting wl_data_device.set_selection for a wl_data_source bound to xdg_toplevel_drag_v1.",
                            );
                            data_source.cancelled();
                        },
                        SelectionSourceClaimError::InvalidSource => {
                            data_source.post_error(
                                wl_data_source::Error::InvalidSource,
                                "Cannot use a drag-and-drop wl_data_source for selection.",
                            );
                        },
                    }
                    return;
                }
                let serial = Serial::from(serial);
                let has_focus = state
                    .seat
                    .get_keyboard()
                    .is_some_and(|kbd| kbd.client_of_object_has_focus(&resource.id()));
                if !has_focus || state.is_foreign_or_non_activation_serial(client, serial) {
                    debug!(
                        ?client,
                        "Denying setting selection by an unfocused client or invalid serial."
                    );
                    if let Some(source) = source {
                        source.cancelled();
                    }
                    return;
                }
                state.set_client_selection(
                    SelectionKind::Clipboard,
                    source.map(ClientSelectionSource::Clipboard),
                    Some(client),
                    Some(serial),
                );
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

impl GlobalDispatch<ZwpPrimarySelectionDeviceManagerV1, ()> for WprsServerState {
    fn bind(
        _state: &mut Self,
        _handle: &DisplayHandle,
        _client: &Client,
        resource: New<ZwpPrimarySelectionDeviceManagerV1>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl Dispatch<ZwpPrimarySelectionDeviceManagerV1, ()> for WprsServerState {
    fn request(
        state: &mut Self,
        client: &Client,
        _resource: &ZwpPrimarySelectionDeviceManagerV1,
        request: zwp_primary_selection_device_manager_v1::Request,
        _data: &(),
        dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            zwp_primary_selection_device_manager_v1::Request::CreateSource { id } => {
                data_init.init(id, PrimarySourceUserData::new());
            },
            zwp_primary_selection_device_manager_v1::Request::GetDevice { id, seat: wl_seat } => {
                let device = data_init.init(
                    id,
                    PrimaryDeviceUserData {
                        wl_seat: wl_seat.clone(),
                    },
                );
                if Seat::<Self>::from_resource(&wl_seat).is_some_and(|s| s == state.seat) {
                    state
                        .data_device_state
                        .primary_devices
                        .push(device.downgrade());
                    if state.data_device_state.selection_focus.as_ref() == Some(client) {
                        state
                            .data_device_state
                            .prune_dead_local_selection(SelectionKind::Primary);
                        let source = state
                            .data_device_state
                            .offer_source_for(SelectionKind::Primary);
                        WprsDataDeviceState::send_primary_to_device(
                            dh,
                            &device,
                            &client.id(),
                            source.as_ref(),
                        );
                    }
                } else {
                    error!(
                        ?client,
                        ?device,
                        "Unmanaged seat given to a zwp_primary_selection_device_v1."
                    );
                }
            },
            zwp_primary_selection_device_manager_v1::Request::Destroy => {},
            _ => unreachable!(),
        }
    }
}

impl Dispatch<ZwpPrimarySelectionSourceV1, PrimarySourceUserData> for WprsServerState {
    fn request(
        state: &mut Self,
        _client: &Client,
        resource: &ZwpPrimarySelectionSourceV1,
        request: zwp_primary_selection_source_v1::Request,
        data: &PrimarySourceUserData,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            zwp_primary_selection_source_v1::Request::Offer { mime_type } => {
                selection::push_mime_type(&mut data.mime_types.lock().unwrap(), mime_type);
            },
            zwp_primary_selection_source_v1::Request::Destroy => {
                data.alive.store(false, Ordering::Release);
                state.on_client_selection_source_destroyed(
                    SelectionKind::Primary,
                    &ClientSelectionSource::Primary(resource.clone()),
                );
            },
            _ => unreachable!(),
        }
    }

    fn destroyed(
        state: &mut Self,
        _client: ClientId,
        resource: &ZwpPrimarySelectionSourceV1,
        data: &PrimarySourceUserData,
    ) {
        data.alive.store(false, Ordering::Release);
        state.on_client_selection_source_destroyed(
            SelectionKind::Primary,
            &ClientSelectionSource::Primary(resource.clone()),
        );
    }
}

impl Dispatch<ZwpPrimarySelectionDeviceV1, PrimaryDeviceUserData> for WprsServerState {
    fn request(
        state: &mut Self,
        client: &Client,
        resource: &ZwpPrimarySelectionDeviceV1,
        request: zwp_primary_selection_device_v1::Request,
        data: &PrimaryDeviceUserData,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        if Seat::<Self>::from_resource(&data.wl_seat).is_none_or(|s| s != state.seat) {
            if let zwp_primary_selection_device_v1::Request::SetSelection {
                source: Some(source),
                ..
            } = request
            {
                source.cancelled();
            }
            return;
        }

        match request {
            zwp_primary_selection_device_v1::Request::SetSelection { source, serial } => {
                let serial = Serial::from(serial);
                let has_focus = state.client_has_keyboard_focus(client)
                    || state.client_has_pointer_focus(client)
                    || state.active_session().is_some_and(|session| {
                        session
                            .touch
                            .client_has_active_slot(client, Resource::is_alive)
                    });
                if !has_focus || state.is_foreign_or_non_activation_serial(client, serial) {
                    debug!(
                        ?client,
                        "Denying setting primary selection by an unfocused client or invalid serial."
                    );
                    if let Some(source) = source {
                        source.cancelled();
                    }
                    return;
                }
                state.set_client_selection(
                    SelectionKind::Primary,
                    source.map(ClientSelectionSource::Primary),
                    Some(client),
                    Some(serial),
                );
            },
            zwp_primary_selection_device_v1::Request::Destroy => {
                state
                    .data_device_state
                    .primary_devices
                    .retain(|weak| weak.id() != resource.id());
            },
            _ => unreachable!(),
        }
    }

    fn destroyed(
        state: &mut Self,
        _client: ClientId,
        resource: &ZwpPrimarySelectionDeviceV1,
        _data: &PrimaryDeviceUserData,
    ) {
        state
            .data_device_state
            .primary_devices
            .retain(|weak| weak.id() != resource.id());
    }
}

impl GlobalDispatch<ExtDataControlManagerV1, ()> for WprsServerState {
    fn bind(
        _state: &mut Self,
        _handle: &DisplayHandle,
        _client: &Client,
        resource: New<ExtDataControlManagerV1>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl Dispatch<ExtDataControlManagerV1, ()> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn request(
        state: &mut Self,
        client: &Client,
        _resource: &ExtDataControlManagerV1,
        request: ext_data_control_manager_v1::Request,
        _data: &(),
        dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            ext_data_control_manager_v1::Request::CreateDataSource { id } => {
                data_init.init(id, DataControlSourceUserData::new());
            },
            ext_data_control_manager_v1::Request::GetDataDevice { id, seat: wl_seat } => {
                let device = data_init.init(
                    id,
                    DataControlDeviceUserData {
                        wl_seat: wl_seat.clone(),
                    },
                );
                if Seat::<Self>::from_resource(&wl_seat).is_some_and(|s| s == state.seat) {
                    state
                        .data_device_state
                        .ext_data_control_devices
                        .push(device.downgrade());
                    let client_id = client.id();
                    for kind in SelectionKind::ALL {
                        state.data_device_state.prune_dead_local_selection(kind);
                        let source = state.data_device_state.offer_source_for(kind);
                        WprsDataDeviceState::send_ext_data_control_to_device(
                            dh,
                            &device,
                            &client_id,
                            kind,
                            source.as_ref(),
                        );
                    }
                } else {
                    error!(
                        ?client,
                        ?device,
                        "Unmanaged seat given to an ext_data_control_device_v1."
                    );
                    device.finished();
                }
            },
            ext_data_control_manager_v1::Request::Destroy => {},
            _ => unreachable!(),
        }
    }
}

impl Dispatch<ExtDataControlSourceV1, DataControlSourceUserData> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn request(
        state: &mut Self,
        _client: &Client,
        resource: &ExtDataControlSourceV1,
        request: ext_data_control_source_v1::Request,
        data: &DataControlSourceUserData,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            ext_data_control_source_v1::Request::Offer { mime_type } => {
                let mut guard = data.inner.lock().unwrap();
                if guard.used {
                    resource.post_error(
                        ext_data_control_source_v1::Error::InvalidOffer,
                        "Cannot add MIME offer after selection source has been used.",
                    );
                    return;
                }
                selection::push_mime_type(&mut guard.mime_types, mime_type);
            },
            ext_data_control_source_v1::Request::Destroy => {
                data.alive.store(false, Ordering::Release);
                state.on_data_control_source_destroyed(&ClientSelectionSource::ExtDataControl(
                    resource.clone(),
                ));
            },
            _ => unreachable!(),
        }
    }

    #[instrument(skip_all, level = "debug")]
    fn destroyed(
        state: &mut Self,
        _client: ClientId,
        resource: &ExtDataControlSourceV1,
        data: &DataControlSourceUserData,
    ) {
        data.alive.store(false, Ordering::Release);
        state.on_data_control_source_destroyed(&ClientSelectionSource::ExtDataControl(
            resource.clone(),
        ));
    }
}

impl Dispatch<ExtDataControlDeviceV1, DataControlDeviceUserData> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn request(
        state: &mut Self,
        _client: &Client,
        resource: &ExtDataControlDeviceV1,
        request: ext_data_control_device_v1::Request,
        data: &DataControlDeviceUserData,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        if matches!(request, ext_data_control_device_v1::Request::Destroy) {
            state
                .data_device_state
                .ext_data_control_devices
                .retain(|weak| weak.id() != resource.id());
            return;
        }
        if Seat::<Self>::from_resource(&data.wl_seat).is_none_or(|s| s != state.seat) {
            return;
        }

        match request {
            ext_data_control_device_v1::Request::SetSelection { source } => {
                if let Some(src) = &source
                    && !src
                        .data::<DataControlSourceUserData>()
                        .is_some_and(DataControlSourceUserData::mark_used)
                {
                    resource.post_error(
                        ext_data_control_device_v1::Error::UsedSource,
                        "Selection source can only be used once.",
                    );
                    return;
                }
                state.set_client_selection(
                    SelectionKind::Clipboard,
                    source.map(ClientSelectionSource::ExtDataControl),
                    None,
                    None,
                );
            },
            ext_data_control_device_v1::Request::SetPrimarySelection { source } => {
                if let Some(src) = &source
                    && !src
                        .data::<DataControlSourceUserData>()
                        .is_some_and(DataControlSourceUserData::mark_used)
                {
                    resource.post_error(
                        ext_data_control_device_v1::Error::UsedSource,
                        "Selection source can only be used once.",
                    );
                    return;
                }
                state.set_client_selection(
                    SelectionKind::Primary,
                    source.map(ClientSelectionSource::ExtDataControl),
                    None,
                    None,
                );
            },
            ext_data_control_device_v1::Request::Destroy => unreachable!(),
            _ => unreachable!(),
        }
    }

    #[instrument(skip_all, level = "debug")]
    fn destroyed(
        state: &mut Self,
        _client: ClientId,
        resource: &ExtDataControlDeviceV1,
        _data: &DataControlDeviceUserData,
    ) {
        state
            .data_device_state
            .ext_data_control_devices
            .retain(|weak| weak.id() != resource.id());
    }
}

impl GlobalDispatch<ZwlrDataControlManagerV1, ()> for WprsServerState {
    fn bind(
        _state: &mut Self,
        _handle: &DisplayHandle,
        _client: &Client,
        resource: New<ZwlrDataControlManagerV1>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl Dispatch<ZwlrDataControlManagerV1, ()> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn request(
        state: &mut Self,
        client: &Client,
        _resource: &ZwlrDataControlManagerV1,
        request: zwlr_data_control_manager_v1::Request,
        _data: &(),
        dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            zwlr_data_control_manager_v1::Request::CreateDataSource { id } => {
                data_init.init(id, DataControlSourceUserData::new());
            },
            zwlr_data_control_manager_v1::Request::GetDataDevice { id, seat: wl_seat } => {
                let device = data_init.init(
                    id,
                    DataControlDeviceUserData {
                        wl_seat: wl_seat.clone(),
                    },
                );
                if Seat::<Self>::from_resource(&wl_seat).is_some_and(|s| s == state.seat) {
                    state
                        .data_device_state
                        .wlr_data_control_devices
                        .push(device.downgrade());
                    let client_id = client.id();
                    for kind in SelectionKind::ALL {
                        if kind == SelectionKind::Primary
                            && device.version()
                                < zwlr_data_control_device_v1::EVT_PRIMARY_SELECTION_SINCE
                        {
                            continue;
                        }
                        state.data_device_state.prune_dead_local_selection(kind);
                        let source = state.data_device_state.offer_source_for(kind);
                        WprsDataDeviceState::send_wlr_data_control_to_device(
                            dh,
                            &device,
                            &client_id,
                            kind,
                            source.as_ref(),
                        );
                    }
                } else {
                    error!(
                        ?client,
                        ?device,
                        "Unmanaged seat given to a zwlr_data_control_device_v1."
                    );
                    device.finished();
                }
            },
            zwlr_data_control_manager_v1::Request::Destroy => {},
            _ => unreachable!(),
        }
    }
}

impl Dispatch<ZwlrDataControlSourceV1, DataControlSourceUserData> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn request(
        state: &mut Self,
        _client: &Client,
        resource: &ZwlrDataControlSourceV1,
        request: zwlr_data_control_source_v1::Request,
        data: &DataControlSourceUserData,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            zwlr_data_control_source_v1::Request::Offer { mime_type } => {
                let mut guard = data.inner.lock().unwrap();
                if guard.used {
                    resource.post_error(
                        zwlr_data_control_source_v1::Error::InvalidOffer,
                        "Cannot add MIME offer after selection source has been used.",
                    );
                    return;
                }
                selection::push_mime_type(&mut guard.mime_types, mime_type);
            },
            zwlr_data_control_source_v1::Request::Destroy => {
                data.alive.store(false, Ordering::Release);
                state.on_data_control_source_destroyed(&ClientSelectionSource::WlrDataControl(
                    resource.clone(),
                ));
            },
            _ => unreachable!(),
        }
    }

    #[instrument(skip_all, level = "debug")]
    fn destroyed(
        state: &mut Self,
        _client: ClientId,
        resource: &ZwlrDataControlSourceV1,
        data: &DataControlSourceUserData,
    ) {
        data.alive.store(false, Ordering::Release);
        state.on_data_control_source_destroyed(&ClientSelectionSource::WlrDataControl(
            resource.clone(),
        ));
    }
}

impl Dispatch<ZwlrDataControlDeviceV1, DataControlDeviceUserData> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn request(
        state: &mut Self,
        _client: &Client,
        resource: &ZwlrDataControlDeviceV1,
        request: zwlr_data_control_device_v1::Request,
        data: &DataControlDeviceUserData,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        if matches!(request, zwlr_data_control_device_v1::Request::Destroy) {
            state
                .data_device_state
                .wlr_data_control_devices
                .retain(|weak| weak.id() != resource.id());
            return;
        }
        if Seat::<Self>::from_resource(&data.wl_seat).is_none_or(|s| s != state.seat) {
            return;
        }

        match request {
            zwlr_data_control_device_v1::Request::SetSelection { source } => {
                if let Some(src) = &source
                    && !src
                        .data::<DataControlSourceUserData>()
                        .is_some_and(DataControlSourceUserData::mark_used)
                {
                    resource.post_error(
                        zwlr_data_control_device_v1::Error::UsedSource,
                        "Selection source can only be used once.",
                    );
                    return;
                }
                state.set_client_selection(
                    SelectionKind::Clipboard,
                    source.map(ClientSelectionSource::WlrDataControl),
                    None,
                    None,
                );
            },
            zwlr_data_control_device_v1::Request::SetPrimarySelection { source } => {
                if resource.version() < zwlr_data_control_device_v1::REQ_SET_PRIMARY_SELECTION_SINCE
                {
                    return;
                }
                if let Some(src) = &source
                    && !src
                        .data::<DataControlSourceUserData>()
                        .is_some_and(DataControlSourceUserData::mark_used)
                {
                    resource.post_error(
                        zwlr_data_control_device_v1::Error::UsedSource,
                        "Selection source can only be used once.",
                    );
                    return;
                }
                state.set_client_selection(
                    SelectionKind::Primary,
                    source.map(ClientSelectionSource::WlrDataControl),
                    None,
                    None,
                );
            },
            zwlr_data_control_device_v1::Request::Destroy => unreachable!(),
            _ => unreachable!(),
        }
    }

    #[instrument(skip_all, level = "debug")]
    fn destroyed(
        state: &mut Self,
        _client: ClientId,
        resource: &ZwlrDataControlDeviceV1,
        _data: &DataControlDeviceUserData,
    ) {
        state
            .data_device_state
            .wlr_data_control_devices
            .retain(|weak| weak.id() != resource.id());
    }
}

#[cfg(test)]
#[path = "data_device_tests.rs"]
mod tests;

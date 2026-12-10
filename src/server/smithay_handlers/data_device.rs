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

//! Data device and drag-and-drop grab handlers.

use std::os::fd::OwnedFd;
use std::sync::Arc;
use std::sync::Mutex;

use crossbeam_channel::Sender;
use smithay::input::Seat;
use smithay::input::SeatHandler;
use smithay::input::dnd::DndAction as SmithayDndAction;
use smithay::input::dnd::DndGrabHandler;
use smithay::input::dnd::GrabType;
use smithay::input::dnd::Source as SmithayDndSource;
use smithay::input::dnd::SourceMetadata as SmithaySourceMetadata;
use smithay::input::pointer::AxisFrame;
use smithay::input::pointer::ButtonEvent;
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
use smithay::reexports::wayland_server::protocol::wl_data_device_manager::DndAction;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
use smithay::utils::IsAlive;
use smithay::utils::Logical;
use smithay::utils::Point;
use smithay::utils::Serial;
use smithay::wayland::selection::data_device::DataDeviceHandler;
use smithay::wayland::selection::data_device::DataDeviceState;
use smithay::wayland::selection::data_device::WaylandDndGrabHandler;

use crate::channel_utils::DiscardingSender;
use crate::prelude::*;
use crate::serialization::Request;
use crate::serialization::SendType;
use crate::serialization::wayland::ClientSurface;
use crate::serialization::wayland::DataDestinationRequest;
use crate::serialization::wayland::DataRequest;
use crate::serialization::wayland::DataSource;
use crate::serialization::wayland::DataSourceRequest;
use crate::serialization::wayland::SourceMetadata;
use crate::server::WprsServerState;
use crate::server::proto_conv::ClientSurfaceExt;
use crate::server::proto_conv::FromSmithay;

impl DataDeviceHandler for WprsServerState {
    fn data_device_state(&mut self) -> &mut DataDeviceState {
        &mut self.data_device_state
    }
}

impl DndGrabHandler for WprsServerState {}

impl WaylandDndGrabHandler for WprsServerState {
    #[instrument(skip(self, source, _seat, _serial, _type), level = "debug")]
    fn dnd_requested<S: SmithayDndSource>(
        &mut self,
        source: S,
        icon: Option<WlSurface>,
        _seat: Seat<Self>,
        _serial: Serial,
        _type: GrabType,
    ) {
        let Some(source_metadata) = source.metadata() else {
            source.cancel();
            return;
        };
        let Some(session) = self.active_session_mut() else {
            source.cancel();
            return;
        };
        debug!("START DRAG: {source_metadata:?}");
        session.dnd_source = Some(Arc::new(source));
        self.serializer
            .writer()
            .send(SendType::Object(Request::Data(DataRequest::SourceRequest(
                DataSourceRequest::StartDrag(
                    SourceMetadata::from_smithay(source_metadata),
                    icon.as_ref()
                        .and_then(|surface| ClientSurface::from_surface(surface).log(loc!()).ok()),
                ),
            ))));
    }
}

pub(crate) struct RemoteDndSource {
    pub(crate) metadata: SmithaySourceMetadata,
    pub(crate) writer: DiscardingSender<Sender<SendType<Request>>>,
    pub(crate) dnd_pipe: Arc<Mutex<Option<OwnedFd>>>,
}

impl IsAlive for RemoteDndSource {
    fn alive(&self) -> bool {
        true
    }
}

impl SmithayDndSource for RemoteDndSource {
    fn metadata(&self) -> Option<SmithaySourceMetadata> {
        Some(self.metadata.clone())
    }

    fn accepted(&self, mime_type: Option<String>) {
        let _ = self.writer.send(SendType::Object(Request::Data(
            DataRequest::DestinationRequest(DataDestinationRequest::DnDAcceptMimeType(mime_type)),
        )));
    }

    fn choose_action(&self, action: SmithayDndAction) {
        let wl_action = match action {
            SmithayDndAction::None => DndAction::None,
            SmithayDndAction::Copy => DndAction::Copy,
            SmithayDndAction::Move => DndAction::Move,
            SmithayDndAction::Ask => DndAction::Ask,
        };
        let _ = self.writer.send(SendType::Object(Request::Data(
            DataRequest::DestinationRequest(DataDestinationRequest::DnDSetDestinationActions(
                wl_action.into(),
            )),
        )));
    }

    fn send(&self, mime_type: &str, fd: OwnedFd) {
        *self.dnd_pipe.lock().unwrap() = Some(fd);
        let _ = self.writer.send(SendType::Object(Request::Data(
            DataRequest::DestinationRequest(DataDestinationRequest::RequestDataTransfer(
                DataSource::DnD,
                mime_type.to_owned(),
            )),
        )));
    }

    fn drop_performed(&self) {}

    fn cancel(&self) {}

    fn finished(&self) {
        let _ = self.writer.send(SendType::Object(Request::Data(
            DataRequest::DestinationRequest(DataDestinationRequest::DnDFinish),
        )));
    }
}

pub(crate) struct DndGrab {
    start_data: GrabStartData<WprsServerState>,
}

impl DndGrab {
    pub fn new(
        focus: Option<(
            <WprsServerState as SeatHandler>::PointerFocus,
            Point<f64, Logical>,
        )>,
        button: u32,
        location: (f64, f64),
    ) -> Self {
        Self {
            start_data: GrabStartData {
                focus,
                button,
                location: location.into(),
            },
        }
    }
}

impl PointerGrab<WprsServerState> for DndGrab {
    fn start_data(&self) -> &GrabStartData<WprsServerState> {
        &self.start_data
    }

    #[instrument(skip(self, _data, _handle), level = "debug")]
    fn motion(
        &mut self,
        _data: &mut WprsServerState,
        _handle: &mut PointerInnerHandle<'_, WprsServerState>,
        focus: Option<(
            <WprsServerState as SeatHandler>::PointerFocus,
            Point<f64, Logical>,
        )>,
        event: &MotionEvent,
    ) {
    }

    #[instrument(skip(self, _data, _handle), level = "debug")]
    fn relative_motion(
        &mut self,
        _data: &mut WprsServerState,
        _handle: &mut PointerInnerHandle<'_, WprsServerState>,
        focus: Option<(
            <WprsServerState as SeatHandler>::PointerFocus,
            Point<f64, Logical>,
        )>,
        event: &RelativeMotionEvent,
    ) {
    }

    #[instrument(skip(self, _data, _handle), level = "debug")]
    fn button(
        &mut self,
        _data: &mut WprsServerState,
        _handle: &mut PointerInnerHandle<'_, WprsServerState>,
        event: &ButtonEvent,
    ) {
    }

    #[instrument(skip(self, _data, _handle), level = "debug")]
    fn axis(
        &mut self,
        _data: &mut WprsServerState,
        _handle: &mut PointerInnerHandle<'_, WprsServerState>,
        details: AxisFrame,
    ) {
    }

    #[instrument(skip(self, _data, _handle), level = "debug")]
    fn frame(
        &mut self,
        _data: &mut WprsServerState,
        _handle: &mut PointerInnerHandle<'_, WprsServerState>,
    ) {
    }

    #[instrument(skip(self, _data, _handle), level = "debug")]
    fn gesture_swipe_begin(
        &mut self,
        _data: &mut WprsServerState,
        _handle: &mut PointerInnerHandle<'_, WprsServerState>,
        event: &GestureSwipeBeginEvent,
    ) {
    }

    #[instrument(skip(self, _data, _handle), level = "debug")]
    fn gesture_swipe_update(
        &mut self,
        _data: &mut WprsServerState,
        _handle: &mut PointerInnerHandle<'_, WprsServerState>,
        event: &GestureSwipeUpdateEvent,
    ) {
    }

    #[instrument(skip(self, _data, _handle), level = "debug")]
    fn gesture_swipe_end(
        &mut self,
        _data: &mut WprsServerState,
        _handle: &mut PointerInnerHandle<'_, WprsServerState>,
        event: &GestureSwipeEndEvent,
    ) {
    }

    #[instrument(skip(self, _data, _handle), level = "debug")]
    fn gesture_pinch_begin(
        &mut self,
        _data: &mut WprsServerState,
        _handle: &mut PointerInnerHandle<'_, WprsServerState>,
        event: &GesturePinchBeginEvent,
    ) {
    }

    #[instrument(skip(self, _data, _handle), level = "debug")]
    fn gesture_pinch_update(
        &mut self,
        _data: &mut WprsServerState,
        _handle: &mut PointerInnerHandle<'_, WprsServerState>,
        event: &GesturePinchUpdateEvent,
    ) {
    }

    #[instrument(skip(self, _data, _handle), level = "debug")]
    fn gesture_pinch_end(
        &mut self,
        _data: &mut WprsServerState,
        _handle: &mut PointerInnerHandle<'_, WprsServerState>,
        event: &GesturePinchEndEvent,
    ) {
    }

    #[instrument(skip(self, _data, _handle), level = "debug")]
    fn gesture_hold_begin(
        &mut self,
        _data: &mut WprsServerState,
        _handle: &mut PointerInnerHandle<'_, WprsServerState>,
        event: &GestureHoldBeginEvent,
    ) {
    }

    #[instrument(skip(self, _data, _handle), level = "debug")]
    fn gesture_hold_end(
        &mut self,
        _data: &mut WprsServerState,
        _handle: &mut PointerInnerHandle<'_, WprsServerState>,
        event: &GestureHoldEndEvent,
    ) {
    }

    #[instrument(skip(self, _data), level = "debug")]
    fn unset(&mut self, _data: &mut WprsServerState) {}
}

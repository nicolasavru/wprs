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

//! Seat, clipboard selection, and primary selection handlers.

use std::os::fd::OwnedFd;

use smithay::input::Seat;
use smithay::input::SeatHandler;
use smithay::input::SeatState;
use smithay::input::pointer::CursorImageStatus as SmithayCursorImageStatus;
use smithay::input::pointer::CursorImageSurfaceData;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
use smithay::wayland::compositor;
use smithay::wayland::selection::SelectionHandler;
use smithay::wayland::selection::SelectionSource;
use smithay::wayland::selection::SelectionTarget;
use smithay::wayland::selection::primary_selection::PrimarySelectionHandler;
use smithay::wayland::selection::primary_selection::PrimarySelectionState;

use crate::prelude::*;
use crate::serialization::Request;
use crate::serialization::SendType;
use crate::serialization::geometry::Point;
use crate::serialization::wayland::ClientSurface;
use crate::serialization::wayland::CursorImage;
use crate::serialization::wayland::CursorImageStatus;
use crate::serialization::wayland::DataDestinationRequest;
use crate::serialization::wayland::DataRequest;
use crate::serialization::wayland::DataSource;
use crate::serialization::wayland::DataSourceRequest;
use crate::serialization::wayland::Role;
use crate::serialization::wayland::SourceMetadata;
use crate::server::LockedSurfaceState;
use crate::server::WprsServerState;
use crate::server::proto_conv::ClientSurfaceExt;
use crate::server::proto_conv::FromSmithay;

impl SeatHandler for WprsServerState {
    type KeyboardFocus = WlSurface;
    type PointerFocus = WlSurface;
    type TouchFocus = WlSurface;

    fn seat_state(&mut self) -> &mut SeatState<Self> {
        &mut self.seat_state
    }

    #[instrument(skip(self, _seat), level = "debug")]
    fn cursor_image(&mut self, _seat: &Seat<Self>, image: SmithayCursorImageStatus) {
        // TODO: move to a fn on serialization::CursorImaveStatus
        let cursor_image_status = {
            match image {
                SmithayCursorImageStatus::Hidden => CursorImageStatus::Hidden,
                SmithayCursorImageStatus::Surface(surface) => {
                    self.insert_surface(&surface).log_and_ignore(loc!());

                    let hotspot = compositor::with_states(&surface, |surface_data| {
                        let hotspot = surface_data
                            .data_map
                            .get::<CursorImageSurfaceData>()
                            .unwrap()
                            .lock()
                            .unwrap()
                            .hotspot;

                        let mut tracked = surface_data
                            .data_map
                            .get::<LockedSurfaceState>()
                            .unwrap()
                            .0
                            .lock()
                            .unwrap();
                        tracked.state.role = Some(Role::Cursor(Point::from_smithay(hotspot)));
                        tracked.dirty = true;

                        hotspot
                    });

                    CursorImageStatus::Surface {
                        client_surface: log_and_return!(ClientSurface::from_surface(&surface)),
                        hotspot: Point::from_smithay(hotspot),
                    }
                },
                SmithayCursorImageStatus::Named(name) => {
                    CursorImageStatus::Named(name.name().to_string())
                },
            }
        };

        // TODO: expose serial to this function, then remove last_enter_serial
        // on client.
        self.serializer
            .writer()
            .send(SendType::Object(Request::CursorImage(CursorImage {
                serial: 0,
                status: cursor_image_status,
            })));
    }
}

impl SelectionHandler for WprsServerState {
    type SelectionUserData = ();

    #[instrument(skip(self, _seat), level = "debug")]
    fn new_selection(
        &mut self,
        ty: SelectionTarget,
        source: Option<SelectionSource>,
        _seat: Seat<Self>,
    ) {
        if let Some(source) = source {
            self.serializer
                .writer()
                .send(SendType::Object(Request::Data(DataRequest::SourceRequest(
                    DataSourceRequest::SetSelection(
                        match ty {
                            SelectionTarget::Clipboard => DataSource::Selection,
                            SelectionTarget::Primary => DataSource::Primary,
                        },
                        SourceMetadata::from_mime_types(source.mime_types()),
                    ),
                ))));
        }
    }

    #[instrument(skip(self, fd, _seat, _user_data), level = "debug")]
    fn send_selection(
        &mut self,
        ty: SelectionTarget,
        mime_type: String,
        fd: OwnedFd,
        _seat: Seat<Self>,
        _user_data: &Self::SelectionUserData,
    ) {
        let Some(session) = self.active_session_mut() else {
            return;
        };
        let data_source = match ty {
            SelectionTarget::Clipboard => {
                session.selection_pipe = Some(fd);

                DataSource::Selection
            },
            SelectionTarget::Primary => {
                session.primary_selection_pipe = Some(fd);

                DataSource::Primary
            },
        };

        self.serializer
            .writer()
            .send(SendType::Object(Request::Data(
                DataRequest::DestinationRequest(DataDestinationRequest::RequestDataTransfer(
                    data_source,
                    mime_type,
                )),
            )));
    }
}

impl PrimarySelectionHandler for WprsServerState {
    fn primary_selection_state(&mut self) -> &mut PrimarySelectionState {
        &mut self.primary_selection_state
    }
}

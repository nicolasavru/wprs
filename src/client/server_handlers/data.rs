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

//! Drag-and-drop and clipboard data-device request handlers.

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::thread;

use smithay_client_toolkit::data_device_manager::data_offer;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::protocol::wl_data_device_manager::DndAction;
use smithay_client_toolkit::shell::WaylandSurface;

use crate::client::RemoteSurface;
use crate::client::WprsClientState;
use crate::fallible_entry::FallibleEntryExt;
use crate::prelude::*;
use crate::serialization::Event;
use crate::serialization::SendType;
use crate::serialization::wayland::ClientSurface;
use crate::serialization::wayland::DataDestinationRequest;
use crate::serialization::wayland::DataEvent;
use crate::serialization::wayland::DataRequest;
use crate::serialization::wayland::DataSource;
use crate::serialization::wayland::DataSourceEvent;
use crate::serialization::wayland::DataSourceRequest;
use crate::serialization::wayland::DataToTransfer;
use crate::serialization::wayland::DataTransferTarget;
use crate::utils;

impl WprsClientState {
    fn send_dnd_cancelled(&self, source_id: u64) {
        self.serializer
            .writer()
            .send(SendType::Object(Event::Data(DataEvent::SourceEvent(
                DataSourceEvent::DnDCancelled { source_id },
            ))));
    }

    #[instrument(skip(self), level = "debug")]
    pub(super) fn handle_data(&mut self, data: DataRequest) -> Result<()> {
        match data {
            DataRequest::SourceRequest(DataSourceRequest::StartDrag(start_drag)) => {
                if self.is_session_locked() || self.input.pressed_buttons.is_empty() {
                    debug!(
                        "cancelling StartDrag {} because session is locked or no pointer button is pressed on host",
                        start_drag.source_id
                    );
                    self.send_dnd_cancelled(start_drag.source_id);
                    return Ok(());
                }

                let Some(origin_surface) = self
                    .remote_display
                    .clients
                    .get(&start_drag.origin.client)
                    .and_then(|client| client.surfaces.get(&start_drag.origin.surface))
                    .map(|surface| surface.wl_surface().clone())
                else {
                    warn!(
                        "cancelling StartDrag {} for unknown origin surface {:?}",
                        start_drag.source_id, start_drag.origin
                    );
                    self.send_dnd_cancelled(start_drag.source_id);
                    return Ok(());
                };

                let Ok(dnd_actions) = DndAction::try_from(start_drag.source.dnd_actions) else {
                    warn!(
                        "cancelling StartDrag {} with invalid dnd actions {}",
                        start_drag.source_id, start_drag.source.dnd_actions
                    );
                    self.send_dnd_cancelled(start_drag.source_id);
                    return Ok(());
                };

                // TODO: support multiple seats
                if self.input.seat_objects.is_empty() {
                    self.send_dnd_cancelled(start_drag.source_id);
                    return Ok(());
                }

                let icon_surface = match start_drag.icon {
                    None => None,
                    Some(ClientSurface { client, surface }) => {
                        let client = self.remote_display.client(&client);
                        let remote_surface =
                            match client.surfaces.entry(surface).or_insert_with_result(|| {
                                RemoteSurface::new(
                                    client.id,
                                    surface,
                                    &self.globals.compositor_state,
                                    &self.qh,
                                    &mut self.object_bimap,
                                )
                            }) {
                                Ok(remote_surface) => remote_surface,
                                Err(err) => {
                                    self.send_dnd_cancelled(start_drag.source_id);
                                    return Err(err).location(loc!());
                                },
                            };
                        Some(remote_surface.wl_surface().clone())
                    },
                };

                let seat_obj = self.input.seat_objects.last().unwrap();

                let source = self
                    .globals
                    .data_device_manager_state
                    .create_drag_and_drop_source(
                        &self.qh,
                        start_drag.source.mime_types.iter().map(String::as_str),
                        dnd_actions,
                    );
                source.start_drag(
                    &seat_obj.data_device,
                    &origin_surface,
                    icon_surface.as_ref(),
                    start_drag.serial,
                );
                self.selection.set_dnd_source(start_drag.source_id, source);
            },
            DataRequest::SourceRequest(DataSourceRequest::CancelDrag(source_id)) => {
                // Dropping `DragSource` destroys the host `WlDataSource`.
                if self.selection.cancel_dnd_source_by_id(source_id) {
                    self.input.pressed_buttons.clear();
                }
            },
            DataRequest::SourceRequest(DataSourceRequest::SetSelection(
                source,
                mut source_metadata,
            )) => {
                if self.is_session_locked() {
                    debug!("ignoring SetSelection({source:?}) while session is locked");
                    return Ok(());
                }
                match source {
                    DataSource::Selection => {
                        // TODO: support multiple seats
                        if let (Some(seat_obj), Some(serial)) = (
                            self.input.seat_objects.last(),
                            self.input.last_implicit_grab_serial.take(),
                        ) {
                            source_metadata.mime_types.push("_wprs_marker".to_string());
                            let mime_types = source_metadata.mime_types.iter().map(String::as_str);
                            let source = self
                                .globals
                                .data_device_manager_state
                                .create_copy_paste_source(&self.qh, mime_types);
                            source.set_selection(&seat_obj.data_device, serial);
                            self.selection.clipboard_source = Some(source);
                        }
                    },
                    DataSource::Primary => {
                        if let (Some(seat_obj), Some(serial)) = (
                            self.input.seat_objects.last(),
                            self.input.last_mouse_down_serial.take(),
                        ) && let (
                            Some(primary_selection_manager_state),
                            Some(primary_selection_device),
                        ) = (
                            &self.globals.primary_selection_manager_state,
                            &seat_obj.primary_selection_device,
                        ) {
                            source_metadata.mime_types.push("_wprs_marker".to_string());
                            let mime_types = source_metadata.mime_types.iter().map(String::as_str);
                            let source = primary_selection_manager_state
                                .create_selection_source(&self.qh, mime_types);
                            source.set_selection(primary_selection_device, serial);
                            self.selection.primary_source = Some(source);
                        }
                    },
                }
            },
            DataRequest::DestinationRequest(DataDestinationRequest::DnDAcceptMimeType {
                offer_id,
                mime_type,
            }) => {
                if let Some(dnd_offer) = self.selection.dnd_offer_by_id(offer_id) {
                    // Use the host enter serial and call the raw `wl_data_offer`
                    // directly so post-drop `DndAction::Ask` accepts also go
                    // through after `wl_data_device.leave`.
                    dnd_offer.inner().accept(dnd_offer.serial, mime_type);
                }
            },
            DataRequest::DestinationRequest(DataDestinationRequest::RequestDataTransfer {
                target,
                mime_type,
                transfer_id,
            }) => {
                let writer = self.serializer.writer();
                let Some(conn_id) = writer.active_conn_id() else {
                    return Ok(());
                };
                if self.is_session_locked() {
                    debug!(
                        "rejecting RequestDataTransfer {transfer_id} ({target:?}, {mime_type:?}) while session is locked"
                    );
                    writer.send_on_connection(
                        conn_id,
                        SendType::Object(Event::Data(DataEvent::TransferData(
                            transfer_id,
                            DataToTransfer::empty_eof(),
                        ))),
                    );
                    return Ok(());
                }
                let read_pipe = match target {
                    DataTransferTarget::Primary => self
                        .selection
                        .primary_offer
                        .as_ref()
                        .and_then(|offer| offer.receive(mime_type.clone()).ok()),
                    DataTransferTarget::Selection => self
                        .selection
                        .clipboard_offer
                        .as_ref()
                        .and_then(|offer| offer.receive(mime_type.clone()).ok()),
                    DataTransferTarget::DnD(offer_id) => {
                        self.selection.dnd_offer_by_id(offer_id).and_then(|offer| {
                            data_offer::receive(offer.inner(), mime_type.clone()).ok()
                        })
                    },
                };
                if let Some(read_pipe) = read_pipe {
                    debug!("spawning receive thread for mime {mime_type} transfer {transfer_id}");
                    // The data source application will write to the other end
                    // of read_pipe at its convenience and then close the file
                    // descriptor, so spawn off a thread to stream `<= 64 KiB`
                    // chunks to the server until EOF (or disconnect). Always
                    // finish with `eof: true` (even empty bytes on error) so
                    // `wprsd` closes the requesting client's fd.
                    let session_locked = Arc::clone(&self.session_locked);
                    thread::spawn(move || {
                        debug!("in receive thread for mime {mime_type} transfer {transfer_id}");
                        utils::stream_read_pipe_chunks(read_pipe, |chunk| {
                            if session_locked.load(Ordering::Acquire) {
                                _ = writer.send_on_connection(
                                    conn_id,
                                    SendType::Object(Event::Data(DataEvent::TransferData(
                                        transfer_id,
                                        DataToTransfer::empty_eof(),
                                    ))),
                                );
                                return false;
                            }
                            debug!("read selection chunk for transfer {transfer_id}: {chunk:?}");
                            writer.send_on_connection(
                                conn_id,
                                SendType::Object(Event::Data(DataEvent::TransferData(
                                    transfer_id,
                                    chunk,
                                ))),
                            )
                        });
                    });
                } else {
                    writer.send_on_connection(
                        conn_id,
                        SendType::Object(Event::Data(DataEvent::TransferData(
                            transfer_id,
                            DataToTransfer::empty_eof(),
                        ))),
                    );
                }
            },
            DataRequest::DestinationRequest(DataDestinationRequest::DnDSetDestinationActions {
                offer_id,
                dnd_actions,
                preferred_action,
            }) => {
                if let Some(dnd_offer) = self.selection.dnd_offer_by_id(offer_id) {
                    let dnd_actions: DndAction = dnd_actions
                        .try_into()
                        .map_err(|()| anyhow!("invalid dnd actions"))
                        .location(loc!())?;
                    let preferred_action: DndAction = preferred_action
                        .try_into()
                        .map_err(|()| anyhow!("invalid preferred dnd action"))
                        .location(loc!())?;
                    if dnd_offer.inner().version() >= 3 {
                        dnd_offer.inner().set_actions(dnd_actions, preferred_action);
                    }
                }
            },
            DataRequest::DestinationRequest(DataDestinationRequest::DnDFinish { offer_id }) => {
                if let Some(dnd_offer) = self.selection.take_dnd_offer_by_id(offer_id) {
                    dnd_offer.finish();
                    dnd_offer.destroy();
                }
            },
            DataRequest::DestinationRequest(DataDestinationRequest::DnDCancel { offer_id }) => {
                if let Some(dnd_offer) = self.selection.take_dnd_offer_by_id(offer_id) {
                    dnd_offer.destroy();
                }
            },
            DataRequest::TransferData(transfer_id, data) => {
                if self.is_session_locked() {
                    return Ok(());
                }
                self.selection
                    .pending_send_pipes
                    .handle_chunk(transfer_id, data)
                    .location(loc!())?;
            },
        }
        Ok(())
    }
}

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

//! Selection, primary selection, and drag-and-drop request handlers.

use std::fs::File;
use std::io::Read;
use std::io::Write;
use std::os::fd::OwnedFd;
use std::thread;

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
use crate::serialization::wayland::DataSourceRequest;
use crate::serialization::wayland::DataToTransfer;

impl WprsClientState {
    #[instrument(skip(self), level = "debug")]
    pub(super) fn handle_data(&mut self, data: DataRequest) -> Result<()> {
        match data {
            DataRequest::SourceRequest(DataSourceRequest::StartDrag(mut source_metadata, icon)) => {
                let icon_surface = match icon {
                    None => None,
                    Some(ClientSurface { client, surface }) => {
                        let client = self.remote_display.client(&client);
                        let remote_surface = client
                            .surfaces
                            .entry(surface)
                            .or_insert_with_result(|| {
                                RemoteSurface::new(
                                    client.id,
                                    surface,
                                    &self.globals.compositor_state,
                                    &self.qh,
                                    &mut self.object_bimap,
                                )
                            })
                            .location(loc!())?;
                        Some(remote_surface.wl_surface())
                    },
                };

                // TODO: support multiple seats
                if let (Some(seat_obj), Some(serial)) = (
                    self.input.seat_objects.iter().last(),
                    self.input.last_mouse_down_serial.take(),
                ) {
                    source_metadata.mime_types.push("_wprs_marker".to_owned());
                    let source = self
                        .globals
                        .data_device_manager_state
                        .create_drag_and_drop_source(
                            &self.qh,
                            source_metadata.mime_types.iter().map(String::as_str),
                            // The error type is (). :(
                            source_metadata
                                .dnd_actions
                                .try_into()
                                .map_err(|_| anyhow!("invalid dnd actions"))
                                .location(loc!())?,
                        );
                    source.start_drag(
                        &seat_obj.data_device,
                        self.input.current_focus.as_ref().location(loc!())?,
                        icon_surface,
                        serial,
                    );
                    self.selection.dnd_source = Some(source);
                }
            },
            DataRequest::SourceRequest(DataSourceRequest::SetSelection(
                source,
                mut source_metadata,
            )) => {
                match source {
                    DataSource::Selection => {
                        // TODO: support multiple seats
                        if let (Some(seat_obj), Some(serial)) = (
                            self.input.seat_objects.iter().last(),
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
                            self.input.seat_objects.iter().last(),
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
                    DataSource::DnD => {},
                }
            },
            DataRequest::DestinationRequest(DataDestinationRequest::DnDAcceptMimeType(
                mime_type,
            )) => {
                if let Some(dnd_offer) = &self.selection.dnd_offer {
                    dnd_offer.accept_mime_type(self.selection.dnd_accept_counter, mime_type);
                    self.selection.dnd_accept_counter += 1;
                }
            },
            DataRequest::DestinationRequest(DataDestinationRequest::RequestDataTransfer(
                source,
                mime_type,
            )) => {
                let read_pipe = match source {
                    DataSource::Primary => {
                        let cur_offer = self
                            .selection
                            .primary_offer
                            .clone()
                            .ok_or(anyhow!("primary_selection_offer was empty"))?;

                        cur_offer.receive(mime_type.clone()).ok()
                    },
                    DataSource::Selection => {
                        let cur_offer = self
                            .selection
                            .clipboard_offer
                            .clone()
                            .ok_or(anyhow!("selection_offer was empty"))?;

                        cur_offer.receive(mime_type.clone()).ok()
                    },
                    DataSource::DnD => {
                        let cur_offer = self
                            .selection
                            .dnd_offer
                            .clone()
                            .ok_or(anyhow!("dnd_offer was empty"))?;

                        cur_offer.receive(mime_type.clone()).ok()
                    },
                };
                if let Some(mut read_pipe) = read_pipe {
                    debug!("spawning receive thread for mime {mime_type}");
                    let writer = self.serializer.writer().clone().into_inner();
                    // The data source application will write to the other end
                    // of read_pipe at its convenience and then close the file
                    // descriptor, so spawn off a thread to perform that read
                    // and send the data to the server whenever the read is
                    // completed. The thread will then terminate.
                    thread::spawn(move || -> Result<()> {
                        debug!("in receive thread for mime {mime_type}");
                        let mut buf = Vec::new();
                        let bytes_read = read_pipe.read_to_end(&mut buf).location(loc!())?;
                        debug!("read selection ({bytes_read:?} bytes): {buf:?}");
                        writer
                            .send(SendType::Object(Event::Data(DataEvent::TransferData(
                                source,
                                DataToTransfer(buf),
                            ))))
                            // This should be infallible, writer is an
                            // InfallibleWriter, but we can't prove that to the
                            // compiler for thread lifetime reasons.
                            .unwrap();
                        Ok(())
                    });
                }
            },
            DataRequest::DestinationRequest(DataDestinationRequest::DnDSetDestinationActions(
                action,
            )) => {
                if let Some(dnd_offer) = &self.selection.dnd_offer {
                    let action = action
                        .try_into()
                        .map_err(|_| anyhow!("invalid dnd action"))
                        .location(loc!())?;
                    dnd_offer.set_actions(action, action);
                }
            },
            DataRequest::DestinationRequest(DataDestinationRequest::DnDFinish) => {
                if let Some(dnd_offer) = &self.selection.dnd_offer {
                    dnd_offer.finish();
                }
            },
            DataRequest::TransferData(source, data) => {
                let write_pipe = match source {
                    DataSource::Primary => self.selection.primary_pipe.take().location(loc!())?,
                    DataSource::Selection => {
                        self.selection.clipboard_pipe.take().location(loc!())?
                    }, // TODO
                    DataSource::DnD => self.selection.dnd_pipe.take().location(loc!())?, // TODO
                };
                let fd = OwnedFd::from(write_pipe);
                let mut f = File::from(fd);
                // If data is large, the write may block if the reader (the
                // application requesting the data) isn't reading it quickly
                // enough, so do the write in a separate thread to avoid
                // blocking the event loop. The thread will then terminate.
                thread::spawn(move || {
                    f.write_all(&data.0).log_and_ignore(loc!());
                });
            },
        }
        Ok(())
    }
}

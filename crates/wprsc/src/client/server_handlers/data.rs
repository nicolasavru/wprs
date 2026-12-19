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

//! Drag-and-drop and clipboard/primary selection request handlers.

use std::os::fd::OwnedFd;

use smithay_client_toolkit::data_device_manager::data_offer;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::protocol::wl_data_device_manager::DndAction;
use smithay_client_toolkit::shell::WaylandSurface;
use wprs_protocol::fallible_entry::FallibleEntryExt;
use wprs_protocol::file_dnd;
use wprs_protocol::prelude::*;
use wprs_protocol::selection;
use wprs_protocol::selection::ApplyPeerOutcome;
use wprs_protocol::selection::HostSelectionBackend;
use wprs_protocol::serialization::Event;
use wprs_protocol::serialization::SendType;
use wprs_protocol::serialization::wayland::ClientSurface;
use wprs_protocol::serialization::wayland::DataDestinationRequest;
use wprs_protocol::serialization::wayland::DataEvent;
use wprs_protocol::serialization::wayland::DataRequest;
use wprs_protocol::serialization::wayland::DataSourceEvent;
use wprs_protocol::serialization::wayland::DataSourceRequest;
use wprs_protocol::serialization::wayland::DataToTransfer;
use wprs_protocol::serialization::wayland::SelectionKind;
use wprs_protocol::serialization::wayland::SelectionMessage;

use crate::client::HostDataControlDevice;
use crate::client::HostSelectionSource;
use crate::client::RemoteSurface;
use crate::client::WprsClientState;

impl WprsClientState {
    fn send_dnd_cancelled(&self, source_id: u64) {
        self.serializer
            .writer()
            .send(SendType::Object(Event::Data(DataEvent::SourceEvent(
                DataSourceEvent::DnDCancelled { source_id },
            ))));
    }

    #[instrument(skip_all, level = "debug")]
    pub(super) fn handle_selection(&mut self, msg: SelectionMessage) -> Result<()> {
        match msg {
            SelectionMessage::Offer {
                kind,
                selection_id,
                serial,
                mime_types,
            } => {
                let locked = self.is_session_locked();
                let resolved_serial = self.input.selection_serial(kind, serial);
                let outcome = self.selection.coordinator.apply_peer_offer(
                    kind,
                    selection_id,
                    mime_types,
                    locked,
                    |clean_mimes| {
                        let seat_obj = self.input.seat_objects.last()?;
                        let marked = selection::with_echo_marker(clean_mimes);
                        let active_dc = seat_obj
                            .data_control_device
                            .as_ref()
                            .map(HostDataControlDevice::protocol);
                        match selection::active_selection_backend(active_dc, kind) {
                            HostSelectionBackend::DataControl(_) => {
                                let manager = self.globals.data_control_manager.as_ref()?;
                                let device = seat_obj.data_control_device.as_ref()?;
                                let source = manager.create_data_source(&self.qh, &marked);
                                device.set_selection(kind, Some(&source));
                                Some(HostSelectionSource::DataControl(source))
                            },
                            HostSelectionBackend::DataDevice => {
                                let serial = resolved_serial?;
                                let mime_strs = marked.iter().map(String::as_str);
                                match kind {
                                    SelectionKind::Clipboard => {
                                        let source = self
                                            .globals
                                            .data_device_manager_state
                                            .create_copy_paste_source(&self.qh, mime_strs);
                                        source.set_selection(&seat_obj.data_device, serial);
                                        Some(HostSelectionSource::Clipboard(source))
                                    },
                                    SelectionKind::Primary => {
                                        let manager = self
                                            .globals
                                            .primary_selection_manager_state
                                            .as_ref()?;
                                        let device = seat_obj.primary_selection_device.as_ref()?;
                                        let source =
                                            manager.create_selection_source(&self.qh, mime_strs);
                                        source.set_selection(device, serial);
                                        Some(HostSelectionSource::Primary(source))
                                    },
                                }
                            },
                        }
                    },
                );
                match outcome {
                    ApplyPeerOutcome::IgnoredLocked => {
                        debug!(
                            ?kind,
                            selection_id = selection_id.0,
                            "Ignoring peer selection offer while session is locked."
                        );
                    },
                    ApplyPeerOutcome::IgnoredStale => {
                        debug!(
                            ?kind,
                            selection_id = selection_id.0,
                            "Ignoring stale peer selection offer."
                        );
                    },
                    ApplyPeerOutcome::BackendUnavailable => {
                        debug!(
                            ?kind,
                            selection_id = selection_id.0,
                            ?resolved_serial,
                            "Unable to install peer selection offer on host compositor."
                        );
                    },
                    ApplyPeerOutcome::ClearedPeer { previous } => {
                        if let Some(seat_obj) = self.input.seat_objects.last() {
                            match &previous {
                                HostSelectionSource::DataControl(_) => {
                                    if let Some(device) = &seat_obj.data_control_device
                                        && device.handles(kind)
                                    {
                                        device.set_selection(kind, None);
                                    }
                                },
                                HostSelectionSource::Clipboard(_) => {
                                    if let Some(serial) = resolved_serial {
                                        seat_obj.data_device.unset_selection(serial);
                                    }
                                },
                                HostSelectionSource::Primary(_) => {
                                    if let (Some(device), Some(serial)) =
                                        (&seat_obj.primary_selection_device, resolved_serial)
                                    {
                                        device.unset_selection(serial);
                                    }
                                },
                            }
                        }
                        drop(previous);
                    },
                    ApplyPeerOutcome::Applied { outbound_clear, .. } => {
                        if let Some(clear_msg) = outbound_clear {
                            self.send_selection_message(clear_msg);
                        }
                    },
                    ApplyPeerOutcome::NoChange => {},
                }
            },
            SelectionMessage::Read {
                kind,
                selection_id,
                transfer_id,
                mime_type,
            } => {
                let writer = self.serializer.writer();
                let Some(conn_id) = writer.active_conn_id() else {
                    return Ok(());
                };
                let read_fd = self
                    .selection
                    .coordinator
                    .local_handle_for_read(kind, selection_id, &mime_type, self.is_session_locked())
                    .and_then(|offer| offer.receive(mime_type.clone()));
                if let Some(read_fd) = read_fd {
                    debug!(
                        ?kind,
                        selection_id = selection_id.0,
                        transfer_id = transfer_id.0,
                        %mime_type,
                        "Starting non-blocking outbound selection transfer."
                    );
                    _ = self.conn.flush();
                    self.pipe_pump
                        .start_read(transfer_id, read_fd, move |chunk| {
                            debug!(
                                transfer_id = transfer_id.0,
                                len = chunk.data.len(),
                                eof = chunk.eof,
                                "Streaming selection chunk to server."
                            );
                            writer.send_on_connection(
                                conn_id,
                                SendType::Object(Event::Selection(SelectionMessage::Data {
                                    transfer_id,
                                    chunk,
                                })),
                            )
                        });
                } else {
                    debug!(
                        ?kind,
                        selection_id = selection_id.0,
                        transfer_id = transfer_id.0,
                        locked = self.is_session_locked(),
                        "Rejecting selection read with immediate EOF."
                    );
                    writer.send_on_connection(
                        conn_id,
                        SendType::Object(Event::Selection(SelectionMessage::Data {
                            transfer_id,
                            chunk: DataToTransfer::empty_eof(),
                        })),
                    );
                }
            },
            SelectionMessage::Data { transfer_id, chunk } => {
                if self.is_session_locked() {
                    return Ok(());
                }
                debug!(
                    transfer_id = transfer_id.0,
                    len = chunk.data.len(),
                    eof = chunk.eof,
                    "Received selection chunk from server."
                );
                self.pipe_pump.push_chunk(transfer_id, chunk);
            },
        }
        Ok(())
    }

    #[instrument(skip_all, level = "debug")]
    pub(super) fn handle_data(&mut self, data: DataRequest) -> Result<()> {
        match data {
            DataRequest::SourceRequest(DataSourceRequest::StartDrag(start_drag)) => {
                if self.is_session_locked()
                    || (self.input.pressed_buttons.is_empty()
                        && !self.input.touch.has_active_slots()
                        && !self.tablet.has_active_tool_grab())
                {
                    debug!(
                        "Cancelling StartDrag {} because no pointer button or touch point is active on host.",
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

                let has_file_uri_mime =
                    file_dnd::mime_list_has_file_dnd(&start_drag.source.mime_types);
                let raw_dnd_actions = if self.allow_file_dnd && has_file_uri_mime {
                    file_dnd::clamp_file_dnd_actions(start_drag.source.dnd_actions)
                } else {
                    start_drag.source.dnd_actions
                };
                let Ok(dnd_actions) = DndAction::try_from(raw_dnd_actions) else {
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
                                    self.globals.fractional_scale_manager(),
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

                let sanitized_mimes = selection::sanitize_mime_types(start_drag.source.mime_types);
                let offered_mimes =
                    selection::with_dnd_echo_marker(&sanitized_mimes, start_drag.source_id);
                let source = self
                    .globals
                    .data_device_manager_state
                    .create_drag_and_drop_source(
                        &self.qh,
                        offered_mimes.iter().map(String::as_str),
                        dnd_actions,
                    );
                let (toplevel_drag, pending_attach) = match (
                    start_drag.toplevel_drag,
                    self.globals.xdg_toplevel_drag_manager.as_ref(),
                ) {
                    (Some(td), Some(manager)) => {
                        let host_drag = manager.get_xdg_toplevel_drag(source.inner(), &self.qh);
                        let pending = match td.initial_attach {
                            Some(attach) => {
                                if let Some(window) =
                                    self.remote_display.toplevel_window(attach.toplevel)
                                {
                                    host_drag.attach(
                                        window.xdg_toplevel(),
                                        attach.offset.x,
                                        attach.offset.y,
                                    );
                                    None
                                } else {
                                    Some(attach)
                                }
                            },
                            None => None,
                        };
                        (Some(host_drag), pending)
                    },
                    _ => (None, None),
                };
                source.start_drag(
                    &seat_obj.data_device,
                    &origin_surface,
                    icon_surface.as_ref(),
                    start_drag.serial,
                );
                self.selection.set_dnd_source(
                    start_drag.source_id,
                    source,
                    toplevel_drag,
                    pending_attach,
                    has_file_uri_mime,
                );
            },
            DataRequest::SourceRequest(DataSourceRequest::StartInternalDrag {
                origin,
                icon,
                serial,
            }) => {
                if self.is_session_locked()
                    || (self.input.pressed_buttons.is_empty()
                        && !self.input.touch.has_active_slots()
                        && !self.tablet.has_active_tool_grab())
                    || self.input.seat_objects.is_empty()
                {
                    return Ok(());
                }
                let Some(origin_surface) = self
                    .remote_display
                    .clients
                    .get(&origin.client)
                    .and_then(|client| client.surfaces.get(&origin.surface))
                    .map(|surface| surface.wl_surface().clone())
                else {
                    warn!("Ignoring StartInternalDrag for unknown origin surface {origin:?}.");
                    return Ok(());
                };
                let icon_surface = match icon {
                    None => None,
                    Some(icon_cs) => {
                        let client = self.remote_display.client(&icon_cs.client);
                        let remote_surface = client
                            .surfaces
                            .entry(icon_cs.surface)
                            .or_insert_with_result(|| {
                                RemoteSurface::new(
                                    client.id,
                                    icon_cs.surface,
                                    &self.globals.compositor_state,
                                    self.globals.fractional_scale_manager(),
                                    &self.qh,
                                    &mut self.object_bimap,
                                )
                            })
                            .location(loc!())?;
                        Some(remote_surface.wl_surface().clone())
                    },
                };
                let seat_obj = self.input.seat_objects.last().unwrap();
                seat_obj.data_device.inner().start_drag(
                    None,
                    &origin_surface,
                    icon_surface.as_ref(),
                    serial,
                );
            },
            DataRequest::SourceRequest(DataSourceRequest::CancelDrag(source_id)) => {
                // Dropping `DragSource` destroys the host `WlDataSource`.
                if self.selection.cancel_dnd_source_by_id(source_id) {
                    self.input.pressed_buttons.clear();
                }
            },
            DataRequest::SourceRequest(DataSourceRequest::ToplevelDragAttach {
                source_id,
                attach,
            }) => {
                if self.is_session_locked() {
                    return Ok(());
                }
                let remote_display = &self.remote_display;
                self.selection.attach_or_defer_toplevel_drag(
                    source_id,
                    attach,
                    |host_drag, attach| {
                        let Some(window) = remote_display.toplevel_window(attach.toplevel) else {
                            return false;
                        };
                        host_drag.attach(window.xdg_toplevel(), attach.offset.x, attach.offset.y);
                        true
                    },
                );
            },
            DataRequest::DestinationRequest(DataDestinationRequest::DnDAcceptMimeType {
                offer_id,
                mime_type,
            }) => {
                if mime_type
                    .as_deref()
                    .is_some_and(|m| !selection::is_valid_mime_type(m))
                {
                    warn!(
                        offer_id,
                        "Ignoring DnDAcceptMimeType with invalid MIME type."
                    );
                    return Ok(());
                }
                if let Some(tracked) = self.selection.dnd_offer_by_id(offer_id) {
                    // Use the host enter serial and call the raw `wl_data_offer`
                    // directly so post-drop `DndAction::Ask` accepts also go
                    // through after `wl_data_device.leave`.
                    tracked
                        .offer
                        .inner()
                        .accept(tracked.offer.serial, mime_type);
                }
            },
            DataRequest::DestinationRequest(DataDestinationRequest::DnDRequestDataTransfer {
                offer_id,
                mime_type,
                transfer_id,
            }) => {
                let writer = self.serializer.writer();
                let Some(conn_id) = writer.active_conn_id() else {
                    return Ok(());
                };
                let file_mime_kind = self
                    .allow_file_dnd
                    .then(|| file_dnd::file_dnd_mime_kind(&mime_type))
                    .flatten();
                if let Some(mime_kind) = file_mime_kind {
                    let read_fd = (!self.is_session_locked())
                        .then(|| self.selection.dropped_dnd_offer_by_id(offer_id))
                        .flatten()
                        .and_then(|tracked| {
                            data_offer::receive(tracked.offer.inner(), mime_type.clone()).ok()
                        })
                        .map(OwnedFd::from);
                    if let Some(read_fd) = read_fd {
                        debug!(
                            offer_id,
                            transfer_id = transfer_id.0,
                            %mime_type,
                            "Starting bounded outbound file-DnD URI-list read."
                        );
                        _ = self.conn.flush();
                        let spawner = self.outbound_file_drops.spawner();
                        self.pipe_pump.start_read_bounded(
                            transfer_id,
                            read_fd,
                            file_dnd::MAX_FILE_DND_URI_LIST_BYTES,
                            move |outcome| {
                                let stream_writer = writer.clone();
                                file_dnd::dispatch_bounded_file_dnd_uri_list(
                                    transfer_id,
                                    mime_kind,
                                    true,
                                    outcome,
                                    &spawner,
                                    |chunk| {
                                        writer.send_on_connection(
                                            conn_id,
                                            SendType::Object(Event::Data(DataEvent::TransferData(
                                                transfer_id,
                                                chunk,
                                            ))),
                                        );
                                    },
                                    move |msg, cancel| {
                                        let is_abort =
                                            matches!(msg, file_dnd::FileDropMessage::Abort { .. });
                                        let wire_msg =
                                            SendType::Object(Event::Data(DataEvent::FileDrop(msg)));
                                        if is_abort {
                                            stream_writer.send_on_connection(conn_id, wire_msg)
                                        } else {
                                            stream_writer.send_on_connection_bulk_paced(
                                                conn_id,
                                                wire_msg,
                                                file_dnd::MAX_QUEUED_FILE_DROP_CHUNKS,
                                                cancel,
                                            )
                                        }
                                    },
                                );
                            },
                        );
                    } else {
                        debug!(
                            offer_id,
                            transfer_id = transfer_id.0,
                            locked = self.is_session_locked(),
                            "Rejecting file-DnD read (undropped, unknown, or locked) with immediate EOF."
                        );
                        writer.send_on_connection(
                            conn_id,
                            SendType::Object(Event::Data(DataEvent::TransferData(
                                transfer_id,
                                DataToTransfer::empty_eof(),
                            ))),
                        );
                    }
                    return Ok(());
                }
                let read_fd = (!self.is_session_locked()
                    && selection::is_valid_mime_type(&mime_type))
                .then(|| self.selection.dnd_offer_by_id(offer_id))
                .flatten()
                .and_then(|tracked| {
                    data_offer::receive(tracked.offer.inner(), mime_type.clone()).ok()
                })
                .map(OwnedFd::from);
                if let Some(read_fd) = read_fd {
                    debug!(
                        offer_id,
                        transfer_id = transfer_id.0,
                        %mime_type,
                        "Starting non-blocking outbound DnD transfer."
                    );
                    _ = self.conn.flush();
                    self.pipe_pump
                        .start_read(transfer_id, read_fd, move |chunk| {
                            debug!(
                                transfer_id = transfer_id.0,
                                len = chunk.data.len(),
                                eof = chunk.eof,
                                "Streaming DnD chunk to server."
                            );
                            writer.send_on_connection(
                                conn_id,
                                SendType::Object(Event::Data(DataEvent::TransferData(
                                    transfer_id,
                                    chunk,
                                ))),
                            )
                        });
                } else {
                    debug!(
                        offer_id,
                        transfer_id = transfer_id.0,
                        locked = self.is_session_locked(),
                        "Rejecting DnD read with immediate EOF."
                    );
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
                if let Some(tracked) = self.selection.dnd_offer_by_id(offer_id) {
                    let (dnd_actions, preferred_action) =
                        if self.allow_file_dnd && tracked.has_file_uri_mime {
                            (
                                file_dnd::clamp_file_dnd_actions(dnd_actions),
                                file_dnd::clamp_file_dnd_actions(preferred_action),
                            )
                        } else {
                            (dnd_actions, preferred_action)
                        };
                    let dnd_actions: DndAction = dnd_actions
                        .try_into()
                        .map_err(|()| anyhow!("invalid dnd actions"))
                        .location(loc!())?;
                    let preferred_action: DndAction = preferred_action
                        .try_into()
                        .map_err(|()| anyhow!("invalid preferred dnd action"))
                        .location(loc!())?;
                    if tracked.offer.inner().version() >= 3 {
                        tracked
                            .offer
                            .inner()
                            .set_actions(dnd_actions, preferred_action);
                    }
                }
            },
            DataRequest::DestinationRequest(DataDestinationRequest::DnDFinish { offer_id }) => {
                if let Some(tracked) = self.selection.take_dnd_offer_by_id(offer_id) {
                    tracked.offer.finish();
                    tracked.offer.destroy();
                }
            },
            DataRequest::DestinationRequest(DataDestinationRequest::DnDCancel { offer_id }) => {
                if let Some(tracked) = self.selection.take_dnd_offer_by_id(offer_id) {
                    tracked.offer.destroy();
                }
            },
            DataRequest::TransferData(transfer_id, data) => {
                if self.is_session_locked() {
                    return Ok(());
                }
                debug!(
                    transfer_id = transfer_id.0,
                    len = data.data.len(),
                    eof = data.eof,
                    "Received DnD chunk from server."
                );
                self.pipe_pump.push_chunk(transfer_id, data);
            },
            DataRequest::FileDrop(msg) => {
                if !self.allow_file_dnd || self.is_session_locked() {
                    return Ok(());
                }
                file_dnd::handle_incoming_file_drop(
                    msg,
                    &mut self.file_drop_store,
                    &mut self.pipe_pump,
                );
            },
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "data_tests.rs"]
mod tests;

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

//! Handlers for events from the wprs server.

mod activation;
mod cursor;
mod data;
mod idle_inhibit;
mod idle_notify;
mod keyboard_shortcuts_inhibit;
mod pointer_constraints;
mod pointer_warp;
mod surface;
mod system_bell;
mod tablet;
mod text_input;
mod xdg_shell;

use crate::client::DecodeResult;
use crate::client::RemoteSurface;
use crate::client::WprsClientState;
use crate::client::decode_worker::TileCacheDecodeOutcome;
use crate::client::subsurface;
use crate::fallible_entry::FallibleEntryExt;
use crate::prelude::*;
use crate::serialization::Capabilities;
use crate::serialization::ClientId;
use crate::serialization::Event;
use crate::serialization::RecvType;
use crate::serialization::Request;
use crate::serialization::SendType;
use crate::serialization::VideoFrame;
use crate::serialization::framing::CompressedTileStream;
use crate::serialization::wayland::CursorImage;
use crate::serialization::wayland::CursorImageStatus;
use crate::serialization::wayland::DataRequest;
use crate::serialization::wayland::SelectionMessage;
use crate::serialization::wayland::SurfaceEvent;
use crate::serialization::wayland::SurfaceEventPayload;
use crate::serialization::wayland::WlSurfaceId;

impl WprsClientState {
    fn request_buffer_resync(&mut self, client_id: ClientId, surface_id: WlSurfaceId) {
        self.decode_pipeline
            .drop_video_decoder(client_id, surface_id)
            .log_and_ignore(loc!());
        if let Some(client) = self.remote_display.clients.get_mut(&client_id)
            && let Some(remote_surface) = client.surfaces.get_mut(&surface_id)
        {
            remote_surface.drop_buffer();
        }
        self.serializer
            .writer()
            .send(SendType::Object(Event::Surface(SurfaceEvent {
                surface_id,
                payload: SurfaceEventPayload::BufferResyncRequested,
            })));
    }

    #[instrument(skip(self), level = "debug")]
    fn handle_client_disconnected(&mut self, client: ClientId) -> Result<()> {
        self.decode_pipeline
            .drop_client_video_decoders(client)
            .log_and_ignore(loc!());
        self.cancel_pointer_gestures_for_client(client);
        self.on_touch_client_disconnected(client);
        self.on_tablet_client_disconnected(client);
        self.clear_relative_pointer_focus_for_client(client);
        self.remove_pointer_constraints_for_client(client);
        self.on_text_input_client_disconnected(client);
        self.remove_idle_inhibitors_for_client(client);
        self.remove_keyboard_shortcuts_inhibit_for_client(client);
        self.input.clear_cursor_for_client(client);
        self.selection
            .clear_pending_toplevel_drag_attach_for_client(client);
        self.clear_toplevel_children_of_client(client);
        if let Some(mut remote_client) = self.remote_display.clients.remove(&client) {
            subsurface::detach_all_subsurfaces(&mut remote_client.surfaces);
        }
        self.object_bimap.retain(|cs, _| cs.client != client);
        Ok(())
    }

    #[instrument(skip(self), level = "debug")]
    fn handle_capabilities(&mut self, caps: Capabilities) -> Result<()> {
        let can_resume = caps.tile_cache_resumed
            && !self.tile_cache_dirty
            && self.tile_cache_session_id != [0u8; 16]
            && caps.tile_cache_session_id == self.tile_cache_session_id
            && self.last_applied_cache_seq > 0;
        if can_resume {
            self.last_connect_tile_cache_resumed = true;
            info!(
                last_applied_seq = self.last_applied_cache_seq,
                "Server confirmed warm RAM tile cache resume.",
            );
        } else {
            if caps.tile_cache_resumed {
                warn!(
                    last_applied_seq = self.last_applied_cache_seq,
                    dirty = self.tile_cache_dirty,
                    "Server reported tile cache resume despite mismatched local client state; clearing cache.",
                );
            }
            self.last_connect_tile_cache_resumed = false;
            self.decode_pipeline.clear_tile_cache().location(loc!())?;
            self.tile_cache_session_id = caps.tile_cache_session_id;
            self.last_applied_cache_seq = 0;
            self.tile_cache_dirty = false;
        }
        self.capabilities.set(caps).location(loc!())
    }

    #[instrument(
        skip_all,
        fields(
            client = buffer_stream.header.client.0,
            surface = buffer_stream.header.surface.0,
            frame_seq = buffer_stream.header.frame_seq,
        ),
        level = "debug"
    )]
    fn dispatch_raw_buffer(&mut self, buffer_stream: CompressedTileStream) -> Result<()> {
        let client_id = buffer_stream.header.client;
        let surface_id = buffer_stream.header.surface;
        let frame_seq = buffer_stream.header.frame_seq;

        let prev_buffer = if let Some(client) = self.remote_display.clients.get_mut(&client_id)
            && let Some(remote_surface) = client.surfaces.get_mut(&surface_id)
        {
            remote_surface.decoding = true;
            remote_surface.buffer.take()
        } else {
            None
        };

        if let Err(err) = self.decode_pipeline.decode_frame(
            client_id,
            surface_id,
            frame_seq,
            buffer_stream,
            prev_buffer,
        ) {
            self.tile_cache_dirty = true;
            if let Some(client) = self.remote_display.clients.get_mut(&client_id)
                && let Some(remote_surface) = client.surfaces.get_mut(&surface_id)
            {
                remote_surface.decoding = false;
            }
            self.request_buffer_resync(client_id, surface_id);
            self.serializer
                .writer()
                .send(SendType::Object(Event::FrameAck { seq: frame_seq }));
            return Err(err).location(loc!());
        }
        Ok(())
    }

    #[instrument(
        skip_all,
        fields(
            client = video_frame.client.0,
            surface = video_frame.surface.0,
            frame_seq = video_frame.frame_seq,
        ),
        level = "debug"
    )]
    fn dispatch_video_frame(&mut self, video_frame: VideoFrame) -> Result<()> {
        let client_id = video_frame.client;
        let surface_id = video_frame.surface;
        let frame_seq = video_frame.frame_seq;

        let prev_buffer = if let Some(client) = self.remote_display.clients.get_mut(&client_id)
            && let Some(remote_surface) = client.surfaces.get_mut(&surface_id)
        {
            remote_surface.decoding = true;
            remote_surface.buffer.take()
        } else {
            None
        };

        if let Err(err) = self.decode_pipeline.decode_video_frame(
            client_id,
            surface_id,
            frame_seq,
            video_frame,
            prev_buffer,
        ) {
            if let Some(client) = self.remote_display.clients.get_mut(&client_id)
                && let Some(remote_surface) = client.surfaces.get_mut(&surface_id)
            {
                remote_surface.decoding = false;
            }
            self.request_buffer_resync(client_id, surface_id);
            self.serializer
                .writer()
                .send(SendType::Object(Event::FrameAck { seq: frame_seq }));
            return Err(err).location(loc!());
        }
        Ok(())
    }

    fn is_immediate_request(request: &RecvType<Request>) -> bool {
        matches!(
            request,
            RecvType::Object(
                Request::HeartbeatAck { .. }
                    | Request::CursorImage(CursorImage {
                        status: CursorImageStatus::Hidden | CursorImageStatus::Named(_),
                        ..
                    })
                    | Request::Selection(SelectionMessage::Data { .. })
                    | Request::Data(DataRequest::TransferData(..))
            )
        )
    }

    fn dispatch_immediate_request(&mut self, request: RecvType<Request>) -> Result<()> {
        match request {
            RecvType::Object(Request::HeartbeatAck { seq: _ }) => Ok(()),
            RecvType::Object(Request::CursorImage(cursor_image)) => {
                self.handle_cursor_image(cursor_image)
            },
            RecvType::Object(Request::Selection(selection)) => self.handle_selection(selection),
            RecvType::Object(Request::Data(data)) => self.handle_data(data),
            other => unreachable!("non-immediate request routed to immediate handler: {other:?}"),
        }
    }

    fn dispatch_ordered_request(&mut self, request: RecvType<Request>) -> Result<()> {
        assert!(
            !self.decode_pipeline.is_in_flight(),
            "Ordered request dispatched while decode is in flight.",
        );
        match request {
            RecvType::Connected(_) => unreachable!("client never receives RecvType::Connected"),
            RecvType::Disconnected => unreachable!("client never receives RecvType::Disconnected"),
            RecvType::Object(Request::Surface(surface)) => self.handle_surface(surface),
            RecvType::Object(Request::Toplevel(toplevel)) => self.handle_toplevel(toplevel),
            RecvType::Object(Request::Popup(popup)) => self.handle_popup(popup),
            RecvType::Object(Request::CursorImage(cursor_image)) => {
                self.handle_cursor_image(cursor_image)
            },
            RecvType::Object(Request::Selection(selection)) => self.handle_selection(selection),
            RecvType::Object(Request::Data(data)) => self.handle_data(data),
            RecvType::Object(Request::Activation(activation)) => self.handle_activation(activation),
            RecvType::Object(Request::PointerConstraint(constraint)) => {
                self.handle_pointer_constraint(constraint)
            },
            RecvType::Object(Request::PointerWarp(warp)) => self.handle_pointer_warp(warp),
            RecvType::Object(Request::TextInput(text_input)) => self.handle_text_input(text_input),
            RecvType::Object(Request::IdleInhibit(idle_inhibit)) => {
                self.handle_idle_inhibit(idle_inhibit)
            },
            RecvType::Object(Request::IdleNotify(idle_notify)) => {
                self.handle_idle_notify(idle_notify)
            },
            RecvType::Object(Request::KeyboardShortcutsInhibit(inhibit)) => {
                self.handle_keyboard_shortcuts_inhibit(inhibit)
            },
            RecvType::Object(Request::SystemBell(system_bell)) => {
                self.handle_system_bell(system_bell)
            },
            RecvType::Object(Request::Tablet(tablet)) => self.handle_tablet(tablet),
            RecvType::Object(Request::ClientDisconnected(client)) => {
                self.handle_client_disconnected(client)
            },
            RecvType::Object(Request::Capabilities(caps)) => self.handle_capabilities(caps),
            RecvType::Object(Request::HeartbeatAck { seq: _ }) => Ok(()),
            RecvType::RawBuffer(buffer) => self.dispatch_raw_buffer(buffer),
            RecvType::VideoFrame(frame) => self.dispatch_video_frame(frame),
        }
    }

    fn drain_pending_ordered_requests(&mut self) {
        while let Some(request) = self.decode_pipeline.next_ready_ordered_request() {
            self.dispatch_ordered_request(request)
                .log_and_ignore(loc!());
        }
    }

    #[instrument(
        skip_all,
        fields(
            session_gen = result.session_gen,
            client = result.client_id.0,
            surface = result.surface_id.0,
            frame_seq = result.frame_seq,
        ),
        level = "debug"
    )]
    pub fn handle_decode_result(&mut self, result: DecodeResult) {
        let DecodeResult {
            session_gen,
            client_id,
            surface_id,
            frame_seq,
            outcome,
            cache_outcome,
        } = result;
        if !self.decode_pipeline.finish_in_flight(session_gen) {
            debug!("Discarding stale decode result from a disconnected session.");
            return;
        }
        match cache_outcome {
            TileCacheDecodeOutcome::Unchanged => {},
            TileCacheDecodeOutcome::Applied { seq, reset_applied } => {
                if reset_applied {
                    self.tile_cache_dirty = false;
                }
                if !self.tile_cache_dirty {
                    self.last_applied_cache_seq = seq;
                }
            },
            TileCacheDecodeOutcome::Dirty => {
                self.tile_cache_dirty = true;
            },
        }

        let apply_res: Result<()> = match outcome {
            Ok(decoded) => (|| -> Result<()> {
                let client = self.remote_display.client(&client_id);
                let remote_surface = client
                    .surfaces
                    .entry(surface_id)
                    .or_insert_with_result(|| {
                        RemoteSurface::new(
                            client.id,
                            surface_id,
                            &self.globals.compositor_state,
                            self.globals.fractional_scale_manager(),
                            &self.qh,
                            &mut self.object_bimap,
                        )
                    })
                    .location(loc!())?;
                remote_surface.decoding = false;
                if let Some(uncommitted) = remote_surface
                    .pending_decoded_damage
                    .replace(decoded.damage)
                {
                    remote_surface
                        .frame_damage
                        .merge_decoded_commit(uncommitted, None);
                }
                remote_surface.buffer = Some(decoded.buffer);
                Ok(())
            })(),
            Err(err) => {
                if let Some(client) = self.remote_display.clients.get_mut(&client_id)
                    && let Some(remote_surface) = client.surfaces.get_mut(&surface_id)
                {
                    remote_surface.decoding = false;
                }
                Err(err)
            },
        };

        if let Err(err) = apply_res {
            Err::<(), _>(err).log_and_ignore(loc!());
            // Request resync before acknowledging the credit so any deferred
            // flush triggered by `FrameAck` sends a full frame instead of an
            // incremental delta against corrupt state.
            self.request_buffer_resync(client_id, surface_id);
        }
        self.serializer
            .writer()
            .send(SendType::Object(Event::FrameAck { seq: frame_seq }));

        self.drain_pending_ordered_requests();
    }

    #[instrument(skip(self), level = "debug")]
    pub fn handle_request(&mut self, request: RecvType<Request>) {
        self.record_server_activity();
        if Self::is_immediate_request(&request) {
            self.dispatch_immediate_request(request)
                .log_and_ignore(loc!());
            return;
        }
        let Some(request) = self.decode_pipeline.enqueue_if_in_flight(request) else {
            return;
        };
        self.dispatch_ordered_request(request)
            .log_and_ignore(loc!());
        // TODO: maybe send errors back to the server.
    }

    #[cfg(test)]
    pub(crate) fn drain_pending_decode(&mut self) {
        while self.decode_pipeline.is_in_flight() {
            let result = self
                .decode_pipeline
                .recv_result_for_test()
                .expect("decode result channel must remain available for drain_pending_decode");
            self.handle_decode_result(result);
        }
    }
}

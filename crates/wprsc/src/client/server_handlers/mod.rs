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

use std::collections::HashMap;
use std::collections::HashSet;
use std::mem;
use std::time::Instant;

#[cfg(all(target_os = "linux", feature = "vulkan"))]
use smithay_client_toolkit::reexports::client::protocol::wl_output::Transform;
use wprs_proto::fallible_entry::FallibleEntryExt;
use wprs_proto::loopback_forward::EnsureForwardOutcome;
use wprs_proto::prelude::*;
use wprs_proto::serialization::Capabilities;
use wprs_proto::serialization::ClientId;
use wprs_proto::serialization::Event;
use wprs_proto::serialization::OpenUrlRequest;
use wprs_proto::serialization::OpenUrlResult;
use wprs_proto::serialization::RecvType;
use wprs_proto::serialization::Request;
use wprs_proto::serialization::SendType;
#[cfg(all(target_os = "linux", feature = "vulkan"))]
use wprs_proto::serialization::VideoCodec;
use wprs_proto::serialization::VideoFrame;
use wprs_proto::serialization::framing::CompressedTileStream;
use wprs_proto::serialization::wayland::ClientSurface;
use wprs_proto::serialization::wayland::CursorImage;
use wprs_proto::serialization::wayland::CursorImageStatus;
use wprs_proto::serialization::wayland::DataRequest;
use wprs_proto::serialization::wayland::SelectionMessage;
use wprs_proto::serialization::wayland::SurfaceEvent;
use wprs_proto::serialization::wayland::SurfaceEventPayload;
use wprs_proto::serialization::wayland::WlSurfaceId;
use wprs_proto::url_open;

use crate::client::DecodeResult;
use crate::client::RemoteSurface;
use crate::client::Role;
use crate::client::WprsClientState;
use crate::client::decode_worker::DecodedFramePayload;
use crate::client::decode_worker::TileCacheDecodeOutcome;
use crate::client::subsurface;
use crate::client::surface_lifecycle;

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
        self.remove_local_grab_override_for_client(client);
        self.input.clear_cursor_for_client(client);
        self.input.clear_host_focus_for_client(client);
        self.preserved_surfaces.retain(|cs| cs.client != client);
        self.preserved_live_children
            .retain(|cs| cs.client != client);
        self.selection
            .clear_pending_toplevel_drag_attach_for_client(client);
        self.clear_toplevel_children_of_client(client);
        if let Some(mut remote_client) = self.remote_display.clients.remove(&client) {
            let mut surface_ids: Vec<WlSurfaceId> =
                remote_client.surfaces.keys().copied().collect();
            surface_ids.sort_unstable_by_key(|id| id.0);
            self.decode_pipeline
                .record_client_surfaces_destroyed(client, surface_ids.clone())
                .log_and_ignore(loc!());
            let mut removed_session_keys = Vec::new();
            for surface_id in surface_ids {
                if let Some(surface) = remote_client.surfaces.get_mut(&surface_id) {
                    surface.clear_host_alpha_modifier();
                    surface.clear_host_background_effect();
                    surface.clear_host_syncobj_surface();
                    if let Some(Role::XdgToplevel(toplevel)) = &mut surface.role {
                        toplevel.apply_parent_update(None, None);
                        if let Some(name) = toplevel.clear_host_toplevel_session() {
                            removed_session_keys.push(name);
                        }
                        toplevel.clear_host_dialog();
                    }
                }
            }
            self.on_remote_toplevel_session_detached(&removed_session_keys);
            let plan = surface_lifecycle::plan_client_teardown(&remote_client.surfaces, |_| false);
            for sub_id in plan.subsurfaces_to_detach {
                subsurface::detach_subsurface(sub_id, &mut remote_client.surfaces);
            }
            for popup_id in plan.popups_lifo {
                let _ = remote_client.surfaces.remove(&popup_id);
            }
            for surface_id in plan.remaining_surfaces {
                let _ = remote_client.surfaces.remove(&surface_id);
            }
        }
        self.object_bimap.retain(|cs, _| cs.client != client);
        Ok(())
    }

    #[instrument(skip(self), level = "debug")]
    fn handle_capabilities(&mut self, caps: Capabilities) -> Result<()> {
        self.current_server_instance_id =
            (caps.server_instance_id != [0u8; 16]).then_some(caps.server_instance_id);
        if !self.preserved_surfaces.is_empty()
            && self.preserved_server_instance_id != self.current_server_instance_id
        {
            info!(
                preserved = self.preserved_surfaces.len(),
                "Server instance ID changed on reconnect; tearing down preserved windows.",
            );
            self.teardown_all_remote_surfaces_ordered();
        }
        self.ensure_host_session_for_capabilities(caps.remote_host_id);
        self.update_host_colors_for_capabilities(caps.remote_host_id, caps.server_instance_id);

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

    #[instrument(skip(self), level = "debug")]
    fn handle_initial_sync_complete(&mut self) -> Result<()> {
        self.preserved_server_instance_id = None;
        let live_children = mem::take(&mut self.preserved_live_children);
        self.record_initial_sync_complete();
        if self.preserved_surfaces.is_empty() {
            self.reconcile_host_session_after_initial_sync();
            let _ = self.conn.flush();
            return Ok(());
        }

        let stale = mem::take(&mut self.preserved_surfaces);
        let mut stale_by_client: HashMap<ClientId, HashSet<WlSurfaceId>> = HashMap::new();
        for target in stale {
            stale_by_client
                .entry(target.client)
                .or_default()
                .insert(target.surface);
        }
        let mut live_by_client: HashMap<ClientId, HashSet<WlSurfaceId>> = HashMap::new();
        for target in live_children {
            live_by_client
                .entry(target.client)
                .or_default()
                .insert(target.surface);
        }

        let mut client_ids: Vec<ClientId> = stale_by_client.keys().copied().collect();
        client_ids.sort_unstable_by_key(|id| id.0);
        let empty_surfaces = HashMap::new();
        let empty_live = HashSet::new();

        let mut plans = Vec::with_capacity(client_ids.len());
        for client_id in client_ids {
            let client_stale = &stale_by_client[&client_id];
            let client_live = live_by_client.get(&client_id).unwrap_or(&empty_live);
            let surfaces = self
                .remote_display
                .clients
                .get(&client_id)
                .map_or(&empty_surfaces, |client| &client.surfaces);
            let plan = surface_lifecycle::plan_initial_sync_reconciliation(
                surfaces,
                client_stale,
                client_live,
            );
            plans.push((client_id, plan));
        }

        let alpha_manager = self.globals.alpha_modifier_manager.as_ref();
        for (client_id, plan) in &plans {
            if plan.alive_uncommitted_subsurfaces.is_empty() {
                continue;
            }
            let Some(client) = self.remote_display.clients.get_mut(client_id) else {
                continue;
            };
            let mut updated = Vec::new();
            for &surface_id in &plan.alive_uncommitted_subsurfaces {
                if let Some(surface) = client.surfaces.get_mut(&surface_id)
                    && surface.set_reconnecting_dimmed(false, alpha_manager, &self.qh)
                {
                    updated.push(surface_id);
                }
            }
            Self::commit_updated_surfaces_bottom_up(client, updated);
        }

        // Clear surviving toplevel parent references before destroying pruned
        // surfaces so Wayland teardown order stays strict across clients.
        for (client_id, plan) in &plans {
            for &surface_id in &plan.to_prune {
                self.clear_toplevel_children_of_surface(ClientSurface {
                    client: *client_id,
                    surface: surface_id,
                });
            }
        }
        for (client_id, plan) in plans {
            for surface_id in plan.to_prune {
                self.handle_surface_destroy(ClientSurface {
                    client: client_id,
                    surface: surface_id,
                });
            }
            if !plan.surviving_parents_to_commit.is_empty()
                && let Some(client) = self.remote_display.clients.get_mut(&client_id)
            {
                Self::commit_updated_surfaces_bottom_up(client, plan.surviving_parents_to_commit);
            }
        }
        self.remote_display
            .clients
            .retain(|_, client| !client.surfaces.is_empty());
        self.reconcile_host_session_after_initial_sync();
        let _ = self.conn.flush();
        Ok(())
    }

    #[instrument(
        skip_all,
        fields(
            client = buffer_stream.header.client,
            surface = buffer_stream.header.surface,
            frame_seq = buffer_stream.header.frame_seq,
        ),
        level = "debug"
    )]
    fn dispatch_raw_buffer(&mut self, buffer_stream: CompressedTileStream) -> Result<()> {
        let client_id = ClientId(buffer_stream.header.client);
        let surface_id = WlSurfaceId(buffer_stream.header.surface);
        let frame_seq = buffer_stream.header.frame_seq;

        let (prev_buffer, overlay_eligible) = if let Some(client) =
            self.remote_display.clients.get_mut(&client_id)
            && let Some(remote_surface) = client.surfaces.get_mut(&surface_id)
        {
            remote_surface.decoding = true;
            let eligible = !matches!(remote_surface.role, Some(Role::Cursor));
            (remote_surface.buffer.take(), eligible)
        } else {
            (None, true)
        };

        if let Err(err) = self.decode_pipeline.decode_frame(
            client_id,
            surface_id,
            frame_seq,
            buffer_stream,
            prev_buffer,
            overlay_eligible,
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

        let (prev_buffer, overlay_eligible, hw_decode_eligible) = if let Some(client) =
            self.remote_display.clients.get_mut(&client_id)
            && let Some(remote_surface) = client.surfaces.get_mut(&surface_id)
        {
            remote_surface.decoding = true;
            let eligible = !matches!(remote_surface.role, Some(Role::Cursor));
            #[cfg(all(target_os = "linux", feature = "vulkan"))]
            let hw_eligible = self.globals.dmabuf_params_factory.is_some()
                && eligible
                && (video_frame.codec != VideoCodec::Av1
                    || !cfg!(feature = "av1")
                    || (remote_surface.buffer_transform == Transform::Normal
                        && remote_surface.current_viewport_state.src.is_none()));
            #[cfg(not(all(target_os = "linux", feature = "vulkan")))]
            let hw_eligible = false;
            (remote_surface.buffer.take(), eligible, hw_eligible)
        } else {
            #[cfg(all(target_os = "linux", feature = "vulkan"))]
            let hw_eligible = self.globals.dmabuf_params_factory.is_some();
            #[cfg(not(all(target_os = "linux", feature = "vulkan")))]
            let hw_eligible = false;
            (None, true, hw_eligible)
        };

        if let Err(err) = self.decode_pipeline.decode_video_frame(
            client_id,
            surface_id,
            frame_seq,
            video_frame,
            prev_buffer,
            overlay_eligible,
            hw_decode_eligible,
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

    #[instrument(skip(self), level = "debug")]
    fn handle_local_shm_pool_resize(&mut self, pool_id: u32, new_size: u32) -> Result<()> {
        self.drain_local_fd_channel();
        self.local_shm.handle_pool_resize(pool_id, new_size)
    }

    fn handle_local_dmabuf_destroy_buffer(&mut self, local_buf_id: u64) -> Result<()> {
        self.drain_local_fd_channel();
        self.local_dmabuf.destroy_buffer(local_buf_id);
        Ok(())
    }

    fn handle_local_dmabuf_destroy_timeline(&mut self, timeline_id: u64) -> Result<()> {
        self.drain_local_fd_channel();
        self.local_dmabuf.destroy_timeline(timeline_id);
        Ok(())
    }

    fn open_url_with_loopback(&mut self, raw_url: &str, now: Instant) -> Result<()> {
        let validated = self.url_opener.authorize_open_url(raw_url, now)?;
        let bound_port = if self.allow_open_url_loopback
            && let Some(target) = url_open::detect_loopback_target(&validated)
        {
            let local_same_host = self.capabilities.is_local_shm();
            let writer = self.serializer.writer();
            let mut send = |event: Event| writer.send(SendType::Object(event));
            let ensure_outcome =
                self.loopback_forwarder
                    .ensure_forward(target, local_same_host, now, &mut send)?;
            (ensure_outcome == EnsureForwardOutcome::NewlyBound).then_some(target.port)
        } else {
            None
        };
        if let Err(err) = self.url_opener.open_validated(&validated) {
            if let Some(port) = bound_port {
                self.loopback_forwarder.remove_forward_if_idle(port);
            }
            return Err(err);
        }
        Ok(())
    }

    #[instrument(skip(self, req), fields(request_id = req.request_id), level = "debug")]
    fn handle_open_url(&mut self, req: OpenUrlRequest) -> Result<()> {
        let error = match self.open_url_with_loopback(&req.url, Instant::now()) {
            Ok(()) => None,
            Err(err) => {
                debug!(
                    request_id = req.request_id,
                    "Rejected or failed OpenUrl request: {err}",
                );
                Some(url_open::sanitize_open_url_error(&err.to_string()))
            },
        };
        self.serializer
            .writer()
            .send(SendType::Object(Event::OpenUrlResult(OpenUrlResult {
                request_id: req.request_id,
                error,
            })));
        Ok(())
    }

    fn handle_loopback_data(&mut self, conn_id: u64, data: Vec<u8>) -> Result<()> {
        let writer = self.serializer.writer();
        let mut send = |event: Event| writer.send(SendType::Object(event));
        self.loopback_forwarder
            .handle_data(conn_id, data, Instant::now(), &mut send);
        Ok(())
    }

    fn handle_loopback_close(&mut self, conn_id: u64, write_eof: bool) -> Result<()> {
        let writer = self.serializer.writer();
        let mut send = |event: Event| writer.send(SendType::Object(event));
        self.loopback_forwarder
            .handle_close(conn_id, write_eof, Instant::now(), &mut send);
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
                    | Request::Data(DataRequest::TransferData(..) | DataRequest::FileDrop(_))
                    | Request::LoopbackData { .. }
                    | Request::LoopbackClose { .. }
                    | Request::ServerInfo { .. }
                    | Request::SetLogLevelResult { .. }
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
            RecvType::Object(Request::LoopbackData { conn_id, data }) => {
                self.handle_loopback_data(conn_id, data)
            },
            RecvType::Object(Request::LoopbackClose { conn_id, write_eof }) => {
                self.handle_loopback_close(conn_id, write_eof)
            },
            RecvType::Object(Request::ServerInfo {
                request_id,
                payload_json,
            }) => self.handle_server_info(request_id, payload_json),
            RecvType::Object(Request::SetLogLevelResult {
                request_id,
                ok,
                stderr,
                file,
                error,
            }) => self.handle_set_log_level_result(request_id, ok, stderr, file, error),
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
            RecvType::Object(Request::RemoveAppSessionKeys(keys)) => {
                self.handle_remove_app_session_keys(keys);
                Ok(())
            },
            RecvType::Object(Request::ActiveAppSessionKeys(keys)) => {
                self.handle_active_app_session_keys(keys);
                Ok(())
            },
            RecvType::Object(Request::InitialSyncComplete) => self.handle_initial_sync_complete(),
            RecvType::Object(Request::LocalShmPoolResize { pool_id, new_size }) => {
                self.handle_local_shm_pool_resize(pool_id, new_size)
            },
            RecvType::Object(Request::LocalDmabufDestroyBuffer { local_buf_id }) => {
                self.handle_local_dmabuf_destroy_buffer(local_buf_id)
            },
            RecvType::Object(Request::LocalDmabufDestroyTimeline { timeline_id }) => {
                self.handle_local_dmabuf_destroy_timeline(timeline_id)
            },
            RecvType::Object(Request::HeartbeatAck { seq: _ }) => Ok(()),
            RecvType::Object(Request::OpenUrl(open_url)) => self.handle_open_url(open_url),
            RecvType::Object(Request::LoopbackData { conn_id, data }) => {
                self.handle_loopback_data(conn_id, data)
            },
            RecvType::Object(Request::LoopbackClose { conn_id, write_eof }) => {
                self.handle_loopback_close(conn_id, write_eof)
            },
            RecvType::Object(Request::ServerInfo {
                request_id,
                payload_json,
            }) => self.handle_server_info(request_id, payload_json),
            RecvType::Object(Request::SetLogLevelResult {
                request_id,
                ok,
                stderr,
                file,
                error,
            }) => self.handle_set_log_level_result(request_id, ok, stderr, file, error),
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
            evicted_video,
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
                match decoded.payload {
                    DecodedFramePayload::Shm(buffer) => {
                        #[cfg(all(target_os = "linux", feature = "vulkan"))]
                        if evicted_video {
                            remote_surface.hw_video.mark_teardown_pending();
                        }
                        #[cfg(not(all(target_os = "linux", feature = "vulkan")))]
                        let _ = evicted_video;
                        remote_surface.buffer = Some(buffer);
                    },
                    #[cfg(all(target_os = "linux", feature = "vulkan"))]
                    DecodedFramePayload::HwVideo {
                        preserved_shm,
                        frame,
                    } => {
                        remote_surface.buffer = preserved_shm;
                        remote_surface
                            .hw_video
                            .import_and_stage(
                                frame,
                                self.globals.dmabuf_params_factory.as_ref(),
                                &self.qh,
                            )
                            .location(loc!())?;
                    },
                }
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

        if self.pending_debug_overlay_refresh {
            self.pending_debug_overlay_refresh = false;
            self.refresh_debug_overlay_surfaces();
        }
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

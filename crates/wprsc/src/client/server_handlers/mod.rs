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
pub(crate) use cursor::is_resize_edge_cursor;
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
use wprs_protocol::constants::WAN_CONSTRAINED_MIN_RTT;
use wprs_protocol::fallible_entry::FallibleEntryExt;
use wprs_protocol::loopback_forward::EnsureForwardOutcome;
use wprs_protocol::pipe_pump::WAN_DATA_TRANSFER_CHUNK_BYTES;
use wprs_protocol::prelude::*;
use wprs_protocol::serialization::Capabilities;
use wprs_protocol::serialization::ClientId;
use wprs_protocol::serialization::Event;
use wprs_protocol::serialization::OpenUrlRequest;
use wprs_protocol::serialization::OpenUrlResult;
use wprs_protocol::serialization::RecvType;
use wprs_protocol::serialization::Request;
use wprs_protocol::serialization::SendType;
#[cfg(all(target_os = "linux", feature = "vulkan"))]
use wprs_protocol::serialization::VideoCodec;
use wprs_protocol::serialization::VideoFrame;
use wprs_protocol::serialization::framing::CompressedTileStream;
use wprs_protocol::serialization::load_recv_timestamp_us;
use wprs_protocol::serialization::monotonic_clock_us;
use wprs_protocol::serialization::wayland::ClientSurface;
use wprs_protocol::serialization::wayland::CursorImage;
use wprs_protocol::serialization::wayland::CursorImageStatus;
use wprs_protocol::serialization::wayland::DATA_TRANSFER_CHUNK_BYTES;
use wprs_protocol::serialization::wayland::DataRequest;
use wprs_protocol::serialization::wayland::PointerConstraintId;
use wprs_protocol::serialization::wayland::PointerConstraintRequest;
use wprs_protocol::serialization::wayland::SelectionMessage;
use wprs_protocol::serialization::wayland::SurfaceEvent;
use wprs_protocol::serialization::wayland::SurfaceEventPayload;
use wprs_protocol::serialization::wayland::SurfaceRequest;
use wprs_protocol::serialization::wayland::SurfaceRequestPayload;
use wprs_protocol::serialization::wayland::TextInputRequest;
use wprs_protocol::serialization::wayland::WlSurfaceId;
use wprs_protocol::serialization::xdg_shell::ToplevelRequest;
use wprs_protocol::serialization::xdg_shell::ToplevelRequestPayload;
use wprs_protocol::url_open;

use crate::client::DecodeError;
use crate::client::DecodeResult;
use crate::client::RemoteSurface;
use crate::client::Role;
use crate::client::WprsClientState;
use crate::client::decode_worker::DecodedFramePayload;
use crate::client::decode_worker::TileCacheDecodeOutcome;
use crate::client::playout_pacer::MAX_STAGED_PLAYOUT_FRAMES;
use crate::client::subsurface;

fn subsurface_chain_depth(
    surfaces: &HashMap<WlSurfaceId, RemoteSurface>,
    id: WlSurfaceId,
) -> usize {
    let max_depth = surfaces.len();
    let mut depth = 0usize;
    let mut cur = id;
    while depth < max_depth {
        let Some(Role::SubSurface(sub)) = surfaces.get(&cur).and_then(|s| s.role.as_ref()) else {
            break;
        };
        depth += 1;
        cur = sub.parent;
    }
    depth
}

fn is_live_uncommitted_subsurface(
    client_id: ClientId,
    surface_id: WlSurfaceId,
    surfaces: &HashMap<WlSurfaceId, RemoteSurface>,
    stale: &HashSet<ClientSurface>,
    live_children: &HashSet<ClientSurface>,
) -> bool {
    let target = ClientSurface {
        client: client_id,
        surface: surface_id,
    };
    if !live_children.contains(&target) {
        return false;
    }
    let Some(Role::SubSurface(sub)) = surfaces.get(&surface_id).and_then(|s| s.role.as_ref())
    else {
        return false;
    };
    let max_depth = surfaces.len();
    let mut cur = sub.parent;
    for _ in 0..max_depth {
        let Some(surface) = surfaces.get(&cur) else {
            return false;
        };
        let cur_key = ClientSurface {
            client: client_id,
            surface: cur,
        };
        match &surface.role {
            Some(Role::XdgToplevel(toplevel)) => {
                return toplevel.configured && !stale.contains(&cur_key);
            },
            Some(Role::SubSurface(next)) => {
                if stale.contains(&cur_key) && !live_children.contains(&cur_key) {
                    return false;
                }
                cur = next.parent;
            },
            _ => return false,
        }
    }
    false
}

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

    #[cfg(any(feature = "av1", all(target_os = "linux", feature = "vulkan")))]
    pub(super) fn request_video_keyframe(&self, surface_id: WlSurfaceId) {
        self.serializer
            .writer()
            .send(SendType::Object(Event::Surface(SurfaceEvent {
                surface_id,
                payload: SurfaceEventPayload::VideoKeyframeRequested,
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
        self.pending_activations.retain(|cs, _| cs.client != client);
        self.selection
            .clear_pending_toplevel_drag_attach_for_client(client);
        self.clear_toplevel_children_of_client(client);
        if let Some(mut remote_client) = self.remote_display.clients.remove(&client) {
            let mut surface_ids: Vec<WlSurfaceId> =
                remote_client.surfaces.keys().copied().collect();
            surface_ids.sort_unstable_by_key(|id| id.0);
            for &surface_id in &surface_ids {
                self.input.pointer_coalescer.clear_for_surface(surface_id);
            }
            self.decode_pipeline
                .record_client_surfaces_destroyed(client, surface_ids.clone())
                .log_and_ignore(loc!());
            let mut removed_session_keys = Vec::new();
            for surface_id in surface_ids {
                if let Some(surface) = remote_client.surfaces.get_mut(&surface_id) {
                    surface.clear_host_alpha_modifier();
                    surface.clear_host_tearing_control();
                    surface.clear_host_fifo();
                    surface.clear_host_commit_timer();
                    surface.clear_staged_playout();
                    surface.clear_host_background_effect();
                    surface.clear_host_syncobj_surface();
                    if let Some(fb_id) = surface.clear_host_dmabuf_feedback() {
                        self.dmabuf_surface_feedback_map.remove(&fb_id);
                    }
                    if let Some(Role::XdgToplevel(toplevel)) = &mut surface.role {
                        toplevel.apply_parent_update(None, None);
                        toplevel.clear_host_dialog();
                        if let Some(name) = toplevel.detach_or_remove_host_toplevel_session() {
                            removed_session_keys.push(name);
                        }
                    }
                }
            }
            self.on_remote_toplevel_session_detached(&removed_session_keys);
            subsurface::detach_all_subsurfaces(&mut remote_client.surfaces);
            let mut popups: Vec<(usize, WlSurfaceId)> = remote_client
                .surfaces
                .iter()
                .filter(|(_, surface)| matches!(surface.role, Some(Role::XdgPopup(_))))
                .map(|(&id, _)| {
                    (
                        crate::client::xdg_shell::popup_depth(&remote_client.surfaces, id),
                        id,
                    )
                })
                .collect();
            popups.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.0.cmp(&a.1.0)));
            for (_, popup_id) in popups {
                remote_client.surfaces.remove(&popup_id);
            }
            let mut remaining: Vec<WlSurfaceId> = remote_client.surfaces.keys().copied().collect();
            remaining.sort_unstable_by_key(|id| id.0);
            for surface_id in remaining {
                remote_client.surfaces.remove(&surface_id);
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
            let prev_last_applied_seq = self.last_applied_cache_seq;
            self.last_connect_tile_cache_resumed = false;
            self.decode_pipeline.clear_tile_cache().location(loc!())?;
            self.tile_cache_session_id = caps.tile_cache_session_id;
            self.last_applied_cache_seq = 0;
            self.last_applied_cache_digest = 0;
            if caps.tile_cache_resumed {
                warn!(
                    last_applied_seq = prev_last_applied_seq,
                    dirty = self.tile_cache_dirty,
                    "Server reported tile cache resume despite mismatched local client state; clearing cache and requesting resync.",
                );
                // Keep dirty until `wprsd` emits an in-band `reset_tile_cache`
                // and immediately request a resync so `wprsd` resets its cache
                // instead of streaming `CacheHit`s against an empty client.
                self.tile_cache_dirty = true;
                self.serializer
                    .writer()
                    .send(SendType::Object(Event::Surface(SurfaceEvent {
                        surface_id: WlSurfaceId(0),
                        payload: SurfaceEventPayload::BufferResyncRequested,
                    })));
            } else {
                self.tile_cache_dirty = false;
            }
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
        let mut alive_uncommitted_by_client: HashMap<ClientId, Vec<WlSurfaceId>> = HashMap::new();
        let mut to_prune: Vec<(usize, ClientSurface)> = Vec::new();

        for &target in &stale {
            let keep_uncommitted_sub =
                self.remote_display
                    .clients
                    .get(&target.client)
                    .is_some_and(|client| {
                        is_live_uncommitted_subsurface(
                            target.client,
                            target.surface,
                            &client.surfaces,
                            &stale,
                            &live_children,
                        )
                    });
            if keep_uncommitted_sub {
                alive_uncommitted_by_client
                    .entry(target.client)
                    .or_default()
                    .push(target.surface);
            } else {
                let depth = self
                    .remote_display
                    .clients
                    .get(&target.client)
                    .map_or(0, |client| {
                        subsurface_chain_depth(&client.surfaces, target.surface)
                    });
                to_prune.push((depth, target));
            }
        }

        if !alive_uncommitted_by_client.is_empty() {
            let alpha_manager = self.globals.alpha_modifier_manager.as_ref();
            for (client_id, surface_ids) in alive_uncommitted_by_client {
                let Some(client) = self.remote_display.clients.get_mut(&client_id) else {
                    continue;
                };
                let mut updated = Vec::new();
                for surface_id in surface_ids {
                    if let Some(surface) = client.surfaces.get_mut(&surface_id)
                        && surface.set_reconnecting_dimmed(false, alpha_manager, &self.qh)
                    {
                        updated.push(surface_id);
                    }
                }
                Self::commit_updated_surfaces_bottom_up(client, updated);
            }
        }

        // Destroy deepest child subsurfaces before parent toplevels and clear
        // surviving toplevel parent references first for strict Wayland RAII.
        to_prune.sort_unstable_by(|a, b| {
            b.0.cmp(&a.0)
                .then_with(|| a.1.client.0.cmp(&b.1.client.0))
                .then_with(|| a.1.surface.0.cmp(&b.1.surface.0))
        });
        let prune_set: HashSet<ClientSurface> = to_prune.iter().map(|&(_, t)| t).collect();
        let mut surviving_parents: HashMap<ClientId, Vec<WlSurfaceId>> = HashMap::new();
        for &(_, target) in &to_prune {
            if let Some(Role::SubSurface(sub)) = self
                .remote_display
                .clients
                .get(&target.client)
                .and_then(|c| c.surfaces.get(&target.surface))
                .and_then(|s| s.role.as_ref())
            {
                let parent_key = ClientSurface {
                    client: target.client,
                    surface: sub.parent,
                };
                if !prune_set.contains(&parent_key) {
                    surviving_parents
                        .entry(target.client)
                        .or_default()
                        .push(sub.parent);
                }
            }
            self.clear_toplevel_children_of_surface(target);
        }
        for (_, target) in to_prune {
            self.handle_surface_destroy(target);
        }
        for (client_id, parents) in surviving_parents {
            if let Some(client) = self.remote_display.clients.get_mut(&client_id) {
                Self::commit_updated_surfaces_bottom_up(client, parents);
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

        let flush_ctx = crate::client::SurfaceFlushContext::from_globals(&self.globals, &self.qh);
        let mut flushed_playout = false;
        let (prev_buffer, overlay_eligible) = if let Some(client) =
            self.remote_display.clients.get_mut(&client_id)
            && let Some(remote_surface) = client.surfaces.get_mut(&surface_id)
        {
            if !remote_surface.staged_playout.is_empty() {
                if let Err(err) = remote_surface.flush_staged_playout_frames(flush_ctx, None) {
                    Err::<(), _>(err).log_and_ignore(loc!());
                } else {
                    flushed_playout = true;
                }
                remote_surface.pending_video_timing = None;
                remote_surface.playout_pacer.clear_pending();
            }
            remote_surface.decoding = true;
            let eligible = !matches!(remote_surface.role, Some(Role::Cursor));
            (remote_surface.buffer.take(), eligible)
        } else {
            (None, true)
        };
        if flushed_playout {
            self.flush_committed_pointer_constraints_for_surface(ClientSurface {
                client: client_id,
                surface: surface_id,
            });
        }

        let recv_done_us = self.serializer.take_frame_recv_timestamp(frame_seq);
        if let Err(err) = self.decode_pipeline.decode_frame(
            client_id,
            surface_id,
            frame_seq,
            buffer_stream,
            prev_buffer,
            recv_done_us.clone(),
            overlay_eligible,
        ) {
            self.tile_cache_dirty = true;
            if let Some(client) = self.remote_display.clients.get_mut(&client_id)
                && let Some(remote_surface) = client.surfaces.get_mut(&surface_id)
            {
                remote_surface.decoding = false;
            }
            self.request_buffer_resync(client_id, surface_id);
            let client_recv_us = recv_done_us
                .as_deref()
                .and_then(load_recv_timestamp_us)
                .unwrap_or_else(monotonic_clock_us);
            self.serializer
                .writer()
                .send(SendType::Object(Event::FrameAck {
                    seq: frame_seq,
                    queue_depth: self.decode_pipeline.pending_frame_count(),
                    decode_us: 0,
                    client_recv_us,
                    cache_state_digest: 0,
                }));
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
        let is_full_video = video_frame.is_full_surface();

        let flush_ctx = crate::client::SurfaceFlushContext::from_globals(&self.globals, &self.qh);
        let mut flushed_playout = false;
        let (prev_buffer, rearm_playout, overlay_eligible, hw_decode_eligible) = if let Some(client) =
            self.remote_display.clients.get_mut(&client_id)
            && let Some(remote_surface) = client.surfaces.get_mut(&surface_id)
        {
            let mut rearm = None;
            let prev = if !remote_surface.staged_playout.is_empty() {
                if is_full_video {
                    if remote_surface.staged_playout.len() >= MAX_STAGED_PLAYOUT_FRAMES {
                        match remote_surface.flush_oldest_staged_playout(flush_ctx) {
                            Ok(Some(next_deadline)) => {
                                flushed_playout = true;
                                let timer_gen =
                                    remote_surface.playout_pacer.arm_next(next_deadline);
                                rearm = Some((timer_gen, next_deadline));
                            },
                            Ok(None) => {
                                flushed_playout = true;
                                remote_surface.playout_pacer.clear_pending();
                            },
                            Err(err) => {
                                Err::<(), _>(err).log_and_ignore(loc!());
                                remote_surface.clear_staged_playout();
                            },
                        }
                    }
                    // Keep staged and currently-attached full-surface buffers
                    // untouched so a burst frame decodes into a fresh slot.
                    None
                } else {
                    if let Err(err) = remote_surface.flush_staged_playout_frames(flush_ctx, None) {
                        Err::<(), _>(err).log_and_ignore(loc!());
                    } else {
                        flushed_playout = true;
                    }
                    remote_surface.pending_video_timing = None;
                    remote_surface.playout_pacer.clear_pending();
                    remote_surface.buffer.take()
                }
            } else {
                remote_surface.buffer.take()
            };
            remote_surface.decoding = true;
            let eligible = !matches!(remote_surface.role, Some(Role::Cursor));
            // `F10`/`FF9`: `plan_hw_video_presentation` composes
            // `parent_viewport_state.src`, so allow hardware video decode on
            // surfaces with `wp_viewport.set_source` (only falling back on
            // non-normal `buffer_transform` when CPU AV1 is available).
            #[cfg(all(target_os = "linux", feature = "vulkan"))]
            let hw_eligible = self.globals.dmabuf_params_factory.is_some()
                && eligible
                && (video_frame.codec != VideoCodec::Av1
                    || !cfg!(feature = "av1")
                    || remote_surface.effective_buffer_transform() == Transform::Normal);
            #[cfg(not(all(target_os = "linux", feature = "vulkan")))]
            let hw_eligible = false;
            (prev, rearm, eligible, hw_eligible)
        } else {
            #[cfg(all(target_os = "linux", feature = "vulkan"))]
            let hw_eligible = self.globals.dmabuf_params_factory.is_some();
            #[cfg(not(all(target_os = "linux", feature = "vulkan")))]
            let hw_eligible = false;
            (None, None, true, hw_eligible)
        };
        if flushed_playout {
            self.flush_committed_pointer_constraints_for_surface(ClientSurface {
                client: client_id,
                surface: surface_id,
            });
        }
        if let Some((timer_gen, deadline)) = rearm_playout {
            self.arm_playout_timer(client_id, surface_id, timer_gen, deadline, Instant::now());
        }

        let recv_done_us = self.serializer.take_frame_recv_timestamp(frame_seq);
        if let Err(err) = self.decode_pipeline.decode_video_frame(
            client_id,
            surface_id,
            frame_seq,
            video_frame,
            prev_buffer,
            recv_done_us.clone(),
            overlay_eligible,
            hw_decode_eligible,
        ) {
            if let Some(client) = self.remote_display.clients.get_mut(&client_id)
                && let Some(remote_surface) = client.surfaces.get_mut(&surface_id)
            {
                remote_surface.decoding = false;
            }
            self.request_buffer_resync(client_id, surface_id);
            let client_recv_us = recv_done_us
                .as_deref()
                .and_then(load_recv_timestamp_us)
                .unwrap_or_else(monotonic_clock_us);
            self.serializer
                .writer()
                .send(SendType::Object(Event::FrameAck {
                    seq: frame_seq,
                    queue_depth: self.decode_pipeline.pending_frame_count(),
                    decode_us: 0,
                    client_recv_us,
                    cache_state_digest: 0,
                }));
            return Err(err).location(loc!());
        }
        Ok(())
    }

    fn on_heartbeat_ack(&mut self, seq: u64, uplink_congested: bool) {
        let _ = self
            .heartbeat
            .on_heartbeat_ack(seq, wprs_protocol::time::BootTime::now());
        self.uplink_congested = uplink_congested;
        let is_wan = uplink_congested
            || self
                .heartbeat
                .last_measured_rtt()
                .is_some_and(|rtt| rtt >= WAN_CONSTRAINED_MIN_RTT);
        let chunk_bytes = if is_wan {
            WAN_DATA_TRANSFER_CHUNK_BYTES
        } else {
            DATA_TRANSFER_CHUNK_BYTES
        };
        self.pipe_pump.set_max_chunk_bytes(chunk_bytes);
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

    fn remote_surface(&self, target: ClientSurface) -> Option<&RemoteSurface> {
        self.remote_display
            .clients
            .get(&target.client)
            .and_then(|c| c.surfaces.get(&target.surface))
    }

    fn has_pending_ordered_surface_destroy(&self, target: ClientSurface) -> bool {
        self.decode_pipeline
            .has_pending_ordered_matching(|pending| {
                matches!(
                    pending,
                    RecvType::Object(Request::Surface(SurfaceRequest {
                        surface,
                        payload: SurfaceRequestPayload::Destroyed,
                    })) if *surface == target
                ) || matches!(
                    pending,
                    RecvType::Object(Request::ClientDisconnected(cid)) if *cid == target.client
                )
            })
    }

    pub(crate) fn is_immediate_request(&self, request: &RecvType<Request>) -> bool {
        match request {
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
                | Request::SetLogLevelResult { .. },
            ) => true,
            RecvType::Object(Request::CursorImage(CursorImage {
                status: CursorImageStatus::Surface { client_surface, .. },
                ..
            })) => {
                let target = *client_surface;
                let ready = self
                    .remote_surface(target)
                    .is_some_and(|s| s.has_committed_buffer && !s.decoding);
                ready
                    && !self
                        .decode_pipeline
                        .has_pending_ordered_matching(|pending| match pending {
                            RecvType::RawBuffer(stream) => {
                                stream.header.client == target.client.0
                                    && stream.header.surface == target.surface.0
                            },
                            RecvType::VideoFrame(frame) => {
                                frame.client == target.client && frame.surface == target.surface
                            },
                            RecvType::Object(Request::Surface(req)) => req.surface == target,
                            RecvType::Object(Request::ClientDisconnected(cid)) => {
                                *cid == target.client
                            },
                            _ => false,
                        })
            },
            RecvType::Object(Request::Toplevel(ToplevelRequest {
                surface,
                payload:
                    ToplevelRequestPayload::Move(_)
                    | ToplevelRequestPayload::Resize(_)
                    | ToplevelRequestPayload::ShowWindowMenu { .. },
            })) => {
                let target = *surface;
                let configured = self.remote_surface(target).is_some_and(
                    |s| matches!(s.role.as_ref(), Some(Role::XdgToplevel(t)) if t.configured),
                );
                configured
                    && !self
                        .decode_pipeline
                        .has_pending_ordered_matching(|pending| {
                            matches!(
                                pending,
                                RecvType::Object(
                                    Request::Surface(SurfaceRequest {
                                        surface,
                                        payload: SurfaceRequestPayload::Destroyed,
                                    })
                                    | Request::Toplevel(ToplevelRequest {
                                        surface,
                                        payload: ToplevelRequestPayload::Destroyed,
                                    }),
                                ) if *surface == target
                            ) || matches!(
                                pending,
                                RecvType::Object(Request::ClientDisconnected(cid))
                                    if *cid == target.client
                            )
                        })
            },
            RecvType::Object(Request::TextInput(TextInputRequest::Commit { surface, .. })) => {
                let target = *surface;
                self.remote_surface(target).is_some()
                    && !self.has_pending_ordered_surface_destroy(target)
                    && !self
                        .decode_pipeline
                        .has_pending_ordered_matching(|pending| {
                            matches!(pending, RecvType::Object(Request::TextInput(_)))
                        })
            },
            RecvType::Object(Request::TextInput(TextInputRequest::Deactivate { .. })) => !self
                .decode_pipeline
                .has_pending_ordered_matching(|pending| {
                    matches!(
                        pending,
                        RecvType::Object(Request::TextInput(_) | Request::ClientDisconnected(_))
                    )
                }),
            RecvType::Object(Request::PointerConstraint(req)) => {
                let constraint_id = |r: &PointerConstraintRequest| -> PointerConstraintId {
                    match *r {
                        PointerConstraintRequest::Create { id, .. }
                        | PointerConstraintRequest::SetRegion { id, .. }
                        | PointerConstraintRequest::SetCursorPositionHint { id, .. }
                        | PointerConstraintRequest::Destroy { id } => id,
                    }
                };
                let target_id = constraint_id(req);
                let create_surface = match *req {
                    PointerConstraintRequest::Create { surface, .. } => {
                        if self.remote_surface(surface).is_none()
                            || self.has_pending_ordered_surface_destroy(surface)
                        {
                            return false;
                        }
                        Some(surface)
                    },
                    PointerConstraintRequest::SetRegion { .. }
                    | PointerConstraintRequest::SetCursorPositionHint { .. }
                    | PointerConstraintRequest::Destroy { .. } => None,
                };
                !self
                    .decode_pipeline
                    .has_pending_ordered_matching(|pending| match pending {
                        RecvType::Object(Request::PointerConstraint(pending_req)) => {
                            constraint_id(pending_req) == target_id
                                || matches!(
                                    (create_surface, pending_req),
                                    (
                                        Some(surf),
                                        PointerConstraintRequest::Create { surface, .. },
                                    ) if *surface == surf
                                )
                        },
                        RecvType::Object(Request::ClientDisconnected(cid)) => {
                            create_surface.is_none_or(|surf| *cid == surf.client)
                        },
                        _ => false,
                    })
            },
            RecvType::Object(Request::PointerWarp(warp)) => {
                self.remote_surface(warp.surface).is_some()
                    && !self.has_pending_ordered_surface_destroy(warp.surface)
            },
            _ => false,
        }
    }

    fn dispatch_immediate_request(&mut self, request: RecvType<Request>) -> Result<()> {
        match request {
            RecvType::Object(Request::HeartbeatAck {
                seq,
                uplink_congested,
            }) => {
                self.on_heartbeat_ack(seq, uplink_congested);
                Ok(())
            },
            RecvType::Object(Request::CursorImage(cursor_image)) => {
                self.handle_cursor_image(cursor_image)
            },
            RecvType::Object(Request::Selection(selection)) => self.handle_selection(selection),
            RecvType::Object(Request::Data(data)) => self.handle_data(data),
            RecvType::Object(Request::Toplevel(toplevel)) => self.handle_toplevel(toplevel),
            RecvType::Object(Request::TextInput(text_input)) => self.handle_text_input(text_input),
            RecvType::Object(Request::PointerConstraint(constraint)) => {
                self.handle_pointer_constraint(constraint)
            },
            RecvType::Object(Request::PointerWarp(warp)) => self.handle_pointer_warp(warp),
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
            RecvType::Object(Request::HeartbeatAck {
                seq,
                uplink_congested,
            }) => {
                self.on_heartbeat_ack(seq, uplink_congested);
                Ok(())
            },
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
            decode_us,
            client_recv_us,
            outcome,
            cache_outcome,
            evicted_video,
            hw_decode_disabled,
        } = result;
        if !self.decode_pipeline.finish_in_flight(session_gen) {
            debug!("Discarding stale decode result from a disconnected session.");
            return;
        }
        let cache_state_digest = match cache_outcome {
            TileCacheDecodeOutcome::Unchanged => 0,
            TileCacheDecodeOutcome::Applied {
                seq,
                reset_applied,
                state_digest,
            } => {
                if reset_applied {
                    self.tile_cache_dirty = false;
                }
                if !self.tile_cache_dirty {
                    self.last_applied_cache_seq = seq;
                    self.last_applied_cache_digest = state_digest;
                }
                state_digest
            },
            TileCacheDecodeOutcome::Dirty => {
                self.tile_cache_dirty = true;
                0
            },
        };

        let apply_res: std::result::Result<(), DecodeError> = match outcome {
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
                        if evicted_video || remote_surface.hw_video.is_direct_on_parent() {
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
                remote_surface.pending_video_timing = decoded.video_timing;
                Ok(())
            })()
            .map_err(DecodeError::Resync),
            Err(err) => {
                let flush_ctx =
                    crate::client::SurfaceFlushContext::from_globals(&self.globals, &self.qh);
                let mut rearm = None;
                let mut flushed_playout = false;
                if let Some(client) = self.remote_display.clients.get_mut(&client_id)
                    && let Some(remote_surface) = client.surfaces.get_mut(&surface_id)
                {
                    remote_surface.decoding = false;
                    if !remote_surface.staged_playout.is_empty()
                        && !remote_surface.has_in_flight_buffer()
                    {
                        let now = Instant::now();
                        match remote_surface.flush_staged_playout_frames(flush_ctx, Some(now)) {
                            Ok(Some(next_deadline)) => {
                                flushed_playout = true;
                                let timer_gen =
                                    remote_surface.playout_pacer.arm_next(next_deadline);
                                rearm = Some((timer_gen, next_deadline, now));
                            },
                            Ok(None) => {
                                flushed_playout = true;
                                remote_surface.playout_pacer.clear_pending();
                            },
                            Err(flush_err) => {
                                Err::<(), _>(flush_err).log_and_ignore(loc!());
                                remote_surface.clear_staged_playout();
                            },
                        }
                    }
                }
                if flushed_playout {
                    self.flush_committed_pointer_constraints_for_surface(ClientSurface {
                        client: client_id,
                        surface: surface_id,
                    });
                }
                if let Some((timer_gen, deadline, now)) = rearm {
                    self.arm_playout_timer(client_id, surface_id, timer_gen, deadline, now);
                }
                Err(err)
            },
        };

        if hw_decode_disabled {
            // Runtime hardware video decode poison/failure disabled Vulkan
            // Video decode (`SM2`): immediately clear advertised HW codecs,
            // notify `wprsd`, and refresh `HostProtocolCaps::VIDEO_FULL_RANGE`.
            self.hw_video_decode_runtime_disabled = true;
            self.decode_pipeline.clear_hw_video_decode_codecs();
            self.serializer
                .writer()
                .send(SendType::Object(Event::UpdateVideoDecodeCodecs(
                    crate::video::supported_video_codecs(),
                )));
            self.send_host_protocol_caps_if_changed();
        }

        match apply_res {
            Ok(()) => {},
            Err(DecodeError::Resync(err)) => {
                Err::<(), _>(err).log_and_ignore(loc!());
                // Request resync before acknowledging the credit so any deferred
                // flush triggered by `FrameAck` sends a full frame instead of an
                // incremental delta against corrupt state.
                self.request_buffer_resync(client_id, surface_id);
            },
            #[cfg(any(feature = "av1", all(target_os = "linux", feature = "vulkan")))]
            Err(DecodeError::VideoKeyframe {
                err,
                restored_buffer,
            }) => {
                Err::<(), _>(err).log_and_ignore(loc!());
                if let Some(buf) = restored_buffer
                    && let Some(client) = self.remote_display.clients.get_mut(&client_id)
                    && let Some(remote_surface) = client.surfaces.get_mut(&surface_id)
                {
                    remote_surface.buffer = Some(*buf);
                }
                // Request an AV1 keyframe (PLI) before acknowledging credit
                // without clearing `ClientTileCache` or dropping the preserved
                // surface buffer.
                self.request_video_keyframe(surface_id);
            },
        }
        self.serializer
            .writer()
            .send(SendType::Object(Event::FrameAck {
                seq: frame_seq,
                queue_depth: self.decode_pipeline.pending_frame_count(),
                decode_us,
                client_recv_us,
                cache_state_digest,
            }));

        if self.pending_debug_overlay_refresh {
            self.pending_debug_overlay_refresh = false;
            self.refresh_debug_overlay_surfaces();
        }
        self.drain_pending_ordered_requests();
    }

    #[instrument(skip(self), level = "debug")]
    pub fn handle_request(&mut self, request: RecvType<Request>) {
        self.record_server_activity();
        if self.is_immediate_request(&request) {
            self.dispatch_immediate_request(request)
                .log_and_ignore(loc!());
            return;
        }
        let request = match self.decode_pipeline.enqueue_if_in_flight(request) {
            crate::client::decode_worker::EnqueueOutcome::DispatchNow(request) => request,
            crate::client::decode_worker::EnqueueOutcome::Queued => return,
            crate::client::decode_worker::EnqueueOutcome::Overflow(reason) => {
                warn!("Disconnecting transport after ordered decode queue overflow: {reason}");
                self.disconnect_transport_with_error(reason);
                return;
            },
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

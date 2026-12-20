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

//! Surface commit and lifecycle request handlers.

use std::mem;
use std::time::Instant;

use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::protocol::wl_output::Transform;
use smithay_client_toolkit::shell::WaylandSurface;
use wprs_protocol::fallible_entry::FallibleEntryExt;
use wprs_protocol::prelude::*;
use wprs_protocol::serialization::ClientId;
use wprs_protocol::serialization::Event;
use wprs_protocol::serialization::SendType;
use wprs_protocol::serialization::geometry::Size;
use wprs_protocol::serialization::wayland;
use wprs_protocol::serialization::wayland::BufferAssignment;
use wprs_protocol::serialization::wayland::ClientSurface;
use wprs_protocol::serialization::wayland::ContentType;
use wprs_protocol::serialization::wayland::CursorImage;
use wprs_protocol::serialization::wayland::CursorImageStatus;
use wprs_protocol::serialization::wayland::KeyboardEvent;
use wprs_protocol::serialization::wayland::PointerEvent;
use wprs_protocol::serialization::wayland::PointerEventKind;
use wprs_protocol::serialization::wayland::SurfaceEvent;
use wprs_protocol::serialization::wayland::SurfaceEventPayload;
use wprs_protocol::serialization::wayland::SurfaceRequest;
use wprs_protocol::serialization::wayland::SurfaceRequestPayload;
use wprs_protocol::serialization::wayland::SurfaceState;
use wprs_protocol::serialization::wayland::WlSurfaceId;
use wprs_protocol::serialization::xdg_shell::ToplevelClose;
use wprs_protocol::serialization::xdg_shell::ToplevelEvent;
use wprs_protocol::state_dir::is_app_session_key;

use crate::client::PendingSurfaceAttributes;
use crate::client::RemoteBuffer;
use crate::client::RemoteSurface;
use crate::client::RemoteXdgPopup;
use crate::client::RemoteXdgToplevel;
use crate::client::Role;
use crate::client::StagedPlayoutFrame;
use crate::client::SurfaceFlushContext;
use crate::client::WprsClientState;
use crate::client::draw_surface_with_border;
use crate::client::playout_pacer::MAX_STAGED_PLAYOUT_FRAMES;
use crate::client::playout_pacer::PlayoutDecision;
use crate::client::subsurface;
use crate::client::subsurface::RemoteSubSurface;
use crate::client::sync_toplevel_border_before_commit;
use crate::client::window_border;
use crate::client::xdg_session::HostXdgToplevelSession;
use crate::client::xdg_shell;
use crate::client::xdg_shell::ResizeCommitOutcome;
use crate::client_utils::FrameDamage;
use crate::local_dmabuf::LocalDmabufSurfaceBuffer;
use crate::proto_conv::IntoSctk;

fn roles_compatible(existing: Option<&Role>, incoming: Option<&wayland::Role>) -> bool {
    matches!(
        (existing, incoming),
        (None, _)
            | (
                Some(Role::XdgToplevel(_)),
                Some(wayland::Role::XdgToplevel(_))
            )
            | (
                Some(Role::SubSurface(_)),
                Some(wayland::Role::SubSurface(_))
            )
    )
}

impl WprsClientState {
    pub(crate) fn replay_host_focus_for_target(&mut self, target: ClientSurface) {
        if self.is_session_locked() || self.is_surface_detached(target.client, target.surface) {
            return;
        }
        // Replay `TextInputEvent::Enter` strictly before `KeyboardEvent::Enter`
        // so GTK4/Qt6 clients reacting to `wl_keyboard.enter` with `enable()+commit()`
        // already observe text-input focus on `wprsd`.
        for seat_obj in &mut self.input.seat_objects {
            if let Some(host_ti) = seat_obj.text_input.as_mut()
                && let Some(event) = host_ti.replay_enter_for_target(target, false)
            {
                self.serializer
                    .writer()
                    .send(SendType::Object(Event::TextInput(event)));
            }
        }
        if let Some((focused, serial)) = self.input.host_keyboard_focus
            && focused == target
        {
            self.serializer
                .writer()
                .send(SendType::Object(Event::KeyboardEvent(
                    KeyboardEvent::Enter {
                        serial,
                        surface_id: target.surface,
                        keycodes: Vec::new(),
                        keysyms: Vec::new(),
                    },
                )));
            if let Some((mod_serial, raw_modifiers, layout_index)) = self.input.last_modifiers {
                self.serializer
                    .writer()
                    .send(SendType::Object(Event::KeyboardEvent(
                        KeyboardEvent::Modifiers {
                            serial: mod_serial,
                            raw_modifiers,
                            layout_index,
                        },
                    )));
            }
        }
        if let Some((focused, position, serial)) = self.input.host_pointer_focus
            && focused == target
        {
            self.serializer
                .writer()
                .send(SendType::Object(Event::PointerFrame(vec![PointerEvent {
                    surface_id: target.surface,
                    position,
                    kind: PointerEventKind::Enter { serial },
                }])));
            for seat_obj in &mut self.input.seat_objects {
                if let Some(host_pointer) = seat_obj.pointer.as_mut() {
                    host_pointer
                        .restore_relative_pointer_focus_for_rebind(target.client, target.surface);
                }
            }
        }
    }

    fn replay_rebound_surface_host_state(&mut self, target: ClientSurface) {
        let Some((
            wl_surface,
            fractional_scale,
            preferred_buffer_scale,
            preferred_buffer_transform,
            toplevel_replay,
        )) = self
            .remote_display
            .clients
            .get_mut(&target.client)
            .and_then(|client| client.surfaces.get_mut(&target.surface))
            .map(|surface| {
                let wl_surface = surface.wl_surface().clone();
                let fractional_scale = surface.fractional_scale_tracker.last_sent_scale120();
                let preferred_buffer_scale = surface.last_preferred_buffer_scale;
                let preferred_buffer_transform = surface.last_preferred_buffer_transform;
                let toplevel_replay = if let Some(Role::XdgToplevel(toplevel)) = &mut surface.role {
                    let last_configure = toplevel.last_host_configure;
                    let last_suspended = toplevel.last_host_suspended;
                    let pending_close = mem::take(&mut toplevel.pending_close);
                    let pause_transition = surface.pause_tracker.on_suspended(last_suspended);
                    Some((last_configure, pause_transition, pending_close))
                } else {
                    None
                };
                (
                    wl_surface,
                    fractional_scale,
                    preferred_buffer_scale,
                    preferred_buffer_transform,
                    toplevel_replay,
                )
            })
        else {
            return;
        };

        self.send_surface_outputs(&wl_surface);

        if let Some(scale120) = fractional_scale {
            self.serializer
                .writer()
                .send(SendType::Object(Event::Surface(SurfaceEvent {
                    surface_id: target.surface,
                    payload: SurfaceEventPayload::PreferredFractionalScale(scale120),
                })));
        }
        if let Some(scale) = preferred_buffer_scale {
            self.serializer
                .writer()
                .send(SendType::Object(Event::Surface(SurfaceEvent {
                    surface_id: target.surface,
                    payload: SurfaceEventPayload::PreferredBufferScale(scale),
                })));
        }
        if let Some(transform) = preferred_buffer_transform {
            self.serializer
                .writer()
                .send(SendType::Object(Event::Surface(SurfaceEvent {
                    surface_id: target.surface,
                    payload: SurfaceEventPayload::PreferredBufferTransform(transform),
                })));
        }

        if let Some((last_configure, pause_transition, pending_close)) = toplevel_replay {
            if pause_transition == Some(true) {
                self.send_surface_paused(target.surface, true);
            }
            if let Some(configure) = last_configure {
                self.serializer
                    .writer()
                    .send(SendType::Object(Event::Toplevel(ToplevelEvent::Configure(
                        configure,
                    ))));
            }
            if pending_close {
                self.serializer
                    .writer()
                    .send(SendType::Object(Event::Toplevel(ToplevelEvent::Close(
                        ToplevelClose {
                            surface_id: target.surface,
                        },
                    ))));
            }
        }

        self.replay_host_focus_for_target(target);
    }
    #[instrument(skip(self), level = "debug")]
    fn handle_commit(
        &mut self,
        client_id: ClientId,
        surface_id: WlSurfaceId,
        mut surface_state: SurfaceState,
    ) -> Result<()> {
        let target = ClientSurface {
            client: client_id,
            surface: surface_id,
        };
        let mut was_preserved = self.preserved_surfaces.remove(&target);
        if was_preserved {
            let role_conflict = self
                .remote_display
                .clients
                .get(&client_id)
                .and_then(|c| c.surfaces.get(&surface_id))
                .is_some_and(|s| !roles_compatible(s.role.as_ref(), surface_state.role.as_ref()));
            if role_conflict {
                warn!(
                    ?target,
                    "Preserved surface role changed across disconnect; tearing down before rebind.",
                );
                self.handle_surface_destroy(target);
                was_preserved = false;
            }
        }

        let buffer_assignment = surface_state.buffer.take();
        let local_shm_ref = match buffer_assignment {
            Some(BufferAssignment::LocalShm(buf_ref)) => Some(buf_ref),
            _ => None,
        };
        let local_dmabuf_commit = match buffer_assignment {
            Some(BufferAssignment::LocalDmabuf(commit)) => Some(commit),
            _ => None,
        };
        let had_new_buffer = buffer_assignment
            .as_ref()
            .is_some_and(BufferAssignment::is_pixel_buffer);
        let buffer_removed = matches!(buffer_assignment, Some(BufferAssignment::Removed));

        let surface_exists = self
            .remote_display
            .clients
            .get(&client_id)
            .is_some_and(|client| client.surfaces.contains_key(&surface_id));
        if !surface_exists
            && surface_state.role.is_none()
            && matches!(buffer_assignment, None | Some(BufferAssignment::Removed))
            && !surface_state
                .z_ordered_children
                .iter()
                .any(|child| child.id != surface_id)
        {
            return Ok(());
        }

        if local_shm_ref.is_some() || local_dmabuf_commit.is_some() {
            self.drain_local_fd_channel();
        }

        let local_shm_buffer = if let Some(buf_ref) = local_shm_ref {
            match self
                .local_shm
                .create_buffer(buf_ref, self.serializer.writer())
            {
                Ok(buf) => Some(buf),
                Err(err) => {
                    self.serializer
                        .writer()
                        .send(SendType::Object(Event::LocalShmSlotReleased {
                            pool_id: buf_ref.pool_id,
                            slot_id: buf_ref.slot_id,
                        }));
                    self.request_buffer_resync(client_id, surface_id);
                    self.serializer
                        .writer()
                        .send(SendType::Object(Event::FrameAck {
                            seq: buf_ref.frame_seq,
                            queue_depth: 0,
                            decode_us: 0,
                            client_recv_us: 0,
                            cache_state_digest: 0,
                        }));
                    return Err(err).location(loc!());
                },
            }
        } else {
            None
        };

        let local_dmabuf_buffer = if let Some(commit) = local_dmabuf_commit {
            let Some((buffer, buffer_data)) = self.local_dmabuf.get_buffer(commit.local_buf_id)
            else {
                warn!(
                    surface = surface_id.0,
                    local_buf_id = commit.local_buf_id,
                    commit_seq = commit.commit_seq,
                    "LocalDmabuf commit referenced unknown or rejected host wl_buffer; releasing and acking frame."
                );
                self.serializer
                    .writer()
                    .send(SendType::Object(Event::LocalDmabufBufferReleased {
                        local_buf_id: commit.local_buf_id,
                        commit_seq: commit.commit_seq,
                        release_sync_abandoned: commit.release_sync.is_some(),
                    }));
                self.serializer
                    .writer()
                    .send(SendType::Object(Event::FrameAck {
                        seq: commit.frame_seq,
                        queue_depth: 0,
                        decode_us: 0,
                        client_recv_us: 0,
                        cache_state_digest: 0,
                    }));
                return Ok(());
            };
            let (acquire_sync, release_sync) = if let (Some(acq), Some(rel)) =
                (commit.acquire_sync, commit.release_sync)
                && self.globals.syncobj_manager.is_some()
            {
                match (
                    self.local_dmabuf.get_timeline(acq.timeline_id),
                    self.local_dmabuf.get_timeline(rel.timeline_id),
                ) {
                    (Some(acq_tl), Some(rel_tl)) => {
                        (Some((acq_tl, acq.point)), Some((rel_tl, rel.point)))
                    },
                    _ => {
                        warn!(
                            surface = surface_id.0,
                            local_buf_id = commit.local_buf_id,
                            acquire_timeline = acq.timeline_id,
                            release_timeline = rel.timeline_id,
                            "LocalDmabuf commit referenced unknown host syncobj timeline; releasing and acking frame."
                        );
                        self.serializer.writer().send(SendType::Object(
                            Event::LocalDmabufBufferReleased {
                                local_buf_id: commit.local_buf_id,
                                commit_seq: commit.commit_seq,
                                release_sync_abandoned: true,
                            },
                        ));
                        self.serializer
                            .writer()
                            .send(SendType::Object(Event::FrameAck {
                                seq: commit.frame_seq,
                                queue_depth: 0,
                                decode_us: 0,
                                client_recv_us: 0,
                                cache_state_digest: 0,
                            }));
                        return Ok(());
                    },
                }
            } else {
                (None, None)
            };
            Some(LocalDmabufSurfaceBuffer {
                buffer,
                buffer_data,
                commit_seq: commit.commit_seq,
                size: Size {
                    w: commit.width,
                    h: commit.height,
                },
                acquire_sync,
                release_sync,
                had_release_sync: commit.release_sync.is_some(),
                dirty: true,
            })
        } else {
            None
        };

        let target = ClientSurface {
            client: client_id,
            surface: surface_id,
        };
        let primary_seat = matches!(surface_state.role, Some(wayland::Role::XdgPopup(_)))
            .then(|| self.primary_seat())
            .flatten();
        let (desired_toplevel_parent, toplevel_parent_window) =
            if let Some(wayland::Role::XdgToplevel(toplevel_state)) = &surface_state.role {
                self.resolve_toplevel_parent(target, toplevel_state.parent)
            } else {
                (None, None)
            };
        let incoming_session_binding =
            if let Some(wayland::Role::XdgToplevel(toplevel_state)) = &surface_state.role {
                toplevel_state.session_binding.clone()
            } else {
                None
            };
        let had_toplevel_role_before = self
            .remote_display
            .clients
            .get(&client_id)
            .and_then(|c| c.surfaces.get(&surface_id))
            .is_some_and(|s| matches!(s.role, Some(Role::XdgToplevel(_))));
        if !had_toplevel_role_before && let Some(binding) = &incoming_session_binding {
            self.release_active_app_session_holder(&binding.key, Some((client_id, surface_id)));
        }
        let pinned_fullscreen_output = if !had_toplevel_role_before
            && self.client_fullscreen
            && matches!(
                &surface_state.role,
                Some(wayland::Role::XdgToplevel(tl)) if tl.fullscreen.is_none()
            ) {
            self.pick_client_fullscreen_output()
        } else {
            None
        };
        if self.preserved_server_instance_id.is_some() {
            for child in &surface_state.z_ordered_children {
                if child.id != surface_id {
                    self.preserved_live_children.insert(ClientSurface {
                        client: client_id,
                        surface: child.id,
                    });
                }
            }
        }

        let mut was_mapped = false;
        let viewport_changed;
        let mut pause_transitions: Vec<(WlSurfaceId, bool)> = Vec::new();
        {
            let flush_ctx = SurfaceFlushContext::from_globals(&self.globals, &self.qh);
            let client = self.remote_display.client(&client_id);
            let mut pause_transition = None;
            let remote_surface = match client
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
                .and_then(|remote_surface| {
                    if !remote_surface.staged_playout.is_empty() {
                        let keep_queued = had_new_buffer
                            && surface_state.content_type == ContentType::Video
                            && remote_surface
                                .pending_video_timing
                                .is_some_and(|t| t.is_full_surface)
                            && !matches!(
                                &surface_state.role,
                                Some(wayland::Role::SubSurface(s)) if s.sync
                            )
                            && !matches!(&remote_surface.role, Some(Role::XdgToplevel(t)) if !t.configured)
                            && !matches!(&remote_surface.role, Some(Role::XdgPopup(p)) if !p.configured);
                        let flush_at = keep_queued.then(Instant::now);
                        let next = remote_surface
                            .flush_staged_playout_preserving_incoming(flush_ctx, flush_at)
                            .location(loc!())?;
                        if next.is_none() {
                            remote_surface.playout_pacer.clear_pending();
                        }
                    }
                    if surface_state.content_type != ContentType::Video {
                        remote_surface.playout_pacer.reset();
                    }

                    was_mapped = remote_surface.has_committed_buffer;
                    pause_transition = remote_surface
                        .apply_buffer(
                            buffer_assignment.clone(),
                            local_shm_buffer,
                            local_dmabuf_buffer,
                            self.globals.single_pixel_buffer_manager(),
                            self.globals.syncobj_manager.as_ref(),
                            &self.qh,
                            &self.decode_pipeline,
                        )
                        .location(loc!())?;
                    Ok(remote_surface)
                }) {
                Ok(remote_surface) => remote_surface,
                Err(err) => {
                    self.request_buffer_resync(client_id, surface_id);
                    if let Some(buf_ref) = local_shm_ref {
                        self.serializer
                            .writer()
                            .send(SendType::Object(Event::FrameAck {
                                seq: buf_ref.frame_seq,
                                queue_depth: 0,
                                decode_us: 0,
                                client_recv_us: 0,
                                cache_state_digest: 0,
                            }));
                    }
                    if let Some(commit) = local_dmabuf_commit {
                        self.serializer
                            .writer()
                            .send(SendType::Object(Event::FrameAck {
                                seq: commit.frame_seq,
                                queue_depth: 0,
                                decode_us: 0,
                                client_recv_us: 0,
                                cache_state_digest: 0,
                            }));
                    }
                    return Err(err).location(loc!());
                },
            };
            if let Some(buf_ref) = local_shm_ref {
                self.serializer
                    .writer()
                    .send(SendType::Object(Event::FrameAck {
                        seq: buf_ref.frame_seq,
                        queue_depth: 0,
                        decode_us: 0,
                        client_recv_us: 0,
                        cache_state_digest: 0,
                    }));
            }
            if let Some(commit) = local_dmabuf_commit {
                self.serializer
                    .writer()
                    .send(SendType::Object(Event::FrameAck {
                        seq: commit.frame_seq,
                        queue_depth: 0,
                        decode_us: 0,
                        client_recv_us: 0,
                        cache_state_digest: 0,
                    }));
            }
            if let Some(paused) = pause_transition {
                pause_transitions.push((surface_id, paused));
            }

            if was_preserved {
                remote_surface.reconnecting_dimmed = false;
            }
            // Stage double-buffered surface attributes instead of emitting
            // host requests eagerly so `draw_buffer_impl` commits them
            // atomically alongside the matching buffer attachment, and
            // `prepare_for_reconnect_preserve` can discard them cleanly if
            // a decode or disconnect interrupts the commit.
            viewport_changed = remote_surface.stage_surface_attributes(PendingSurfaceAttributes {
                buffer_scale: Some(surface_state.buffer_scale),
                buffer_transform: Some(
                    surface_state
                        .buffer_transform
                        .map(IntoSctk::into_sctk)
                        .unwrap_or(Transform::Normal),
                ),
                viewport_state: Some(surface_state.viewport_state.unwrap_or_default()),
                content_type: Some(surface_state.content_type),
                alpha_multiplier: Some(surface_state.alpha_multiplier),
                presentation_hint: Some(surface_state.presentation_hint),
                blur_region: Some(surface_state.blur_region.take()),
                color_description: Some(surface_state.color_description),
                input_region: Some(surface_state.input_region.take()),
                opaque_region: Some(surface_state.opaque_region.take()),
                fifo: surface_state.fifo,
                commit_timing_delay_ns: surface_state.commit_timing_delay_ns,
            });

            #[cfg(all(target_os = "linux", feature = "vulkan"))]
            if remote_surface.hw_video.is_active() {
                let wl_surface = remote_surface.wl_surface().clone();
                let buffer_scale = remote_surface.effective_buffer_scale();
                let buffer_transform = remote_surface.effective_buffer_transform();
                let parent_vp = remote_surface.effective_viewport_state();
                let wp_vp = self
                    .globals
                    .wp_viewporter
                    .as_ref()
                    .and_then(|vp| vp.get().ok());
                if let Err(err) = remote_surface.hw_video.prepare_presentation_for_commit(
                    &wl_surface,
                    buffer_scale,
                    buffer_transform,
                    parent_vp,
                    &self.globals.compositor_state,
                    &self.globals.subcompositor,
                    wp_vp,
                    &self.qh,
                ) {
                    // Clean software fallback without wiping connection-wide
                    // `ClientTileCache` (`F10`/`FF9`): tear down the NV12 overlay,
                    // drop this surface's video decoder, and request a fresh keyframe.
                    warn!(
                        ?err,
                        client = client_id.0,
                        surface = surface_id.0,
                        "Hardware NV12 presentation geometry unsupported; falling back without wiping tile cache."
                    );
                    if remote_surface.hw_video.clear_for_switch_or_unmap() {
                        remote_surface.restore_parent_viewport();
                    }
                    self.decode_pipeline
                        .drop_video_decoder(client_id, surface_id)
                        .log_and_ignore(loc!());
                    self.request_video_keyframe(surface_id);
                    return Ok(());
                }
            }

            let app_damage = surface_state.damage.take();
            if had_new_buffer
                && let Some(decoded_damage) = remote_surface.pending_decoded_damage.take()
            {
                remote_surface
                    .frame_damage
                    .merge_decoded_commit(decoded_damage, app_damage);
            } else {
                remote_surface
                    .frame_damage
                    .merge_commit(app_damage, had_new_buffer);
            }
            remote_surface.add_buffer_delta(surface_state.buffer_delta.take());
        }

        let client = self.remote_display.client(&client_id);
        let surfaces = &mut client.surfaces;

        pause_transitions.extend(
            subsurface::populate_subsurfaces(
                client.id,
                surface_id,
                &surface_state.z_ordered_children,
                surfaces,
                &self.globals.compositor_state,
                &self.globals.subcompositor,
                self.globals.fractional_scale_manager(),
                &self.qh,
                &mut self.object_bimap,
            )
            .location(loc!())?,
        );
        subsurface::reorder_subsurfaces(surface_id, &surface_state, surfaces).location(loc!())?;
        #[cfg(all(target_os = "linux", feature = "vulkan"))]
        if let Some(remote_surface) = surfaces.get(&surface_id) {
            remote_surface
                .hw_video
                .ensure_subsurface_above_parent(remote_surface.wl_surface());
        }

        let mut registered_session_key = None;
        let mut window_geometry_changed = false;
        match &surface_state.role {
            Some(wayland::Role::Cursor(_)) => {
                if let Some(remote_surface) = surfaces.get_mut(&surface_id)
                    && remote_surface.role.is_none()
                {
                    remote_surface.role = Some(Role::Cursor);
                }
            },
            Some(wayland::Role::SubSurface(subsurface_state)) => {
                let parent_id = subsurface_state.parent;
                pause_transitions.extend(
                    RemoteSubSurface::apply(
                        client.id,
                        surface_state,
                        surface_id,
                        surfaces,
                        &self.globals.compositor_state,
                        &self.globals.subcompositor,
                        self.globals.fractional_scale_manager(),
                        &self.qh,
                        &mut self.object_bimap,
                    )
                    .location(loc!())?,
                );
                window_border::ensure_parent_border_above_children(parent_id, surfaces);
            },
            Some(wayland::Role::XdgToplevel(_)) => {
                let (geom_changed, session_key) = RemoteXdgToplevel::apply(
                    client.id,
                    surface_state,
                    surface_id,
                    desired_toplevel_parent,
                    toplevel_parent_window.as_ref(),
                    surfaces,
                    &self.globals.xdg_shell_state,
                    &self.globals.output_state,
                    self.globals.toplevel_icon_manager(),
                    self.resolved_icon_badge_color,
                    self.globals.toplevel_tag_manager(),
                    self.globals.xdg_dialog_manager(),
                    &self.globals.shm_state,
                    self.current_server_instance_id,
                    self.host_session.as_mut(),
                    &self.qh,
                    &self.title_prefix,
                    self.client_fullscreen,
                    pinned_fullscreen_output,
                    was_preserved,
                )
                .location(loc!())?;
                registered_session_key = session_key;
                window_geometry_changed = geom_changed;
            },
            Some(wayland::Role::XdgPopup(_)) => RemoteXdgPopup::apply(
                surface_state,
                surface_id,
                surfaces,
                &self.globals.xdg_shell_state,
                primary_seat.as_ref(),
                &self.qh,
            )
            .location(loc!())?,
            None => {
                pause_transitions.extend(subsurface::detach_subsurface(surface_id, surfaces));
            },
        }

        if buffer_removed || matches!(buffer_assignment, Some(BufferAssignment::SinglePixel(_))) {
            self.decode_pipeline
                .drop_video_decoder(client_id, surface_id)
                .log_and_ignore(loc!());
        }
        if buffer_removed {
            self.selection
                .clear_pending_toplevel_drag_attach_for(target);
        } else if let Some(Role::XdgToplevel(toplevel)) =
            surfaces.get(&surface_id).and_then(|s| s.role.as_ref())
        {
            self.selection
                .apply_pending_toplevel_drag_attach(target, toplevel.local_window.xdg_toplevel());
        }
        // Flush any pre-commit `xdg_activation_v1.activate` stashed for
        // `target` strictly before its initial host `wl_surface.commit()` so
        // the host compositor maps the new window focused.
        if !self.session_locked
            && let Some(token) = self.pending_activations.remove(&target)
            && let Some(activation) = self.globals.xdg_activation.as_ref()
            && let Some(remote_surface) = surfaces.get(&surface_id)
        {
            let wl_surface = remote_surface.wl_surface();
            if wl_surface.is_alive() {
                activation.activate(token, wl_surface);
            }
        }
        let mut unmapped_toplevel = false;
        if buffer_removed
            && was_mapped
            && let Some(remote_surface) = surfaces.get_mut(&surface_id)
        {
            match &mut remote_surface.role {
                Some(Role::XdgToplevel(toplevel)) => {
                    toplevel.reset_on_unmap();
                    unmapped_toplevel = true;
                },
                Some(Role::XdgPopup(popup)) => popup.reset_on_unmap(),
                _ => {},
            }
        }
        if buffer_removed {
            pause_transitions.extend(subsurface::reset_descendant_subsurfaces_on_parent_unmap(
                surface_id, surfaces,
            ));
        }
        let is_live_toplevel = !buffer_removed
            && surfaces
                .get(&surface_id)
                .is_some_and(|s| matches!(s.role, Some(Role::XdgToplevel(_))));
        let strip_cursor_overlay = surfaces.get(&surface_id).is_some_and(|s| {
            matches!(s.role, Some(Role::Cursor))
                && s.buffer
                    .as_ref()
                    .is_some_and(RemoteBuffer::has_clean_pixels)
        });
        if unmapped_toplevel {
            self.clear_local_grab_override_on_unmap(target);
        }
        if is_live_toplevel {
            self.apply_client_inhibit_shortcuts_for_toplevel(target);
        }
        if strip_cursor_overlay {
            self.strip_debug_overlay_for_surface(target);
        }

        let flush_ctx = SurfaceFlushContext::from_globals(&self.globals, &self.qh);
        let border_ctx = self.globals.border_sync_context(
            self.resolved_border_color,
            self.border_width.get(),
            &self.qh,
        );
        let av_sync = &mut self.av_sync;
        let surfaces = &mut self.remote_display.client(&client_id).surfaces;
        // Decouple `wl_surface.commit` from `frame_callback_completed` so new
        // remote frames are published immediately (mailbox semantics) while
        // `draw_buffer_impl` keeps at most one `wl_surface.frame` callback
        // in flight for pause detection.
        let any_child_attached =
            subsurface::commit_sync_children(surface_id, surfaces, flush_ctx).location(loc!())?;
        enum CommitAction {
            SkipSyncSubsurface,
            CommitUnconfiguredToplevel,
            CommitUnconfiguredPopup,
            Draw,
        }
        let action = match &surfaces.get(&surface_id).location(loc!())?.role {
            Some(Role::SubSurface(subsurface)) if subsurface.sync => {
                CommitAction::SkipSyncSubsurface
            },
            Some(Role::XdgToplevel(toplevel)) if !toplevel.configured => {
                CommitAction::CommitUnconfiguredToplevel
            },
            Some(Role::XdgPopup(popup)) if !popup.configured => {
                CommitAction::CommitUnconfiguredPopup
            },
            _ => CommitAction::Draw,
        };
        let mut playout_timer_to_arm = None;
        let mut committed_host_tree = false;
        match action {
            CommitAction::SkipSyncSubsurface => {},
            CommitAction::CommitUnconfiguredToplevel => {
                surfaces
                    .get_mut(&surface_id)
                    .location(loc!())?
                    .flush_pending_non_buffer_attributes(flush_ctx)
                    .location(loc!())?;
                sync_toplevel_border_before_commit(surfaces, surface_id, &border_ctx);
                let remote_surface = surfaces.get_mut(&surface_id).location(loc!())?;
                if let Some(Role::XdgToplevel(toplevel)) = &remote_surface.role {
                    toplevel.commit();
                }
                committed_host_tree = true;
            },
            CommitAction::CommitUnconfiguredPopup => {
                let remote_surface = surfaces.get_mut(&surface_id).location(loc!())?;
                remote_surface
                    .flush_pending_non_buffer_attributes(flush_ctx)
                    .location(loc!())?;
                if let Some(Role::XdgPopup(popup)) = &remote_surface.role {
                    popup.commit();
                }
                committed_host_tree = true;
            },
            CommitAction::Draw => {
                let commit_now = Instant::now();
                let mut av_sync_video = None;
                let mut scheduled_delay_us = 0u64;
                let delayed = {
                    let remote_surface = surfaces.get_mut(&surface_id).location(loc!())?;
                    let video_timing = remote_surface.pending_video_timing.take();
                    if had_new_buffer
                        && let Some(timing) = video_timing
                        && timing.capture_ts_us > 0
                    {
                        let content_type = remote_surface.effective_content_type();
                        av_sync_video = Some((content_type, timing.capture_ts_us));
                        if timing.is_full_surface {
                            let av_sync_delay_ms = av_sync.recommended_video_delay_ms(
                                content_type,
                                remote_surface.playout_pacer.margin_ms(),
                                commit_now,
                            );
                            remote_surface
                                .playout_pacer
                                .set_av_sync_delay_ms(av_sync_delay_ms);
                        }
                    }
                    if had_new_buffer
                        && let Some(timing) = video_timing
                        && timing.is_full_surface
                        && let PlayoutDecision::DelayUntil { deadline, .. } =
                            remote_surface.playout_pacer.schedule(
                                remote_surface.effective_content_type(),
                                timing.capture_ts_us,
                                timing.is_keyframe,
                                commit_now,
                            )
                        && let Some(buffer) = remote_surface.buffer.take()
                    {
                        let monotonic_deadline = remote_surface
                            .staged_playout
                            .back()
                            .map_or(deadline, |back| deadline.max(back.deadline));
                        scheduled_delay_us = u64::try_from(
                            monotonic_deadline
                                .saturating_duration_since(commit_now)
                                .as_micros(),
                        )
                        .unwrap_or(u64::MAX);
                        remote_surface.frame_damage = FrameDamage::Empty;
                        remote_surface.staged_playout.push_back(StagedPlayoutFrame {
                            buffer,
                            deadline: monotonic_deadline,
                        });
                        while remote_surface.staged_playout.len() > MAX_STAGED_PLAYOUT_FRAMES {
                            remote_surface
                                .flush_oldest_staged_playout(flush_ctx)
                                .location(loc!())?;
                            committed_host_tree = true;
                        }
                        if let Some(front) = remote_surface.staged_playout.front() {
                            let next_deadline = front.deadline;
                            let timer_gen = remote_surface.playout_pacer.arm_next(next_deadline);
                            playout_timer_to_arm = Some((timer_gen, next_deadline, commit_now));
                        }
                        true
                    } else {
                        if !remote_surface.staged_playout.is_empty() {
                            remote_surface.staged_playout.clear();
                            remote_surface.playout_pacer.clear_pending();
                            remote_surface.frame_damage = FrameDamage::Full;
                        }
                        false
                    }
                };
                if av_sync.is_enabled()
                    && let Some((content_type, capture_ts_us)) = av_sync_video
                {
                    av_sync.record_video_frame(
                        content_type,
                        capture_ts_us,
                        wprs_protocol::time::monotonic_now_us(),
                        scheduled_delay_us,
                        commit_now,
                    );
                }
                if !delayed {
                    let _ = draw_surface_with_border(
                        surfaces,
                        surface_id,
                        flush_ctx,
                        any_child_attached,
                        &border_ctx,
                    )
                    .location(loc!())?;
                    committed_host_tree = true;
                }
            },
        }

        let is_buffered_cursor = surfaces
            .get(&surface_id)
            .is_some_and(|s| matches!(s.role, Some(Role::Cursor)) && s.has_committed_buffer);
        let now = Instant::now();
        let withheld_transition = surfaces
            .get_mut(&surface_id)
            .and_then(|remote_surface| remote_surface.pause_tracker.check_frame_withheld(now));
        let resize_outcome = ResizeCommitOutcome::from_commit(
            buffer_assignment.as_ref(),
            any_child_attached || viewport_changed || window_geometry_changed,
        );
        let next_configure = surfaces
            .get_mut(&surface_id)
            .and_then(|remote_surface| remote_surface.role.as_mut())
            .and_then(Role::as_xdg_toplevel_mut)
            .and_then(|toplevel| toplevel.resize_pacer.on_commit(resize_outcome, now));
        if let Some((timer_gen, deadline, now)) = playout_timer_to_arm {
            self.arm_playout_timer(client_id, surface_id, timer_gen, deadline, now);
        }
        if committed_host_tree {
            self.flush_committed_pointer_constraints_for_tree(client_id, surface_id);
        }
        if let Some(session_key) = registered_session_key {
            self.record_host_session_key(session_key);
        } else if was_preserved && had_toplevel_role_before {
            let needs_session_reconcile = self
                .remote_display
                .clients
                .get(&client_id)
                .and_then(|c| c.surfaces.get(&surface_id))
                .and_then(|s| s.role.as_ref())
                .and_then(Role::as_xdg_toplevel)
                .is_some_and(|toplevel| {
                    let current = toplevel
                        .host_toplevel_session()
                        .map(HostXdgToplevelSession::name);
                    match (&incoming_session_binding, current) {
                        (Some(binding), Some(cur)) => cur != binding.key,
                        (Some(_), None) => true,
                        (None, Some(cur)) => is_app_session_key(cur),
                        (None, None) => self.host_session.is_some(),
                    }
                });
            if needs_session_reconcile {
                self.apply_toplevel_session_binding(
                    client_id,
                    surface_id,
                    incoming_session_binding,
                );
            }
        }
        for (paused_surface_id, paused) in pause_transitions {
            self.send_surface_paused(paused_surface_id, paused);
        }
        if let Some(paused) = withheld_transition {
            self.send_surface_paused(surface_id, paused);
        }
        if let Some(configure) = next_configure {
            self.serializer
                .writer()
                .send(SendType::Object(Event::Toplevel(ToplevelEvent::Configure(
                    configure,
                ))));
        }
        if is_buffered_cursor
            && matches!(
                self.input.current_cursor_image,
                Some(CursorImage {
                    status: CursorImageStatus::Surface { client_surface, .. },
                    ..
                }) if client_surface == target
            )
        {
            self.apply_current_cursor_image(None).log_and_ignore(loc!());
        }
        if !had_toplevel_role_before && self.remote_display.toplevel_window(target).is_some() {
            self.materialize_pending_children_for_parent(target);
        }
        if self.remote_display.toplevel_window(target).is_some() {
            self.ensure_host_dmabuf_surface_feedback(target);
        }
        self.materialize_pointer_constraint_for_surface(target);
        self.materialize_idle_inhibitor_for_surface(target);
        self.materialize_keyboard_shortcuts_inhibitor_for_surface(target);
        if (!self.input.pointer_constraints.is_empty()
            || !self.idle_inhibit.is_empty()
            || !self.keyboard_shortcuts_inhibit.is_empty())
            && let Some(children) = self
                .remote_display
                .clients
                .get(&client_id)
                .and_then(|c| c.surfaces.get(&surface_id))
                .map(|s| {
                    s.z_ordered_children
                        .iter()
                        .filter(|child| child.id != surface_id)
                        .map(|child| child.id)
                        .collect::<Vec<_>>()
                })
        {
            for child_id in children {
                let child = ClientSurface {
                    client: client_id,
                    surface: child_id,
                };
                self.materialize_pointer_constraint_for_surface(child);
                self.materialize_idle_inhibitor_for_surface(child);
                self.materialize_keyboard_shortcuts_inhibitor_for_surface(child);
            }
        }
        if was_preserved {
            self.replay_rebound_surface_host_state(target);
        }
        Ok(())
    }

    fn handle_surface_destroy_single(&mut self, surface: ClientSurface) {
        self.decode_pipeline
            .drop_video_decoder(surface.client, surface.surface)
            .log_and_ignore(loc!());
        self.decode_pipeline
            .record_surface_destroyed(surface.client, surface.surface)
            .log_and_ignore(loc!());
        self.cancel_pointer_gestures_for_surface(surface.client, surface.surface);
        self.on_touch_surface_destroyed(surface.client, surface.surface);
        self.on_tablet_surface_destroyed(surface.client, surface.surface);
        self.clear_relative_pointer_focus_for_surface(surface.client, surface.surface);
        self.input
            .pointer_coalescer
            .clear_for_surface(surface.surface);
        self.remove_pointer_constraints_for_surface(surface.client, surface.surface);
        self.on_text_input_surface_destroyed(surface.client, surface.surface);
        self.remove_idle_inhibitor_for_surface(surface.client, surface.surface);
        self.remove_keyboard_shortcuts_inhibit_for_surface(surface.client, surface.surface);
        self.input
            .clear_cursor_for_surface(surface.client, surface.surface);
        self.remove_local_grab_override_for_surface(surface);
        self.preserved_surfaces.remove(&surface);
        self.preserved_live_children.remove(&surface);
        self.pending_activations.remove(&surface);
        self.input.clear_host_focus_for_surface(surface);
        self.selection
            .clear_pending_toplevel_drag_attach_for(surface);
        self.clear_toplevel_children_of_surface(surface);
        let removed_session_key = self
            .remote_display
            .clients
            .get_mut(&surface.client)
            .and_then(|client| client.surfaces.get_mut(&surface.surface))
            .and_then(|remote_surface| {
                if let Some(fb_id) = remote_surface.clear_host_dmabuf_feedback() {
                    self.dmabuf_surface_feedback_map.remove(&fb_id);
                }
                remote_surface
                    .role
                    .as_mut()
                    .and_then(Role::as_xdg_toplevel_mut)
                    .and_then(RemoteXdgToplevel::detach_or_remove_host_toplevel_session)
            });
        if let Some(name) = removed_session_key {
            self.on_remote_toplevel_session_detached(&[name]);
        }
        self.object_bimap.remove_by_left(&surface);
        let pause_transitions =
            if let Some(client) = self.remote_display.clients.get_mut(&surface.client) {
                subsurface::destroy_surface(surface.surface, &mut client.surfaces)
            } else {
                Vec::new()
            };
        for (paused_surface_id, paused) in pause_transitions {
            self.send_surface_paused(paused_surface_id, paused);
        }
    }

    #[instrument(skip(self), level = "debug")]
    pub(super) fn handle_surface_destroy(&mut self, surface: ClientSurface) {
        // Tear down any descendant `xdg_popup`s deepest-first before destroying
        // their parent toplevel/popup so the host compositor never observes
        // `xdg_wm_base::Error::NotTheTopmostPopup` or orphaned child popups.
        let descendant_popups = self
            .remote_display
            .clients
            .get(&surface.client)
            .map(|client| {
                xdg_shell::collect_descendant_popups_lifo(&client.surfaces, surface.surface)
            })
            .unwrap_or_default();
        for popup_id in descendant_popups {
            self.handle_surface_destroy_single(ClientSurface {
                client: surface.client,
                surface: popup_id,
            });
        }
        self.handle_surface_destroy_single(surface);
    }

    #[instrument(skip(self), level = "debug")]
    pub(super) fn handle_surface(&mut self, request: SurfaceRequest) -> Result<()> {
        match request.payload {
            SurfaceRequestPayload::Commit(surface_state) => {
                self.handle_commit(
                    request.surface.client,
                    request.surface.surface,
                    *surface_state,
                )
                .location(loc!())?;
            },
            SurfaceRequestPayload::Destroyed => {
                self.handle_surface_destroy(request.surface);
            },
        }
        Ok(())
    }
}

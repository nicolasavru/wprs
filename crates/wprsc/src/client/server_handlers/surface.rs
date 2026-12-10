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

//! Surface commit, destruction, and buffer-resync handlers.

use std::mem;
use std::time::Instant;

use smithay_client_toolkit::shell::WaylandSurface;
use wprs_proto::fallible_entry::FallibleEntryExt;
use wprs_proto::prelude::*;
use wprs_proto::serialization::ClientId;
use wprs_proto::serialization::Event;
use wprs_proto::serialization::SendType;
use wprs_proto::serialization::geometry::Size;
use wprs_proto::serialization::wayland;
use wprs_proto::serialization::wayland::BufferAssignment;
use wprs_proto::serialization::wayland::ClientSurface;
use wprs_proto::serialization::wayland::KeyboardEvent;
use wprs_proto::serialization::wayland::PointerEvent;
use wprs_proto::serialization::wayland::PointerEventKind;
use wprs_proto::serialization::wayland::SurfaceEvent;
use wprs_proto::serialization::wayland::SurfaceEventPayload;
use wprs_proto::serialization::wayland::SurfaceRequest;
use wprs_proto::serialization::wayland::SurfaceRequestPayload;
use wprs_proto::serialization::wayland::SurfaceState;
use wprs_proto::serialization::wayland::WlSurfaceId;
use wprs_proto::serialization::xdg_shell::ToplevelClose;
use wprs_proto::serialization::xdg_shell::ToplevelEvent;
use wprs_proto::state_dir::is_app_session_key;

use crate::client::RemoteBuffer;
use crate::client::RemoteSurface;
use crate::client::RemoteXdgPopup;
use crate::client::RemoteXdgToplevel;
use crate::client::Role;
use crate::client::WprsClientState;
use crate::client::draw_surface_with_border;
use crate::client::subsurface;
use crate::client::subsurface::RemoteSubSurface;
use crate::client::surface_lifecycle;
use crate::client::surface_lifecycle::SurfaceCommitAction;
use crate::client::surface_lifecycle::SurfaceLifecycleNode;
use crate::client::surface_lifecycle::SurfaceRoleKind;
use crate::client::sync_toplevel_border_before_commit;
use crate::client::window_border;
use crate::client::xdg_session::HostXdgToplevelSession;
use crate::local_dmabuf::LocalDmabufSurfaceBuffer;
use crate::proto_conv::IntoSctk;

fn wayland_role_kind(role: &wayland::Role) -> SurfaceRoleKind {
    match role {
        wayland::Role::Cursor(_) => SurfaceRoleKind::Cursor,
        wayland::Role::SubSurface(sub) => SurfaceRoleKind::SubSurface {
            parent: sub.parent,
            sync: sub.sync,
        },
        wayland::Role::XdgToplevel(_) => SurfaceRoleKind::XdgToplevel { configured: false },
        wayland::Role::XdgPopup(popup) => SurfaceRoleKind::XdgPopup {
            parent: popup.parent_surface_id,
            configured: false,
        },
    }
}

impl WprsClientState {
    pub(super) fn request_buffer_resync(&mut self, client_id: ClientId, surface_id: WlSurfaceId) {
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

    fn replay_rebound_surface_host_state(&mut self, target: ClientSurface) {
        let Some((wl_surface, fractional_scale, toplevel_replay)) = self
            .remote_display
            .clients
            .get_mut(&target.client)
            .and_then(|client| client.surfaces.get_mut(&target.surface))
            .map(|surface| {
                let wl_surface = surface.wl_surface().clone();
                let fractional_scale = surface.fractional_scale_tracker.last_sent_scale120();
                let toplevel_replay = if let Some(Role::XdgToplevel(toplevel)) = &mut surface.role {
                    let last_configure = toplevel.last_host_configure;
                    let last_suspended = toplevel.last_host_suspended;
                    let pending_close = mem::take(&mut toplevel.pending_close);
                    let pause_transition = surface.pause_tracker.on_suspended(last_suspended);
                    Some((last_configure, pause_transition, pending_close))
                } else {
                    None
                };
                (wl_surface, fractional_scale, toplevel_replay)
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

        if !self.is_session_locked() {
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
                        host_pointer.restore_relative_pointer_focus_for_rebind(
                            target.client,
                            target.surface,
                        );
                    }
                }
            }
        }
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
                .is_some_and(|s| {
                    !surface_lifecycle::are_preserved_roles_compatible(
                        s.role_kind(),
                        surface_state.role.as_ref().map(wayland_role_kind),
                    )
                });
            if role_conflict {
                warn!(
                    ?target,
                    "Preserved surface role changed across disconnect; tearing down before rebind.",
                );
                self.handle_surface_destroy(client_id, surface_id);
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
        if !was_preserved
            && !surface_exists
            && surface_state.role.is_none()
            && matches!(buffer_assignment, None | Some(BufferAssignment::Removed))
            && !surface_state
                .z_ordered_children
                .iter()
                .any(|child| child.id != surface_id)
        {
            if buffer_removed {
                self.selection
                    .clear_pending_toplevel_drag_attach_for(target);
                self.decode_pipeline
                    .drop_video_decoder(client_id, surface_id)
                    .log_and_ignore(loc!());
            }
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
                    }));
                self.serializer
                    .writer()
                    .send(SendType::Object(Event::FrameAck {
                        seq: commit.frame_seq,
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
                            },
                        ));
                        self.serializer
                            .writer()
                            .send(SendType::Object(Event::FrameAck {
                                seq: commit.frame_seq,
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
                dirty: true,
            })
        } else {
            None
        };

        let frame_callback_completed = {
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
                    pause_transition = remote_surface
                        .apply_buffer(
                            buffer_assignment,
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
                            }));
                    }
                    if let Some(commit) = local_dmabuf_commit {
                        self.serializer
                            .writer()
                            .send(SendType::Object(Event::FrameAck {
                                seq: commit.frame_seq,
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
                    }));
            }
            if let Some(commit) = local_dmabuf_commit {
                self.serializer
                    .writer()
                    .send(SendType::Object(Event::FrameAck {
                        seq: commit.frame_seq,
                    }));
            }
            if let Some(paused) = pause_transition {
                self.serializer
                    .writer()
                    .send(SendType::Object(Event::Surface(SurfaceEvent {
                        surface_id,
                        payload: SurfaceEventPayload::Paused(paused),
                    })));
            }

            remote_surface.set_transformation(
                surface_state.buffer_scale,
                surface_state.buffer_transform.map(IntoSctk::into_sctk),
            );

            remote_surface.set_viewport_state(
                surface_state.viewport_state,
                &self.globals.wp_viewporter,
                &self.qh,
            );
            #[cfg(all(target_os = "linux", feature = "vulkan"))]
            if remote_surface.hw_video.is_active() {
                let wl_surface = remote_surface.wl_surface().clone();
                let buffer_scale = remote_surface.buffer_scale;
                let buffer_transform = remote_surface.buffer_transform;
                let parent_vp = remote_surface.current_viewport_state;
                let wp_vp = self
                    .globals
                    .wp_viewporter
                    .as_ref()
                    .and_then(|vp| vp.get().ok());
                match remote_surface.hw_video.prepare_presentation_for_commit(
                    &wl_surface,
                    buffer_scale,
                    buffer_transform,
                    parent_vp,
                    &self.globals.compositor_state,
                    &self.globals.subcompositor,
                    wp_vp,
                    &self.qh,
                ) {
                    Ok(vp_override) => {
                        remote_surface.apply_parent_viewport_override(
                            vp_override,
                            &self.globals.wp_viewporter,
                            &self.qh,
                        );
                    },
                    Err(err) => {
                        self.request_buffer_resync(client_id, surface_id);
                        return Err(err).location(loc!());
                    },
                }
            }
            remote_surface.set_content_type(
                surface_state.content_type,
                &self.globals.wp_content_type_manager,
                &self.qh,
            );
            if was_preserved {
                remote_surface.reconnecting_dimmed = false;
            }
            remote_surface.set_alpha_multiplier(
                surface_state.alpha_multiplier,
                self.globals.alpha_modifier_manager.as_ref(),
                &self.qh,
            );
            remote_surface
                .set_blur_region(
                    surface_state.blur_region.take(),
                    self.globals.background_effect_manager.as_ref(),
                    &self.globals.compositor_state,
                    &self.qh,
                )
                .location(loc!())?;

            remote_surface
                .set_input_region(
                    surface_state.input_region.take(),
                    &self.globals.compositor_state,
                )
                .location(loc!())?;
            remote_surface
                .set_opaque_region(
                    surface_state.opaque_region.take(),
                    &self.globals.compositor_state,
                )
                .location(loc!())?;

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

            remote_surface.frame_callback_completed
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
            self.release_active_app_session_holder(&binding.key, Some(target));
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
        let client = self.remote_display.client(&client_id);
        let surfaces = &mut client.surfaces;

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
        .location(loc!())?;
        subsurface::reorder_subsurfaces(surface_id, &surface_state, surfaces).location(loc!())?;
        #[cfg(all(target_os = "linux", feature = "vulkan"))]
        if let Some(remote_surface) = surfaces.get(&surface_id) {
            remote_surface
                .hw_video
                .ensure_subsurface_above_parent(remote_surface.wl_surface());
        }

        let mut toplevel_icon_updated = false;
        let mut registered_session_key = None;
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
                .location(loc!())?;
                window_border::ensure_parent_border_above_children(parent_id, surfaces);
            },
            Some(wayland::Role::XdgToplevel(_)) => {
                let (icon_updated, session_key) = RemoteXdgToplevel::apply(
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
                toplevel_icon_updated = icon_updated;
                registered_session_key = session_key;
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
                subsurface::detach_subsurface(surface_id, surfaces);
            },
        }

        if buffer_removed {
            self.selection
                .clear_pending_toplevel_drag_attach_for(target);
            self.decode_pipeline
                .drop_video_decoder(client_id, surface_id)
                .log_and_ignore(loc!());
        } else if let Some(Role::XdgToplevel(toplevel)) =
            surfaces.get(&surface_id).and_then(|s| s.role.as_ref())
        {
            self.selection
                .apply_pending_toplevel_drag_attach(target, toplevel.local_window.xdg_toplevel());
        }
        let mut unmapped_toplevel = false;
        if buffer_removed && let Some(remote_surface) = surfaces.get_mut(&surface_id) {
            match &mut remote_surface.role {
                Some(Role::XdgToplevel(toplevel)) => {
                    toplevel.reset_on_unmap();
                    unmapped_toplevel = true;
                },
                Some(Role::XdgPopup(popup)) => popup.reset_on_unmap(),
                _ => {},
            }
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

        let border_ctx = self.globals.border_sync_context(
            self.resolved_border_color,
            self.border_width.get(),
            &self.qh,
        );
        let surfaces = &mut self.remote_display.client(&client_id).surfaces;
        if frame_callback_completed {
            subsurface::commit_sync_children(surface_id, surfaces).location(loc!())?;
            let action = surface_lifecycle::plan_surface_commit_action(
                surfaces.get(&surface_id).location(loc!())?.role_kind(),
            );
            match action {
                SurfaceCommitAction::SkipSyncSubsurface => {},
                SurfaceCommitAction::CommitUnconfiguredToplevel => {
                    sync_toplevel_border_before_commit(surfaces, surface_id, &border_ctx);
                    surfaces.get_mut(&surface_id).location(loc!())?.commit();
                },
                SurfaceCommitAction::CommitUnconfiguredPopup => {
                    surfaces.get_mut(&surface_id).location(loc!())?.commit();
                },
                SurfaceCommitAction::Draw => {
                    draw_surface_with_border(surfaces, surface_id, &self.qh, &border_ctx)
                        .location(loc!())?;
                },
            }
        } else if toplevel_icon_updated
            && surfaces.get(&surface_id).is_some_and(|remote_surface| {
                !remote_surface.has_in_flight_buffer() && !remote_surface.has_dirty_buffer()
            })
        {
            sync_toplevel_border_before_commit(surfaces, surface_id, &border_ctx);
            if let Some(remote_surface) = surfaces.get_mut(&surface_id) {
                remote_surface.flush_pending_window_geometry();
                remote_surface.commit();
            }
        }

        let now = Instant::now();
        let withheld_transition = surfaces
            .get_mut(&surface_id)
            .and_then(|remote_surface| remote_surface.pause_tracker.check_frame_withheld(now));
        let next_configure = surfaces
            .get_mut(&surface_id)
            .and_then(|remote_surface| remote_surface.role.as_mut())
            .and_then(Role::as_xdg_toplevel_mut)
            .and_then(|toplevel| {
                toplevel
                    .resize_pacer
                    .on_commit(buffer_assignment.as_ref(), now)
            });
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
                        (None, None) => false,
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
        if !had_toplevel_role_before && self.remote_display.toplevel_window(target).is_some() {
            self.materialize_pending_children_for_parent(target);
        }
        self.materialize_pointer_constraint_for_surface(target);
        self.materialize_idle_inhibitor_for_surface(target);
        self.materialize_keyboard_shortcuts_inhibitor_for_surface(target);
        if (!self.idle_inhibit.is_empty() || !self.keyboard_shortcuts_inhibit.is_empty())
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
                self.materialize_idle_inhibitor_for_surface(child);
                self.materialize_keyboard_shortcuts_inhibitor_for_surface(child);
            }
        }
        if was_preserved {
            self.replay_rebound_surface_host_state(target);
        }
        Ok(())
    }

    #[instrument(skip(self), level = "debug")]
    pub(super) fn handle_surface_destroy(&mut self, client_id: ClientId, surface_id: WlSurfaceId) {
        // Tear down any descendant `xdg_popup`s deepest-first before destroying
        // their parent toplevel/popup so the host compositor never observes
        // `xdg_wm_base::Error::NotTheTopmostPopup` or orphaned child popups.
        let descendant_popups = self
            .remote_display
            .clients
            .get(&client_id)
            .map(|client| {
                surface_lifecycle::collect_descendant_popups_lifo(&client.surfaces, surface_id)
            })
            .unwrap_or_default();
        for popup_id in descendant_popups {
            self.handle_surface_destroy_single(client_id, popup_id);
        }
        self.handle_surface_destroy_single(client_id, surface_id);
    }

    fn handle_surface_destroy_single(&mut self, client_id: ClientId, surface_id: WlSurfaceId) {
        self.decode_pipeline
            .drop_video_decoder(client_id, surface_id)
            .log_and_ignore(loc!());
        self.decode_pipeline
            .record_surface_destroyed(client_id, surface_id)
            .log_and_ignore(loc!());
        self.cancel_pointer_gestures_for_surface(client_id, surface_id);
        self.on_touch_surface_destroyed(client_id, surface_id);
        self.on_tablet_surface_destroyed(client_id, surface_id);
        self.clear_relative_pointer_focus_for_surface(client_id, surface_id);
        self.remove_pointer_constraints_for_surface(client_id, surface_id);
        self.on_text_input_surface_destroyed(client_id, surface_id);
        self.remove_idle_inhibitor_for_surface(client_id, surface_id);
        self.remove_keyboard_shortcuts_inhibit_for_surface(client_id, surface_id);
        self.input.clear_cursor_for_surface(client_id, surface_id);
        let target = ClientSurface {
            client: client_id,
            surface: surface_id,
        };
        self.remove_local_grab_override_for_surface(target);
        self.preserved_surfaces.remove(&target);
        self.preserved_live_children.remove(&target);
        self.input.clear_host_focus_for_surface(target);
        self.selection
            .clear_pending_toplevel_drag_attach_for(target);
        self.clear_toplevel_children_of_surface(target);
        let removed_session_key = self
            .remote_display
            .clients
            .get_mut(&client_id)
            .and_then(|client| client.surfaces.get_mut(&surface_id))
            .and_then(|surface| surface.role.as_mut())
            .and_then(Role::as_xdg_toplevel_mut)
            .and_then(RemoteXdgToplevel::clear_host_toplevel_session);
        if let Some(name) = removed_session_key {
            self.on_remote_toplevel_session_detached(&[name]);
        }
        self.object_bimap.remove_by_left(&target);
        if let Some(client) = self.remote_display.clients.get_mut(&client_id) {
            subsurface::destroy_surface(surface_id, &mut client.surfaces);
        }
    }

    #[instrument(skip(self), level = "debug")]
    pub(super) fn handle_surface(&mut self, request: SurfaceRequest) -> Result<()> {
        match request.payload {
            SurfaceRequestPayload::Commit(surface_state) => {
                self.handle_commit(
                    request.surface.client,
                    request.surface.surface,
                    surface_state,
                )
                .location(loc!())?;
            },
            SurfaceRequestPayload::Destroyed => {
                self.handle_surface_destroy(request.surface.client, request.surface.surface);
            },
        }
        Ok(())
    }
}

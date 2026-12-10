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

use smithay_client_toolkit::shell::WaylandSurface;

use crate::client::RemoteSurface;
use crate::client::RemoteXdgPopup;
use crate::client::RemoteXdgToplevel;
use crate::client::Role;
use crate::client::WprsClientState;
use crate::client::proto_conv::IntoSctk;
use crate::client::subsurface;
use crate::client::subsurface::RemoteSubSurface;
use crate::fallible_entry::FallibleEntryExt;
use crate::prelude::*;
use crate::serialization::ClientId;
use crate::serialization::Event;
use crate::serialization::SendType;
use crate::serialization::wayland;
use crate::serialization::wayland::BufferAssignment;
use crate::serialization::wayland::ClientSurface;
use crate::serialization::wayland::SurfaceRequest;
use crate::serialization::wayland::SurfaceRequestPayload;
use crate::serialization::wayland::SurfaceState;
use crate::serialization::wayland::WlSurfaceId;
use crate::serialization::xdg_shell::ToplevelEvent;

impl WprsClientState {
    #[instrument(skip(self), level = "debug")]
    fn handle_commit(
        &mut self,
        client_id: ClientId,
        surface_id: WlSurfaceId,
        mut surface_state: SurfaceState,
    ) -> Result<()> {
        let buffer_assignment = surface_state.buffer.take();
        let had_new_buffer = buffer_assignment
            .as_ref()
            .is_some_and(BufferAssignment::is_new);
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
        let client = self.remote_display.client(&client_id);
        let surfaces = &mut client.surfaces;

        {
            let remote_surface = surfaces
                .entry(surface_id)
                .or_insert_with_result(|| {
                    RemoteSurface::new(
                        client.id,
                        surface_id,
                        &self.globals.compositor_state,
                        &self.qh,
                        &mut self.object_bimap,
                    )
                })
                .location(loc!())?;

            remote_surface
                .apply_buffer(
                    buffer_assignment.clone(),
                    &mut self.buffer_cache,
                    &mut self.pool,
                )
                .location(loc!())?;

            remote_surface.set_transformation(
                surface_state.buffer_scale,
                surface_state.buffer_transform.map(IntoSctk::into_sctk),
            );

            remote_surface.set_viewport_state(
                surface_state.viewport_state,
                &self.globals.wp_viewporter,
                &self.qh,
            );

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

            if !buffer_removed {
                remote_surface
                    .frame_damage
                    .merge_commit(surface_state.damage.take(), had_new_buffer);
            }
        }

        // Split subsurface updates around applying `surface_id`'s own role:
        // 1. Detach stale children first so parent-child inversions where the
        //    former parent commits first clear its old child edge before
        //    reparenting beneath that child.
        // 2. Apply `surface_id`'s own role (reparenting or detaching
        //    `surface_id`) before attaching incoming children so inversions
        //    where the former child commits first clear its old parent edge
        //    instead of hitting a false cycle error.
        let z_ordered_children = mem::take(&mut surface_state.z_ordered_children);
        subsurface::detach_stale_subsurfaces(surface_id, &z_ordered_children, surfaces)
            .location(loc!())?;

        match &surface_state.role {
            Some(wayland::Role::Cursor(_)) => {},
            Some(wayland::Role::SubSurface(_)) => RemoteSubSurface::apply(
                client.id,
                surface_state,
                surface_id,
                surfaces,
                &self.globals.compositor_state,
                &self.globals.subcompositor,
                &self.qh,
                &mut self.object_bimap,
            )
            .location(loc!())?,
            Some(wayland::Role::XdgToplevel(_)) => RemoteXdgToplevel::apply(
                surface_state,
                surface_id,
                surfaces,
                &self.globals.xdg_shell_state,
                &self.qh,
                &self.title_prefix,
            )
            .location(loc!())?,
            Some(wayland::Role::XdgPopup(_)) => RemoteXdgPopup::apply(
                surface_state,
                surface_id,
                surfaces,
                &self.globals.xdg_shell_state,
                &self.qh,
            )
            .location(loc!())?,
            None => {
                subsurface::detach_subsurface(surface_id, surfaces);
            },
        }

        subsurface::attach_subsurfaces(
            client.id,
            surface_id,
            &z_ordered_children,
            surfaces,
            &self.globals.compositor_state,
            &self.globals.subcompositor,
            &self.qh,
            &mut self.object_bimap,
        )
        .location(loc!())?;
        subsurface::reorder_subsurfaces(surface_id, &z_ordered_children, surfaces)
            .location(loc!())?;

        // Read `frame_callback_completed` after role updates so detaching or
        // reparenting a subsurface with an in-flight frame callback unblocks
        // this commit too.
        let surface = surfaces.get_mut(&surface_id).location(loc!())?;
        if buffer_removed {
            match &mut surface.role {
                Some(Role::XdgToplevel(toplevel)) => toplevel.reset_on_unmap(),
                Some(Role::XdgPopup(popup)) => popup.reset_on_unmap(),
                Some(Role::Cursor | Role::SubSurface(_)) | None => {},
            }
        }
        if surface.frame_callback_completed {
            // Keep synchronized child subsurfaces buffered across an unconfigured
            // toplevel/popup initial commit so `commit_children_and_draw` commits
            // them atomically with the parent on initial `configure`.
            match &surface.role {
                Some(Role::SubSurface(subsurface)) if subsurface.sync => {},
                Some(Role::XdgToplevel(toplevel)) if !toplevel.configured => {
                    toplevel.commit();
                },
                Some(Role::XdgPopup(popup)) if !popup.configured => {
                    popup.commit();
                },
                None
                | Some(
                    Role::Cursor | Role::SubSurface(_) | Role::XdgToplevel(_) | Role::XdgPopup(_),
                ) => {
                    subsurface::commit_sync_children(surface_id, surfaces).location(loc!())?;
                    surfaces
                        .get_mut(&surface_id)
                        .location(loc!())?
                        .draw_buffer_send_frame(&self.qh)
                        .location(loc!())?;
                },
            }
        }

        let next_configure = surfaces
            .get_mut(&surface_id)
            .and_then(|remote_surface| remote_surface.role.as_mut())
            .and_then(Role::as_xdg_toplevel_mut)
            .and_then(|toplevel| {
                toplevel
                    .resize_pacer
                    .on_commit(buffer_assignment.as_ref(), Instant::now())
            });
        if let Some(configure) = next_configure {
            self.serializer
                .writer()
                .send(SendType::Object(Event::Toplevel(ToplevelEvent::Configure(
                    configure,
                ))));
        }
        Ok(())
    }

    #[instrument(skip(self), level = "debug")]
    pub(super) fn handle_surface_destroy(&mut self, surface: ClientSurface) {
        self.object_bimap.remove_by_left(&surface);
        if let Some(client) = self.remote_display.clients.get_mut(&surface.client) {
            subsurface::destroy_surface(surface.surface, &mut client.surfaces);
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
                self.handle_surface_destroy(request.surface);
            },
        }
        Ok(())
    }
}

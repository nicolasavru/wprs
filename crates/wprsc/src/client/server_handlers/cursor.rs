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

//! Cursor image and cursor surface handlers.

use smithay_client_toolkit::reexports::client::protocol::wl_pointer::WlPointer;
use smithay_client_toolkit::shell::WaylandSurface;
use wprs_protocol::fallible_entry::FallibleEntryExt;
use wprs_protocol::prelude::*;
use wprs_protocol::serialization::wayland::ClientSurface;
use wprs_protocol::serialization::wayland::CursorImage;
use wprs_protocol::serialization::wayland::CursorImageStatus;
use wprs_protocol::serialization::wayland::CursorShape;

use crate::client::RemoteBuffer;
use crate::client::RemoteSurface;
use crate::client::Role;
use crate::client::WprsClientState;

pub(crate) fn is_resize_edge_cursor(shape: CursorShape) -> bool {
    matches!(
        shape,
        CursorShape::EResize
            | CursorShape::NResize
            | CursorShape::NeResize
            | CursorShape::NwResize
            | CursorShape::SResize
            | CursorShape::SeResize
            | CursorShape::SwResize
            | CursorShape::WResize
            | CursorShape::EwResize
            | CursorShape::NsResize
            | CursorShape::NeswResize
            | CursorShape::NwseResize
            | CursorShape::ColResize
            | CursorShape::RowResize
    )
}

impl WprsClientState {
    pub(super) fn ensure_cursor_surface(&mut self, client_surface: ClientSurface) -> Result<()> {
        let client = self.remote_display.client(&client_surface.client);
        let remote_surface = client
            .surfaces
            .entry(client_surface.surface)
            .or_insert_with_result(|| {
                RemoteSurface::new(
                    client.id,
                    client_surface.surface,
                    &self.globals.compositor_state,
                    self.globals.fractional_scale_manager(),
                    &self.qh,
                    &mut self.object_bimap,
                )
            })
            .location(loc!())?;
        remote_surface.role = Some(Role::Cursor);
        let needs_overlay_strip = remote_surface
            .buffer
            .as_ref()
            .is_some_and(RemoteBuffer::has_clean_pixels);
        if needs_overlay_strip {
            self.strip_debug_overlay_for_surface(client_surface);
        }
        Ok(())
    }

    pub(crate) fn apply_current_cursor_image(
        &self,
        target_pointer: Option<&WlPointer>,
    ) -> Result<()> {
        let Some(cursor_image) = self.input.current_cursor_image else {
            return Ok(());
        };
        let seat_obj = target_pointer
            .and_then(|ptr| {
                self.input
                    .seat_objects
                    .iter()
                    .find(|seat| seat.pointer.as_ref().is_some_and(|p| p.pointer() == ptr))
            })
            .or_else(|| self.input.seat_objects.last());
        let Some(seat_obj) = seat_obj else {
            return Ok(());
        };
        let Some(host_pointer) = seat_obj.pointer.as_ref() else {
            warn!("State has no pointer capability, ignoring cursor image.");
            return Ok(());
        };
        let Some(serial) = host_pointer
            .latest_enter_serial()
            .or(self.input.last_enter_serial)
            .or(cursor_image.serial)
        else {
            return Ok(());
        };

        match cursor_image.status {
            CursorImageStatus::Named(shape) => {
                host_pointer
                    .set_shape(&self.conn, serial, shape)
                    .location(loc!())?;
            },
            CursorImageStatus::Surface {
                client_surface,
                hotspot,
            } => {
                let remote_surface = self
                    .remote_display
                    .clients
                    .get(&client_surface.client)
                    .and_then(|client| client.surfaces.get(&client_surface.surface))
                    .context(loc!(), "current_cursor_image references unknown surface")?;
                // Calling `wl_pointer.set_cursor` on a surface with no
                // committed buffer hides the host cursor; defer binding until
                // the cursor surface commits a buffer.
                if !remote_surface.has_committed_buffer {
                    return Ok(());
                }
                host_pointer.set_surface(serial, remote_surface.wl_surface(), hotspot);
            },
            CursorImageStatus::Hidden => {
                host_pointer.hide(serial);
            },
        }
        Ok(())
    }

    #[instrument(skip_all, level = "debug")]
    pub(super) fn handle_cursor_image(&mut self, cursor_image: CursorImage) -> Result<()> {
        if cursor_image.seq < self.input.last_cursor_seq {
            debug!(
                "ignoring stale cursor image seq {} < {}",
                cursor_image.seq, self.input.last_cursor_seq
            );
            return Ok(());
        }
        self.input.last_cursor_seq = cursor_image.seq;
        if let CursorImageStatus::Surface { client_surface, .. } = cursor_image.status {
            self.ensure_cursor_surface(client_surface)
                .location(loc!())?;
        }
        self.input.current_cursor_image = Some(cursor_image);
        let entered = self
            .input
            .seat_objects
            .iter()
            .filter_map(|seat| seat.pointer.as_ref()?.entered_surface())
            .next_back()
            .map(|(client, surface)| ClientSurface { client, surface });
        if let Some(cs) = entered {
            self.input.current_cursor_surface = Some(cs);
            let cacheable = match cursor_image.status {
                CursorImageStatus::Hidden => false,
                CursorImageStatus::Named(shape) => !is_resize_edge_cursor(shape),
                CursorImageStatus::Surface { .. } => true,
            };
            if cacheable {
                self.input
                    .last_cursor_by_surface
                    .insert(cs, cursor_image.status);
            }
        }
        self.apply_current_cursor_image(None)
    }
}

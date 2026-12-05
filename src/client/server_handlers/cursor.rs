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

use smithay_client_toolkit::shell::WaylandSurface;

use crate::client::RemoteSurface;
use crate::client::Role;
use crate::client::WprsClientState;
use crate::fallible_entry::FallibleEntryExt;
use crate::prelude::*;
use crate::serialization::wayland::ClientSurface;
use crate::serialization::wayland::CursorImage;
use crate::serialization::wayland::CursorImageStatus;

impl WprsClientState {
    fn ensure_cursor_surface(&mut self, client_surface: ClientSurface) -> Result<()> {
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
        Ok(())
    }

    pub(crate) fn apply_current_cursor_image(&self) -> Result<()> {
        let Some(cursor_image) = self.input.current_cursor_image.as_ref() else {
            return Ok(());
        };
        let Some(seat_obj) = self.input.seat_objects.last() else {
            return Ok(());
        };
        let Some(themed_pointer) = seat_obj.pointer.as_ref() else {
            warn!("State has no pointer capability, ignoring cursor image.");
            return Ok(());
        };

        match &cursor_image.status {
            CursorImageStatus::Named(name) => {
                themed_pointer
                    .set_cursor(
                        &self.conn,
                        name.parse()
                            .with_context(loc!(), || format!("Unknown cursor name {name:?}."))?,
                    )
                    .location(loc!())?;
            },
            CursorImageStatus::Surface {
                client_surface,
                hotspot,
            } => {
                let cursor_wl_surface = self
                    .remote_display
                    .clients
                    .get(&client_surface.client)
                    .and_then(|client| client.surfaces.get(&client_surface.surface))
                    .map(WaylandSurface::wl_surface)
                    .context(loc!(), "current_cursor_image references unknown surface")?;
                themed_pointer.pointer().set_cursor(
                    self.input.last_enter_serial,
                    Some(cursor_wl_surface),
                    hotspot.x,
                    hotspot.y,
                );
            },
            CursorImageStatus::Hidden => {
                themed_pointer.hide_cursor().location(loc!())?;
            },
        }
        Ok(())
    }

    #[instrument(skip(self), level = "debug")]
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
        self.apply_current_cursor_image()
    }
}

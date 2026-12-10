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
    #[instrument(skip(self), level = "debug")]
    pub(super) fn handle_cursor_image(&mut self, cursor_image: CursorImage) -> Result<()> {
        // TODO: support multiple seats
        let Some(themed_pointer) = self
            .input
            .seat_objects
            .last()
            .location(loc!())?
            .pointer
            .as_ref()
        else {
            warn!("State has no pointer capability, ignoring cursor image.");
            return Ok(());
        };

        match cursor_image.status {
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
                client_surface: ClientSurface { client, surface },
                hotspot,
            } => {
                let client = self
                    .remote_display
                    .clients
                    .get_mut(&client)
                    .location(loc!())?;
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
                match remote_surface.role {
                    None => remote_surface.role = Some(Role::Cursor),
                    Some(Role::Cursor) => {},
                    Some(_) => {
                        bail!("Surface {surface:?} already has a non-cursor role.");
                    },
                }
                themed_pointer.pointer().set_cursor(
                    self.input.last_enter_serial,
                    Some(remote_surface.wl_surface()),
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
}

#[cfg(test)]
#[path = "cursor_tests.rs"]
mod tests;

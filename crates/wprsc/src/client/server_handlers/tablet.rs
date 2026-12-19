// Copyright 2026 Google LLC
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

//! Server-to-client `zwp_tablet_v2` request handler (`set_cursor` and
//! `set_feedback`) for `wprsc`.

use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::shell::WaylandSurface;
use wprs_protocol::prelude::*;
use wprs_protocol::serialization::geometry::Point;
use wprs_protocol::serialization::tablet::TabletRequest;

use crate::client::WprsClientState;

impl WprsClientState {
    #[instrument(skip_all, level = "debug")]
    pub(super) fn handle_tablet(&mut self, request: TabletRequest) -> Result<()> {
        if !request.is_valid() {
            warn!("Ignoring invalid TabletRequest from wprsd.");
            return Ok(());
        }
        if self.is_session_locked() {
            return Ok(());
        }
        match request {
            TabletRequest::SetCursor {
                tool,
                serial,
                cursor,
            } => match cursor {
                Some(cursor_surface) => {
                    self.ensure_cursor_surface(cursor_surface.surface)
                        .location(loc!())?;
                    let Some(wl_surface) = self
                        .remote_display
                        .clients
                        .get(&cursor_surface.surface.client)
                        .and_then(|c| c.surfaces.get(&cursor_surface.surface.surface))
                        .map(|s| s.wl_surface().clone())
                        .filter(Proxy::is_alive)
                    else {
                        return Ok(());
                    };
                    self.tablet.set_tool_cursor(
                        tool,
                        serial,
                        Some(&wl_surface),
                        cursor_surface.hotspot,
                    );
                },
                None => {
                    self.tablet
                        .set_tool_cursor(tool, serial, None, Point { x: 0, y: 0 });
                },
            },
            TabletRequest::SetCursorShape {
                tool,
                serial,
                shape,
            } => {
                if let Some(manager) = self.globals.cursor_shape_manager.as_ref() {
                    self.tablet
                        .set_tool_cursor_shape(tool, serial, shape, manager, &self.qh);
                }
            },
            TabletRequest::SetFeedback {
                pad,
                target,
                description,
                serial,
            } => {
                self.tablet
                    .set_pad_feedback(pad, target, description, serial);
            },
        }
        Ok(())
    }
}

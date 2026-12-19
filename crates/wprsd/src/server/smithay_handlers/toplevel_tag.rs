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

//! `xdg_toplevel_tag_v1` request handler for `wprsd`.

use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_toplevel::XdgToplevel;
use smithay::reexports::wayland_server::Resource;
use smithay::wayland::compositor;
use smithay::wayland::xdg_toplevel_tag::XdgToplevelTagHandler;
use wprs_protocol::prelude::*;
use wprs_protocol::serialization::ClientId;
use wprs_protocol::serialization::Request;
use wprs_protocol::serialization::SendType;
use wprs_protocol::serialization::wayland::ClientSurface;
use wprs_protocol::serialization::wayland::Role;
use wprs_protocol::serialization::wayland::WlSurfaceId;
use wprs_protocol::serialization::xdg_shell::ToplevelRequest;
use wprs_protocol::serialization::xdg_shell::ToplevelRequestPayload;
use wprs_protocol::serialization::xdg_shell::normalize_toplevel_tag_string;

use crate::proto_conv::ClientIdExt;
use crate::proto_conv::WlSurfaceIdExt;
use crate::server::LockedSurfaceState;
use crate::server::WprsServerState;

enum ToplevelTagField {
    Tag,
    Description,
}

impl WprsServerState {
    fn update_toplevel_tag_field(
        &mut self,
        toplevel: &XdgToplevel,
        field: ToplevelTagField,
        value: String,
    ) {
        if !toplevel.is_alive() {
            debug!("Ignoring xdg_toplevel_tag_v1 update for dead xdg_toplevel.");
            return;
        }
        let Some(toplevel_surface) = self.xdg_shell_state.get_toplevel(toplevel) else {
            debug!("Ignoring xdg_toplevel_tag_v1 update for unknown xdg_toplevel.");
            return;
        };
        let surface = toplevel_surface.wl_surface();
        if !surface.is_alive() {
            debug!("Ignoring xdg_toplevel_tag_v1 update for dead wl_surface.");
            return;
        }
        let Some(client) = surface.client() else {
            debug!("Ignoring xdg_toplevel_tag_v1 update for surface without client.");
            return;
        };

        let normalized = normalize_toplevel_tag_string(value);
        let surface_id = WlSurfaceId::from_surface(surface);
        let is_committed = self
            .active_session()
            .is_some_and(|session| session.is_surface_committed(surface_id));

        let changed = compositor::with_states(surface, |surface_data| {
            let Some(locked_state) = surface_data.data_map.get::<LockedSurfaceState>() else {
                return false;
            };
            let mut tracked = locked_state.0.lock().unwrap();
            let Some(Role::XdgToplevel(toplevel_state)) = &mut tracked.state.role else {
                return false;
            };
            let slot = match field {
                ToplevelTagField::Tag => &mut toplevel_state.tag,
                ToplevelTagField::Description => &mut toplevel_state.description,
            };
            if *slot == normalized {
                return false;
            }
            *slot = normalized.clone();
            if !is_committed {
                tracked.dirty = true;
            }
            true
        });

        if changed && is_committed {
            let payload = match field {
                ToplevelTagField::Tag => ToplevelRequestPayload::SetTag(normalized),
                ToplevelTagField::Description => ToplevelRequestPayload::SetDescription(normalized),
            };
            self.serializer
                .writer()
                .send(SendType::Object(Request::Toplevel(ToplevelRequest {
                    surface: ClientSurface {
                        client: ClientId::from_client(&client),
                        surface: surface_id,
                    },
                    payload,
                })));
        }
    }
}

impl XdgToplevelTagHandler for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn set_tag(&mut self, toplevel: XdgToplevel, tag: String) {
        self.update_toplevel_tag_field(&toplevel, ToplevelTagField::Tag, tag);
    }

    #[instrument(skip_all, level = "debug")]
    fn set_description(&mut self, toplevel: XdgToplevel, description: String) {
        self.update_toplevel_tag_field(&toplevel, ToplevelTagField::Description, description);
    }
}

#[cfg(test)]
#[path = "toplevel_tag_tests.rs"]
mod tests;

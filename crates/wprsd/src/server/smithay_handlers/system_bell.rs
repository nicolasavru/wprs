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

//! `xdg_system_bell_v1` request handler for `wprsd`.

use smithay::reexports::wayland_server::Resource;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
use smithay::wayland::xdg_system_bell::XdgSystemBellHandler;
use wprs_protocol::prelude::*;
use wprs_protocol::serialization::Request;
use wprs_protocol::serialization::SendType;
use wprs_protocol::serialization::wayland::ClientSurface;
use wprs_protocol::serialization::wayland::SystemBellRequest;

use crate::proto_conv::ClientSurfaceExt;
use crate::server::WprsServerState;

impl XdgSystemBellHandler for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn ring(&mut self, surface: Option<WlSurface>) {
        let Some(session) = self.active_session() else {
            debug!("Suppressing xdg_system_bell_v1.ring while detached.");
            return;
        };
        if session.session_locked {
            debug!("Suppressing xdg_system_bell_v1.ring while session-locked.");
            return;
        }
        let client_surface = match surface {
            None => None,
            Some(wl_surface) => {
                if !wl_surface.is_alive() {
                    debug!("Ignoring xdg_system_bell_v1.ring for dead wl_surface.");
                    return;
                }
                let Ok(cs) = ClientSurface::from_surface(&wl_surface) else {
                    debug!("Ignoring xdg_system_bell_v1.ring for surface without client.");
                    return;
                };
                // Only attach `Some(cs)` when the surface is tracked in
                // `object_map` and already committed to the active `wprsc`
                // session. Per `xdg-system-bell-v1.xml`, `surface` is an
                // optional toplevel association hint (`allow-null="true"`), so
                // uncommitted or unindexed surfaces degrade cleanly to `None`
                // without polluting `object_map` or dropping the bell.
                (self.object_map.contains_key(&cs.surface)
                    && session.is_surface_committed(cs.surface))
                .then_some(cs)
            },
        };
        self.serializer
            .writer()
            .send(SendType::Object(Request::SystemBell(SystemBellRequest {
                surface: client_surface,
            })));
    }
}

#[cfg(test)]
#[path = "system_bell_tests.rs"]
mod tests;

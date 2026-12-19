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

//! `xdg_system_bell_v1` request handler from `wprsd`.

use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::shell::WaylandSurface;
use wprs_protocol::prelude::*;
use wprs_protocol::serialization::wayland::SystemBellRequest;

use crate::client::WprsClientState;

impl WprsClientState {
    #[instrument(skip_all, level = "debug")]
    pub(super) fn handle_system_bell(&mut self, request: SystemBellRequest) -> Result<()> {
        if self.is_session_locked() {
            debug!("Suppressing xdg_system_bell_v1.ring while session-locked.");
            return Ok(());
        }
        let Some(system_bell) = self.globals.system_bell.as_ref() else {
            return Ok(());
        };
        let host_surface = request.surface.and_then(|cs| {
            let resolved = self
                .remote_display
                .clients
                .get(&cs.client)
                .and_then(|client| client.surfaces.get(&cs.surface))
                .map(WaylandSurface::wl_surface)
                .filter(|surface| surface.is_alive());
            if resolved.is_none() {
                debug!(
                    client = cs.client.0,
                    surface = cs.surface.0,
                    "Host surface unavailable for xdg_system_bell_v1.ring; falling back to unassociated bell.",
                );
            }
            resolved
        });
        system_bell.ring(host_surface);
        Ok(())
    }
}

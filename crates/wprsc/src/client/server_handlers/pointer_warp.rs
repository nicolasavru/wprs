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

//! `wp_pointer_warp_v1` request handler from `wprsd`.

use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::shell::WaylandSurface;
use wprs_protocol::prelude::*;
use wprs_protocol::serialization::wayland::PointerWarpRequest;

use crate::client::WprsClientState;

impl WprsClientState {
    #[instrument(skip_all, level = "debug")]
    pub(super) fn handle_pointer_warp(&mut self, request: PointerWarpRequest) -> Result<()> {
        if self.is_session_locked() {
            debug!("Suppressing wp_pointer_warp_v1.warp_pointer while session-locked.");
            return Ok(());
        }
        if !request.has_finite_floats() {
            warn!(
                x = request.position.x,
                y = request.position.y,
                "Ignoring PointerWarpRequest with non-finite coordinates.",
            );
            return Ok(());
        }
        let Some(manager) = self.globals.pointer_warp_manager.as_ref() else {
            return Ok(());
        };
        let Some(host_surface) = self
            .remote_display
            .clients
            .get(&request.surface.client)
            .and_then(|client| client.surfaces.get(&request.surface.surface))
            .map(WaylandSurface::wl_surface)
            .filter(|surface| surface.is_alive())
        else {
            debug!(
                client = request.surface.client.0,
                surface = request.surface.surface.0,
                "Ignoring wp_pointer_warp_v1.warp_pointer for unavailable host surface.",
            );
            return Ok(());
        };
        let Some(host_pointer) = self
            .input
            .host_pointer_for_warp(request.surface, request.serial)
        else {
            debug!("Ignoring wp_pointer_warp_v1.warp_pointer without live host wl_pointer.");
            return Ok(());
        };
        manager.warp_pointer(
            host_surface,
            host_pointer,
            request.position.x,
            request.position.y,
            request.serial,
        );
        Ok(())
    }
}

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

//! `wp_pointer_warp_v1` request handler for `wprsd`.

use smithay::input::pointer::PointerHandle;
use smithay::reexports::wayland_server::Resource;
use smithay::reexports::wayland_server::protocol::wl_pointer::WlPointer;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
use smithay::utils::Logical;
use smithay::utils::Point;
use smithay::utils::Serial;
use smithay::wayland::pointer_warp::PointerWarpHandler;
use wprs_protocol::prelude::*;
use wprs_protocol::serialization::ClientId;
use wprs_protocol::serialization::Request;
use wprs_protocol::serialization::SendType;
use wprs_protocol::serialization::geometry::Point as WirePoint;
use wprs_protocol::serialization::wayland::ClientSurface;
use wprs_protocol::serialization::wayland::PointerWarpRequest;

use crate::proto_conv::ClientIdExt;
use crate::proto_conv::ClientSurfaceExt;
use crate::proto_conv::FromSmithay;
use crate::serial_map::SerialKind;
use crate::server::WprsServerState;

impl PointerWarpHandler for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn warp_pointer(
        &mut self,
        surface: WlSurface,
        pointer: WlPointer,
        pos: Point<f64, Logical>,
        serial: Serial,
    ) {
        let Some(session) = self.active_session() else {
            debug!("Suppressing wp_pointer_warp_v1.warp_pointer while detached.");
            return;
        };
        if session.session_locked {
            debug!("Suppressing wp_pointer_warp_v1.warp_pointer while session-locked.");
            return;
        }
        let position = WirePoint::from_smithay(pos);
        if !position.x.is_finite() || !position.y.is_finite() {
            warn!(
                x = position.x,
                y = position.y,
                "Ignoring wp_pointer_warp_v1.warp_pointer with non-finite coordinates.",
            );
            return;
        }
        if !surface.is_alive() || !pointer.is_alive() {
            debug!("Ignoring wp_pointer_warp_v1.warp_pointer for dead surface or pointer.");
            return;
        }
        let (Some(surface_client), Some(pointer_client)) = (surface.client(), pointer.client())
        else {
            debug!("Ignoring wp_pointer_warp_v1.warp_pointer without client.");
            return;
        };
        if surface_client != pointer_client {
            warn!(
                "Ignoring wp_pointer_warp_v1.warp_pointer with mismatched surface and pointer clients."
            );
            return;
        }
        let Some(pointer_handle) = PointerHandle::<Self>::from_resource(&pointer)
            .filter(|handle| self.seat.get_pointer().as_ref() == Some(handle))
        else {
            warn!("Ignoring wp_pointer_warp_v1.warp_pointer for unknown wl_pointer.");
            return;
        };
        // Guard against cross-client spoofing on `wprsc`'s shared host Wayland
        // connection while allowing a focused client to warp onto any of its
        // own committed surfaces per `pointer-warp-v1.xml` (enter serial is
        // valid for any surface of the client, and the host compositor enforces
        // exact surface bounds and focus policy).
        let client_has_pointer_focus = pointer_handle.current_focus().is_some_and(|focused| {
            focused.is_alive() && focused.client().as_ref() == Some(&surface_client)
        });
        if !client_has_pointer_focus {
            debug!("Ignoring wp_pointer_warp_v1.warp_pointer for unfocused client.");
            return;
        }
        let Ok(client_surface) = ClientSurface::from_surface(&surface) else {
            debug!("Ignoring wp_pointer_warp_v1.warp_pointer for surface without client.");
            return;
        };
        if !self.object_map.contains_key(&client_surface.surface)
            || !session.is_surface_committed(client_surface.surface)
        {
            debug!(
                surface = client_surface.surface.0,
                "Ignoring wp_pointer_warp_v1.warp_pointer for uncommitted or unindexed surface.",
            );
            return;
        }
        // Non-destructive lookup so repeated warps and subsequent move/resize/
        // constraint operations using the same enter serial keep working.
        let client_id = ClientId::from_client(&surface_client);
        let Some(host_serial) = session
            .serial_map
            .get_for_client(serial, client_id)
            .filter(|entry| entry.kind == SerialKind::PointerEnter)
            .map(|entry| entry.host_serial)
        else {
            debug!(
                serial = u32::from(serial),
                "Ignoring wp_pointer_warp_v1.warp_pointer with unknown serial.",
            );
            return;
        };

        self.serializer
            .writer()
            .send(SendType::Object(Request::PointerWarp(PointerWarpRequest {
                surface: client_surface,
                position,
                serial: host_serial,
            })));
    }
}

#[cfg(test)]
#[path = "pointer_warp_tests.rs"]
mod tests;

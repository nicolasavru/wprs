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

//! `xdg_activation_v1` request handlers from `wprsd`.

use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::shell::WaylandSurface;
use wprs_protocol::prelude::*;
use wprs_protocol::serialization::Event;
use wprs_protocol::serialization::SendType;
use wprs_protocol::serialization::wayland::ActivationRequest;
use wprs_protocol::serialization::wayland::MAX_ACTIVATION_TOKEN_LEN;
use wprs_protocol::serialization::wayland::MAX_PENDING_ACTIVATION_TOKENS;
use wprs_protocol::serialization::wayland::sanitize_activation_app_id;
use wprs_protocol::serialization::wayland::sanitize_activation_token;

use crate::client::WprsClientState;

impl WprsClientState {
    #[instrument(skip_all, level = "debug")]
    pub(super) fn handle_activation(&mut self, request: ActivationRequest) -> Result<()> {
        match request {
            ActivationRequest::CreateToken {
                request_id,
                serial,
                surface,
                app_id,
            } => {
                if self.is_session_locked() {
                    self.serializer
                        .writer()
                        .send(SendType::Object(Event::ActivationTokenDone {
                            request_id,
                            token: None,
                        }));
                    return Ok(());
                }
                let host_seat = serial.and_then(|s| self.primary_seat().map(|seat| (s, seat)));
                let host_surface = surface.and_then(|cs| {
                    self.remote_display
                        .clients
                        .get(&cs.client)
                        .and_then(|client| client.surfaces.get(&cs.surface))
                        .map(|s| s.wl_surface().clone())
                        .filter(Proxy::is_alive)
                });
                let app_id = app_id.and_then(sanitize_activation_app_id);

                let created = self.globals.xdg_activation.as_mut().is_some_and(|act| {
                    act.create_token(
                        &self.qh,
                        request_id,
                        host_seat.as_ref().map(|(s, seat)| (*s, seat)),
                        host_surface.as_ref(),
                        app_id,
                    )
                });
                if !created {
                    self.serializer
                        .writer()
                        .send(SendType::Object(Event::ActivationTokenDone {
                            request_id,
                            token: None,
                        }));
                }
            },
            ActivationRequest::Activate { token, surface } => {
                if self.is_session_locked() {
                    return Ok(());
                }
                let Some(token) = sanitize_activation_token(token) else {
                    warn!(
                        limit = MAX_ACTIVATION_TOKEN_LEN,
                        "Ignoring empty, oversized, or invalid ActivationRequest::Activate token.",
                    );
                    return Ok(());
                };
                let Some(activation) = self.globals.xdg_activation.as_ref() else {
                    return Ok(());
                };
                let Some(host_surface) = self
                    .remote_display
                    .clients
                    .get(&surface.client)
                    .and_then(|client| client.surfaces.get(&surface.surface))
                    .map(WaylandSurface::wl_surface)
                    .filter(|s| s.is_alive())
                else {
                    if self.pending_activations.contains_key(&surface)
                        || self.pending_activations.len() < MAX_PENDING_ACTIVATION_TOKENS
                    {
                        self.pending_activations.insert(surface, token);
                    } else {
                        debug!(
                            client = surface.client.0,
                            surface = surface.surface.0,
                            limit = MAX_PENDING_ACTIVATION_TOKENS,
                            "Pending pre-commit activation limit reached; dropping Activate.",
                        );
                    }
                    return Ok(());
                };
                activation.activate(token, host_surface);
            },
        }
        Ok(())
    }
}

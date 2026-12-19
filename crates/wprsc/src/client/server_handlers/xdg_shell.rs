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

//! XDG toplevel and popup request handlers.

use smithay_client_toolkit::shell::xdg::window::Window;
use wprs_protocol::prelude::*;
use wprs_protocol::serialization::ClientId;
use wprs_protocol::serialization::wayland::ClientSurface;
use wprs_protocol::serialization::xdg_shell;
use wprs_protocol::serialization::xdg_shell::PopupRequest;
use wprs_protocol::serialization::xdg_shell::PopupRequestPayload;
use wprs_protocol::serialization::xdg_shell::ToplevelRequest;
use wprs_protocol::serialization::xdg_shell::ToplevelRequestPayload;

use crate::client::RemoteXdgPopup;
use crate::client::Role;
use crate::client::WprsClientState;
use crate::client::sync_and_commit_toplevel_border_if_changed;

impl WprsClientState {
    pub(super) fn resolve_toplevel_parent(
        &self,
        child: ClientSurface,
        parent: Option<ClientSurface>,
    ) -> (Option<ClientSurface>, Option<Window>) {
        let Some(parent) = parent else {
            return (None, None);
        };
        if parent == child || self.remote_display.would_create_parent_cycle(child, parent) {
            return (None, None);
        }
        let parent_window = self.remote_display.toplevel_window(parent);
        (Some(parent), parent_window)
    }

    pub(super) fn materialize_pending_children_for_parent(&mut self, parent: ClientSurface) {
        let Some(parent_window) = self.remote_display.toplevel_window(parent) else {
            return;
        };
        let waiting_children: Vec<ClientSurface> = self
            .remote_display
            .clients
            .iter()
            .flat_map(|(&client_id, client)| {
                client
                    .surfaces
                    .iter()
                    .filter_map(move |(&surface_id, surface)| {
                        let toplevel = surface.xdg_toplevel().ok()?;
                        (toplevel.desired_parent == Some(parent)
                            && toplevel.applied_parent != Some(parent))
                        .then_some(ClientSurface {
                            client: client_id,
                            surface: surface_id,
                        })
                    })
            })
            .collect();

        for child in waiting_children {
            if child == parent || self.remote_display.would_create_parent_cycle(child, parent) {
                continue;
            }
            if let Some(client) = self.remote_display.clients.get_mut(&child.client)
                && let Some(surface) = client.surfaces.get_mut(&child.surface)
                && let Some(Role::XdgToplevel(toplevel)) = &mut surface.role
            {
                toplevel.apply_parent_update(Some(parent), Some(&parent_window));
            }
        }
    }

    pub(super) fn clear_toplevel_children_of_surface(&mut self, destroyed: ClientSurface) {
        for client in self.remote_display.clients.values_mut() {
            for surface in client.surfaces.values_mut() {
                if let Some(Role::XdgToplevel(toplevel)) = &mut surface.role
                    && (toplevel.desired_parent == Some(destroyed)
                        || toplevel.applied_parent == Some(destroyed))
                {
                    toplevel.apply_parent_update(None, None);
                }
            }
        }
    }

    pub(super) fn clear_toplevel_children_of_client(&mut self, disconnected: ClientId) {
        for (&client_id, client) in &mut self.remote_display.clients {
            if client_id == disconnected {
                continue;
            }
            for surface in client.surfaces.values_mut() {
                if let Some(Role::XdgToplevel(toplevel)) = &mut surface.role
                    && (toplevel
                        .desired_parent
                        .is_some_and(|parent| parent.client == disconnected)
                        || toplevel
                            .applied_parent
                            .is_some_and(|parent| parent.client == disconnected))
                {
                    toplevel.apply_parent_update(None, None);
                }
            }
        }
    }

    #[instrument(skip(self), level = "debug")]
    pub(super) fn handle_toplevel(&mut self, request: ToplevelRequest) -> Result<()> {
        if matches!(request.payload, ToplevelRequestPayload::Destroyed) {
            // TODO(https://github.com/wayland-transpositor/wprs/pull/114):
            // remove this workaround once sctk allows destroying `Window`
            // without destroying its underlying `WlSurface`. Do not drop
            // `surface.role` before `handle_surface_destroy`: child
            // `wl_subsurface`s must be destroyed before the parent `wl_surface`.
            self.handle_surface_destroy(request.surface);
            return Ok(());
        }

        if let ToplevelRequestPayload::SetParent(parent) = request.payload {
            let child = request.surface;
            let (desired_parent, parent_window) = self.resolve_toplevel_parent(child, parent);
            let Some(client) = self.remote_display.clients.get_mut(&child.client) else {
                return Ok(());
            };
            let Ok(surface) = client.surface(&child.surface) else {
                warn!("Received SetParent request for unknown surface.");
                return Ok(());
            };
            if let Some(Role::XdgToplevel(toplevel)) = &mut surface.role {
                toplevel.apply_parent_update(desired_parent, parent_window.as_ref());
            }
            return Ok(());
        }

        if let ToplevelRequestPayload::SetSessionBinding(binding) = request.payload {
            self.apply_toplevel_session_binding(
                request.surface.client,
                request.surface.surface,
                binding,
            );
            return Ok(());
        }

        let primary_seat = matches!(
            request.payload,
            ToplevelRequestPayload::Move(_)
                | ToplevelRequestPayload::Resize(_)
                | ToplevelRequestPayload::ShowWindowMenu { .. }
        )
        .then(|| self.primary_seat())
        .flatten();

        let Some(client) = self.remote_display.clients.get_mut(&request.surface.client) else {
            return Ok(());
        };
        let Ok(surface) = client.surface(&request.surface.surface) else {
            warn!("received request for unknown surface");
            return Ok(());
        };

        let mut commit_decoration_destroy = false;
        let mut fullscreen_changed = false;
        if let Some(Role::XdgToplevel(toplevel)) = &mut surface.role {
            match request.payload {
                ToplevelRequestPayload::Destroyed
                | ToplevelRequestPayload::SetParent(_)
                | ToplevelRequestPayload::SetSessionBinding(_) => {
                    unreachable!()
                },
                ToplevelRequestPayload::SetMaximized => {
                    toplevel.maximized = Some(true);
                    toplevel.local_window.set_maximized();
                },
                ToplevelRequestPayload::UnsetMaximized => {
                    toplevel.maximized = Some(false);
                    toplevel.local_window.unset_maximized();
                },
                ToplevelRequestPayload::SetFullscreen(output_id) => {
                    toplevel.fullscreen = Some(xdg_shell::FullscreenState::Set(output_id));
                    toplevel.pinned_fullscreen_output_id = None;
                    toplevel.on_fullscreen_request(true);
                    let output = output_id
                        .and_then(|id| crate::client::find_output(&self.globals.output_state, id));
                    toplevel.local_window.set_fullscreen(output.as_ref());
                    fullscreen_changed = true;
                },
                ToplevelRequestPayload::UnsetFullscreen => {
                    toplevel.fullscreen = Some(xdg_shell::FullscreenState::Unset);
                    toplevel.pinned_fullscreen_output_id = None;
                    toplevel.on_fullscreen_request(false);
                    toplevel.local_window.unset_fullscreen();
                    fullscreen_changed = true;
                },
                ToplevelRequestPayload::SetMinimized => {
                    toplevel.local_window.set_minimized();
                },
                ToplevelRequestPayload::Move(xdg_shell::Move { serial }) => {
                    let seat = primary_seat.location(loc!())?;
                    toplevel.local_window.xdg_toplevel()._move(&seat, serial);
                },
                ToplevelRequestPayload::Resize(xdg_shell::Resize { serial, edge }) => {
                    let seat = primary_seat.location(loc!())?;
                    toplevel.local_window.xdg_toplevel().resize(
                        &seat,
                        serial,
                        // The error type is (). :(
                        edge.try_into()
                            .map_err(|_| anyhow!("invalid edge"))
                            .location(loc!())?,
                    );
                },
                ToplevelRequestPayload::ShowWindowMenu { serial, location } => {
                    let seat = primary_seat.location(loc!())?;
                    toplevel
                        .local_window
                        .show_window_menu(&seat, serial, (location.x, location.y));
                },
                ToplevelRequestPayload::SetTag(tag) => {
                    toplevel.set_tag(tag, self.globals.toplevel_tag_manager());
                },
                ToplevelRequestPayload::SetDescription(description) => {
                    toplevel.set_description(description, self.globals.toplevel_tag_manager());
                },
                ToplevelRequestPayload::SetDialogHint(hint) => {
                    toplevel.set_dialog_hint(hint, self.globals.xdg_dialog_manager(), &self.qh);
                },
                ToplevelRequestPayload::SetDecorationIntent(intent) => {
                    let decoration_manager = self.globals.xdg_decoration_manager();
                    commit_decoration_destroy = toplevel.set_decoration_intent(
                        intent,
                        decoration_manager.as_ref(),
                        request.surface,
                        &self.qh,
                    );
                },
            }
        }
        let mut committed = false;
        if commit_decoration_destroy && surface.can_commit_surface_extension_update() {
            surface.commit();
            committed = true;
        }
        if fullscreen_changed {
            let border_ctx = self.globals.border_sync_context(
                self.resolved_border_color,
                self.border_width.get(),
                &self.qh,
            );
            if sync_and_commit_toplevel_border_if_changed(
                client,
                request.surface.surface,
                &border_ctx,
            ) {
                committed = true;
            }
        }
        if committed {
            self.flush_committed_pointer_constraints_for_surface(request.surface);
        }
        Ok(())
    }

    #[instrument(skip(self), level = "debug")]
    pub(super) fn handle_popup(&mut self, request: PopupRequest) -> Result<()> {
        match request.payload {
            PopupRequestPayload::Destroyed => {
                // TODO(https://github.com/wayland-transpositor/wprs/pull/114):
                // remove this workaround once sctk allows destroying `Popup`
                // without destroying its underlying `WlSurface`. Do not drop
                // `surface.role` before `handle_surface_destroy`: child
                // `wl_subsurface`s must be destroyed before the parent `wl_surface`.
                self.handle_surface_destroy(request.surface);
            },
            PopupRequestPayload::Grab { serial } => {
                let Some(seat) = self.primary_seat() else {
                    return Ok(());
                };
                let Some(client) = self.remote_display.clients.get_mut(&request.surface.client)
                else {
                    return Ok(());
                };
                let Ok(surface) = client.surface(&request.surface.surface) else {
                    warn!("Received popup grab request for unknown surface.");
                    return Ok(());
                };
                if !surface.has_committed_buffer
                    && let Some(Role::XdgPopup(popup)) = &surface.role
                {
                    popup.local_popup.xdg_popup().grab(&seat, serial);
                }
            },
            PopupRequestPayload::Reposition { positioner, token } => {
                let Some(client) = self.remote_display.clients.get_mut(&request.surface.client)
                else {
                    return Ok(());
                };
                let Ok(surface) = client.surface(&request.surface.surface) else {
                    warn!("Received popup reposition request for unknown surface.");
                    return Ok(());
                };
                if let Some(Role::XdgPopup(popup)) = &surface.role {
                    let sctk_positioner =
                        RemoteXdgPopup::new_positioner(&self.globals.xdg_shell_state, &positioner)
                            .location(loc!())?;
                    popup.local_popup.reposition(&sctk_positioner, token);
                }
            },
        }
        Ok(())
    }
}

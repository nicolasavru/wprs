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

//! XDG shell, XDG decoration, and KDE decoration handlers.

use smithay::input::Seat;
use smithay::output::Output;
use smithay::reexports::wayland_protocols::xdg::decoration::zv1::server::zxdg_toplevel_decoration_v1::Mode as XdgDecorationMode;
use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_toplevel;
use smithay::reexports::wayland_protocols_misc::server_decoration::server::org_kde_kwin_server_decoration::Mode as KdeDecorationMode;
use smithay::reexports::wayland_protocols_misc::server_decoration::server::org_kde_kwin_server_decoration::OrgKdeKwinServerDecoration;
use smithay::reexports::wayland_server::Client;
use smithay::reexports::wayland_server::Resource;
use smithay::reexports::wayland_server::WEnum;
use smithay::reexports::wayland_server::protocol::wl_output;
use smithay::reexports::wayland_server::protocol::wl_seat;
use smithay::reexports::wayland_server::protocol::wl_surface;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
use smithay::utils::Logical;
use smithay::utils::Point;
use smithay::utils::Serial;
use smithay::wayland::compositor;
use smithay::wayland::compositor::SurfaceData;
use smithay::wayland::shell::kde::decoration::KdeDecorationHandler;
use smithay::wayland::shell::kde::decoration::KdeDecorationState;
use smithay::wayland::shell::xdg::Configure;
use smithay::wayland::shell::xdg::PopupSurface;
use smithay::wayland::shell::xdg::PositionerState;
use smithay::wayland::shell::xdg::SurfaceCachedState;
use smithay::wayland::shell::xdg::ToplevelSurface;
use smithay::wayland::shell::xdg::XdgShellHandler;
use smithay::wayland::shell::xdg::XdgShellState;
use smithay::wayland::shell::xdg::XdgToplevelSurfaceData;
use smithay::wayland::shell::xdg::decoration::XdgDecorationHandler;

use crate::proto_conv::ClientIdExt;
use crate::proto_conv::ClientSurfaceExt;
use crate::proto_conv::FromSmithay;
use crate::proto_conv::TryFromSmithay;
use crate::proto_conv::WlSurfaceIdExt;
use crate::proto_conv::XdgPopupStateExt;
use crate::serial_map::SerialKind;
use crate::server::LockedSurfaceState;
use crate::server::PendingDamage;
use crate::server::RemovedSessionSurface;
use crate::server::WprsServerState;
use wprs_protocol::prelude::*;
use wprs_protocol::serialization;
use wprs_protocol::serialization::HostProtocolCaps;
use wprs_protocol::serialization::Request;
use wprs_protocol::serialization::SendType;
use wprs_protocol::serialization::geometry::Point as SerPoint;
use wprs_protocol::serialization::geometry::Rectangle;
use wprs_protocol::serialization::geometry::Size;
use wprs_protocol::serialization::wayland::ClientSurface;
use wprs_protocol::serialization::wayland::Role;
use wprs_protocol::serialization::wayland::SurfaceState;
use wprs_protocol::serialization::wayland::WlSurfaceId;
use wprs_protocol::serialization::xdg_shell::DecorationIntent;
use wprs_protocol::serialization::xdg_shell::DecorationMode;
use wprs_protocol::serialization::xdg_shell::FullscreenState;
use wprs_protocol::serialization::xdg_shell::Move;
use wprs_protocol::serialization::xdg_shell::PopupRequest;
use wprs_protocol::serialization::xdg_shell::PopupRequestPayload;
use wprs_protocol::serialization::xdg_shell::Resize;
use wprs_protocol::serialization::xdg_shell::ToplevelRequest;
use wprs_protocol::serialization::xdg_shell::ToplevelRequestPayload;
use wprs_protocol::serialization::xdg_shell::XdgPopupState;
use wprs_protocol::serialization::xdg_shell::XdgPositioner;
use wprs_protocol::serialization::xdg_shell::XdgSurfaceState;
use wprs_protocol::serialization::xdg_shell::XdgToplevelState;

#[instrument(skip_all, level = "debug")]
pub fn set_xdg_surface_attributes(surface_data: &SurfaceData, surface_state: &mut SurfaceState) {
    if surface_data.cached_state.has::<SurfaceCachedState>() {
        let mut guard = surface_data.cached_state.get::<SurfaceCachedState>();
        let surface_cached_state = guard.current();

        let xdg_surface_state = XdgSurfaceState {
            window_geometry: surface_cached_state.geometry.map(Rectangle::from_smithay),
            max_size: Size::from_smithay(surface_cached_state.max_size),
            min_size: Size::from_smithay(surface_cached_state.min_size),
        };
        surface_state.xdg_surface_state = Some(xdg_surface_state);
    }
}

#[instrument(skip_all, level = "debug")]
pub fn set_xdg_toplevel_attributes(
    surface_data: &SurfaceData,
    toplevel_state: &mut XdgToplevelState,
) -> Result<()> {
    let toplevel_attributes = surface_data
        .data_map
        .get::<XdgToplevelSurfaceData>()
        .location(loc!())?
        .lock()
        .unwrap();
    // Be careful about not moving objects out of
    // toplevel_attributes here.
    toplevel_state.parent = toplevel_attributes
        .parent
        .as_ref()
        .filter(|parent| parent.is_alive())
        .and_then(|parent| ClientSurface::from_surface(parent).ok());
    toplevel_state.title.clone_from(&toplevel_attributes.title);
    toplevel_state
        .app_id
        .clone_from(&toplevel_attributes.app_id);

    // toplevel_state.maximized = toplevel_attributes
    //     .current
    //     .states
    //     .contains(xdg_toplevel::State::Maximized);

    // match toplevel_attributes.current.decoration_mode {
    //     Some(
    // }

    // dbg!("TOPLEVEL ATTRIBUTES", &toplevel_attributes);
    Ok(())
}

impl WprsServerState {
    pub(crate) fn sync_toplevel_parent(&mut self, toplevel: &ToplevelSurface) {
        let surface = toplevel.wl_surface();
        if !surface.is_alive() {
            return;
        }
        let Some(client) = surface.client() else {
            return;
        };
        let desired_parent = toplevel
            .parent()
            .filter(Resource::is_alive)
            .and_then(|parent| ClientSurface::from_surface(&parent).ok());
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
            if toplevel_state.parent == desired_parent {
                return false;
            }
            toplevel_state.parent = desired_parent;
            if !is_committed {
                tracked.dirty = true;
            }
            true
        });

        if changed && is_committed {
            self.serializer
                .writer()
                .send(SendType::Object(Request::Toplevel(ToplevelRequest {
                    surface: ClientSurface {
                        client: serialization::ClientId::from_client(&client),
                        surface: surface_id,
                    },
                    payload: ToplevelRequestPayload::SetParent(desired_parent),
                })));
        }
    }

    fn send_toplevel_request(&self, toplevel: &ToplevelSurface, payload: ToplevelRequestPayload) {
        let surface = toplevel.wl_surface();
        let Some(client) = surface.client() else {
            return;
        };
        let surface_id = WlSurfaceId::from_surface(surface);
        if !self
            .active_session()
            .is_some_and(|session| session.is_surface_committed(surface_id))
        {
            return;
        }
        self.serializer
            .writer()
            .send(SendType::Object(Request::Toplevel(ToplevelRequest {
                surface: ClientSurface {
                    client: serialization::ClientId::from_client(&client),
                    surface: surface_id,
                },
                payload,
            })));
    }

    pub fn update_state_and_send_toplevel_request<F>(
        &mut self,
        surface: &ToplevelSurface,
        mut toplevel_state_mutator: F,
        payload_to_send: ToplevelRequestPayload,
    ) where
        F: FnMut(&mut XdgToplevelState),
    {
        // Changing maximized/fullscreen is not idempotent, and can be ignored by the compositor,
        // so we must send every request we receive once the surface has been committed to `wprsc`.
        // Before the initial commit (or while disconnected), record the state so the initial
        // `Commit` (or reconnect sync) applies it without sending a `ToplevelRequest` for an
        // unknown surface on `wprsc`.
        let surface_id = WlSurfaceId::from_surface(surface.wl_surface());
        let is_committed = self
            .active_session()
            .is_some_and(|session| session.is_surface_committed(surface_id));
        compositor::with_states(surface.wl_surface(), |surface_data| {
            let locked_state = surface_data
                .data_map
                .get::<LockedSurfaceState>()
                .expect("LockedSurfaceState inserted in new_toplevel");
            let tracked = &mut locked_state.0.lock().unwrap();

            if let Some(Role::XdgToplevel(toplevel_state)) = &mut tracked.state.role {
                let prev_fullscreen = toplevel_state.fullscreen;
                toplevel_state_mutator(toplevel_state);
                if toplevel_state.fullscreen != prev_fullscreen {
                    tracked.preserved_fullscreen_output_id = None;
                }
                if !is_committed {
                    tracked.dirty = true;
                }
            }
        });

        if is_committed {
            self.send_toplevel_request(surface, payload_to_send);
        }

        if !self.is_connected() && surface.is_initial_configure_sent() {
            self.send_detached_toplevel_configure(surface);
        }
    }

    pub(crate) fn output_id_for_wl_output(&self, wl_output: &wl_output::WlOutput) -> Option<u32> {
        let output = Output::from_resource(wl_output)?;
        self.outputs
            .iter()
            .find_map(|(&id, (candidate, _))| (*candidate == output).then_some(id))
    }

    pub(crate) fn client_wl_output_for_id(
        &self,
        surface: &WlSurface,
        output_id: u32,
    ) -> Option<wl_output::WlOutput> {
        let client = surface.client()?;
        self.outputs
            .get(&output_id)
            .and_then(|(output, _)| output.client_outputs(&client).next())
    }

    pub(crate) fn send_detached_toplevel_configure(&self, toplevel: &ToplevelSurface) {
        let (decoration_intent, maximized, fullscreen) =
            compositor::with_states(toplevel.wl_surface(), |surface_data| {
                surface_data
                    .data_map
                    .get::<LockedSurfaceState>()
                    .and_then(|locked| match &locked.0.lock().unwrap().state.role {
                        Some(Role::XdgToplevel(tl)) => {
                            Some((tl.decoration_intent, tl.maximized, tl.fullscreen))
                        },
                        _ => None,
                    })
                    .unwrap_or((DecorationIntent::NoDecorationObject, None, None))
            });
        let fullscreen_output = match fullscreen {
            Some(FullscreenState::Set(output_id)) => {
                output_id.and_then(|id| self.client_wl_output_for_id(toplevel.wl_surface(), id))
            },
            _ => None,
        };
        toplevel.with_pending_state(|state| {
            state.states.set(xdg_toplevel::State::Activated);
            match maximized {
                Some(true) => {
                    state.states.set(xdg_toplevel::State::Maximized);
                },
                Some(false) => {
                    state.states.unset(xdg_toplevel::State::Maximized);
                },
                None => {},
            }
            match fullscreen {
                Some(FullscreenState::Set(_)) => {
                    state.states.set(xdg_toplevel::State::Fullscreen);
                },
                Some(FullscreenState::Unset) => {
                    state.states.unset(xdg_toplevel::State::Fullscreen);
                },
                None => {},
            }
            state.fullscreen_output = fullscreen_output;
            state.decoration_mode = Some(match decoration_intent {
                DecorationIntent::Server => XdgDecorationMode::ServerSide,
                DecorationIntent::NoDecorationObject
                | DecorationIntent::ServerDefault
                | DecorationIntent::Client => XdgDecorationMode::ClientSide,
            });
        });
        toplevel.send_configure();
    }

    fn set_decoration_intent(&mut self, surface: &WlSurface, intent: DecorationIntent) -> bool {
        let surface_id = WlSurfaceId::from_surface(surface);
        let is_committed = self
            .active_session()
            .is_some_and(|session| session.is_surface_committed(surface_id));
        let host_supports_xdg_decoration = self
            .host_protocol_caps
            .contains(HostProtocolCaps::XDG_DECORATION);
        let (changed, client_surface) = compositor::with_states(surface, |surface_data| {
            let Some(locked_state) = surface_data.data_map.get::<LockedSurfaceState>() else {
                return (false, None);
            };
            let tracked = &mut locked_state.0.lock().unwrap();

            // Even though the KDE server decoration protocol can send
            // decorations for any surface, only forward them for XdgToplevel
            // since that's what wprs currently expects.
            let Some(Role::XdgToplevel(toplevel_state)) = &mut tracked.state.role else {
                return (false, None);
            };
            let changed = toplevel_state.decoration_intent != intent;
            toplevel_state.decoration_intent = intent;

            if !is_committed {
                tracked.dirty = true;
                return (false, None);
            }
            (changed, Some(tracked.state.client_surface()))
        });
        if changed
            && host_supports_xdg_decoration
            && let Some(client_surface) = client_surface
        {
            // Decoration requests are not double-buffered: send a dedicated
            // `ToplevelRequest` so `wprsc` updates the host without emitting a
            // synthetic `wl_surface.commit()`.
            self.serializer
                .writer()
                .send(SendType::Object(Request::Toplevel(ToplevelRequest {
                    surface: client_surface,
                    payload: ToplevelRequestPayload::SetDecorationIntent(intent),
                })));
            return true;
        }
        false
    }

    fn send_post_commit_decoration_configure(&self, toplevel: &ToplevelSurface) {
        if !self.is_connected() {
            self.send_detached_toplevel_configure(toplevel);
        } else {
            if !self
                .host_protocol_caps
                .contains(HostProtocolCaps::XDG_DECORATION)
            {
                toplevel.with_pending_state(|state| {
                    state.decoration_mode = Some(XdgDecorationMode::ClientSide);
                });
            }
            toplevel.send_configure();
        }
    }

    fn reset_xdg_role(
        &mut self,
        surface: &WlSurface,
        expected_msg: &str,
    ) -> Option<RemovedSessionSurface> {
        let surface_id = WlSurfaceId::from_surface(surface);
        let removed = self
            .session
            .as_mut()
            .map(|session| session.remove_surface(surface_id));
        self.discard_in_flight_shadow_for(surface_id);
        compositor::with_states(surface, |surface_data| {
            let mut tracked = surface_data
                .data_map
                .get::<LockedSurfaceState>()
                .expect(expected_msg)
                .0
                .lock()
                .unwrap();
            tracked.state.role = None;
            tracked.has_committed = false;
            tracked.grabbed_popup = false;
            tracked.dirty = true;
            tracked.pending_buffer_delta = None;
            tracked.pending_damage = PendingDamage::None;
            tracked.pending_toplevel_icon = None;
            tracked.deferred_reactive_popup_configure = None;
            tracked.toplevel_icon = None;
        });
        removed
    }
    fn translate_positioner_parent_configure(
        &self,
        client: Option<&Client>,
        positioner: &mut XdgPositioner,
    ) {
        let Some(server_serial) = positioner.parent_configure else {
            return;
        };
        positioner.parent_configure = client
            .zip(self.active_session())
            .and_then(|(client, session)| {
                session.serial_map.get_for_client(
                    Serial::from(server_serial),
                    serialization::ClientId::from_client(client),
                )
            })
            .filter(|entry| entry.kind == SerialKind::Configure)
            .map(|entry| entry.host_serial);
    }
}

impl XdgShellHandler for WprsServerState {
    fn xdg_shell_state(&mut self) -> &mut XdgShellState {
        &mut self.xdg_shell_state
    }

    #[instrument(skip(self), level = "debug")]
    fn new_toplevel(&mut self, toplevel: ToplevelSurface) {
        log_and_return!(self.insert_surface(toplevel.wl_surface()));
        let surface_id = WlSurfaceId::from_surface(toplevel.wl_surface());
        if let Some(session) = self.session.as_mut() {
            session.clear_surface_committed(surface_id);
            session.clear_toplevel_icon_dirty(surface_id);
        }
        self.toplevel_surfaces
            .entry(toplevel.wl_surface().id())
            .or_insert_with(|| toplevel.clone());
        compositor::with_states(toplevel.wl_surface(), |surface_data| {
            let tracked = &mut surface_data
                .data_map
                .get::<LockedSurfaceState>()
                .unwrap()
                .0
                .lock()
                .unwrap();
            tracked.state.role = Some(Role::XdgToplevel(Default::default()));
            tracked.has_committed = false;
            tracked.dirty = true;
            tracked.pending_toplevel_icon = None;
            tracked.toplevel_icon = None;
        });
        // Defer the initial configure until the client performs its initial
        // commit (per `xdg-shell` and `xdg-decoration-unstable-v1`): when
        // `wprsc` is connected, `handle_toplevel_configure` forwards the host
        // compositor's configure; when detached, `commit` emits the fallback
        // configure after `zxdg_toplevel_decoration_v1` has been created.
    }

    #[instrument(skip(self), level = "debug")]
    fn toplevel_destroyed(&mut self, toplevel: ToplevelSurface) {
        let surface_id = WlSurfaceId::from_surface(toplevel.wl_surface());
        let client_still_alive = toplevel.wl_surface().client().is_some();
        self.on_xdg_foreign_surface_destroyed(surface_id);
        self.on_xdg_dialog_toplevel_destroyed(toplevel.xdg_toplevel());
        self.on_xdg_toplevel_drag_toplevel_destroyed(toplevel.xdg_toplevel());
        self.on_session_toplevel_destroyed(surface_id, client_still_alive);
        let surface_obj_id = toplevel.wl_surface().id();
        if self
            .toplevel_surfaces
            .get(&surface_obj_id)
            .is_some_and(|existing| existing.xdg_toplevel() == toplevel.xdg_toplevel())
        {
            self.toplevel_surfaces.remove(&surface_obj_id);
            if let Some(remaining) = self
                .xdg_shell_state
                .toplevel_surfaces()
                .iter()
                .find(|t| t.wl_surface().id() == surface_obj_id)
                .cloned()
            {
                self.toplevel_surfaces.insert(surface_obj_id, remaining);
            }
        }
        // If client() returns None, the surface was already destroyed and an
        // appropriate message would have been sent to the client, so we don't
        // need to worry about destroying the toplevel.
        if let Some(client) = toplevel.wl_surface().client()
            && let Some(removed) = self.reset_xdg_role(
                toplevel.wl_surface(),
                "LockedSurfaceState inserted in new_toplevel",
            )
        {
            if removed.was_committed && self.is_connected() {
                self.serializer
                    .writer()
                    .send(SendType::Object(Request::Toplevel(ToplevelRequest {
                        surface: ClientSurface {
                            client: serialization::ClientId::from_client(&client),
                            surface: surface_id,
                        },
                        payload: ToplevelRequestPayload::Destroyed,
                    })));
            }
            if let Some(held) = removed.held_frame_callbacks {
                self.schedule_or_fire_frame_callbacks(
                    held.surface,
                    surface_id,
                    held.callbacks,
                    held.ready_at,
                );
            }
            if removed.was_deferred {
                self.flush_ready_deferred_sync_ancestors();
            }
            self.maybe_emit_initial_sync_complete();
        }
    }

    #[instrument(skip(self))]
    fn new_popup(&mut self, popup: PopupSurface, positioner: PositionerState) {
        log_and_return!(self.insert_surface(popup.wl_surface()));
        let surface_id = WlSurfaceId::from_surface(popup.wl_surface());
        if let Some(session) = self.session.as_mut() {
            session.clear_surface_committed(surface_id);
        }
        self.popup_surfaces
            .entry(popup.wl_surface().id())
            .or_insert_with(|| popup.clone());

        // Uses with_states internally and with_states is not reentrant.
        let mut popup_state = log_and_return!(XdgPopupState::from_popup(&popup, &positioner));
        let client = popup.wl_surface().client();
        self.translate_positioner_parent_configure(client.as_ref(), &mut popup_state.positioner);
        compositor::with_states(popup.wl_surface(), |surface_data| {
            let tracked = &mut surface_data
                .data_map
                .get::<LockedSurfaceState>()
                .unwrap()
                .0
                .lock()
                .unwrap();
            tracked.state.role = Some(Role::XdgPopup(popup_state));
            tracked.has_committed = false;
            tracked.grabbed_popup = false;
            tracked.dirty = true;
        });
    }

    #[instrument(skip(self), level = "debug")]
    fn popup_destroyed(&mut self, popup: PopupSurface) {
        // Transfer keyboard and selection focus from a destroyed grabbed popup
        // to its live same-client ancestor immediately before Smithay clears
        // `XdgPopupSurfaceData.parent` so same-flush `set_selection` requests
        // (e.g. context-menu Copy) are not dropped during the 1-RTT host round-trip.
        self.transfer_keyboard_focus_to_parent_if_focused(popup.wl_surface());
        let surface_obj_id = popup.wl_surface().id();
        if self
            .popup_surfaces
            .get(&surface_obj_id)
            .is_some_and(|existing| existing.xdg_popup() == popup.xdg_popup())
        {
            self.popup_surfaces.remove(&surface_obj_id);
            if let Some(remaining) = self
                .xdg_shell_state
                .popup_surfaces()
                .iter()
                .find(|p| p.wl_surface().id() == surface_obj_id)
                .cloned()
            {
                self.popup_surfaces.insert(surface_obj_id, remaining);
            }
        }
        // If client() returns None, the surface was already destroyed and an
        // appropriate message would have been sent to the client, so we don't
        // need to worry about destroying the popup.
        if let Some(client) = popup.wl_surface().client() {
            let surface_id = WlSurfaceId::from_surface(popup.wl_surface());
            if let Some(removed) = self.reset_xdg_role(
                popup.wl_surface(),
                "LockedSurfaceState inserted in new_popup",
            ) {
                if removed.was_committed && self.is_connected() {
                    self.serializer
                        .writer()
                        .send(SendType::Object(Request::Popup(PopupRequest {
                            surface: ClientSurface {
                                client: serialization::ClientId::from_client(&client),
                                surface: surface_id,
                            },
                            payload: PopupRequestPayload::Destroyed,
                        })));
                }
                if let Some(held) = removed.held_frame_callbacks {
                    self.schedule_or_fire_frame_callbacks(
                        held.surface,
                        surface_id,
                        held.callbacks,
                        held.ready_at,
                    );
                }
                if removed.was_deferred {
                    self.flush_ready_deferred_sync_ancestors();
                }
                self.maybe_emit_initial_sync_complete();
            }
        };
    }

    #[instrument(skip_all, level = "debug")]
    fn grab(&mut self, surface: PopupSurface, seat: wl_seat::WlSeat, serial: Serial) {
        if Seat::<Self>::from_resource(&seat).is_none_or(|s| s != self.seat) {
            warn!("Ignoring popup grab request for unknown wl_seat.");
            return;
        }
        let Some(client) = surface.wl_surface().client() else {
            return;
        };
        let surface_id = WlSurfaceId::from_surface(surface.wl_surface());
        let Some(host_serial) = self.resolve_client_input_serial(
            &client,
            serial,
            SerialKind::is_popup_or_menu_grab,
            true,
        ) else {
            warn!(
                "Ignoring popup grab request with invalid, foreign, or unfocused serial {serial:?}."
            );
            return;
        };
        let is_committed = self
            .active_session()
            .is_some_and(|session| session.is_surface_committed(surface_id));
        let mut send_immediate_grab = false;
        compositor::with_states(surface.wl_surface(), |surface_data| {
            let Some(locked_state) = surface_data.data_map.get::<LockedSurfaceState>() else {
                return;
            };
            let mut tracked = locked_state.0.lock().unwrap();
            if tracked.state.buffer.is_some() {
                warn!("Ignoring popup grab request for already-mapped surface {surface_id:?}.");
                return;
            }
            let mut is_popup = false;
            if let Some(Role::XdgPopup(popup_state)) = &mut tracked.state.role {
                is_popup = true;
                if is_committed {
                    popup_state.grab_serial = None;
                } else {
                    popup_state.grab_serial = Some(host_serial);
                }
            }
            if is_popup {
                tracked.grabbed_popup = true;
                if is_committed {
                    send_immediate_grab = true;
                } else {
                    tracked.dirty = true;
                }
            }
        });
        if send_immediate_grab && self.is_connected() {
            self.serializer
                .writer()
                .send(SendType::Object(Request::Popup(PopupRequest {
                    surface: ClientSurface {
                        client: serialization::ClientId::from_client(&client),
                        surface: surface_id,
                    },
                    payload: PopupRequestPayload::Grab {
                        serial: host_serial,
                    },
                })));
        }
    }

    // TODO(smithay-client-toolkit): Forward `ack_configure` end-to-end once
    // `sctk` stops calling `xdg_surface.ack_configure` unconditionally before
    // `WindowHandler::configure` / `PopupHandler::configure`.
    fn ack_configure(&mut self, _surface: wl_surface::WlSurface, _configure: Configure) {}

    #[instrument(skip(self), level = "debug")]
    fn parent_changed(&mut self, surface: ToplevelSurface) {
        let surface_id = WlSurfaceId::from_surface(surface.wl_surface());
        self.xdg_foreign_state.detach_child(surface_id);
        self.sync_toplevel_parent(&surface);
    }

    fn maximize_request(&mut self, surface: ToplevelSurface) {
        self.update_state_and_send_toplevel_request(
            &surface,
            |toplevel_state| toplevel_state.maximized = Some(true),
            ToplevelRequestPayload::SetMaximized,
        );
    }

    fn unmaximize_request(&mut self, surface: ToplevelSurface) {
        self.update_state_and_send_toplevel_request(
            &surface,
            |toplevel_state| toplevel_state.maximized = Some(false),
            ToplevelRequestPayload::UnsetMaximized,
        );
    }

    #[instrument(skip_all, level = "debug")]
    fn fullscreen_request(
        &mut self,
        surface: ToplevelSurface,
        output: Option<wl_output::WlOutput>,
    ) {
        let output_id = output
            .as_ref()
            .and_then(|wl_output| self.output_id_for_wl_output(wl_output));
        self.update_state_and_send_toplevel_request(
            &surface,
            |toplevel_state| toplevel_state.fullscreen = Some(FullscreenState::Set(output_id)),
            ToplevelRequestPayload::SetFullscreen(output_id),
        );
    }

    #[instrument(skip_all, level = "debug")]
    fn unfullscreen_request(&mut self, surface: ToplevelSurface) {
        self.update_state_and_send_toplevel_request(
            &surface,
            |toplevel_state| toplevel_state.fullscreen = Some(FullscreenState::Unset),
            ToplevelRequestPayload::UnsetFullscreen,
        );
    }

    fn minimize_request(&mut self, surface: ToplevelSurface) {
        self.send_toplevel_request(&surface, ToplevelRequestPayload::SetMinimized);
    }

    fn move_request(&mut self, surface: ToplevelSurface, seat: wl_seat::WlSeat, serial: Serial) {
        if Seat::<Self>::from_resource(&seat).is_none_or(|s| s != self.seat) {
            warn!("Ignoring move request for unknown wl_seat.");
            return;
        }
        let Some(client) = surface.wl_surface().client() else {
            return;
        };
        let Some(client_serial) = self.resolve_client_input_serial(
            &client,
            serial,
            SerialKind::is_interactive_grab,
            true,
        ) else {
            warn!("Ignoring move request with invalid, foreign, or unfocused serial {serial:?}.");
            return;
        };

        self.send_toplevel_request(
            &surface,
            ToplevelRequestPayload::Move(Move {
                serial: client_serial,
            }),
        );
    }

    fn resize_request(
        &mut self,
        surface: ToplevelSurface,
        seat: wl_seat::WlSeat,
        serial: Serial,
        edges: xdg_toplevel::ResizeEdge,
    ) {
        if Seat::<Self>::from_resource(&seat).is_none_or(|s| s != self.seat) {
            warn!("Ignoring resize request for unknown wl_seat.");
            return;
        }
        let Some(client) = surface.wl_surface().client() else {
            return;
        };
        let Some(client_serial) = self.resolve_client_input_serial(
            &client,
            serial,
            SerialKind::is_interactive_grab,
            true,
        ) else {
            warn!("Ignoring resize request with invalid, foreign, or unfocused serial {serial:?}.");
            return;
        };

        self.send_toplevel_request(
            &surface,
            ToplevelRequestPayload::Resize(Resize {
                serial: client_serial,
                edge: edges.into(),
            }),
        );
    }

    fn reposition_request(&mut self, popup: PopupSurface, positioner: PositionerState, token: u32) {
        popup.with_pending_state(|state| {
            state.positioner = positioner;
            state.geometry = positioner.get_geometry();
        });

        let surface = popup.wl_surface();
        let surface_id = WlSurfaceId::from_surface(surface);
        let client = surface.client();
        let is_committed = self
            .active_session()
            .is_some_and(|session| session.is_surface_committed(surface_id));
        let mut xdg_positioner = XdgPositioner::from_smithay(&positioner);
        self.translate_positioner_parent_configure(client.as_ref(), &mut xdg_positioner);
        let mut is_popup = false;
        compositor::with_states(surface, |surface_data| {
            let locked_state = surface_data
                .data_map
                .get::<LockedSurfaceState>()
                .expect("LockedSurfaceState inserted in new_popup");
            let tracked = &mut locked_state.0.lock().unwrap();

            if let Some(Role::XdgPopup(popup_state)) = &mut tracked.state.role {
                popup_state.positioner = xdg_positioner;
                popup_state.reposition_token = Some(token);
                is_popup = true;
                if !is_committed {
                    tracked.dirty = true;
                }
            } else {
                error!("reposition called on surface that wasn't a popup");
            }
        });

        if !is_popup {
            return;
        }
        if is_committed {
            if let Some(client) = client
                && self.is_connected()
            {
                self.serializer
                    .writer()
                    .send(SendType::Object(Request::Popup(PopupRequest {
                        surface: ClientSurface {
                            client: serialization::ClientId::from_client(&client),
                            surface: surface_id,
                        },
                        payload: PopupRequestPayload::Reposition {
                            positioner: xdg_positioner,
                            token,
                        },
                    })));
            }
        } else {
            // Smithay's `send_repositioned` emits `repositioned`,
            // `xdg_popup.configure`, and `xdg_surface.configure` together.
            let _ = popup.send_repositioned(token);
        }
    }

    #[instrument(skip_all, level = "debug")]
    fn show_window_menu(
        &mut self,
        surface: ToplevelSurface,
        seat: wl_seat::WlSeat,
        serial: Serial,
        location: Point<i32, Logical>,
    ) {
        if Seat::<Self>::from_resource(&seat).is_none_or(|s| s != self.seat) {
            warn!("Ignoring show_window_menu request for unknown wl_seat.");
            return;
        }
        let Some(client) = surface.wl_surface().client() else {
            return;
        };
        let Some(client_serial) = self.resolve_client_input_serial(
            &client,
            serial,
            SerialKind::is_popup_or_menu_grab,
            true,
        ) else {
            warn!(
                "Ignoring show_window_menu request with invalid, foreign, or unfocused serial {serial:?}."
            );
            return;
        };

        self.send_toplevel_request(
            &surface,
            ToplevelRequestPayload::ShowWindowMenu {
                serial: client_serial,
                location: SerPoint::from_smithay(location),
            },
        );
    }
}

impl XdgDecorationHandler for WprsServerState {
    #[instrument(skip(self), level = "debug")]
    fn new_decoration(&mut self, toplevel: ToplevelSurface) {
        // Wait for the initial commit before sending the initial configure.
        // Upgrade from `NoDecorationObject` to `ServerDefault` so `wprsc`
        // instantiates a host `zxdg_toplevel_decoration_v1`; if the toplevel
        // was already configured and the update was not forwarded to a host
        // with `zxdg_decoration_manager_v1`, emit the mandatory configure now.
        let forwarded =
            self.set_decoration_intent(toplevel.wl_surface(), DecorationIntent::ServerDefault);
        if !forwarded && toplevel.is_initial_configure_sent() {
            self.send_post_commit_decoration_configure(&toplevel);
        }
    }

    #[instrument(skip(self), level = "debug")]
    fn request_mode(&mut self, toplevel: ToplevelSurface, mode: XdgDecorationMode) {
        if let Ok(mode) = DecorationMode::try_from_smithay(mode).log(loc!()) {
            let forwarded = self.set_decoration_intent(toplevel.wl_surface(), mode.into());
            if !forwarded && toplevel.is_initial_configure_sent() {
                self.send_post_commit_decoration_configure(&toplevel);
            }
        }
    }

    #[instrument(skip(self), level = "debug")]
    fn unset_mode(&mut self, toplevel: ToplevelSurface) {
        let forwarded =
            self.set_decoration_intent(toplevel.wl_surface(), DecorationIntent::ServerDefault);
        if !forwarded && toplevel.is_initial_configure_sent() {
            self.send_post_commit_decoration_configure(&toplevel);
        }
    }

    #[instrument(skip(self), level = "debug")]
    fn decoration_destroyed(&mut self, toplevel: ToplevelSurface) {
        self.set_decoration_intent(toplevel.wl_surface(), DecorationIntent::NoDecorationObject);
    }
}

impl KdeDecorationHandler for WprsServerState {
    fn kde_decoration_state(&self) -> &KdeDecorationState {
        &self.kde_decoration_state
    }

    #[instrument(skip(self, _decoration), level = "debug")]
    fn new_decoration(&mut self, surface: &WlSurface, _decoration: &OrgKdeKwinServerDecoration) {
        self.set_decoration_intent(surface, DecorationIntent::ServerDefault);
    }

    #[instrument(skip(self, decoration), level = "debug")]
    fn request_mode(
        &mut self,
        surface: &WlSurface,
        decoration: &OrgKdeKwinServerDecoration,
        mode: WEnum<KdeDecorationMode>,
    ) {
        let Some(requested) = mode.into_result().log(loc!()).ok() else {
            return;
        };
        let effective = if self.is_connected()
            && !self
                .host_protocol_caps
                .contains(HostProtocolCaps::XDG_DECORATION)
            && requested == KdeDecorationMode::Server
        {
            KdeDecorationMode::Client
        } else {
            requested
        };
        decoration.mode(effective);

        if let Ok(wire_mode) = DecorationMode::try_from_smithay(effective).log(loc!()) {
            self.set_decoration_intent(surface, wire_mode.into());
        }
    }

    #[instrument(skip(self, _decoration), level = "debug")]
    fn release(&mut self, _decoration: &OrgKdeKwinServerDecoration, surface: &WlSurface) {
        self.set_decoration_intent(surface, DecorationIntent::NoDecorationObject);
    }
}

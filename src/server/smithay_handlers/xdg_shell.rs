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

use smithay::reexports::wayland_protocols::xdg::decoration::zv1::server::zxdg_toplevel_decoration_v1::Mode as XdgDecorationMode;
use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_toplevel;
use smithay::reexports::wayland_protocols_misc::server_decoration::server::org_kde_kwin_server_decoration::Mode as KdeDecorationMode;
use smithay::reexports::wayland_protocols_misc::server_decoration::server::org_kde_kwin_server_decoration::OrgKdeKwinServerDecoration;
use smithay::reexports::wayland_server::Resource;
use smithay::reexports::wayland_server::WEnum;
use smithay::reexports::wayland_server::protocol::wl_output;
use smithay::reexports::wayland_server::protocol::wl_seat;
use smithay::reexports::wayland_server::protocol::wl_surface;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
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

use super::surface::get_surface_z_order;
use crate::prelude::*;
use crate::serialization;
use crate::serialization::Request;
use crate::serialization::SendType;
use crate::serialization::geometry::Rectangle;
use crate::serialization::geometry::Size;
use crate::serialization::wayland::ClientSurface;
use crate::serialization::wayland::Role;
use crate::serialization::wayland::SurfaceRequest;
use crate::serialization::wayland::SurfaceRequestPayload;
use crate::serialization::wayland::SurfaceState;
use crate::serialization::wayland::WlSurfaceId;
use crate::serialization::xdg_shell::DecorationMode;
use crate::serialization::xdg_shell::Move;
use crate::serialization::xdg_shell::PopupRequest;
use crate::serialization::xdg_shell::PopupRequestPayload;
use crate::serialization::xdg_shell::Resize;
use crate::serialization::xdg_shell::ToplevelRequest;
use crate::serialization::xdg_shell::ToplevelRequestPayload;
use crate::serialization::xdg_shell::XdgPopupState;
use crate::serialization::xdg_shell::XdgPositioner;
use crate::serialization::xdg_shell::XdgSurfaceState;
use crate::serialization::xdg_shell::XdgToplevelState;
use crate::server::LockedSurfaceState;
use crate::server::WprsServerState;
use crate::server::proto_conv::ClientIdExt;
use crate::server::proto_conv::FromSmithay;
use crate::server::proto_conv::IntoSmithay;
use crate::server::proto_conv::TryFromSmithay;
use crate::server::proto_conv::WlSurfaceIdExt;
use crate::server::proto_conv::XdgPopupStateExt;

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
pub(super) fn clear_xdg_window_geometry(
    surface_data: &SurfaceData,
    surface_state: &mut SurfaceState,
) {
    if surface_data.cached_state.has::<SurfaceCachedState>() {
        let mut cached = surface_data.cached_state.get::<SurfaceCachedState>();
        let prev_current = cached.current().geometry;
        cached.current().geometry = None;
        // Smithay's `SurfaceCachedState::commit` copies `pending` to `current`
        // without resetting `pending`. Clear `pending` too unless a newer
        // uncommitted `set_window_geometry` already replaced it.
        if cached.pending().geometry == prev_current {
            cached.pending().geometry = None;
        }
    }
    if let Some(xdg_surface_state) = &mut surface_state.xdg_surface_state {
        xdg_surface_state.window_geometry = None;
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
        .map(WlSurfaceId::from_surface);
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

#[derive(Clone, Copy, Debug)]
enum ToplevelWindowStateRequest {
    SetMaximized,
    UnsetMaximized,
    SetFullscreen,
    UnsetFullscreen,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum DecorationUpdate {
    Ignored,
    Forwarded,
    DeferredForSync,
    NeedsLocalConfigure,
}

impl WprsServerState {
    fn send_toplevel_request(&self, toplevel: &ToplevelSurface, payload: ToplevelRequestPayload) {
        let surface = toplevel.wl_surface();
        if !surface.is_alive() {
            return;
        }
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
            })))
    }

    fn update_state_and_send_toplevel_request(
        &mut self,
        surface: &ToplevelSurface,
        request: ToplevelWindowStateRequest,
    ) {
        // Skip dead surfaces: `new_toplevel` returns early without inserting
        // `LockedSurfaceState` when `surface` is already destroyed.
        if !surface.wl_surface().is_alive() {
            return;
        }

        // Changing maximized/fullscreen is not idempotent, and can be ignored by the compositor,
        // so we must send every request we receive once the surface has been committed to `wprsc`.
        // Before the initial commit (or while disconnected), record the state so the initial
        // `Commit` (or reconnect sync) applies it without sending a `ToplevelRequest` for an
        // unknown surface on `wprsc`.
        let surface_id = WlSurfaceId::from_surface(surface.wl_surface());
        let is_committed = self
            .active_session()
            .is_some_and(|session| session.is_surface_committed(surface_id));
        let (payload, target_state, enabled) =
            compositor::with_states(surface.wl_surface(), |surface_data| {
                let locked_state = surface_data
                    .data_map
                    .get::<LockedSurfaceState>()
                    .expect("LockedSurfaceState inserted in new_toplevel");
                let mut tracked = locked_state.0.lock().unwrap();
                let tracked = &mut *tracked;
                let toplevel_state = match &mut tracked.state.role {
                    Some(Role::XdgToplevel(toplevel_state)) => {
                        if !is_committed {
                            tracked.dirty = true;
                        }
                        Some(toplevel_state)
                    },
                    _ => None,
                };
                match request {
                    ToplevelWindowStateRequest::SetMaximized => {
                        if let Some(tl) = toplevel_state {
                            tl.maximized = Some(true);
                        }
                        (
                            ToplevelRequestPayload::SetMaximized,
                            xdg_toplevel::State::Maximized,
                            true,
                        )
                    },
                    ToplevelWindowStateRequest::UnsetMaximized => {
                        if let Some(tl) = toplevel_state {
                            tl.maximized = Some(false);
                        }
                        (
                            ToplevelRequestPayload::UnsetMaximized,
                            xdg_toplevel::State::Maximized,
                            false,
                        )
                    },
                    ToplevelWindowStateRequest::SetFullscreen => {
                        if let Some(tl) = toplevel_state {
                            tl.fullscreen = Some(true);
                        }
                        (
                            ToplevelRequestPayload::SetFullscreen,
                            xdg_toplevel::State::Fullscreen,
                            true,
                        )
                    },
                    ToplevelWindowStateRequest::UnsetFullscreen => {
                        if let Some(tl) = toplevel_state {
                            tl.fullscreen = Some(false);
                        }
                        (
                            ToplevelRequestPayload::UnsetFullscreen,
                            xdg_toplevel::State::Fullscreen,
                            false,
                        )
                    },
                }
            });

        if is_committed {
            self.send_toplevel_request(surface, payload);
        } else if !self.is_connected() && surface.is_initial_configure_sent() {
            // Preserve the last configured state (including host-configured
            // `decoration_mode`, `Activated`/`Suspended`, and the sibling
            // `Maximized`/`Fullscreen` bit) and update only the requested bit.
            surface.with_pending_state(|state| {
                state.states.unset(xdg_toplevel::State::Resizing);
                if enabled {
                    state.states.set(target_state);
                } else {
                    state.states.unset(target_state);
                }
            });
            surface.send_configure();
        }
    }

    /// Emits a fallback initial or post-unmap configure when no `wprsc`
    /// session is connected (`!toplevel.is_initial_configure_sent()`).
    pub(super) fn send_detached_toplevel_configure(&self, toplevel: &ToplevelSurface) {
        assert!(
            !toplevel.is_initial_configure_sent(),
            "send_detached_toplevel_configure must only run for initial or post-unmap configures"
        );
        let (decoration_mode, maximized, fullscreen) =
            compositor::with_states(toplevel.wl_surface(), |surface_data| {
                surface_data
                    .data_map
                    .get::<LockedSurfaceState>()
                    .and_then(|locked| match &locked.0.lock().unwrap().state.role {
                        Some(Role::XdgToplevel(tl)) => {
                            Some((tl.decoration_mode, tl.maximized, tl.fullscreen))
                        },
                        _ => None,
                    })
                    .unwrap_or((None, None, None))
            });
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
                Some(true) => {
                    state.states.set(xdg_toplevel::State::Fullscreen);
                },
                Some(false) => {
                    state.states.unset(xdg_toplevel::State::Fullscreen);
                },
                None => {},
            }
            state.decoration_mode = Some(
                decoration_mode
                    .map(IntoSmithay::into_smithay)
                    .unwrap_or(XdgDecorationMode::ClientSide),
            );
        });
        toplevel.send_configure();
    }

    fn set_decoration_mode(
        &mut self,
        surface: &WlSurface,
        mode: Option<DecorationMode>,
    ) -> DecorationUpdate {
        if !surface.is_alive() {
            return DecorationUpdate::Ignored;
        }
        let is_connected = self.is_connected();
        let active_session = self.active_session();
        let status = compositor::with_states(surface, |surface_data| {
            let Some(locked_state) = surface_data.data_map.get::<LockedSurfaceState>() else {
                return DecorationUpdate::Ignored;
            };
            let tracked = &mut locked_state.0.lock().unwrap();
            let surface_id = tracked.state.id;

            // Even though the KDE server decoration protocol can send
            // decorations for any surface, only forward them for XdgToplevel
            // since that's what wprs currently expects.
            let Some(Role::XdgToplevel(toplevel_state)) = &mut tracked.state.role else {
                return DecorationUpdate::Ignored;
            };
            let is_committed =
                active_session.is_some_and(|session| session.is_surface_committed(surface_id));
            let changed = toplevel_state.decoration_mode != mode;
            toplevel_state.decoration_mode = mode;

            if is_committed {
                if changed {
                    DecorationUpdate::Forwarded
                } else {
                    DecorationUpdate::NeedsLocalConfigure
                }
            } else {
                tracked.dirty = true;
                if is_connected {
                    DecorationUpdate::DeferredForSync
                } else {
                    DecorationUpdate::NeedsLocalConfigure
                }
            }
        });

        if status != DecorationUpdate::Forwarded {
            return status;
        }

        // `zxdg_toplevel_decoration_v1::{set_mode, unset_mode}` are not
        // double-buffered: forward mode changes immediately so `wprsc` updates
        // the host compositor without waiting for a commit.
        let surface_order = get_surface_z_order(surface);
        compositor::with_states(surface, |surface_data| {
            let Some(locked_state) = surface_data.data_map.get::<LockedSurfaceState>() else {
                return DecorationUpdate::Ignored;
            };
            let tracked = &mut locked_state.0.lock().unwrap();
            tracked.state.z_ordered_children = surface_order;
            let surface_state_to_send = tracked.state.clone_without_buffer();
            let surface = surface_state_to_send.client_surface();
            self.serializer
                .writer()
                .send(SendType::Object(Request::Surface(SurfaceRequest {
                    surface,
                    payload: SurfaceRequestPayload::Commit(surface_state_to_send),
                })));
            if tracked.state.buffer.is_some() {
                tracked.dirty = false;
            }
            DecorationUpdate::Forwarded
        })
    }

    fn send_post_commit_decoration_configure(
        &self,
        toplevel: &ToplevelSurface,
        detached_mode_override: Option<XdgDecorationMode>,
    ) {
        if !toplevel.wl_surface().is_alive() {
            return;
        }
        if !self.is_connected() {
            // Preserve the last configured state (including host-configured
            // `Activated`/`Suspended` and `Maximized`/`Fullscreen`) and update
            // only `decoration_mode`.
            toplevel.with_pending_state(|state| {
                state.states.unset(xdg_toplevel::State::Resizing);
                if let Some(mode) = detached_mode_override {
                    state.decoration_mode = Some(mode);
                } else {
                    state
                        .decoration_mode
                        .get_or_insert(XdgDecorationMode::ClientSide);
                }
            });
        }
        toplevel.send_configure();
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
        });
        // Defer the initial configure until the client performs its initial
        // commit (per `xdg-shell` and `xdg-decoration-unstable-v1`): when
        // `wprsc` is connected, `handle_toplevel_configure` forwards the host
        // compositor's configure; when detached, `commit` emits the fallback
        // configure after `zxdg_toplevel_decoration_v1` has been created.
    }

    #[instrument(skip(self), level = "debug")]
    fn toplevel_destroyed(&mut self, toplevel: ToplevelSurface) {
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
        // If `is_alive()` returns false, the surface was already destroyed and an
        // appropriate message was already sent (or `new_toplevel` returned early
        // without inserting `LockedSurfaceState`), so we don't need to worry
        // about destroying the toplevel.
        if toplevel.wl_surface().is_alive() {
            let surface_id = WlSurfaceId::from_surface(toplevel.wl_surface());
            if let Some(session) = self.session.as_mut() {
                session.sync_tree.remove_surface(surface_id);
            }
            compositor::with_states(toplevel.wl_surface(), |surface_data| {
                let mut tracked = surface_data
                    .data_map
                    .get::<LockedSurfaceState>()
                    .expect("LockedSurfaceState inserted in new_toplevel")
                    .0
                    .lock()
                    .unwrap();
                tracked.state.role = None;
                tracked.set_committed_wl_buffer(None);
                tracked.state.buffer = None;
                tracked.has_committed = false;
                tracked.dirty = true;
            });

            self.send_toplevel_request(&toplevel, ToplevelRequestPayload::Destroyed);
            if let Some(session) = self.session.as_mut() {
                session.clear_surface_committed(surface_id);
            }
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
        let popup_state = log_and_return!(XdgPopupState::from_popup(&popup, &positioner));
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
            tracked.dirty = true;
        });

        // TODO: this sometimes sends duplicate configures and causes "The popup
        // positioner is not reactive" errors, but without this popups break
        // completely.
        popup.send_configure().log_and_ignore(loc!());
    }

    #[instrument(skip(self), level = "debug")]
    fn popup_destroyed(&mut self, popup: PopupSurface) {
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
        // If `is_alive()` returns false, the surface was already destroyed and an
        // appropriate message was already sent (or `new_popup` returned early
        // without inserting `LockedSurfaceState`), so we don't need to worry
        // about destroying the popup.
        if popup.wl_surface().is_alive()
            && let Some(client) = popup.wl_surface().client()
        {
            let surface_id = WlSurfaceId::from_surface(popup.wl_surface());
            let was_committed = if let Some(session) = self.session.as_mut() {
                session.sync_tree.remove_surface(surface_id);
                session.clear_surface_committed(surface_id)
            } else {
                false
            };
            // Uses with_states internally and with_states is not reentrant.
            compositor::with_states(popup.wl_surface(), |surface_data| {
                let mut tracked = surface_data
                    .data_map
                    .get::<LockedSurfaceState>()
                    .expect("LockedSurfaceState inserted in new_popup")
                    .0
                    .lock()
                    .unwrap();
                tracked.state.role = None;
                tracked.set_committed_wl_buffer(None);
                tracked.state.buffer = None;
                tracked.has_committed = false;
                tracked.dirty = true;
            });

            if was_committed && self.is_connected() {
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
        }
    }

    fn grab(&mut self, _surface: PopupSurface, _seat: wl_seat::WlSeat, _serial: Serial) {
        // TODO: this works in sway but breaks popups in mutter
        // "This means it requests to be sent a popup_done event when the pointer leaves the grab area.", do we need to do something here?
        // maybe mutter is denying the grab? maybe because we're passing 0 as the serial?

        // let mut surface_state = self
        //     .surfaces
        //     .get_mut(&serialization::wayland::WlSurfaceId::new(surface.wl_surface()))
        //     .unwrap();
        // surface_state.xdg_popup().unwrap().grab_requested = true;
    }

    fn ack_configure(&mut self, _surface: wl_surface::WlSurface, _configure: Configure) {}

    fn maximize_request(&mut self, surface: ToplevelSurface) {
        self.update_state_and_send_toplevel_request(
            &surface,
            ToplevelWindowStateRequest::SetMaximized,
        );
    }

    fn unmaximize_request(&mut self, surface: ToplevelSurface) {
        self.update_state_and_send_toplevel_request(
            &surface,
            ToplevelWindowStateRequest::UnsetMaximized,
        );
    }

    fn fullscreen_request(
        &mut self,
        surface: ToplevelSurface,
        _output: Option<wl_output::WlOutput>,
    ) {
        // TODO: do anything with output? Probably not, but also depends on how
        // exactly we handle output enter/exit events and updating outputs
        // between client reconnections.
        self.update_state_and_send_toplevel_request(
            &surface,
            ToplevelWindowStateRequest::SetFullscreen,
        );
    }

    fn unfullscreen_request(&mut self, surface: ToplevelSurface) {
        self.update_state_and_send_toplevel_request(
            &surface,
            ToplevelWindowStateRequest::UnsetFullscreen,
        );
    }

    fn minimize_request(&mut self, surface: ToplevelSurface) {
        self.send_toplevel_request(&surface, ToplevelRequestPayload::SetMinimized);
    }

    fn move_request(&mut self, surface: ToplevelSurface, _seat: wl_seat::WlSeat, serial: Serial) {
        let Some(client_serial) = self
            .session
            .as_ref()
            .and_then(|session| session.serial_map.get(serial))
        else {
            warn!("Received move request with unknown serial {serial:?}.");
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
        _seat: wl_seat::WlSeat,
        serial: Serial,
        edges: xdg_toplevel::ResizeEdge,
    ) {
        let Some(client_serial) = self
            .session
            .as_ref()
            .and_then(|session| session.serial_map.get(serial))
        else {
            warn!("Received resize request with unknown serial {serial:?}.");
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
        let surface = popup.wl_surface();
        if !surface.is_alive() {
            return;
        }

        popup.send_repositioned(token);

        let surface_id = WlSurfaceId::from_surface(surface);
        let is_committed = self
            .active_session()
            .is_some_and(|session| session.is_surface_committed(surface_id));
        let xdg_positioner = XdgPositioner::from_smithay(&positioner);
        let surface_order = is_committed.then(|| get_surface_z_order(surface));
        compositor::with_states(surface, |surface_data| {
            let locked_state = surface_data
                .data_map
                .get::<LockedSurfaceState>()
                .expect("LockedSurfaceState inserted in new_popup");
            let tracked = &mut locked_state.0.lock().unwrap();

            if let Some(Role::XdgPopup(popup_state)) = &mut tracked.state.role {
                popup_state.positioner = xdg_positioner;
            } else {
                error!("reposition called on surface that wasn't a popup");
                return;
            }

            if let Some(surface_order) = surface_order {
                tracked.state.z_ordered_children = surface_order;
                let surface_state_to_send = tracked.state.clone_without_buffer();
                let surface = surface_state_to_send.client_surface();
                self.serializer
                    .writer()
                    .send(SendType::Object(Request::Surface(SurfaceRequest {
                        surface,
                        payload: SurfaceRequestPayload::Commit(surface_state_to_send),
                    })));
                if tracked.state.buffer.is_some() {
                    tracked.dirty = false;
                }
            } else {
                tracked.dirty = true;
            }
        });
    }

    // TODO: show_window_menu
}

impl XdgDecorationHandler for WprsServerState {
    #[instrument(skip(self), level = "debug")]
    fn new_decoration(&mut self, toplevel: ToplevelSurface) {
        // Wait for the initial commit before sending the initial configure.
        // Only emit a configure here if the toplevel was already configured
        // before creating its decoration object so the client still receives
        // the mandatory initial `zxdg_toplevel_decoration_v1.configure`,
        // deferring while connected and waiting for reconnect sync.
        let surface = toplevel.wl_surface();
        if !surface.is_alive() || !toplevel.is_initial_configure_sent() {
            return;
        }
        let surface_id = WlSurfaceId::from_surface(surface);
        let is_committed = self
            .active_session()
            .is_some_and(|session| session.is_surface_committed(surface_id));
        if !self.is_connected() || is_committed {
            self.send_post_commit_decoration_configure(&toplevel, None);
        }
    }

    #[instrument(skip(self), level = "debug")]
    fn request_mode(&mut self, toplevel: ToplevelSurface, mode: XdgDecorationMode) {
        if let Ok(decoration_mode) = DecorationMode::try_from_smithay(mode).log(loc!())
            && self.set_decoration_mode(toplevel.wl_surface(), Some(decoration_mode))
                == DecorationUpdate::NeedsLocalConfigure
            && toplevel.is_initial_configure_sent()
        {
            self.send_post_commit_decoration_configure(&toplevel, Some(mode));
        }
    }

    #[instrument(skip(self), level = "debug")]
    fn unset_mode(&mut self, toplevel: ToplevelSurface) {
        if self.set_decoration_mode(toplevel.wl_surface(), None)
            == DecorationUpdate::NeedsLocalConfigure
            && toplevel.is_initial_configure_sent()
        {
            self.send_post_commit_decoration_configure(
                &toplevel,
                Some(XdgDecorationMode::ClientSide),
            );
        }
    }

    #[instrument(skip(self), level = "debug")]
    fn decoration_destroyed(&mut self, toplevel: ToplevelSurface) {
        // `zxdg_toplevel_decoration_v1.destroy` is double-buffered and runs in
        // Smithay's `post_commit_hook` right before `CompositorHandler::commit`.
        // Record the mode change here so `commit_impl` forwards it atomically
        // with the co-committed surface state instead of emitting a stale
        // synthetic `Commit` first.
        compositor::with_states(toplevel.wl_surface(), |surface_data| {
            let Some(locked_state) = surface_data.data_map.get::<LockedSurfaceState>() else {
                return;
            };
            let tracked = &mut locked_state.0.lock().unwrap();
            let Some(Role::XdgToplevel(toplevel_state)) = &mut tracked.state.role else {
                return;
            };
            if toplevel_state.decoration_mode != Some(DecorationMode::Client) {
                toplevel_state.decoration_mode = Some(DecorationMode::Client);
                tracked.dirty = true;
            }
        });
    }
}

impl KdeDecorationHandler for WprsServerState {
    fn kde_decoration_state(&self) -> &KdeDecorationState {
        &self.kde_decoration_state
    }

    #[instrument(skip(self, _surface, _decoration), level = "debug")]
    fn new_decoration(&mut self, _surface: &WlSurface, _decoration: &OrgKdeKwinServerDecoration) {}

    #[instrument(skip(self, decoration), level = "debug")]
    fn request_mode(
        &mut self,
        surface: &WlSurface,
        decoration: &OrgKdeKwinServerDecoration,
        mode: WEnum<KdeDecorationMode>,
    ) {
        let mode = mode.into_result().log(loc!()).ok();
        if let Some(mode) = mode {
            decoration.mode(mode);
        }

        let mode: Option<DecorationMode> =
            mode.and_then(|m| DecorationMode::try_from_smithay(m).log(loc!()).ok());
        if mode.is_some() {
            self.set_decoration_mode(surface, mode);
        };
    }

    #[instrument(skip(self, _decoration), level = "debug")]
    fn release(&mut self, _decoration: &OrgKdeKwinServerDecoration, surface: &WlSurface) {
        self.set_decoration_mode(surface, None);
    }
}

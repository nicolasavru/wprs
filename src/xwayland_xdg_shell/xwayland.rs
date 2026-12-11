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

use std::os::fd::OwnedFd;

use smithay::reexports::wayland_server::Resource;
use smithay::utils::Logical;
use smithay::utils::Rectangle;
use smithay::wayland::selection::SelectionTarget;
use smithay::xwayland::X11Surface;
use smithay::xwayland::X11Wm;
use smithay::xwayland::XwmHandler;
use smithay::xwayland::xwm::Reorder;
use smithay::xwayland::xwm::ResizeEdge as X11ResizeEdge;
use smithay::xwayland::xwm::WmWindowProperty;
use smithay::xwayland::xwm::XwmId;
use smithay_client_toolkit::globals::ProvidesBoundGlobal;
use smithay_client_toolkit::reexports::csd_frame::DecorationsFrame;
use smithay_client_toolkit::reexports::protocols::xdg::decoration::zv1::client::zxdg_decoration_manager_v1::ZxdgDecorationManagerV1;
use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_toplevel::ResizeEdge as SctkResizeEdge;
use smithay_client_toolkit::shell::WaylandSurface;
use smithay_client_toolkit::shell::xdg::XdgShell;
use smithay_client_toolkit::shell::xdg::window::DecorationMode;
use smithay_client_toolkit::shell::xdg::window::Window;

use crate::prelude::*;
use crate::serialization::geometry::Point;
use crate::server::proto_conv::FromSmithay;
use crate::xwayland_xdg_shell::WprsState;
use crate::xwayland_xdg_shell::client::Role;
use crate::xwayland_xdg_shell::client::XwaylandClientState;
use crate::xwayland_xdg_shell::compositor::clear_seat_focus_and_selection;
use crate::xwayland_xdg_shell::compositor::popup_parent_origin;
use crate::xwayland_xdg_shell::compositor::resolve_toplevel_parent;
use crate::xwayland_xdg_shell::decoration::MotifDecorationPolicy;
use crate::xwayland_xdg_shell::x11_surface_dialog_hint;
use crate::xwayland_xdg_shell::xsurface_from_x11_surface;

pub(crate) fn x11_resize_edge_to_xdg(edge: X11ResizeEdge) -> SctkResizeEdge {
    match edge {
        X11ResizeEdge::Top => SctkResizeEdge::Top,
        X11ResizeEdge::Bottom => SctkResizeEdge::Bottom,
        X11ResizeEdge::Left => SctkResizeEdge::Left,
        X11ResizeEdge::TopLeft => SctkResizeEdge::TopLeft,
        X11ResizeEdge::BottomLeft => SctkResizeEdge::BottomLeft,
        X11ResizeEdge::Right => SctkResizeEdge::Right,
        X11ResizeEdge::TopRight => SctkResizeEdge::TopRight,
        X11ResizeEdge::BottomRight => SctkResizeEdge::BottomRight,
    }
}

fn handle_toplevel_state_request(
    state: &mut WprsState,
    window: &X11Surface,
    request_name: &str,
    forward: impl FnOnce(&Window),
    record: impl FnOnce(&X11Surface),
) {
    if state.outer.is_none() {
        record(window);
        return;
    }
    match xsurface_from_x11_surface(&mut state.surfaces, window)
        .and_then(|xwayland_surface| xwayland_surface.role.as_ref())
    {
        Some(Role::XdgToplevel(toplevel)) => forward(&toplevel.local_window),
        None => {
            debug!(
                window_id = window.window_id(),
                "Recording pre-association {request_name} request on X11 surface."
            );
            record(window);
        },
        Some(Role::Cursor | Role::XdgPopup(_)) => {
            warn!("Received {request_name} request for non-XdgToplevel surface.");
        },
    }
}

fn sync_x11_dialog_hint(state: &mut WprsState, window: &X11Surface) {
    let Some(outer) = state.outer.as_ref() else {
        return;
    };
    let Some(xwayland_surface) = xsurface_from_x11_surface(&mut state.surfaces, window) else {
        return;
    };
    if let Some(Role::XdgToplevel(toplevel)) = &mut xwayland_surface.role {
        let desired = x11_surface_dialog_hint(window);
        if toplevel.sync_dialog_hint(
            desired,
            outer.client_state.xdg_dialog_manager.as_ref(),
            &outer.client_state.qh,
        ) {
            let _ = outer.client_state.conn.flush();
        }
    }
}

fn handle_modal_request(state: &mut WprsState, window: &X11Surface, modal: bool) {
    window.set_modal(modal).log_and_ignore(loc!());
    sync_x11_dialog_hint(state, window);
}

fn sync_x11_transient_parent_and_dialog(state: &mut WprsState, window: &X11Surface) {
    if state.outer.is_none() {
        return;
    }
    let Some(surface_id) = state.surfaces.iter().find_map(|(id, xws)| {
        xws.x11_surface
            .as_ref()
            .is_some_and(|s| s == window)
            .then(|| id.clone())
    }) else {
        return;
    };
    let is_toplevel = state
        .surfaces
        .get(&surface_id)
        .is_some_and(|xws| matches!(xws.role, Some(Role::XdgToplevel(_))));
    if !is_toplevel {
        return;
    }

    let new_parent = resolve_toplevel_parent(state, &surface_id, window);
    let new_parent_id = new_parent.as_ref().map(|p| p.surface_id.clone());
    let old_parent_id = state
        .surfaces
        .get(&surface_id)
        .and_then(|xws| xws.parent_id.clone());

    let parent_changed = old_parent_id != new_parent_id;
    if parent_changed {
        if let Some(old_pid) = &old_parent_id
            && let Some(old_parent) = state.surfaces.get_mut(old_pid)
        {
            old_parent.children.remove(&surface_id);
        }
        if let Some(new_pid) = &new_parent_id
            && let Some(parent_surface) = state.surfaces.get_mut(new_pid)
        {
            parent_surface.children.insert(surface_id.clone());
        }
    }

    let Some(outer) = state.outer.as_ref() else {
        return;
    };
    let mut dialog_changed = false;
    if let Some(xwayland_surface) = state.surfaces.get_mut(&surface_id) {
        if parent_changed {
            xwayland_surface.parent_id = new_parent_id;
        }
        if let Some(Role::XdgToplevel(toplevel)) = &mut xwayland_surface.role {
            if parent_changed {
                toplevel
                    .local_window
                    .xdg_toplevel()
                    .set_parent(new_parent.as_ref().map(|p| &p.xdg_toplevel));
            }
            let desired = x11_surface_dialog_hint(window);
            dialog_changed = toplevel.sync_dialog_hint(
                desired,
                outer.client_state.xdg_dialog_manager.as_ref(),
                &outer.client_state.qh,
            );
        }
    }
    if parent_changed || dialog_changed {
        let _ = outer.client_state.conn.flush();
    }
}

impl XwmHandler for WprsState {
    fn xwm_state(&mut self, _xwm: XwmId) -> &mut X11Wm {
        self.compositor_state.xwm.as_mut().unwrap()
    }

    fn new_window(&mut self, _xwm: XwmId, _window: X11Surface) {}

    fn new_override_redirect_window(&mut self, _xwm: XwmId, _window: X11Surface) {}

    fn map_window_request(&mut self, _xwm: XwmId, window: X11Surface) {
        self.track_x11_window_shape(&window);
        window.set_mapped(true).log_and_ignore(loc!());
    }

    fn mapped_override_redirect_window(&mut self, _xwm: XwmId, window: X11Surface) {
        self.track_x11_window_shape(&window);
    }

    #[instrument(skip(self, _xwm), level = "debug")]
    fn unmapped_window(&mut self, _xwm: XwmId, window: X11Surface) {
        self.untrack_x11_window_shape(window.window_id());
        let surface_id = window.wl_surface().map(|s| s.id()).or_else(|| {
            let win_id = window.window_id();
            self.surfaces.iter().find_map(|(id, xws)| {
                xws.x11_surface
                    .as_ref()
                    .is_some_and(|s| s.window_id() == win_id)
                    .then(|| id.clone())
            })
        });
        if let Some(surface_id) = surface_id {
            self.remove_surface(&surface_id);
        }

        // Without this, xwayland still thinks the key that triggered the
        // window close is still held down and sends key repeat events.
        if let Some(keyboard) = self.compositor_state.seat.get_keyboard()
            && let Some(focus) = keyboard.current_focus()
            && focus.window_id() == window.window_id()
        {
            let dh = self.compositor_state.dh.clone();
            let seat = self.compositor_state.seat.clone();
            clear_seat_focus_and_selection(&dh, &seat, self);
            self.release_all_pressed_keys().log_and_ignore(loc!());
        }

        if !window.is_override_redirect() && window.alive() {
            window.set_mapped(false).log_and_ignore(loc!());
        }
    }

    fn destroyed_window(&mut self, xwm: XwmId, window: X11Surface) {
        self.unmapped_window(xwm, window);
    }

    fn configure_request(
        &mut self,
        _xwm: XwmId,
        window: X11Surface,
        x: Option<i32>,
        y: Option<i32>,
        w: Option<u32>,
        h: Option<u32>,
        _reorder: Option<Reorder>,
    ) {
        let mut geo = window.geometry();

        if let Some(xwayland_surface) = xsurface_from_x11_surface(&mut self.surfaces, &window) {
            if let Some(role) = &xwayland_surface.role {
                // toplevel windows are not allowed to move themselves
                if !matches!(role, Role::XdgToplevel { .. }) {
                    if let Some(x) = x
                        && x != 0
                    {
                        geo.loc.x = x;
                    }
                    if let Some(y) = y
                        && y != 0
                    {
                        geo.loc.y = y;
                    }
                }

                // toplevels are also not allowed to resize themselves after they are configured,
                // or else their frame will desync with their surface
                if !matches!(role, Role::XdgToplevel(toplevel) if toplevel.configured) {
                    if let Some(w) = w
                        && w > 1
                    {
                        geo.size.w = w as i32;
                    }
                    if let Some(h) = h
                        && h > 1
                    {
                        geo.size.h = h as i32;
                    }
                }
            }
        } else {
            // we don't know when we will be assigned a role, so accept any requested
            // dimensions.
            if let Some(x) = x
                && x != 0
            {
                geo.loc.x = x;
            }
            if let Some(y) = y
                && y != 0
            {
                geo.loc.y = y;
            }
            if let Some(w) = w
                && w > 1
            {
                geo.size.w = w as i32;
            }
            if let Some(h) = h
                && h > 1
            {
                geo.size.h = h as i32;
            }
        }

        if window.is_mapped() {
            // Under Wayland, windows don't get to resize themselves. Many X apps
            // need a synthetic configure reply though. Additionally, some broken
            // toolkits (read: Java) will still render the window at the size they
            // asked for, even if the request wasn't granted, and also ignore
            // ConfigureNotify events where the size equals the current size, so
            // trigger a redraw by resizing the window by a small amount and then
            // resizing it back to the original size.
            let mut hack_geo = geo;
            hack_geo.size.w -= 1;

            window.configure(hack_geo).unwrap();
            window.configure(geo).unwrap();
        } else {
            window.configure(geo).unwrap();
        }
    }

    fn configure_notify(
        &mut self,
        _xwm: XwmId,
        window: X11Surface,
        geometry: Rectangle<i32, Logical>,
        _above: Option<u32>,
    ) {
        if self.outer.is_none() {
            return;
        }
        let Some(surface_id) = self.surfaces.iter().find_map(|(id, xws)| {
            xws.x11_surface
                .as_ref()
                .is_some_and(|s| s == &window)
                .then(|| id.clone())
        }) else {
            return;
        };

        let parent_origin = self
            .surfaces
            .get(&surface_id)
            .and_then(|xws| match &xws.role {
                Some(Role::XdgPopup(popup)) => popup_parent_origin(&self.surfaces, &popup.parent),
                _ => None,
            });
        let Some((parent_x11_loc, parent_frame_offset)) = parent_origin else {
            return;
        };

        let Some(outer) = self.outer.as_ref() else {
            return;
        };
        let client_state = &outer.client_state;
        let Some(xwayland_surface) = self.surfaces.get_mut(&surface_id) else {
            return;
        };
        if let Some(Role::XdgPopup(popup)) = &mut xwayland_surface.role {
            popup
                .reposition(
                    &client_state.xdg_shell_state,
                    geometry,
                    parent_x11_loc,
                    parent_frame_offset,
                )
                .log_and_ignore(loc!());
        }
    }

    // For maximize and fullscreen: send the appropriate request to the wayland
    // compositor we're running in and let the subsequent configure trigger the
    // appropriate X11 configures. Requests arriving before Xwayland associates
    // a `wl_surface` and toplevel role are recorded on `window` so
    // `XWaylandXdgToplevel::set_role` forwards them on the initial commit.
    //
    // For unmaximize and unfullscreen: the wayland compositor we're running in
    // will follow up with a configure with the geometry to use, so we don't
    // need to worry about saving the old geometry and restoring it here.

    fn maximize_request(&mut self, _xwm: XwmId, window: X11Surface) {
        handle_toplevel_state_request(self, &window, "maximize", Window::set_maximized, |w| {
            w.set_maximized(true).log_and_ignore(loc!())
        });
    }

    fn unmaximize_request(&mut self, _xwm: XwmId, window: X11Surface) {
        handle_toplevel_state_request(self, &window, "unmaximize", Window::unset_maximized, |w| {
            w.set_maximized(false).log_and_ignore(loc!())
        });
    }

    fn fullscreen_request(&mut self, _xwm: XwmId, window: X11Surface) {
        handle_toplevel_state_request(
            self,
            &window,
            "fullscreen",
            |local_window| local_window.set_fullscreen(None),
            |w| w.set_fullscreen(true).log_and_ignore(loc!()),
        );
    }

    fn unfullscreen_request(&mut self, _xwm: XwmId, window: X11Surface) {
        handle_toplevel_state_request(
            self,
            &window,
            "unfullscreen",
            Window::unset_fullscreen,
            |w| w.set_fullscreen(false).log_and_ignore(loc!()),
        );
    }

    fn modal_request(&mut self, _xwm: XwmId, window: X11Surface) {
        handle_modal_request(self, &window, true);
    }

    fn unmodal_request(&mut self, _xwm: XwmId, window: X11Surface) {
        handle_modal_request(self, &window, false);
    }

    fn minimize_request(&mut self, _xwm: XwmId, window: X11Surface) {
        if self.outer.is_none() {
            return;
        }
        if let Some(xwayland_surface) = xsurface_from_x11_surface(&mut self.surfaces, &window) {
            if let Some(Role::XdgToplevel(toplevel)) = &xwayland_surface.role {
                toplevel.local_window.set_minimized();
            } else {
                warn!("Received minimize request for non-XdgToplevel surface.");
            }
        } else {
            warn!("Received minimize request for unknown surface.");
        }
    }

    fn resize_request(
        &mut self,
        _xwm: XwmId,
        window: X11Surface,
        _button: u32,
        edges: X11ResizeEdge,
    ) {
        let Some((seat, serial)) = self
            .client_state()
            .and_then(XwaylandClientState::interactive_grab_seat_and_serial)
        else {
            if self.outer.is_some() {
                warn!("Received resize request without an active seat/serial.");
            }
            return;
        };
        if let Some(xwayland_surface) = xsurface_from_x11_surface(&mut self.surfaces, &window) {
            if let Some(Role::XdgToplevel(toplevel)) = &xwayland_surface.role {
                toplevel
                    .local_window
                    .resize(&seat, serial, x11_resize_edge_to_xdg(edges));
            } else {
                warn!("Received resize request for non-XdgToplevel surface.");
            }
        } else {
            warn!("Received resize request for unknown surface.");
        }
    }

    fn move_request(&mut self, _xwm: XwmId, window: X11Surface, _button: u32) {
        let Some((seat, serial)) = self
            .client_state()
            .and_then(XwaylandClientState::interactive_grab_seat_and_serial)
        else {
            if self.outer.is_some() {
                warn!("Received move request without an active seat/serial.");
            }
            return;
        };
        if let Some(xwayland_surface) = xsurface_from_x11_surface(&mut self.surfaces, &window) {
            if let Some(Role::XdgToplevel(toplevel)) = &xwayland_surface.role {
                toplevel.local_window.move_(&seat, serial);
            } else {
                warn!("Received move request for non-XdgToplevel surface.");
            }
        } else {
            warn!("Received move request for unknown surface.");
        }
    }

    #[instrument(skip(self, _xwm), level = "debug")]
    fn allow_selection_access(&mut self, _xwm: XwmId, selection: SelectionTarget) -> bool {
        self.client_state()
            .is_some_and(|client_state| match selection {
                SelectionTarget::Clipboard => client_state.selection_offer.is_some(),
                SelectionTarget::Primary => client_state.primary_selection_offer.is_some(),
            })
    }

    #[instrument(skip(self, _xwm), level = "debug")]
    fn send_selection(
        &mut self,
        _xwm: XwmId,
        selection: SelectionTarget,
        mime_type: String,
        fd: OwnedFd,
    ) {
        let Some(client_state) = self.client_state() else {
            return;
        };
        let read_pipe = match selection {
            SelectionTarget::Primary => {
                let Some(cur_offer) = client_state.primary_selection_offer.clone() else {
                    warn!("primary_selection_offer was empty");
                    return;
                };

                cur_offer.receive(mime_type.clone()).ok()
            },
            SelectionTarget::Clipboard => {
                let Some(cur_offer) = client_state.selection_offer.clone() else {
                    warn!("selection_offer was empty");
                    return;
                };
                cur_offer.receive(mime_type.clone()).ok()
            },
        };

        if let Some(read_pipe) = read_pipe {
            debug!(%mime_type, "Starting non-blocking XWayland selection pipe relay.");
            self.pipe_pump.start_relay(OwnedFd::from(read_pipe), fd);
        }
    }

    #[instrument(skip(self, _xwm), level = "debug")]
    fn new_selection(
        &mut self,
        _xwm: XwmId,
        selection: SelectionTarget,
        mut mime_types: Vec<String>,
    ) {
        let Some(client_state) = self.client_state_mut() else {
            return;
        };
        if let Some(seat_obj) = client_state.seat_objects.last() {
            mime_types.push("_xwayland_xdg_shell_marker".to_owned());

            match selection {
                SelectionTarget::Clipboard => {
                    client_state.selection_offer = None;
                    let source = client_state
                        .data_device_manager_state
                        .create_copy_paste_source(
                            &client_state.qh,
                            mime_types.iter().map(String::as_str),
                        );

                    source.set_selection(
                        &seat_obj.data_device,
                        client_state.last_implicit_grab_serial,
                    );

                    client_state.selection_source = Some(source);
                },
                SelectionTarget::Primary => {
                    client_state.primary_selection_offer = None;
                    if let (Some(primary_selection_manager_state), Some(primary_selection_device)) = (
                        &client_state.primary_selection_manager_state,
                        &seat_obj.primary_selection_device,
                    ) {
                        let source = primary_selection_manager_state.create_selection_source(
                            &client_state.qh,
                            mime_types.iter().map(String::as_str),
                        );

                        source.set_selection(
                            primary_selection_device,
                            client_state.last_implicit_grab_serial,
                        );

                        client_state.primary_selection_source = Some(source);
                    }
                },
            };
        }
    }

    #[instrument(skip(self, _xwm), level = "debug")]
    fn cleared_selection(&mut self, _xwm: XwmId, selection: SelectionTarget) {
        let Some(client_state) = self.client_state_mut() else {
            return;
        };
        let serial = client_state.last_implicit_grab_serial;
        match selection {
            SelectionTarget::Clipboard => {
                if let Some(source) = client_state.selection_source.take() {
                    if let Some(seat_obj) = client_state.seat_objects.last() {
                        seat_obj.data_device.unset_selection(serial);
                    }
                    drop(source);
                }
            },
            SelectionTarget::Primary => {
                if let Some(source) = client_state.primary_selection_source.take() {
                    if let Some(seat_obj) = client_state.seat_objects.last()
                        && let Some(primary_selection_device) = &seat_obj.primary_selection_device
                    {
                        primary_selection_device.unset_selection(serial);
                    }
                    drop(source);
                }
            },
        }
    }

    fn property_notify(&mut self, _xwm: XwmId, window: X11Surface, property: WmWindowProperty) {
        match property {
            WmWindowProperty::TransientFor => {
                sync_x11_transient_parent_and_dialog(self, &window);
                return;
            },
            WmWindowProperty::WindowType => {
                sync_x11_dialog_hint(self, &window);
                return;
            },
            _ => {},
        }

        let Some(outer) = self.outer.as_ref() else {
            return;
        };
        let client_state = &outer.client_state;
        let has_xdg_decoration =
            <XdgShell as ProvidesBoundGlobal<ZxdgDecorationManagerV1, 1>>::bound_global(
                &client_state.xdg_shell_state,
            )
            .is_ok();
        let Some(xwayland_surface) = xsurface_from_x11_surface(&mut self.surfaces, &window) else {
            return;
        };

        match property {
            WmWindowProperty::Title => {
                let title = window.title();
                let committed_size = xwayland_surface
                    .buffer_attached
                    .then(|| {
                        xwayland_surface
                            .buffer
                            .as_ref()
                            .map(|b| (b.metadata.width, b.metadata.height))
                    })
                    .flatten();
                if let Some(Role::XdgToplevel(toplevel)) = &mut xwayland_surface.role {
                    toplevel.local_window.set_title(&title);
                    let matches_committed = toplevel.frame_matches_size(committed_size);
                    if let Some(frame) = toplevel.window_frame.as_mut() {
                        frame.set_title(title);
                        if toplevel.configured
                            && !frame.is_hidden()
                            && frame.is_dirty()
                            && matches_committed
                            && frame.draw()
                        {
                            toplevel.local_window.wl_surface().commit();
                        }
                    }
                }
            },
            WmWindowProperty::Class => {
                if let Some(Role::XdgToplevel(toplevel)) = &xwayland_surface.role {
                    toplevel.local_window.set_app_id(window.class());
                }
            },
            WmWindowProperty::NormalHints => {
                if let Some(Role::XdgToplevel(toplevel)) = &xwayland_surface.role {
                    toplevel.sync_size_hints(&window);
                }
            },
            WmWindowProperty::MotifHints => {
                let policy = MotifDecorationPolicy::for_x11_surface(&window);
                let committed_size = xwayland_surface
                    .buffer_attached
                    .then(|| {
                        xwayland_surface
                            .buffer
                            .as_ref()
                            .map(|b| (b.metadata.width, b.metadata.height))
                    })
                    .flatten();
                if let Some(Role::XdgToplevel(toplevel)) = &mut xwayland_surface.role {
                    let mode_changed = toplevel.sync_decoration_mode(policy);
                    if !toplevel.configured {
                        return;
                    }
                    if mode_changed {
                        let host_in_client_mode = toplevel
                            .last_configure
                            .as_ref()
                            .is_some_and(|c| c.decoration_mode == DecorationMode::Client);
                        if host_in_client_mode
                            && (!has_xdg_decoration
                                || toplevel.requested_decoration_mode == DecorationMode::Client)
                        {
                            let last_configure = toplevel.last_configure.clone();
                            let cur_loc = window.geometry().loc;
                            toplevel
                                .apply_decoration(
                                    &window,
                                    last_configure.as_ref(),
                                    xwayland_surface.buffer.as_ref().map(|b| &b.metadata),
                                    committed_size,
                                    client_state,
                                    |_, _| Point::from_smithay(cur_loc),
                                )
                                .log_and_ignore(loc!());
                            if let Some(frame) = toplevel.window_frame.as_mut()
                                && !frame.is_hidden()
                                && frame.is_dirty()
                            {
                                frame.draw();
                            }
                        }
                        toplevel.local_window.wl_surface().commit();
                    } else if toplevel
                        .window_frame
                        .as_ref()
                        .is_some_and(|frame| !frame.is_hidden())
                    {
                        toplevel.sync_frame_motif_policy(policy);
                        if let Some(frame) = toplevel.window_frame.as_mut()
                            && frame.is_dirty()
                        {
                            frame.draw();
                        }
                        toplevel.local_window.wl_surface().commit();
                    }
                }
            },
            _ => {},
        }
    }
}

#[cfg(test)]
#[path = "xwayland_tests.rs"]
mod tests;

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
use smithay_client_toolkit::reexports::csd_frame::DecorationsFrame;
use smithay_client_toolkit::shell::WaylandSurface;

use crate::prelude::*;
use crate::xwayland_xdg_shell::WprsState;
use crate::xwayland_xdg_shell::client::Role;
use crate::xwayland_xdg_shell::compositor::clear_seat_focus_and_selection;
use crate::xwayland_xdg_shell::compositor::popup_parent_origin;
use crate::xwayland_xdg_shell::compositor::resolve_toplevel_parent;
use crate::xwayland_xdg_shell::xsurface_from_x11_surface;

fn sync_x11_transient_parent(state: &mut WprsState, window: &X11Surface) {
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

    if old_parent_id == new_parent_id {
        return;
    }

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

    if let Some(xwayland_surface) = state.surfaces.get_mut(&surface_id) {
        xwayland_surface.parent_id = new_parent_id;
        if let Some(Role::XdgToplevel(toplevel)) = &xwayland_surface.role {
            toplevel
                .local_window
                .xdg_toplevel()
                .set_parent(new_parent.as_ref().map(|p| &p.xdg_toplevel));
        }
    }
    let _ = state.client_state.conn.flush();
}

impl XwmHandler for WprsState {
    fn xwm_state(&mut self, _xwm: XwmId) -> &mut X11Wm {
        self.compositor_state.xwm.as_mut().unwrap()
    }

    fn new_window(&mut self, _xwm: XwmId, _window: X11Surface) {}

    fn new_override_redirect_window(&mut self, _xwm: XwmId, _window: X11Surface) {}

    fn map_window_request(&mut self, _xwm: XwmId, window: X11Surface) {
        window.set_mapped(true).unwrap();
        self.compositor_state.x11_surfaces.push(window);
    }

    fn mapped_override_redirect_window(&mut self, _xwm: XwmId, window: X11Surface) {
        self.compositor_state.x11_surfaces.push(window);
    }

    #[instrument(skip(self, _xwm), level = "debug")]
    fn unmapped_window(&mut self, _xwm: XwmId, window: X11Surface) {
        if let Some(wl_surface) = window.wl_surface() {
            // TODO: verify that we don't end up with stale entries
            let surface_id = wl_surface.id();
            self.remove_surface(&surface_id);

            // TODO: maybe do this on leave?
            // Without this, xwayland still thinks the key that triggered the
            // window close is still held down and sends key repeat events.
            if let Some(keyboard) = self.compositor_state.seat.get_keyboard()
                && let Some(focus) = keyboard.current_focus()
                && focus == window
            {
                let dh = self.compositor_state.dh.clone();
                let seat = self.compositor_state.seat.clone();
                clear_seat_focus_and_selection(&dh, &seat, self);
            }
        }

        if !window.is_override_redirect() {
            window.set_mapped(false).unwrap();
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
        let Some(surface_id) = self.surfaces.iter().find_map(|(id, xws)| {
            xws.x11_surface
                .as_ref()
                .is_some_and(|s| s == &window)
                .then(|| id.clone())
        }) else {
            return;
        };

        let Some((parent_x11_loc, parent_frame_offset)) =
            self.surfaces
                .get(&surface_id)
                .and_then(|xws| match &xws.role {
                    Some(Role::XdgPopup(popup)) => {
                        popup_parent_origin(&self.surfaces, &popup.parent)
                    },
                    _ => None,
                })
        else {
            return;
        };

        let Some(xwayland_surface) = self.surfaces.get_mut(&surface_id) else {
            return;
        };
        if let Some(Role::XdgPopup(popup)) = &mut xwayland_surface.role {
            popup
                .reposition(
                    &self.client_state.xdg_shell_state,
                    geometry,
                    parent_x11_loc,
                    parent_frame_offset,
                )
                .log_and_ignore(loc!());
        }
    }

    // For maximize and fullscreeen: send the appropriate request to the wayland
    // compositor we're running in and let the subsequent configure trigger the
    // appropriate X11 configures.
    //
    // For unmaximize and unfullscreen: the wayland compositor we're running in
    // will follow up with a configure with the geometry to use, so we don't
    // need to worry about that saving the old geometry and restoring it here.

    fn maximize_request(&mut self, _xwm: XwmId, window: X11Surface) {
        if let Some(xwayland_surface) = xsurface_from_x11_surface(&mut self.surfaces, &window) {
            if let Some(Role::XdgToplevel(toplevel)) = &xwayland_surface.role {
                toplevel.local_window.set_maximized();
            } else {
                warn!("Received maximize request for non-XdgToplevel surface.");
            }
        } else {
            warn!("Received maximize request for unknown surface.");
        }
    }

    fn unmaximize_request(&mut self, _xwm: XwmId, window: X11Surface) {
        if let Some(xwayland_surface) = xsurface_from_x11_surface(&mut self.surfaces, &window) {
            if let Some(Role::XdgToplevel(toplevel)) = &xwayland_surface.role {
                toplevel.local_window.unset_maximized();
            } else {
                warn!("Received unmaximize request for non-XdgToplevel surface.");
            }
        } else {
            warn!("Received unmaximize request for unknown surface.");
        }
    }

    fn fullscreen_request(&mut self, _xwm: XwmId, window: X11Surface) {
        if let Some(xwayland_surface) = xsurface_from_x11_surface(&mut self.surfaces, &window) {
            if let Some(Role::XdgToplevel(toplevel)) = &mut xwayland_surface.role {
                toplevel.local_window.set_fullscreen(None);
            } else {
                warn!("Received fullscreen request for non-XdgToplevel surface.");
            }
        } else {
            warn!("Received fullscreen request for unknown surface.");
        }
    }

    fn unfullscreen_request(&mut self, _xwm: XwmId, window: X11Surface) {
        if let Some(xwayland_surface) = xsurface_from_x11_surface(&mut self.surfaces, &window) {
            if let Some(Role::XdgToplevel(toplevel)) = &mut xwayland_surface.role {
                toplevel.local_window.unset_fullscreen();
            } else {
                warn!("Received unfullscreen request for non-XdgToplevel surface.");
            }
        } else {
            warn!("Received unfullscreen request for unknown surface.");
        }
    }

    fn resize_request(
        &mut self,
        _xwm: XwmId,
        _window: X11Surface,
        _button: u32,
        _edges: X11ResizeEdge,
    ) {
        // TODO, base on frame_action, but need to get serial from somewhere.
    }

    fn move_request(&mut self, _xwm: XwmId, _window: X11Surface, _button: u32) {
        // TODO, base on frame_action, but need to get serial from somewhere.
    }

    #[instrument(skip(self, _xwm), level = "debug")]
    fn allow_selection_access(&mut self, _xwm: XwmId, selection: SelectionTarget) -> bool {
        true
        // TODO: the below should be correct but needs to be verified.
        // !self.client_state.selection_offers.is_empty()
    }

    #[instrument(skip(self, _xwm), level = "debug")]
    fn send_selection(
        &mut self,
        _xwm: XwmId,
        selection: SelectionTarget,
        mime_type: String,
        fd: OwnedFd,
    ) {
        let read_pipe = match selection {
            SelectionTarget::Primary => {
                let Some(cur_offer) = self.client_state.primary_selection_offer.clone() else {
                    warn!("primary_selection_offer was empty");
                    return;
                };

                cur_offer.receive(mime_type.clone()).ok()
            },
            SelectionTarget::Clipboard => {
                let Some(cur_offer) = self.client_state.selection_offer.clone() else {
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
        if let Some(seat_obj) = self.client_state.seat_objects.last() {
            mime_types.push("_xwayland_xdg_shell_marker".to_owned());

            match selection {
                SelectionTarget::Clipboard => {
                    let source = self
                        .client_state
                        .data_device_manager_state
                        .create_copy_paste_source(
                            &self.client_state.qh,
                            mime_types.iter().map(String::as_str),
                        );

                    source.set_selection(
                        &seat_obj.data_device,
                        self.client_state.last_implicit_grab_serial,
                    );

                    self.client_state.selection_source = Some(source);
                },
                SelectionTarget::Primary => {
                    if let (Some(primary_selection_manager_state), Some(primary_selection_device)) = (
                        &self.client_state.primary_selection_manager_state,
                        &seat_obj.primary_selection_device,
                    ) {
                        let source = primary_selection_manager_state.create_selection_source(
                            &self.client_state.qh,
                            mime_types.iter().map(String::as_str),
                        );

                        source.set_selection(
                            primary_selection_device,
                            self.client_state.last_implicit_grab_serial,
                        );

                        self.client_state.primary_selection_source = Some(source);
                    }
                },
            };
        }
    }

    fn cleared_selection(&mut self, _xwm: XwmId, _selection: SelectionTarget) {
        // TODO
    }

    fn property_notify(&mut self, _xwm: XwmId, window: X11Surface, property: WmWindowProperty) {
        match property {
            WmWindowProperty::TransientFor => {
                sync_x11_transient_parent(self, &window);
            },
            WmWindowProperty::Title
                if let Some(xwayland_surface) =
                    xsurface_from_x11_surface(&mut self.surfaces, &window) =>
            {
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
            WmWindowProperty::Class
                if let Some(xwayland_surface) =
                    xsurface_from_x11_surface(&mut self.surfaces, &window)
                    && let Some(Role::XdgToplevel(toplevel)) = &xwayland_surface.role =>
            {
                toplevel.local_window.set_app_id(window.class());
            },
            _ => {},
        }
    }
}

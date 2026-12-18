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
use smithay::xwayland::xwm::WmInputModel;
use smithay::xwayland::xwm::WmWindowProperty;
use smithay::xwayland::xwm::XwmId;
use smithay_client_toolkit::globals::ProvidesBoundGlobal;
use smithay_client_toolkit::reexports::csd_frame::DecorationsFrame;
use smithay_client_toolkit::reexports::csd_frame::WindowState;
use smithay_client_toolkit::reexports::protocols::xdg::decoration::zv1::client::zxdg_decoration_manager_v1::ZxdgDecorationManagerV1;
use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_toplevel::ResizeEdge as SctkResizeEdge;
use smithay_client_toolkit::shell::WaylandSurface;
use smithay_client_toolkit::shell::xdg::XdgShell;
use smithay_client_toolkit::shell::xdg::window::DecorationMode;
use smithay_client_toolkit::shell::xdg::window::Window;
use smithay_client_toolkit::shell::xdg::window::WindowConfigure;

use crate::prelude::*;
use crate::serialization::geometry::Point;
use crate::server::proto_conv::FromSmithay;
use crate::xwayland_xdg_shell::MAX_WAYLAND_METADATA_BYTES;
use crate::xwayland_xdg_shell::WprsState;
use crate::xwayland_xdg_shell::client::Role;
use crate::xwayland_xdg_shell::compositor::associate_x11_surface;
use crate::xwayland_xdg_shell::compositor::clear_seat_focus_and_selection;
use crate::xwayland_xdg_shell::compositor::focus_seat_with_selection;
use crate::xwayland_xdg_shell::compositor::popup_parent_origin;
use crate::xwayland_xdg_shell::compositor::resolve_toplevel_parent;
use crate::xwayland_xdg_shell::decoration::MotifDecorationPolicy;
use crate::xwayland_xdg_shell::is_hidden_dummy_x11_window;
use crate::xwayland_xdg_shell::sanitize_wayland_mime;
use crate::xwayland_xdg_shell::sanitize_wayland_string;
use crate::xwayland_xdg_shell::truncate_frame_title;
use crate::xwayland_xdg_shell::utf8_to_latin1;
use crate::xwayland_xdg_shell::x11_root_geometry;
use crate::xwayland_xdg_shell::x11_surface_dialog_hint;
use crate::xwayland_xdg_shell::xsurface_from_x11_surface;

pub(crate) fn is_floating_window_state(state: WindowState) -> bool {
    !state.intersects(WindowState::MAXIMIZED | WindowState::FULLSCREEN | WindowState::TILED)
}

pub(crate) fn is_floating_toplevel(last_configure: Option<&WindowConfigure>) -> bool {
    last_configure.is_none_or(|c| is_floating_window_state(c.state))
}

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

fn resolve_selection_offer_mime(
    offer_has_mime: impl Fn(&str) -> bool,
    requested: &str,
) -> Option<(String, bool)> {
    if requested == "STRING" && !offer_has_mime("STRING") {
        if offer_has_mime("text/plain;charset=utf-8") {
            Some(("text/plain;charset=utf-8".to_string(), true))
        } else if offer_has_mime("text/plain") {
            Some(("text/plain".to_string(), true))
        } else {
            None
        }
    } else {
        Some((requested.to_string(), false))
    }
}

impl XwmHandler for WprsState {
    fn xwm_state(&mut self, _xwm: XwmId) -> &mut X11Wm {
        self.compositor_state.xwm.as_mut().unwrap()
    }

    fn new_window(&mut self, _xwm: XwmId, window: X11Surface) {
        self.compositor_state
            .known_x11_windows
            .insert(window.window_id(), window);
    }

    fn new_override_redirect_window(&mut self, _xwm: XwmId, window: X11Surface) {
        self.compositor_state
            .known_x11_windows
            .insert(window.window_id(), window);
    }

    fn map_window_request(&mut self, _xwm: XwmId, window: X11Surface) {
        self.compositor_state
            .known_x11_windows
            .insert(window.window_id(), window.clone());
        self.track_x11_window_shape(&window);
        window.set_mapped(true).log_and_ignore(loc!());
    }

    fn mapped_override_redirect_window(&mut self, _xwm: XwmId, window: X11Surface) {
        self.compositor_state
            .known_x11_windows
            .insert(window.window_id(), window.clone());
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
        let restore_parent_id = surface_id.as_ref().and_then(|sid| {
            let is_popup = self
                .surfaces
                .get(sid)
                .is_some_and(|xws| matches!(xws.role, Some(Role::XdgPopup(_))));
            if !is_popup {
                return None;
            }
            let ancestor_id = self.find_non_or_ancestor_surface_id(sid)?;
            let accepts_input = self
                .surfaces
                .get(&ancestor_id)
                .and_then(|s| s.x11_surface.as_ref())
                .is_some_and(|x11| x11.input_model() != WmInputModel::None);
            accepts_input.then_some(ancestor_id)
        });
        if let Some(surface_id) = surface_id {
            self.remove_surface(&surface_id);
        }

        // Release held keys and depressed/latched modifiers *before* clearing or
        // transferring focus so Xwayland delivers the release events to the
        // closing surface instead of leaving keys/modifiers stuck.
        if let Some(keyboard) = self.compositor_state.seat.get_keyboard()
            && let Some(focus) = keyboard.current_focus()
            && focus.window_id() == window.window_id()
        {
            self.release_all_pressed_keys().log_and_ignore(loc!());
            self.clear_depressed_and_latched_modifiers();
            let dh = self.compositor_state.dh.clone();
            let seat = self.compositor_state.seat.clone();
            let restore_target = restore_parent_id.and_then(|pid| {
                let x11 = self.surfaces.get(&pid)?.x11_surface.clone()?;
                if !x11.alive() || x11.input_model() == WmInputModel::None {
                    return None;
                }
                let client = x11.wl_surface()?.client()?;
                Some((pid, x11, client))
            });
            if let Some((parent_id, parent_x11, client)) = restore_target {
                let activate_target = parent_x11.clone();
                if let Some(client_state) = self.client_state_mut() {
                    client_state.last_keyboard_surface = Some(parent_id);
                }
                focus_seat_with_selection(&dh, &seat, self, &keyboard, parent_x11, client, |_| {
                    activate_target.set_activated(true).log_and_ignore(loc!());
                    Ok(())
                })
                .log_and_ignore(loc!());
            } else {
                clear_seat_focus_and_selection(&dh, &seat, self);
            }
        }

        if !window.is_override_redirect() && window.alive() {
            window.set_mapped(false).log_and_ignore(loc!());
        }
    }

    fn destroyed_window(&mut self, xwm: XwmId, window: X11Surface) {
        self.compositor_state
            .known_x11_windows
            .remove(&window.window_id());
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
        let orig_geo = x11_root_geometry(&window);
        let mut geo = orig_geo;

        let role = xsurface_from_x11_surface(&mut self.surfaces, &window)
            .and_then(|xwayland_surface| xwayland_surface.role.as_ref());
        let (allow_move, allow_resize) = match role {
            Some(Role::XdgToplevel(toplevel)) => (
                false,
                !toplevel.configured || is_floating_toplevel(toplevel.last_configure.as_ref()),
            ),
            Some(Role::Cursor | Role::XdgPopup(_)) | None => (true, true),
        };
        let requested_w = w
            .filter(|&v| v >= 1)
            .map(|v| i32::try_from(v).unwrap_or(i32::MAX));
        let requested_h = h
            .filter(|&v| v >= 1)
            .map(|v| i32::try_from(v).unwrap_or(i32::MAX));
        let resize_requested = requested_w.is_some_and(|v| v != orig_geo.size.w)
            || requested_h.is_some_and(|v| v != orig_geo.size.h);
        if allow_move {
            if let Some(x) = x {
                geo.loc.x = x;
            }
            if let Some(y) = y {
                geo.loc.y = y;
            }
        }
        if allow_resize {
            if let Some(w) = requested_w {
                geo.size.w = w;
            }
            if let Some(h) = requested_h {
                geo.size.h = h;
            }
        }
        geo.size.w = geo.size.w.max(1);
        geo.size.h = geo.size.h.max(1);

        if allow_resize
            && geo.size != orig_geo.size
            && let Some(xwayland_surface) = xsurface_from_x11_surface(&mut self.surfaces, &window)
            && let Some(Role::XdgToplevel(toplevel)) = &mut xwayland_surface.role
            && toplevel.configured
        {
            toplevel.apply_floating_self_resize(&window, geo.size.w, geo.size.h);
        }

        let resize_rejected = resize_requested && !allow_resize;
        if window.is_mapped() && resize_rejected {
            // Some toolkits (notably Java) ignore synthetic ConfigureNotify
            // events whose size matches the current size after a rejected
            // resize request, so bounce width by 1 px and back to trigger a
            // redraw without underflowing 1 px windows.
            let mut hack_geo = geo;
            hack_geo.size.w = if geo.size.w > 1 {
                geo.size.w - 1
            } else {
                geo.size.w.saturating_add(1)
            };

            window.configure(hack_geo).log_and_ignore(loc!());
            window.configure(geo).log_and_ignore(loc!());
        } else {
            window.configure(geo).log_and_ignore(loc!());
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

        let was_hidden_dummy = self
            .surfaces
            .get(&surface_id)
            .is_some_and(|xws| xws.hidden_dummy);
        if was_hidden_dummy {
            let has_empty_shape = self
                .compositor_state
                .x11_shape_mirror
                .as_ref()
                .and_then(|m| m.window_shape(window.window_id()))
                .is_some_and(|(b, _)| b.is_some_and(<[_]>::is_empty));
            if !is_hidden_dummy_x11_window(
                (geometry.size.w, geometry.size.h),
                window.opacity(),
                has_empty_shape,
            ) && let Some(inner_surface) = self.compositor_surface_from_id(&surface_id)
            {
                associate_x11_surface(self, &inner_surface, window).log_and_ignore(loc!());
            }
            return;
        }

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
        let target_output = self.resolve_fullscreen_monitor_output(&window);
        handle_toplevel_state_request(
            self,
            &window,
            "fullscreen",
            |local_window| local_window.set_fullscreen(target_output.as_ref()),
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
                // `xdg_shell` does not emit a minimize ack; re-assert
                // `WM_STATE = NormalState` so clients such as Wine >= 9 do not
                // stall waiting for a `WM_STATE` transition.
                window.set_hidden(false).log_and_ignore(loc!());
            } else {
                warn!("Received minimize request for non-XdgToplevel surface.");
            }
        } else {
            warn!("Received minimize request for unknown surface.");
        }
    }

    fn unminimize_request(&mut self, _xwm: XwmId, window: X11Surface) {
        window.set_hidden(false).log_and_ignore(loc!());
        if !window.is_override_redirect() && window.alive() {
            window.set_mapped(true).log_and_ignore(loc!());
        }
    }

    fn demands_attention_request(&mut self, _xwm: XwmId, window: X11Surface) {
        let Some(surface_id) = self.surfaces.iter().find_map(|(id, xws)| {
            xws.x11_surface
                .as_ref()
                .is_some_and(|s| s == &window)
                .then(|| id.clone())
        }) else {
            return;
        };
        if let Some(xws) = self.surfaces.get_mut(&surface_id) {
            xws.was_urgent = true;
        }
        self.request_surface_activation(&surface_id, window.pid(), Some(window.class()), false);
    }

    fn undemands_attention_request(&mut self, _xwm: XwmId, window: X11Surface) {
        if let Some(xws) = xsurface_from_x11_surface(&mut self.surfaces, &window) {
            xws.was_urgent = false;
        }
    }

    fn active_window_request(
        &mut self,
        _xwm: XwmId,
        window: X11Surface,
        _timestamp: u32,
        _currently_active_window: Option<X11Surface>,
    ) {
        let Some(surface_id) = self.surfaces.iter().find_map(|(id, xws)| {
            xws.x11_surface
                .as_ref()
                .is_some_and(|s| s == &window)
                .then(|| id.clone())
        }) else {
            return;
        };
        // Gate serial attachment strictly on our own seat's keyboard focus PID
        // rather than trusting the client-supplied `currently_active_window`.
        self.request_surface_activation(&surface_id, window.pid(), Some(window.class()), true);
    }

    fn resize_request(
        &mut self,
        _xwm: XwmId,
        window: X11Surface,
        _button: u32,
        edges: X11ResizeEdge,
    ) {
        let Some(surface_id) = self.surfaces.iter().find_map(|(id, xws)| {
            xws.x11_surface
                .as_ref()
                .is_some_and(|s| s == &window)
                .then(|| id.clone())
        }) else {
            warn!("Received resize request for unknown surface.");
            return;
        };
        let Some((seat, serial)) = self
            .client_state()
            .and_then(|cs| cs.validated_pointer_press_for_surface(&surface_id))
        else {
            if self.outer.is_some() {
                warn!(
                    "Rejected resize request without an active pointer press on the target surface."
                );
            }
            return;
        };
        if let Some(Role::XdgToplevel(toplevel)) =
            self.surfaces.get(&surface_id).and_then(|s| s.role.as_ref())
        {
            toplevel
                .local_window
                .resize(&seat, serial, x11_resize_edge_to_xdg(edges));
        } else {
            warn!("Received resize request for non-XdgToplevel surface.");
        }
    }

    fn move_request(&mut self, _xwm: XwmId, window: X11Surface, _button: u32) {
        let Some(surface_id) = self.surfaces.iter().find_map(|(id, xws)| {
            xws.x11_surface
                .as_ref()
                .is_some_and(|s| s == &window)
                .then(|| id.clone())
        }) else {
            warn!("Received move request for unknown surface.");
            return;
        };
        let Some((seat, serial)) = self
            .client_state()
            .and_then(|cs| cs.validated_pointer_press_for_surface(&surface_id))
        else {
            if self.outer.is_some() {
                warn!(
                    "Rejected move request without an active pointer press on the target surface."
                );
            }
            return;
        };
        if let Some(Role::XdgToplevel(toplevel)) =
            self.surfaces.get(&surface_id).and_then(|s| s.role.as_ref())
        {
            toplevel.local_window.move_(&seat, serial);
        } else {
            warn!("Received move request for non-XdgToplevel surface.");
        }
    }

    #[instrument(skip(self, _xwm), level = "debug")]
    fn allow_selection_access(&mut self, _xwm: XwmId, selection: SelectionTarget) -> bool {
        if !self.has_active_x11_keyboard_focus() {
            return false;
        }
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
        if !self.has_active_x11_keyboard_focus() {
            return;
        }
        let Some(mime_type) = sanitize_wayland_mime(&mime_type) else {
            return;
        };
        let Some(client_state) = self.client_state() else {
            return;
        };
        let (read_pipe, transcode_to_latin1) = match selection {
            SelectionTarget::Primary => {
                let Some(cur_offer) = client_state.primary_selection_offer.clone() else {
                    warn!("primary_selection_offer was empty");
                    return;
                };
                let Some((request_mime, transcode)) = cur_offer.with_mime_types(|m| {
                    resolve_selection_offer_mime(|t| m.iter().any(|s| s == t), &mime_type)
                }) else {
                    return;
                };
                (cur_offer.receive(request_mime).ok(), transcode)
            },
            SelectionTarget::Clipboard => {
                let Some(cur_offer) = client_state.selection_offer.clone() else {
                    warn!("selection_offer was empty");
                    return;
                };
                let Some((request_mime, transcode)) = cur_offer.with_mime_types(|m| {
                    resolve_selection_offer_mime(|t| m.iter().any(|s| s == t), &mime_type)
                }) else {
                    return;
                };
                (cur_offer.receive(request_mime).ok(), transcode)
            },
        };

        if let Some(read_pipe) = read_pipe {
            if transcode_to_latin1 {
                debug!(%mime_type, "Starting non-blocking UTF-8 to Latin-1 selection relay.");
                self.start_transcoded_selection_relay(OwnedFd::from(read_pipe), fd, utf8_to_latin1);
            } else {
                debug!(%mime_type, "Starting non-blocking XWayland selection pipe relay.");
                self.pipe_pump.start_relay(OwnedFd::from(read_pipe), fd);
            }
        }
    }

    #[instrument(skip(self, _xwm), level = "debug")]
    fn new_selection(&mut self, _xwm: XwmId, selection: SelectionTarget, mime_types: Vec<String>) {
        self.on_x11_new_selection(selection, mime_types);
    }

    #[instrument(skip(self, _xwm), level = "debug")]
    fn cleared_selection(&mut self, _xwm: XwmId, selection: SelectionTarget) {
        self.on_x11_cleared_selection(selection);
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
            WmWindowProperty::Opacity => {
                let surface_entry = self.surfaces.iter().find_map(|(id, xws)| {
                    xws.x11_surface
                        .as_ref()
                        .is_some_and(|s| s == &window)
                        .then(|| (id.clone(), xws.hidden_dummy))
                });
                if let Some((surface_id, is_hidden_dummy)) = surface_entry {
                    if is_hidden_dummy {
                        let size = x11_root_geometry(&window).size;
                        let has_empty_shape = self
                            .compositor_state
                            .x11_shape_mirror
                            .as_ref()
                            .and_then(|m| m.window_shape(window.window_id()))
                            .is_some_and(|(b, _)| b.is_some_and(<[_]>::is_empty));
                        if !is_hidden_dummy_x11_window(
                            (size.w, size.h),
                            window.opacity(),
                            has_empty_shape,
                        ) && let Some(inner_surface) =
                            self.compositor_surface_from_id(&surface_id)
                        {
                            associate_x11_surface(self, &inner_surface, window)
                                .log_and_ignore(loc!());
                        }
                    } else {
                        self.sync_surface_opacity(&surface_id, true);
                    }
                }
                return;
            },
            WmWindowProperty::Hints => {
                let urgent = window.hints().is_some_and(|h| h.urgent);
                let surface_id = self.surfaces.iter().find_map(|(id, xws)| {
                    xws.x11_surface
                        .as_ref()
                        .is_some_and(|s| s == &window)
                        .then(|| id.clone())
                });
                if let Some(surface_id) = surface_id {
                    let triggered = self.surfaces.get_mut(&surface_id).is_some_and(|xws| {
                        let was = xws.was_urgent;
                        xws.was_urgent = urgent;
                        urgent && !was
                    });
                    if triggered {
                        self.request_surface_activation(
                            &surface_id,
                            window.pid(),
                            Some(window.class()),
                            false,
                        );
                    }
                }
                return;
            },
            WmWindowProperty::Other(atom) => {
                if self
                    .compositor_state
                    .x11_aux
                    .as_ref()
                    .is_some_and(|aux| aux.atom_fullscreen_monitors() == atom)
                    && window.is_fullscreen()
                {
                    let target_output = self.resolve_fullscreen_monitor_output(&window);
                    if let Some(outer) = self.outer.as_ref()
                        && let Some(Role::XdgToplevel(toplevel)) =
                            xsurface_from_x11_surface(&mut self.surfaces, &window)
                                .and_then(|s| s.role.as_ref())
                    {
                        toplevel.local_window.set_fullscreen(target_output.as_ref());
                        let _ = outer.client_state.conn.flush();
                    }
                } else if self
                    .compositor_state
                    .x11_aux
                    .as_ref()
                    .is_some_and(|aux| aux.atom_wm_icon() == atom)
                    && let Some(surface_id) = self.surfaces.iter().find_map(|(id, xws)| {
                        xws.x11_surface
                            .as_ref()
                            .is_some_and(|s| s == &window)
                            .then(|| id.clone())
                    })
                {
                    self.sync_toplevel_icon(&surface_id);
                }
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
                let raw_title = window.title();
                let title = sanitize_wayland_string(&raw_title, MAX_WAYLAND_METADATA_BYTES);
                let frame_title = truncate_frame_title(&raw_title);
                let committed_size = xwayland_surface.committed_logical_size();
                if let Some(Role::XdgToplevel(toplevel)) = &mut xwayland_surface.role {
                    toplevel.local_window.set_title(&title);
                    let matches_committed = toplevel.frame_matches_size(committed_size);
                    if let Some(frame) = toplevel.window_frame.as_mut() {
                        frame.set_title(frame_title);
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
                    toplevel.local_window.set_app_id(sanitize_wayland_string(
                        &window.class(),
                        MAX_WAYLAND_METADATA_BYTES,
                    ));
                }
            },
            WmWindowProperty::NormalHints => {
                let committed_size = xwayland_surface.committed_logical_size();
                let logical_size = xwayland_surface.logical_buffer_dims();
                if let Some(Role::XdgToplevel(toplevel)) = &xwayland_surface.role {
                    toplevel.sync_size_hints(&window, logical_size);
                    let resize_in_flight = toplevel.frame_size.is_some()
                        && !toplevel.frame_matches_size(committed_size);
                    if toplevel.configured && !resize_in_flight {
                        toplevel.local_window.wl_surface().commit();
                    }
                }
            },
            WmWindowProperty::FrameExtents => {
                let committed_size = xwayland_surface.committed_logical_size();
                let logical_size = xwayland_surface.logical_buffer_dims();
                if let Some(Role::XdgToplevel(toplevel)) = &mut xwayland_surface.role
                    && toplevel.window_frame.is_none()
                    && toplevel.configured
                {
                    let (w, h) = committed_size.or(logical_size).unwrap_or_else(|| {
                        (
                            window.last_configure().size.w,
                            window.last_configure().size.h,
                        )
                    });
                    if w > 0 && h > 0 {
                        toplevel.apply_undecorated_window_geometry(&window, w, h);
                        toplevel.sync_size_hints(&window, Some((w, h)));
                        toplevel.local_window.wl_surface().commit();
                    }
                }
            },
            WmWindowProperty::MotifHints => {
                let policy = MotifDecorationPolicy::for_x11_surface(&window);
                let committed_size = xwayland_surface.committed_logical_size();
                let logical_buffer_size = xwayland_surface.logical_buffer_dims();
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
                            let cur_loc = x11_root_geometry(&window).loc;
                            toplevel
                                .apply_decoration(
                                    &window,
                                    last_configure.as_ref(),
                                    logical_buffer_size,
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

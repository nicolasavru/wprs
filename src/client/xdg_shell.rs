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

use std::collections::HashMap;

use smithay_client_toolkit::reexports::client::QueueHandle;
use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_positioner;
use smithay_client_toolkit::shell::xdg;
use smithay_client_toolkit::shell::xdg::XdgShell;
use smithay_client_toolkit::shell::xdg::XdgSurface;
use smithay_client_toolkit::shell::xdg::popup;
use smithay_client_toolkit::shell::xdg::window::Window;
use smithay_client_toolkit::shell::xdg::window::WindowDecorations;

use crate::client::RemoteSurface;
use crate::client::Role;
use crate::client::WprsClientState;
use crate::client::proto_conv::IntoSctk;
use crate::prelude::*;
use crate::serialization::geometry::Size;
use crate::serialization::wayland::SurfaceState;
use crate::serialization::wayland::WlSurfaceId;
use crate::serialization::xdg_shell::DecorationMode;
use crate::serialization::xdg_shell::XdgPositioner;

#[derive(Debug)]
pub struct RemoteXdgToplevel {
    pub local_window: Window,
    pub configured: bool,
    pub title: Option<String>,
    pub title_prefix: String,
    pub app_id: Option<String>,
    pub decoration_mode: Option<DecorationMode>,
    pub max_size: Size<i32>,
    pub min_size: Size<i32>,
}

impl RemoteXdgToplevel {
    pub fn set_role(
        surface_state: &SurfaceState,
        surface_id: WlSurfaceId,
        surfaces: &mut HashMap<WlSurfaceId, RemoteSurface>,
        xdg_shell_state: &XdgShell,
        qh: &QueueHandle<WprsClientState>,
        title_prefix: &str,
    ) -> Result<()> {
        let local_surface = {
            let surface = surfaces.get_mut(&surface_id).location(loc!())?;
            if surface.role.is_some() {
                return Ok(());
            }
            surface.local_surface.take().location(loc!())?
        };
        let toplevel_state = surface_state.xdg_toplevel().location(loc!())?;

        let local_window =
            xdg_shell_state.create_window(local_surface, WindowDecorations::ServerDefault, qh);

        if let Some(id) = toplevel_state.parent {
            local_window.set_parent(Some(
                &surfaces
                    .get(&id)
                    .location(loc!())?
                    .xdg_toplevel()
                    .location(loc!())?
                    .local_window,
            ));
        }

        if let Some(maximized) = toplevel_state.maximized {
            if maximized {
                local_window.set_maximized();
            } else {
                local_window.unset_maximized();
            }
        }

        if let Some(fullscreen) = toplevel_state.fullscreen {
            if fullscreen {
                local_window.set_fullscreen(None);
            } else {
                local_window.unset_fullscreen();
            }
        }

        let new_toplevel = Self {
            local_window,
            configured: false,
            title: None,
            title_prefix: title_prefix.to_owned(),
            app_id: None,
            decoration_mode: None,
            max_size: (0, 0).into(),
            min_size: (0, 0).into(),
        };

        let surface = surfaces.get_mut(&surface_id).location(loc!())?;
        surface.role = Some(Role::XdgToplevel(new_toplevel));
        Ok(())
    }

    fn set_title(&mut self, title: Option<String>) {
        if self.title != title {
            self.title = title;
            if let Some(title) = &self.title {
                self.local_window
                    .set_title(format!("{}{}", self.title_prefix, title));
            }
        }
    }

    fn set_app_id(&mut self, app_id: Option<String>) {
        if self.app_id != app_id {
            self.app_id = app_id;
            if let Some(app_id) = &self.app_id {
                self.local_window.set_app_id(app_id);
            }
        }
    }

    fn set_decoration_mode(&mut self, mode: Option<DecorationMode>) {
        if self.decoration_mode != mode {
            self.decoration_mode = mode;
            self.local_window
                .request_decoration_mode(mode.map(IntoSctk::into_sctk));
        }
    }

    fn set_max_size(&mut self, max_size: Size<i32>) {
        if self.max_size != max_size {
            self.max_size = max_size;
            self.local_window
                .set_max_size(Some((self.max_size.w as u32, self.max_size.h as u32)));
        }
    }

    fn set_min_size(&mut self, min_size: Size<i32>) {
        if self.min_size != min_size {
            self.min_size = min_size;
            self.local_window
                .set_min_size(Some((self.min_size.w as u32, self.min_size.h as u32)));
        }
    }

    pub fn update(surface_state: SurfaceState, surface: &mut RemoteSurface) -> Result<()> {
        let remote_toplevel = surface
            .role
            .as_mut()
            .location(loc!())?
            .as_xdg_toplevel_mut()
            .location(loc!())?;

        // TODO: only update if changed

        // TODO: why isn't this always set?
        // let xdg_surface_state = surface_state.xdg_surface_state.as_ref().unwrap();
        if let Some(xdg_surface_state) = &surface_state.xdg_surface_state
            && let Some(window_geometry) = xdg_surface_state.window_geometry
        {
            remote_toplevel.set_window_geometry(
                window_geometry.loc.x as u32,
                window_geometry.loc.y as u32,
                window_geometry.size.w as u32,
                window_geometry.size.h as u32,
            );
            remote_toplevel.set_max_size(xdg_surface_state.max_size);
            remote_toplevel.set_min_size(xdg_surface_state.min_size);
        }

        let toplevel_state = surface_state
            .role
            .location(loc!())?
            .into_xdg_toplevel()
            // The error type is the enum. :(
            .map_err(|_| anyhow!("role wasn't xdg toplevel"))
            .location(loc!())?;

        remote_toplevel.set_title(toplevel_state.title);
        remote_toplevel.set_app_id(toplevel_state.app_id);
        remote_toplevel.set_decoration_mode(toplevel_state.decoration_mode);

        Ok(())
    }

    pub fn apply(
        surface_state: SurfaceState,
        surface_id: WlSurfaceId,
        surfaces: &mut HashMap<WlSurfaceId, RemoteSurface>,
        xdg_shell_state: &XdgShell,
        qh: &QueueHandle<WprsClientState>,
        title_prefix: &str,
    ) -> Result<()> {
        Self::set_role(
            &surface_state,
            surface_id,
            surfaces,
            xdg_shell_state,
            qh,
            title_prefix,
        )
        .location(loc!())?;
        let surface = surfaces.get_mut(&surface_id).location(loc!())?;
        Self::update(surface_state, surface)
    }
}

#[derive(Debug, Eq, PartialEq)]
struct ValidatedPositioner {
    anchor: xdg_positioner::Anchor,
    gravity: xdg_positioner::Gravity,
    constraint_adjustment: xdg_positioner::ConstraintAdjustment,
}

fn validate_positioner(positioner: &XdgPositioner) -> Result<ValidatedPositioner> {
    // Reject incomplete or non-positive positioners before creating a host
    // xdg_positioner; sending zero/negative size or an incomplete positioner
    // raises a fatal host protocol error and disconnects wprsc.
    if positioner.width <= 0 || positioner.height <= 0 {
        return Err(anyhow!(
            "Invalid xdg_positioner size: {}x{}.",
            positioner.width,
            positioner.height,
        ))
        .location(loc!());
    }
    if positioner.anchor_rect.size.w <= 0 || positioner.anchor_rect.size.h <= 0 {
        return Err(anyhow!(
            "Invalid xdg_positioner anchor_rect size: {}x{}.",
            positioner.anchor_rect.size.w,
            positioner.anchor_rect.size.h,
        ))
        .location(loc!());
    }
    let anchor = xdg_positioner::Anchor::try_from(positioner.anchor_edges)
        // The error type is (). :(
        .map_err(|_| anyhow!("Invalid anchor."))
        .location(loc!())?;
    let gravity = xdg_positioner::Gravity::try_from(positioner.gravity)
        // The error type is (). :(
        .map_err(|_| anyhow!("Invalid gravity."))
        .location(loc!())?;
    let constraint_adjustment =
        xdg_positioner::ConstraintAdjustment::from_bits_truncate(positioner.constraint_adjustment);
    if constraint_adjustment.bits() != positioner.constraint_adjustment {
        warn!(
            raw_bits = format_args!("{:#x}", positioner.constraint_adjustment),
            dropped_bits = format_args!(
                "{:#x}",
                positioner.constraint_adjustment & !constraint_adjustment.bits()
            ),
            "Dropping unknown xdg_positioner constraint_adjustment bits.",
        );
    }
    Ok(ValidatedPositioner {
        anchor,
        gravity,
        constraint_adjustment,
    })
}

#[derive(Debug)]
pub struct RemoteXdgPopup {
    pub local_popup: popup::Popup,
    pub configured: bool,
    pub positioner: XdgPositioner,
}

impl RemoteXdgPopup {
    pub fn new_positioner(
        xdg_shell_state: &XdgShell,
        positioner: &XdgPositioner,
    ) -> Result<xdg::XdgPositioner> {
        let validated = validate_positioner(positioner).location(loc!())?;
        let new_positioner = xdg::XdgPositioner::new(xdg_shell_state).location(loc!())?;
        new_positioner.set_size(positioner.width, positioner.height);
        new_positioner.set_anchor_rect(
            positioner.anchor_rect.loc.x,
            positioner.anchor_rect.loc.y,
            positioner.anchor_rect.size.w,
            positioner.anchor_rect.size.h,
        );
        new_positioner.set_anchor(validated.anchor);
        new_positioner.set_gravity(validated.gravity);
        new_positioner.set_constraint_adjustment(validated.constraint_adjustment);
        new_positioner.set_offset(positioner.offset.x, positioner.offset.y);
        if positioner.reactive {
            new_positioner.set_reactive();
        }
        if let Some(parent_size) = &positioner.parent_size {
            new_positioner.set_parent_size(parent_size.w, parent_size.h);
        }
        if let Some(parent_configure) = positioner.parent_configure {
            new_positioner.set_parent_configure(parent_configure);
        }
        Ok(new_positioner)
    }

    pub fn set_role(
        surface_state: &SurfaceState,
        surface_id: WlSurfaceId,
        surfaces: &mut HashMap<WlSurfaceId, RemoteSurface>,
        xdg_shell_state: &XdgShell,
        qh: &QueueHandle<WprsClientState>,
    ) -> Result<()> {
        let local_surface = {
            let surface = surfaces.get_mut(&surface_id).location(loc!())?;
            if surface.role.is_some() {
                return Ok(());
            }
            surface.local_surface.take().location(loc!())?
        };
        let popup_state = surface_state.xdg_popup().location(loc!())?;

        let parent = surfaces
            .get(&popup_state.parent_surface_id)
            .location(loc!())?
            .xdg_surface();

        let positioner =
            Self::new_positioner(xdg_shell_state, &popup_state.positioner).location(loc!())?;

        let local_popup = popup::Popup::from_surface(
            parent.as_ref(),
            &positioner,
            qh,
            local_surface,
            xdg_shell_state,
        )
        .location(loc!())?;

        // if popup_state.grab_requested {
        //     local_popup
        //         .xdg_popup()
        //         .grab(&seat_state.seats().next().location(loc!())?, 0); // TODO: serial
        // }

        let new_popup = Self {
            local_popup,
            configured: false,
            positioner: popup_state.positioner,
        };
        let surface = surfaces.get_mut(&surface_id).location(loc!())?;
        surface.role = Some(Role::XdgPopup(new_popup));
        Ok(())
    }

    pub fn update(
        surface_state: SurfaceState,
        surface: &mut RemoteSurface,
        xdg_shell_state: &XdgShell,
    ) -> Result<()> {
        let remote_popup = surface.xdg_popup_mut().location(loc!())?;
        // TODO: why isn't this always set?
        // let xdg_surface_state = surface_state.xdg_surface_state.as_ref().location(loc!())?;
        if let Some(xdg_surface_state) = surface_state.xdg_surface_state
            && let Some(window_geometry) = xdg_surface_state.window_geometry
        {
            remote_popup.set_window_geometry(
                window_geometry.loc.x as u32,
                window_geometry.loc.y as u32,
                window_geometry.size.w as u32,
                window_geometry.size.h as u32,
            );
        }

        let popup_state = surface_state.xdg_popup().location(loc!())?;
        if remote_popup.positioner != popup_state.positioner {
            let positioner =
                Self::new_positioner(xdg_shell_state, &popup_state.positioner).location(loc!())?;
            remote_popup.local_popup.reposition(&positioner, 0);
            remote_popup.positioner = popup_state.positioner;
        }

        Ok(())
    }

    pub fn apply(
        surface_state: SurfaceState,
        surface_id: WlSurfaceId,
        surfaces: &mut HashMap<WlSurfaceId, RemoteSurface>,
        xdg_shell_state: &XdgShell,
        qh: &QueueHandle<WprsClientState>,
    ) -> Result<()> {
        Self::set_role(&surface_state, surface_id, surfaces, xdg_shell_state, qh)
            .location(loc!())?;
        let surface = surfaces.get_mut(&surface_id).location(loc!())?;
        Self::update(surface_state, surface, xdg_shell_state)
    }
}

#[cfg(test)]
#[path = "xdg_shell_tests.rs"]
mod tests;

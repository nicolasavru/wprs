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
use std::time::Duration;
use std::time::Instant;

use smithay_client_toolkit::reexports::client::QueueHandle;
use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_positioner;
use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_surface;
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
use crate::serialization::geometry::Rectangle;
use crate::serialization::geometry::Size;
use crate::serialization::wayland::BufferAssignment;
use crate::serialization::wayland::SurfaceState;
use crate::serialization::wayland::WlSurfaceId;
use crate::serialization::xdg_shell::DecorationMode;
use crate::serialization::xdg_shell::ToplevelConfigure;
use crate::serialization::xdg_shell::XdgPositioner;

/// Sanitizes `(min_size, max_size)` for `xdg_toplevel.set_min_size` and
/// `set_max_size`: clamps negative components to `0` at the signed `Size<i32>`
/// wire boundary and raises any non-zero maximum smaller than the corresponding
/// minimum up to that minimum so quirky remote clients (which Smithay does not
/// reject) cannot trigger a fatal host `invalid_size` error.
pub(crate) fn sanitize_xdg_size_bounds(
    min_size: Size<i32>,
    max_size: Size<i32>,
) -> (Size<i32>, Size<i32>) {
    let min = Size {
        w: min_size.w.max(0),
        h: min_size.h.max(0),
    };
    let mut max = Size {
        w: max_size.w.max(0),
        h: max_size.h.max(0),
    };
    if max.w > 0 && max.w < min.w {
        max.w = min.w;
    }
    if max.h > 0 && max.h < min.h {
        max.h = min.h;
    }
    (min, max)
}

/// Maximum duration a drag-resize configure remains in flight before a newer
/// resizing configure is dispatched anyway (safeguards against clamped or
/// fixed-size apps that ack without producing a new buffer commit).
pub(crate) const RESIZE_IN_FLIGHT_TIMEOUT: Duration = Duration::from_millis(250);

/// Paces host drag-resize `xdg_toplevel.configure` events to at most one
/// resize round-trip in flight per toplevel.
///
/// While `WindowState::RESIZING` is active and a resize configure is already in
/// flight, newer resizing configures coalesce to the latest configure and flush
/// once the remote surface commits a new buffer (or once
/// [`RESIZE_IN_FLIGHT_TIMEOUT`] elapses). Initial configures and non-resizing
/// configures (e.g., drag release, activation, maximize/fullscreen, decoration
/// change) bypass pacing and drop any queued resize immediately.
#[derive(Debug, Default)]
pub(crate) struct DragResizePacer {
    in_flight_since: Option<Instant>,
    pending: Option<ToplevelConfigure>,
}

impl DragResizePacer {
    pub(crate) fn on_configure(
        &mut self,
        configure: ToplevelConfigure,
        is_resizing: bool,
        is_initial: bool,
        now: Instant,
    ) -> Option<ToplevelConfigure> {
        let send_now = is_initial
            || !is_resizing
            || self.in_flight_since.is_none_or(|sent_at| {
                now.saturating_duration_since(sent_at) >= RESIZE_IN_FLIGHT_TIMEOUT
            });
        if send_now {
            self.in_flight_since = is_resizing.then_some(now);
            self.pending = None;
            Some(configure)
        } else {
            self.pending = Some(configure);
            None
        }
    }

    pub(crate) fn on_commit(
        &mut self,
        buffer: Option<&BufferAssignment>,
        now: Instant,
    ) -> Option<ToplevelConfigure> {
        match buffer {
            Some(BufferAssignment::New(_)) => match self.pending.take() {
                Some(next) => {
                    self.in_flight_since = Some(now);
                    Some(next)
                },
                None => {
                    self.in_flight_since = None;
                    None
                },
            },
            Some(BufferAssignment::Removed) => {
                self.in_flight_since = None;
                self.pending = None;
                None
            },
            None => None,
        }
    }
}

/// Tracks desired vs. host-applied `xdg_surface.set_window_geometry` state.
///
/// Host compositors ignore or clamp `set_window_geometry` committed before an
/// `xdg_surface` is configured and mapped with a buffer, and do not recalculate
/// it when a buffer is later attached. Staging desired geometry here and
/// flushing it right before committing a configured, mapped `wl_surface` keeps
/// `set_window_geometry` atomic with the first mapped buffer (including
/// reconnect sync and unmap/remap) while skipping unchanged steady-state
/// commits.
#[derive(Debug, Default, Copy, Clone, Eq, PartialEq)]
struct WindowGeometryTracker {
    applied: Option<Rectangle<i32>>,
    pending: Option<Rectangle<i32>>,
}

impl WindowGeometryTracker {
    fn stage(&mut self, geometry: Rectangle<i32>) {
        if self.applied == Some(geometry) {
            self.pending = None;
        } else {
            self.pending = Some(geometry);
        }
    }

    fn stage_valid(&mut self, geometry: Rectangle<i32>) {
        // Per xdg-shell, `set_window_geometry` with width <= 0 or height <= 0
        // raises fatal `xdg_surface::Error::InvalidSize`.
        if geometry.size.w <= 0 || geometry.size.h <= 0 {
            warn!("Ignoring non-positive xdg window geometry: {geometry:?}.");
            return;
        }
        self.stage(geometry);
    }

    fn flush(&mut self, xdg_surface: &xdg_surface::XdgSurface) {
        let Some(geometry) = self.pending.take() else {
            return;
        };
        xdg_surface.set_window_geometry(
            geometry.loc.x,
            geometry.loc.y,
            geometry.size.w,
            geometry.size.h,
        );
        self.applied = Some(geometry);
    }

    fn reset(&mut self) {
        self.applied = None;
        self.pending = None;
    }
}

#[derive(Debug)]
pub struct RemoteXdgToplevel {
    pub local_window: Window,
    pub configured: bool,
    pub(crate) resize_pacer: DragResizePacer,
    pub parent: Option<WlSurfaceId>,
    pub title: Option<String>,
    pub title_prefix: String,
    pub app_id: Option<String>,
    pub decoration_mode: Option<DecorationMode>,
    window_geometry: WindowGeometryTracker,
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
        {
            let surface = surfaces.get(&surface_id).location(loc!())?;
            if matches!(surface.role, Some(Role::XdgToplevel(_))) {
                return Ok(());
            }
            if surface.role.is_some() {
                bail!("surface {surface_id:?} already has a non-toplevel role");
            }
        }
        let toplevel_state = surface_state.xdg_toplevel().location(loc!())?;
        let desired_parent = toplevel_state.parent.filter(|&id| id != surface_id);
        let parent_window = desired_parent.and_then(|id| {
            surfaces
                .get(&id)
                .and_then(|s| s.xdg_toplevel().ok())
                .map(|t| t.local_window.clone())
        });
        let applied_parent = parent_window.as_ref().and(desired_parent);

        let local_surface = surfaces
            .get_mut(&surface_id)
            .location(loc!())?
            .local_surface
            .take()
            .location(loc!())?;

        let local_window =
            xdg_shell_state.create_window(local_surface, WindowDecorations::ServerDefault, qh);

        if let Some(parent_window) = &parent_window {
            local_window.set_parent(Some(parent_window));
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
            resize_pacer: DragResizePacer::default(),
            parent: applied_parent,
            title: None,
            title_prefix: title_prefix.to_owned(),
            app_id: None,
            decoration_mode: None,
            window_geometry: WindowGeometryTracker::default(),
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

    pub(crate) fn flush_pending_window_geometry(&mut self) {
        if self.configured {
            self.window_geometry.flush(self.local_window.xdg_surface());
        }
    }

    pub(crate) fn reset_on_unmap(&mut self) {
        self.configured = false;
        self.window_geometry.reset();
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

    pub fn update(
        surface_state: SurfaceState,
        surface_id: WlSurfaceId,
        surfaces: &mut HashMap<WlSurfaceId, RemoteSurface>,
    ) -> Result<()> {
        let toplevel_state = surface_state
            .role
            .location(loc!())?
            .into_xdg_toplevel()
            // The error type is the enum. :(
            .map_err(|_| anyhow!("role wasn't xdg toplevel"))
            .location(loc!())?;

        let desired_parent = toplevel_state.parent.filter(|&id| id != surface_id);
        let current_parent = surfaces
            .get(&surface_id)
            .location(loc!())?
            .xdg_toplevel()
            .location(loc!())?
            .parent;
        let parent_update = if current_parent != desired_parent {
            let parent_window = desired_parent.and_then(|id| {
                surfaces
                    .get(&id)
                    .and_then(|s| s.xdg_toplevel().ok())
                    .map(|t| t.local_window.clone())
            });
            (desired_parent.is_none() || parent_window.is_some())
                .then_some((parent_window.as_ref().and(desired_parent), parent_window))
        } else {
            None
        };

        let remote_toplevel = surfaces
            .get_mut(&surface_id)
            .location(loc!())?
            .role
            .as_mut()
            .location(loc!())?
            .as_xdg_toplevel_mut()
            .location(loc!())?;

        if let Some((applied_parent, parent_window)) = parent_update {
            remote_toplevel
                .local_window
                .set_parent(parent_window.as_ref());
            remote_toplevel.parent = applied_parent;
        }

        if let Some(xdg_surface_state) = &surface_state.xdg_surface_state {
            if let Some(window_geometry) = xdg_surface_state.window_geometry {
                remote_toplevel.window_geometry.stage_valid(window_geometry);
            }
            let (min_size, max_size) =
                sanitize_xdg_size_bounds(xdg_surface_state.min_size, xdg_surface_state.max_size);
            remote_toplevel.set_max_size(max_size);
            remote_toplevel.set_min_size(min_size);
        }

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
        Self::update(surface_state, surface_id, surfaces)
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
    window_geometry: WindowGeometryTracker,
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
        {
            let surface = surfaces.get(&surface_id).location(loc!())?;
            if matches!(surface.role, Some(Role::XdgPopup(_))) {
                return Ok(());
            }
            if surface.role.is_some() {
                bail!("surface {surface_id:?} already has a non-popup role");
            }
        }
        let popup_state = surface_state.xdg_popup().location(loc!())?;

        let parent = surfaces
            .get(&popup_state.parent_surface_id)
            .location(loc!())?
            .xdg_surface()
            .with_context(loc!(), || {
                format!(
                    "Popup parent {:?} has no xdg_surface role.",
                    popup_state.parent_surface_id
                )
            })?;

        let positioner =
            Self::new_positioner(xdg_shell_state, &popup_state.positioner).location(loc!())?;

        let local_surface = surfaces
            .get_mut(&surface_id)
            .location(loc!())?
            .local_surface
            .take()
            .location(loc!())?;

        let local_popup = popup::Popup::from_surface(
            Some(&parent),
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
            window_geometry: WindowGeometryTracker::default(),
            positioner: popup_state.positioner,
        };
        let surface = surfaces.get_mut(&surface_id).location(loc!())?;
        surface.role = Some(Role::XdgPopup(new_popup));
        Ok(())
    }

    pub(crate) fn flush_pending_window_geometry(&mut self) {
        if self.configured {
            self.window_geometry.flush(self.local_popup.xdg_surface());
        }
    }

    pub(crate) fn reset_on_unmap(&mut self) {
        self.configured = false;
        self.window_geometry.reset();
    }

    pub fn update(
        surface_state: SurfaceState,
        surface: &mut RemoteSurface,
        xdg_shell_state: &XdgShell,
    ) -> Result<()> {
        let remote_popup = surface.xdg_popup_mut().location(loc!())?;
        if let Some(xdg_surface_state) = surface_state.xdg_surface_state
            && let Some(window_geometry) = xdg_surface_state.window_geometry
        {
            remote_popup.window_geometry.stage_valid(window_geometry);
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

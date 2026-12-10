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

//! Canonical Wayland-specification host protocol oracle.
//!
//! Encodes the fatal protocol rules of `wayland.xml`, `xdg-shell.xml`,
//! `viewporter.xml`, and `xdg-session-management-v1.xml`, keyed directly to the
//! generated Wayland XML `<enum name="error">` variants, plus `wprs`
//! session-level invariants. Designed to be embedded directly inside
//! Stateright model states (`Clone + Eq + Hash`) and reused by stateful E2E
//! protocol monitors.

use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::collections::VecDeque;

use wayland_client::protocol::wl_subcompositor;
use wayland_client::protocol::wl_subsurface;
use wayland_client::protocol::wl_surface;
use wayland_protocols::wp::viewporter::client::wp_viewport;
use wayland_protocols::wp::viewporter::client::wp_viewporter;
use wayland_protocols::xdg::shell::client::xdg_popup;
use wayland_protocols::xdg::shell::client::xdg_surface;
use wayland_protocols::xdg::shell::client::xdg_toplevel;
use wayland_protocols::xdg::shell::client::xdg_wm_base;
use wprsc::xdg_session_protocol::client::xdg_session_manager_v1;
use wprsc::xdg_session_protocol::client::xdg_session_v1;

#[cfg(test)]
#[path = "wayland_oracle_tests.rs"]
mod tests;

/// Session- and `wprs`-level invariants checked alongside fatal Wayland
/// protocol errors.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub enum SessionInvariantError {
    /// `xdg_surface.set_window_geometry` emitted before the surface was
    /// configured and mapped with a buffer.
    WindowGeometryWhileUnmapped { surface: u32 },
    /// Unbalanced seat `enter`/`leave` or focus targeting a destroyed surface.
    UnbalancedSeatFocus { device: SeatDevice, surface: u32 },
    /// Live host resource or grab remained active across disconnect/lock/sync.
    LeakedResource { kind: LeakedResourceKind },
    /// Frame-credit cap violated (`in_flight > max_in_flight`).
    FrameCreditOverflow {
        in_flight: usize,
        max_in_flight: usize,
    },
    /// Presentation timestamp moved backwards or preceded its frame callback.
    NonMonotonicPresentation { prev_ns: u64, next_ns: u64 },
    /// Committed frame or presentation callback remained unresolved at
    /// quiescence.
    WithheldCallbackOnQuiescence,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub enum SeatDevice {
    Keyboard,
    Pointer,
    Touch,
    TextInput,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub enum LeakedResourceKind {
    PointerConstraint,
    ShortcutsInhibitor,
    DndGrab,
    TextInputFocus,
    OrphanedHostWindow,
}

/// Fatal Wayland protocol or session-invariant violation detected by
/// [`WaylandHostOracle`].
///
/// Every Wayland protocol variant wraps the exact generated `<enum name="error">`
/// type from `wayland-client`, `wayland-protocols`, or
/// `wprsc::xdg_session_protocol`.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub enum WaylandHostError {
    WlSurface(wl_surface::Error),
    WlSubcompositor(wl_subcompositor::Error),
    WlSubsurface(wl_subsurface::Error),
    XdgWmBase(xdg_wm_base::Error),
    XdgSurface(xdg_surface::Error),
    XdgToplevel(xdg_toplevel::Error),
    XdgPopup(xdg_popup::Error),
    WpViewporter(wp_viewporter::Error),
    WpViewport(wp_viewport::Error),
    XdgSessionManager(xdg_session_manager_v1::Error),
    XdgSession(xdg_session_v1::Error),
    SessionInvariant(SessionInvariantError),
}

/// Surface buffer metadata attached to a `wl_surface` in [`WaylandHostOracle`].
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub struct BufferSpec {
    pub width: i32,
    pub height: i32,
}

/// `wp_viewport.set_source` rectangle stored in fixed-point `1/256` units so
/// fractional source sizes can be validated without floating-point hashing.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub struct ViewportSourceFixed {
    pub x256: i32,
    pub y256: i32,
    pub w256: i32,
    pub h256: i32,
}

/// `xdg_positioner` completeness inputs validated on `xdg_surface.get_popup`.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub struct PositionerSpec {
    pub width: i32,
    pub height: i32,
    pub anchor_w: i32,
    pub anchor_h: i32,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
enum SurfaceRole {
    Subsurface { parent: u32 },
    XdgSurface { role: Option<XdgRole> },
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
enum XdgRole {
    Toplevel {
        parent: Option<u32>,
        min_size: (i32, i32),
        max_size: (i32, i32),
        session_binding: Option<u32>,
    },
    Popup {
        parent: u32,
        grabbed: bool,
    },
}

#[derive(Debug, Clone, Eq, PartialEq, Hash)]
struct HostSurface {
    role: Option<SurfaceRole>,
    scale: i32,
    transform: i32,
    pending_buffer: Option<Option<BufferSpec>>,
    committed_buffer: Option<BufferSpec>,
    has_viewport: bool,
    viewport_source: Option<ViewportSourceFixed>,
    viewport_dest: Option<(i32, i32)>,
    pending_configure_serials: VecDeque<u32>,
    initial_commit_done: bool,
    acked_initial_configure: bool,
    mapped: bool,
    pending_window_geometry: Option<(i32, i32, i32, i32)>,
    subsurface_children: BTreeSet<u32>,
}

impl Default for HostSurface {
    fn default() -> Self {
        Self {
            role: None,
            scale: 1,
            transform: 0,
            pending_buffer: None,
            committed_buffer: None,
            has_viewport: false,
            viewport_source: None,
            viewport_dest: None,
            pending_configure_serials: VecDeque::new(),
            initial_commit_done: false,
            acked_initial_configure: false,
            mapped: false,
            pending_window_geometry: None,
            subsurface_children: BTreeSet::new(),
        }
    }
}

#[derive(Debug, Default, Clone, Eq, PartialEq, Hash)]
struct HostSession {
    /// Live `name_id -> toplevel_surface_id` bindings inside this session.
    toplevel_names: BTreeMap<u32, u32>,
}

/// Stateful host-compositor protocol oracle enforcing `wayland.xml`,
/// `xdg-shell.xml`, `viewporter.xml`, and `xdg-session-management-v1.xml`.
#[derive(Debug, Default, Clone, Eq, PartialEq, Hash)]
pub struct WaylandHostOracle {
    surfaces: BTreeMap<u32, HostSurface>,
    /// Live `wp_viewport` IDs mapped to their target `wl_surface` ID (retained
    /// even after `wl_surface.destroy` so post-destroy calls trigger `NoSurface`).
    viewports: BTreeMap<u32, u32>,
    /// Live `xdg_session_v1` IDs keyed by session name/ID.
    sessions: BTreeMap<u32, HostSession>,
    /// Persisted toplevel names per session ID (retained across `destroy_session`
    /// until `remove_session` or `session_remove_toplevel`).
    persisted_sessions: BTreeMap<u32, BTreeSet<u32>>,
    /// Active grabbing popup stack in LIFO order (topmost is `last()`).
    popup_grab_stack: Vec<u32>,
    /// Balanced seat focus state (`keyboard`, `pointer`).
    keyboard_focus: Option<u32>,
    pointer_focus: Option<u32>,
    first_error: Option<WaylandHostError>,
}

impl WaylandHostOracle {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn first_error(&self) -> Option<WaylandHostError> {
        self.first_error
    }

    pub fn live_surface_count(&self) -> usize {
        self.surfaces.len()
    }

    pub fn live_toplevel_count(&self) -> usize {
        self.surfaces
            .values()
            .filter(|s| {
                matches!(
                    s.role,
                    Some(SurfaceRole::XdgSurface {
                        role: Some(XdgRole::Toplevel { .. })
                    })
                )
            })
            .count()
    }

    pub fn live_popup_count(&self) -> usize {
        self.surfaces
            .values()
            .filter(|s| {
                matches!(
                    s.role,
                    Some(SurfaceRole::XdgSurface {
                        role: Some(XdgRole::Popup { .. })
                    })
                )
            })
            .count()
    }

    pub fn live_subsurface_count(&self) -> usize {
        self.surfaces
            .values()
            .filter(|s| matches!(s.role, Some(SurfaceRole::Subsurface { .. })))
            .count()
    }

    pub fn live_viewport_count(&self) -> usize {
        self.viewports.len()
    }

    pub fn live_session_count(&self) -> usize {
        self.sessions.len()
    }

    pub fn popup_grab_depth(&self) -> usize {
        self.popup_grab_stack.len()
    }

    pub fn has_surface(&self, id: u32) -> bool {
        self.surfaces.contains_key(&id)
    }

    pub fn is_mapped(&self, id: u32) -> bool {
        self.surfaces.get(&id).is_some_and(|s| s.mapped)
    }

    pub fn keyboard_focus(&self) -> Option<u32> {
        self.keyboard_focus
    }

    pub fn pointer_focus(&self) -> Option<u32> {
        self.pointer_focus
    }

    fn fail(&mut self, err: WaylandHostError) -> Result<(), WaylandHostError> {
        if self.first_error.is_none() {
            self.first_error = Some(err);
        }
        Err(err)
    }

    pub fn create_surface(&mut self, id: u32) {
        self.surfaces.insert(id, HostSurface::default());
    }

    pub fn destroy_surface(&mut self, id: u32) -> Result<(), WaylandHostError> {
        let Some(surf) = self.surfaces.get(&id) else {
            return Ok(());
        };
        if surf.role.is_some() {
            return self.fail(WaylandHostError::WlSurface(
                wl_surface::Error::DefunctRoleObject,
            ));
        }
        if self.keyboard_focus == Some(id) {
            self.keyboard_focus = None;
        }
        if self.pointer_focus == Some(id) {
            self.pointer_focus = None;
        }
        self.surfaces.remove(&id);
        Ok(())
    }

    /// Reaps a surface on implicit client socket disconnect (EOF) without
    /// treating unordered backend object destruction as a wire protocol error.
    pub fn force_remove_surface(&mut self, id: u32) {
        let Some(surf) = self.surfaces.remove(&id) else {
            return;
        };
        self.popup_grab_stack.retain(|&pid| pid != id);
        if self.keyboard_focus == Some(id) {
            self.keyboard_focus = None;
        }
        if self.pointer_focus == Some(id) {
            self.pointer_focus = None;
        }
        match surf.role {
            Some(SurfaceRole::Subsurface { parent }) => {
                if let Some(parent_surf) = self.surfaces.get_mut(&parent) {
                    parent_surf.subsurface_children.remove(&id);
                }
            },
            Some(SurfaceRole::XdgSurface {
                role:
                    Some(XdgRole::Toplevel {
                        session_binding: Some(session_id),
                        ..
                    }),
            }) => {
                if let Some(session) = self.sessions.get_mut(&session_id) {
                    session.toplevel_names.retain(|_, &mut sid| sid != id);
                }
            },
            _ => {},
        }
    }

    pub fn set_buffer_scale(&mut self, id: u32, scale: i32) -> Result<(), WaylandHostError> {
        if scale <= 0 {
            return self.fail(WaylandHostError::WlSurface(wl_surface::Error::InvalidScale));
        }
        if let Some(surf) = self.surfaces.get_mut(&id) {
            surf.scale = scale;
        }
        Ok(())
    }

    pub fn set_buffer_transform(
        &mut self,
        id: u32,
        transform: i32,
    ) -> Result<(), WaylandHostError> {
        if !(0..=7).contains(&transform) {
            return self.fail(WaylandHostError::WlSurface(
                wl_surface::Error::InvalidTransform,
            ));
        }
        if let Some(surf) = self.surfaces.get_mut(&id) {
            surf.transform = transform;
        }
        Ok(())
    }

    pub fn attach(
        &mut self,
        id: u32,
        buffer: Option<BufferSpec>,
        dx: i32,
        dy: i32,
        surface_v5: bool,
    ) -> Result<(), WaylandHostError> {
        if surface_v5 && (dx != 0 || dy != 0) {
            return self.fail(WaylandHostError::WlSurface(
                wl_surface::Error::InvalidOffset,
            ));
        }
        if let Some(surf) = self.surfaces.get_mut(&id) {
            surf.pending_buffer = Some(buffer);
        }
        Ok(())
    }

    pub fn get_subsurface(&mut self, id: u32, parent: u32) -> Result<(), WaylandHostError> {
        if !self.surfaces.contains_key(&parent) {
            return self.fail(WaylandHostError::WlSubcompositor(
                wl_subcompositor::Error::BadParent,
            ));
        }
        if id == parent || !self.surfaces.contains_key(&id) {
            return self.fail(WaylandHostError::WlSubcompositor(
                wl_subcompositor::Error::BadSurface,
            ));
        }
        if self.surfaces[&id].role.is_some() || self.is_subsurface_ancestor(id, parent) {
            return self.fail(WaylandHostError::WlSubcompositor(
                wl_subcompositor::Error::BadSurface,
            ));
        }
        self.surfaces.get_mut(&id).unwrap().role = Some(SurfaceRole::Subsurface { parent });
        self.surfaces
            .get_mut(&parent)
            .unwrap()
            .subsurface_children
            .insert(id);
        Ok(())
    }

    pub fn place_subsurface(&mut self, id: u32, sibling: u32) -> Result<(), WaylandHostError> {
        let Some(SurfaceRole::Subsurface { parent }) = self.surfaces.get(&id).and_then(|s| s.role)
        else {
            return self.fail(WaylandHostError::WlSubsurface(
                wl_subsurface::Error::BadSurface,
            ));
        };
        let valid = sibling == parent
            || self
                .surfaces
                .get(&parent)
                .is_some_and(|p| p.subsurface_children.contains(&sibling));
        if !valid {
            return self.fail(WaylandHostError::WlSubsurface(
                wl_subsurface::Error::BadSurface,
            ));
        }
        Ok(())
    }

    pub fn destroy_subsurface(&mut self, id: u32) -> Result<(), WaylandHostError> {
        let Some(SurfaceRole::Subsurface { parent }) = self.surfaces.get(&id).and_then(|s| s.role)
        else {
            return Ok(());
        };
        if let Some(surf) = self.surfaces.get_mut(&id) {
            surf.role = None;
        }
        if let Some(parent_surf) = self.surfaces.get_mut(&parent) {
            parent_surf.subsurface_children.remove(&id);
        }
        Ok(())
    }

    pub fn get_xdg_surface(&mut self, id: u32) -> Result<(), WaylandHostError> {
        let Some(surf) = self.surfaces.get_mut(&id) else {
            return Ok(());
        };
        if surf.role.is_some() {
            return self.fail(WaylandHostError::XdgWmBase(xdg_wm_base::Error::Role));
        }
        surf.role = Some(SurfaceRole::XdgSurface { role: None });
        Ok(())
    }

    pub fn destroy_xdg_wm_base(&mut self) -> Result<(), WaylandHostError> {
        let has_live_xdg = self
            .surfaces
            .values()
            .any(|s| matches!(s.role, Some(SurfaceRole::XdgSurface { .. })));
        if has_live_xdg {
            return self.fail(WaylandHostError::XdgWmBase(
                xdg_wm_base::Error::DefunctSurfaces,
            ));
        }
        Ok(())
    }

    pub fn destroy_xdg_surface(&mut self, id: u32) -> Result<(), WaylandHostError> {
        let Some(surf) = self.surfaces.get_mut(&id) else {
            return Ok(());
        };
        match surf.role {
            Some(SurfaceRole::XdgSurface { role: Some(_) }) => {
                return self.fail(WaylandHostError::XdgSurface(
                    xdg_surface::Error::DefunctRoleObject,
                ));
            },
            Some(SurfaceRole::XdgSurface { role: None }) => {
                surf.role = None;
                surf.pending_configure_serials.clear();
                surf.initial_commit_done = false;
                surf.acked_initial_configure = false;
                surf.mapped = false;
            },
            _ => {},
        }
        Ok(())
    }

    pub fn get_toplevel(&mut self, id: u32) -> Result<(), WaylandHostError> {
        let Some(surf) = self.surfaces.get_mut(&id) else {
            return Ok(());
        };
        match surf.role {
            Some(SurfaceRole::XdgSurface { role: None }) => {
                surf.role = Some(SurfaceRole::XdgSurface {
                    role: Some(XdgRole::Toplevel {
                        parent: None,
                        min_size: (0, 0),
                        max_size: (0, 0),
                        session_binding: None,
                    }),
                });
                Ok(())
            },
            Some(SurfaceRole::XdgSurface { role: Some(_) }) => self.fail(
                WaylandHostError::XdgSurface(xdg_surface::Error::AlreadyConstructed),
            ),
            _ => self.fail(WaylandHostError::XdgWmBase(xdg_wm_base::Error::Role)),
        }
    }

    pub fn destroy_toplevel(&mut self, id: u32) -> Result<(), WaylandHostError> {
        if self.has_child_popup(id) {
            return self.fail(WaylandHostError::XdgWmBase(
                xdg_wm_base::Error::NotTheTopmostPopup,
            ));
        }
        let session_binding = match self.surfaces.get(&id).and_then(|s| s.role) {
            Some(SurfaceRole::XdgSurface {
                role:
                    Some(XdgRole::Toplevel {
                        session_binding, ..
                    }),
            }) => session_binding,
            _ => return Ok(()),
        };
        if let Some(session_id) = session_binding
            && let Some(session) = self.sessions.get_mut(&session_id)
        {
            session.toplevel_names.retain(|_, &mut sid| sid != id);
        }
        if let Some(surf) = self.surfaces.get_mut(&id) {
            surf.role = Some(SurfaceRole::XdgSurface { role: None });
            surf.mapped = false;
            surf.initial_commit_done = false;
            surf.acked_initial_configure = false;
        }
        Ok(())
    }

    pub fn set_toplevel_parent(
        &mut self,
        id: u32,
        parent: Option<u32>,
    ) -> Result<(), WaylandHostError> {
        if let Some(p) = parent {
            let valid_parent = p != id
                && matches!(
                    self.surfaces.get(&p).and_then(|s| s.role),
                    Some(SurfaceRole::XdgSurface {
                        role: Some(XdgRole::Toplevel { .. })
                    })
                )
                && !self.is_toplevel_ancestor(id, p);
            if !valid_parent {
                return self.fail(WaylandHostError::XdgToplevel(
                    xdg_toplevel::Error::InvalidParent,
                ));
            }
        }
        if let Some(SurfaceRole::XdgSurface {
            role: Some(XdgRole::Toplevel { parent: slot, .. }),
        }) = self.surfaces.get_mut(&id).and_then(|s| s.role.as_mut())
        {
            *slot = parent;
        }
        Ok(())
    }

    pub fn set_toplevel_min_size(
        &mut self,
        id: u32,
        width: i32,
        height: i32,
    ) -> Result<(), WaylandHostError> {
        if width < 0 || height < 0 {
            return self.fail(WaylandHostError::XdgToplevel(
                xdg_toplevel::Error::InvalidSize,
            ));
        }
        if let Some(SurfaceRole::XdgSurface {
            role: Some(XdgRole::Toplevel { min_size, .. }),
        }) = self.surfaces.get_mut(&id).and_then(|s| s.role.as_mut())
        {
            *min_size = (width, height);
        }
        Ok(())
    }

    pub fn set_toplevel_max_size(
        &mut self,
        id: u32,
        width: i32,
        height: i32,
    ) -> Result<(), WaylandHostError> {
        if width < 0 || height < 0 {
            return self.fail(WaylandHostError::XdgToplevel(
                xdg_toplevel::Error::InvalidSize,
            ));
        }
        if let Some(SurfaceRole::XdgSurface {
            role: Some(XdgRole::Toplevel { max_size, .. }),
        }) = self.surfaces.get_mut(&id).and_then(|s| s.role.as_mut())
        {
            *max_size = (width, height);
        }
        Ok(())
    }

    pub fn set_toplevel_min_max_size(
        &mut self,
        id: u32,
        min_size: (i32, i32),
        max_size: (i32, i32),
    ) -> Result<(), WaylandHostError> {
        self.set_toplevel_min_size(id, min_size.0, min_size.1)?;
        self.set_toplevel_max_size(id, max_size.0, max_size.1)
    }

    pub fn toplevel_resize(&mut self, edge: u32) -> Result<(), WaylandHostError> {
        const VALID_EDGES: [u32; 9] = [0, 1, 2, 4, 5, 6, 8, 9, 10];
        if !VALID_EDGES.contains(&edge) {
            return self.fail(WaylandHostError::XdgToplevel(
                xdg_toplevel::Error::InvalidResizeEdge,
            ));
        }
        Ok(())
    }

    pub fn get_popup(
        &mut self,
        id: u32,
        parent: u32,
        positioner: PositionerSpec,
    ) -> Result<(), WaylandHostError> {
        if positioner.width <= 0
            || positioner.height <= 0
            || positioner.anchor_w <= 0
            || positioner.anchor_h <= 0
        {
            return self.fail(WaylandHostError::XdgWmBase(
                xdg_wm_base::Error::InvalidPositioner,
            ));
        }
        let valid_parent = parent != id
            && matches!(
                self.surfaces.get(&parent).and_then(|s| s.role),
                Some(SurfaceRole::XdgSurface { role: Some(_) })
            );
        if !valid_parent {
            return self.fail(WaylandHostError::XdgWmBase(
                xdg_wm_base::Error::InvalidPopupParent,
            ));
        }
        let Some(surf) = self.surfaces.get_mut(&id) else {
            return Ok(());
        };
        match surf.role {
            Some(SurfaceRole::XdgSurface { role: None }) => {
                surf.role = Some(SurfaceRole::XdgSurface {
                    role: Some(XdgRole::Popup {
                        parent,
                        grabbed: false,
                    }),
                });
                Ok(())
            },
            Some(SurfaceRole::XdgSurface { role: Some(_) }) => self.fail(
                WaylandHostError::XdgSurface(xdg_surface::Error::AlreadyConstructed),
            ),
            _ => self.fail(WaylandHostError::XdgWmBase(xdg_wm_base::Error::Role)),
        }
    }

    pub fn popup_grab(&mut self, id: u32) -> Result<(), WaylandHostError> {
        let Some(surf) = self.surfaces.get(&id) else {
            return Ok(());
        };
        let Some(SurfaceRole::XdgSurface {
            role: Some(XdgRole::Popup { parent, grabbed }),
        }) = surf.role
        else {
            return self.fail(WaylandHostError::XdgPopup(xdg_popup::Error::InvalidGrab));
        };
        if surf.mapped || grabbed {
            return self.fail(WaylandHostError::XdgPopup(xdg_popup::Error::InvalidGrab));
        }
        if let Some(&top) = self.popup_grab_stack.last()
            && parent != top
        {
            return self.fail(WaylandHostError::XdgPopup(xdg_popup::Error::InvalidGrab));
        }
        if let Some(SurfaceRole::XdgSurface {
            role: Some(XdgRole::Popup { grabbed, .. }),
        }) = self.surfaces.get_mut(&id).and_then(|s| s.role.as_mut())
        {
            *grabbed = true;
        }
        self.popup_grab_stack.push(id);
        Ok(())
    }

    pub fn popup_reposition(
        &mut self,
        id: u32,
        positioner: PositionerSpec,
    ) -> Result<(), WaylandHostError> {
        if positioner.width <= 0
            || positioner.height <= 0
            || positioner.anchor_w <= 0
            || positioner.anchor_h <= 0
        {
            return self.fail(WaylandHostError::XdgWmBase(
                xdg_wm_base::Error::InvalidPositioner,
            ));
        }
        if !matches!(
            self.surfaces.get(&id).and_then(|s| s.role),
            Some(SurfaceRole::XdgSurface {
                role: Some(XdgRole::Popup { .. })
            })
        ) {
            return self.fail(WaylandHostError::XdgSurface(
                xdg_surface::Error::NotConstructed,
            ));
        }
        Ok(())
    }

    pub fn destroy_popup(&mut self, id: u32) -> Result<(), WaylandHostError> {
        if self.has_child_popup(id) {
            return self.fail(WaylandHostError::XdgWmBase(
                xdg_wm_base::Error::NotTheTopmostPopup,
            ));
        }
        if let Some(&top) = self.popup_grab_stack.last() {
            if top == id {
                self.popup_grab_stack.pop();
            } else if self.popup_grab_stack.contains(&id) {
                return self.fail(WaylandHostError::XdgWmBase(
                    xdg_wm_base::Error::NotTheTopmostPopup,
                ));
            }
        }
        if let Some(surf) = self.surfaces.get_mut(&id)
            && matches!(
                surf.role,
                Some(SurfaceRole::XdgSurface {
                    role: Some(XdgRole::Popup { .. })
                })
            )
        {
            surf.role = Some(SurfaceRole::XdgSurface { role: None });
            surf.mapped = false;
            surf.initial_commit_done = false;
            surf.acked_initial_configure = false;
        }
        Ok(())
    }

    /// Host compositor sends `xdg_surface.configure(serial)`.
    pub fn send_xdg_configure(&mut self, id: u32, serial: u32) {
        if let Some(surf) = self.surfaces.get_mut(&id) {
            surf.pending_configure_serials.push_back(serial);
        }
    }

    pub fn ack_configure(&mut self, id: u32, serial: u32) -> Result<(), WaylandHostError> {
        let Some(surf) = self.surfaces.get_mut(&id) else {
            return Ok(());
        };
        if !matches!(surf.role, Some(SurfaceRole::XdgSurface { role: Some(_) })) {
            return self.fail(WaylandHostError::XdgSurface(
                xdg_surface::Error::NotConstructed,
            ));
        }
        let Some(pos) = surf
            .pending_configure_serials
            .iter()
            .position(|&s| s == serial)
        else {
            return self.fail(WaylandHostError::XdgSurface(
                xdg_surface::Error::InvalidSerial,
            ));
        };
        surf.pending_configure_serials.drain(..=pos);
        surf.acked_initial_configure = true;
        Ok(())
    }

    pub fn set_window_geometry(
        &mut self,
        id: u32,
        x: i32,
        y: i32,
        w: i32,
        h: i32,
    ) -> Result<(), WaylandHostError> {
        let Some(surf) = self.surfaces.get_mut(&id) else {
            return Ok(());
        };
        if !matches!(surf.role, Some(SurfaceRole::XdgSurface { role: Some(_) })) {
            return self.fail(WaylandHostError::XdgSurface(
                xdg_surface::Error::NotConstructed,
            ));
        }
        if w <= 0 || h <= 0 {
            return self.fail(WaylandHostError::XdgSurface(
                xdg_surface::Error::InvalidSize,
            ));
        }
        let will_have_buffer = match surf.pending_buffer {
            Some(buf) => buf.is_some(),
            None => surf.committed_buffer.is_some(),
        };
        if !surf.acked_initial_configure || !will_have_buffer {
            return self.fail(WaylandHostError::SessionInvariant(
                SessionInvariantError::WindowGeometryWhileUnmapped { surface: id },
            ));
        }
        surf.pending_window_geometry = Some((x, y, w, h));
        Ok(())
    }

    pub fn get_viewport(
        &mut self,
        viewport_id: u32,
        surface_id: u32,
    ) -> Result<(), WaylandHostError> {
        let Some(surf) = self.surfaces.get_mut(&surface_id) else {
            return Ok(());
        };
        if surf.has_viewport {
            return self.fail(WaylandHostError::WpViewporter(
                wp_viewporter::Error::ViewportExists,
            ));
        }
        surf.has_viewport = true;
        self.viewports.insert(viewport_id, surface_id);
        Ok(())
    }

    pub fn destroy_viewport(&mut self, viewport_id: u32) {
        if let Some(surface_id) = self.viewports.remove(&viewport_id)
            && let Some(surf) = self.surfaces.get_mut(&surface_id)
        {
            surf.has_viewport = false;
            surf.viewport_source = None;
            surf.viewport_dest = None;
        }
    }

    pub fn viewport_set_source(
        &mut self,
        viewport_id: u32,
        src: Option<ViewportSourceFixed>,
    ) -> Result<(), WaylandHostError> {
        let Some(&surface_id) = self.viewports.get(&viewport_id) else {
            return Ok(());
        };
        let Some(surf) = self.surfaces.get_mut(&surface_id) else {
            return self.fail(WaylandHostError::WpViewport(wp_viewport::Error::NoSurface));
        };
        if let Some(s) = src
            && (s.x256 < 0 || s.y256 < 0 || s.w256 <= 0 || s.h256 <= 0)
        {
            return self.fail(WaylandHostError::WpViewport(wp_viewport::Error::BadValue));
        }
        surf.viewport_source = src;
        Ok(())
    }

    pub fn viewport_set_destination(
        &mut self,
        viewport_id: u32,
        dest: Option<(i32, i32)>,
    ) -> Result<(), WaylandHostError> {
        let Some(&surface_id) = self.viewports.get(&viewport_id) else {
            return Ok(());
        };
        let Some(surf) = self.surfaces.get_mut(&surface_id) else {
            return self.fail(WaylandHostError::WpViewport(wp_viewport::Error::NoSurface));
        };
        if let Some((w, h)) = dest
            && (w <= 0 || h <= 0)
        {
            return self.fail(WaylandHostError::WpViewport(wp_viewport::Error::BadValue));
        }
        surf.viewport_dest = dest;
        Ok(())
    }

    pub fn get_session(&mut self, session_id: u32) -> Result<(), WaylandHostError> {
        self.get_session_checked(session_id, true, true)
    }

    pub fn get_session_checked(
        &mut self,
        session_id: u32,
        valid_reason: bool,
        valid_session_id: bool,
    ) -> Result<(), WaylandHostError> {
        if !valid_reason {
            return self.fail(WaylandHostError::XdgSessionManager(
                xdg_session_manager_v1::Error::InvalidReason,
            ));
        }
        if !valid_session_id {
            return self.fail(WaylandHostError::XdgSessionManager(
                xdg_session_manager_v1::Error::InvalidSessionId,
            ));
        }
        if self.sessions.contains_key(&session_id) {
            return self.fail(WaylandHostError::XdgSessionManager(
                xdg_session_manager_v1::Error::InUse,
            ));
        }
        self.sessions.insert(session_id, HostSession::default());
        self.persisted_sessions.entry(session_id).or_default();
        Ok(())
    }

    pub fn seed_persisted_session_name(&mut self, session_id: u32, name_id: u32) {
        if name_id != 0 {
            self.persisted_sessions
                .entry(session_id)
                .or_default()
                .insert(name_id);
        }
    }

    pub fn destroy_session(&mut self, session_id: u32) {
        self.sessions.remove(&session_id);
        for surf in self.surfaces.values_mut() {
            if let Some(SurfaceRole::XdgSurface {
                role:
                    Some(XdgRole::Toplevel {
                        session_binding, ..
                    }),
            }) = &mut surf.role
                && *session_binding == Some(session_id)
            {
                *session_binding = None;
            }
        }
    }

    pub fn remove_session(&mut self, session_id: u32) {
        self.persisted_sessions.remove(&session_id);
        self.destroy_session(session_id);
    }

    fn session_bind_toplevel_impl(
        &mut self,
        session_id: u32,
        name_id: u32,
        surface_id: u32,
        is_restore: bool,
    ) -> Result<(), WaylandHostError> {
        if name_id == 0 {
            return self.fail(WaylandHostError::XdgSession(
                xdg_session_v1::Error::InvalidName,
            ));
        }
        let Some(surf) = self.surfaces.get(&surface_id) else {
            return Ok(());
        };
        let Some(SurfaceRole::XdgSurface {
            role: Some(XdgRole::Toplevel {
                session_binding, ..
            }),
        }) = surf.role
        else {
            return self.fail(WaylandHostError::XdgWmBase(xdg_wm_base::Error::Role));
        };
        if session_binding.is_some() {
            return self.fail(WaylandHostError::XdgSession(
                xdg_session_v1::Error::AlreadyAdded,
            ));
        }
        if is_restore && (surf.mapped || surf.initial_commit_done) {
            return self.fail(WaylandHostError::XdgSession(
                xdg_session_v1::Error::AlreadyMapped,
            ));
        }
        let persisted_conflict = !is_restore
            && self
                .persisted_sessions
                .get(&session_id)
                .is_some_and(|names| names.contains(&name_id));
        if let Some(session) = self.sessions.get_mut(&session_id) {
            if session.toplevel_names.contains_key(&name_id) || persisted_conflict {
                return self.fail(WaylandHostError::XdgSession(
                    xdg_session_v1::Error::NameInUse,
                ));
            }
            session.toplevel_names.insert(name_id, surface_id);
        } else if persisted_conflict {
            return self.fail(WaylandHostError::XdgSession(
                xdg_session_v1::Error::NameInUse,
            ));
        }
        self.persisted_sessions
            .entry(session_id)
            .or_default()
            .insert(name_id);
        if let Some(SurfaceRole::XdgSurface {
            role: Some(XdgRole::Toplevel {
                session_binding, ..
            }),
        }) = self
            .surfaces
            .get_mut(&surface_id)
            .and_then(|s| s.role.as_mut())
        {
            *session_binding = Some(session_id);
        }
        Ok(())
    }

    pub fn session_add_toplevel(
        &mut self,
        session_id: u32,
        name_id: u32,
        surface_id: u32,
    ) -> Result<(), WaylandHostError> {
        self.session_bind_toplevel_impl(session_id, name_id, surface_id, false)
    }

    pub fn session_restore_toplevel(
        &mut self,
        session_id: u32,
        name_id: u32,
        surface_id: u32,
    ) -> Result<(), WaylandHostError> {
        self.session_bind_toplevel_impl(session_id, name_id, surface_id, true)
    }

    pub fn session_bind_toplevel(
        &mut self,
        session_id: u32,
        name_id: u32,
        surface_id: u32,
    ) -> Result<(), WaylandHostError> {
        self.session_restore_toplevel(session_id, name_id, surface_id)
    }

    pub fn session_unbind_toplevel(&mut self, surface_id: u32) {
        let session_binding = match self
            .surfaces
            .get_mut(&surface_id)
            .and_then(|s| s.role.as_mut())
        {
            Some(SurfaceRole::XdgSurface {
                role:
                    Some(XdgRole::Toplevel {
                        session_binding, ..
                    }),
            }) => session_binding.take(),
            _ => None,
        };
        if let Some(session_id) = session_binding
            && let Some(session) = self.sessions.get_mut(&session_id)
        {
            session
                .toplevel_names
                .retain(|_, &mut sid| sid != surface_id);
        }
    }

    pub fn session_remove_toplevel(&mut self, session_id: u32, name_id: u32) {
        if let Some(persisted) = self.persisted_sessions.get_mut(&session_id) {
            persisted.remove(&name_id);
        }
        let detached = self
            .sessions
            .get_mut(&session_id)
            .and_then(|session| session.toplevel_names.remove(&name_id));
        if let Some(surface_id) = detached
            && let Some(SurfaceRole::XdgSurface {
                role:
                    Some(XdgRole::Toplevel {
                        session_binding, ..
                    }),
            }) = self
                .surfaces
                .get_mut(&surface_id)
                .and_then(|s| s.role.as_mut())
            && *session_binding == Some(session_id)
        {
            *session_binding = None;
        }
    }

    pub fn session_rename_toplevel(
        &mut self,
        session_id: u32,
        surface_id: u32,
        new_name_id: u32,
    ) -> Result<(), WaylandHostError> {
        if new_name_id == 0 {
            return self.fail(WaylandHostError::XdgSession(
                xdg_session_v1::Error::InvalidName,
            ));
        }
        let old_name_id = self.sessions.get(&session_id).and_then(|session| {
            session
                .toplevel_names
                .iter()
                .find_map(|(&name, &sid)| (sid == surface_id).then_some(name))
        });
        let Some(old_name_id) = old_name_id else {
            return Ok(());
        };
        if old_name_id == new_name_id {
            return Ok(());
        }
        let active_conflict = self
            .sessions
            .get(&session_id)
            .is_some_and(|session| session.toplevel_names.contains_key(&new_name_id));
        let persisted_conflict = self
            .persisted_sessions
            .get(&session_id)
            .is_some_and(|names| names.contains(&new_name_id));
        if active_conflict || persisted_conflict {
            return self.fail(WaylandHostError::XdgSession(
                xdg_session_v1::Error::NameInUse,
            ));
        }
        if let Some(session) = self.sessions.get_mut(&session_id) {
            session.toplevel_names.remove(&old_name_id);
            session.toplevel_names.insert(new_name_id, surface_id);
        }
        if let Some(persisted) = self.persisted_sessions.get_mut(&session_id) {
            persisted.remove(&old_name_id);
            persisted.insert(new_name_id);
        }
        Ok(())
    }

    pub fn commit(&mut self, id: u32) -> Result<(), WaylandHostError> {
        let Some(surf) = self.surfaces.get_mut(&id) else {
            return Ok(());
        };
        if let Some(buf_opt) = surf.pending_buffer.take() {
            surf.committed_buffer = buf_opt;
        }
        let has_buffer = surf.committed_buffer.is_some();

        surf.initial_commit_done = true;

        if let Some(SurfaceRole::XdgSurface { role: Some(role) }) = surf.role {
            if has_buffer && !surf.acked_initial_configure {
                return self.fail(WaylandHostError::XdgSurface(
                    xdg_surface::Error::UnconfiguredBuffer,
                ));
            }
            if let XdgRole::Toplevel {
                min_size, max_size, ..
            } = role
                && ((max_size.0 > 0 && min_size.0 > max_size.0)
                    || (max_size.1 > 0 && min_size.1 > max_size.1))
            {
                return self.fail(WaylandHostError::XdgWmBase(
                    xdg_wm_base::Error::InvalidSurfaceState,
                ));
            }
            let was_mapped = surf.mapped;
            if has_buffer {
                surf.mapped = true;
            } else if was_mapped {
                surf.mapped = false;
                surf.acked_initial_configure = false;
                if let Some(SurfaceRole::XdgSurface {
                    role:
                        Some(XdgRole::Toplevel {
                            min_size, max_size, ..
                        }),
                }) = &mut surf.role
                {
                    *min_size = (0, 0);
                    *max_size = (0, 0);
                }
            }
        }

        if let Some(buf) = surf.committed_buffer {
            if surf.viewport_dest.is_none()
                && surf.viewport_source.is_none()
                && (buf.width % surf.scale != 0 || buf.height % surf.scale != 0)
            {
                return self.fail(WaylandHostError::WlSurface(wl_surface::Error::InvalidSize));
            }
            if let Some(src) = surf.viewport_source {
                if surf.viewport_dest.is_none() && (src.w256 % 256 != 0 || src.h256 % 256 != 0) {
                    return self.fail(WaylandHostError::WpViewport(wp_viewport::Error::BadSize));
                }
                let (logical_w, logical_h) = if surf.transform % 2 == 1 {
                    (buf.height, buf.width)
                } else {
                    (buf.width, buf.height)
                };
                let max_w256 = (i64::from(logical_w) * 256) / i64::from(surf.scale);
                let max_h256 = (i64::from(logical_h) * 256) / i64::from(surf.scale);
                if i64::from(src.x256) + i64::from(src.w256) > max_w256
                    || i64::from(src.y256) + i64::from(src.h256) > max_h256
                {
                    return self.fail(WaylandHostError::WpViewport(
                        wp_viewport::Error::OutOfBuffer,
                    ));
                }
            }
        }
        surf.pending_window_geometry = None;
        Ok(())
    }

    pub fn seat_keyboard_enter(&mut self, id: u32) -> Result<(), WaylandHostError> {
        if !self.surfaces.contains_key(&id) || self.keyboard_focus.is_some() {
            return self.fail(WaylandHostError::SessionInvariant(
                SessionInvariantError::UnbalancedSeatFocus {
                    device: SeatDevice::Keyboard,
                    surface: id,
                },
            ));
        }
        self.keyboard_focus = Some(id);
        Ok(())
    }

    pub fn seat_keyboard_leave(&mut self, id: u32) -> Result<(), WaylandHostError> {
        if self.keyboard_focus != Some(id) {
            return self.fail(WaylandHostError::SessionInvariant(
                SessionInvariantError::UnbalancedSeatFocus {
                    device: SeatDevice::Keyboard,
                    surface: id,
                },
            ));
        }
        self.keyboard_focus = None;
        Ok(())
    }

    pub fn seat_pointer_enter(&mut self, id: u32) -> Result<(), WaylandHostError> {
        if !self.surfaces.contains_key(&id) || self.pointer_focus.is_some() {
            return self.fail(WaylandHostError::SessionInvariant(
                SessionInvariantError::UnbalancedSeatFocus {
                    device: SeatDevice::Pointer,
                    surface: id,
                },
            ));
        }
        self.pointer_focus = Some(id);
        Ok(())
    }

    pub fn seat_pointer_leave(&mut self, id: u32) -> Result<(), WaylandHostError> {
        if self.pointer_focus != Some(id) {
            return self.fail(WaylandHostError::SessionInvariant(
                SessionInvariantError::UnbalancedSeatFocus {
                    device: SeatDevice::Pointer,
                    surface: id,
                },
            ));
        }
        self.pointer_focus = None;
        Ok(())
    }

    fn is_subsurface_ancestor(&self, ancestor: u32, mut node: u32) -> bool {
        for _ in 0..=self.surfaces.len() {
            if node == ancestor {
                return true;
            }
            let Some(SurfaceRole::Subsurface { parent }) =
                self.surfaces.get(&node).and_then(|s| s.role)
            else {
                return false;
            };
            node = parent;
        }
        false
    }

    fn is_toplevel_ancestor(&self, ancestor: u32, mut node: u32) -> bool {
        for _ in 0..=self.surfaces.len() {
            if node == ancestor {
                return true;
            }
            let Some(SurfaceRole::XdgSurface {
                role:
                    Some(XdgRole::Toplevel {
                        parent: Some(parent),
                        ..
                    }),
            }) = self.surfaces.get(&node).and_then(|s| s.role)
            else {
                return false;
            };
            node = parent;
        }
        false
    }

    fn has_child_popup(&self, parent_id: u32) -> bool {
        self.surfaces.values().any(|s| {
            matches!(
                s.role,
                Some(SurfaceRole::XdgSurface {
                    role: Some(XdgRole::Popup { parent, .. })
                }) if parent == parent_id
            )
        })
    }
}

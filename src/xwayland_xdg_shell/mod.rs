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
use std::collections::HashSet;
use std::ffi::OsStr;
use std::sync::Arc;

use bimap::BiMap;
use calloop::PostAction;
use calloop::RegistrationToken;
use smithay::backend::input::InputTime;
use smithay::backend::input::KeyState as SmithayKeyState;
use smithay::input::keyboard::FilterResult;
use smithay::input::keyboard::KeysymHandle;
use smithay::input::keyboard::ModifiersState;
use smithay::output::Output;
use smithay::reexports::calloop::LoopHandle;
use smithay::reexports::wayland_server::DisplayHandle;
use smithay::reexports::wayland_server::Resource;
use smithay::reexports::wayland_server::backend::ObjectId as CompositorObjectId;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface as CompositorWlSurface;
use smithay::utils::Rectangle;
use smithay::utils::SERIAL_COUNTER;
use smithay::utils::Serial;
use smithay::xwayland::X11Surface;
use smithay::xwayland::xwm::WmWindowType;
use smithay_client_toolkit::compositor::CompositorState;
use smithay_client_toolkit::compositor::Surface;
use smithay_client_toolkit::compositor::SurfaceData;
use smithay_client_toolkit::output::OutputData;
use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::QueueHandle;
use smithay_client_toolkit::reexports::client::backend::ObjectId as ClientObjectId;
use smithay_client_toolkit::reexports::client::globals::GlobalList;
use smithay_client_toolkit::reexports::client::protocol::wl_output::Transform as SctkTransform;
use smithay_client_toolkit::reexports::client::protocol::wl_surface::WlSurface as ClientWlSurface;
use smithay_client_toolkit::shell::WaylandSurface;
use smithay_client_toolkit::shell::xdg::XdgShell;
use smithay_client_toolkit::shm::Shm;
use smithay_client_toolkit::subcompositor::SubcompositorState;
use tracing::Span;

use crate::args;
use crate::client_utils::FrameDamage;
use crate::client_utils::HostRegistryTeardown;
use crate::compositor_utils;
use crate::pipe_pump::PipePump;
use crate::pipe_pump::PipePumpHost;
use crate::prelude::*;
use crate::serialization::wayland::KeyState;
use crate::serialization::wayland::Region;
use crate::systemd::SystemdNotifier;
use crate::xwayland_xdg_shell::client::XWaylandSubSurface;

pub mod client;
pub mod compositor;
pub mod decoration;
pub mod dnd;
#[cfg(test)]
#[path = "fixes_tests.rs"]
mod fixes_tests;
pub(crate) mod keyboard_grab;
pub mod reconnect;
pub(crate) mod shape;
#[cfg(test)]
mod tests;
pub mod wmname;
pub mod xwayland;

use client::Role;
use client::XWaylandBuffer;
use client::XWaylandXdgPopup;
use client::XWaylandXdgToplevel;
use client::XwaylandClientState;
use compositor::DecorationBehavior;
use compositor::WprsCompositorState;
use compositor::X11Parent;
use compositor::XwaylandOptions;
use keyboard_grab::OuterKeyboardShortcutsInhibitor;
use keyboard_grab::XWaylandKeyboardGrabBridge;
use reconnect::OuterReconnectDriver;
use reconnect::RetainedBuffer;
use shape::X11ShapeMirror;
use shape::masked_retained_buffer;
use shape::x11_shape_input_region;

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub(crate) enum WaylandWindowType {
    Toplevel,
    Popup,
    SubSurface,
}

/// Classifies an X11 window into its target Wayland shell role.
///
/// Override-redirect windows and EWMH popup window types always map to
/// `Popup` even when `WM_TRANSIENT_FOR` is set, so context menus and dropdowns
/// receive `xdg_positioner` constraint adjustments instead of being downgraded
/// to subsurfaces.
pub(crate) fn classify_wayland_window_type(
    window_type: Option<WmWindowType>,
    is_override_redirect: bool,
    has_explicit_transient_parent: bool,
) -> WaylandWindowType {
    if is_override_redirect {
        return WaylandWindowType::Popup;
    }

    // https://specifications.freedesktop.org/wm-spec/wm-spec-latest.html#idm45317634120064
    let resolved_type = window_type.unwrap_or(if has_explicit_transient_parent {
        WmWindowType::Dialog
    } else {
        WmWindowType::Normal
    });

    match resolved_type {
        WmWindowType::Combo
        | WmWindowType::Dnd
        | WmWindowType::DropdownMenu
        | WmWindowType::Menu
        | WmWindowType::Notification
        | WmWindowType::PopupMenu
        | WmWindowType::Toolbar
        | WmWindowType::Tooltip => WaylandWindowType::Popup,
        WmWindowType::Desktop
        | WmWindowType::Dialog
        | WmWindowType::Dock
        | WmWindowType::Normal
        | WmWindowType::Splash
        | WmWindowType::Utility => {
            if has_explicit_transient_parent {
                WaylandWindowType::SubSurface
            } else {
                WaylandWindowType::Toplevel
            }
        },
    }
}

/// Resolves the outer `wl_surface` input region for an XWayland surface.
///
/// Priority order:
/// 1. X11 drag-icon windows (`_NET_WM_WINDOW_TYPE_DND`) always use an empty
///    click-through region so pointer and DnD hit-testing pass through to the
///    target window underneath.
/// 2. Active X11 `SHAPE` (`SK::BOUNDING` / custom `SK::INPUT`) rectangles when
///    present.
/// 3. `Xwayland`'s inner `wl_surface` input region, keeping `None` (infinite)
///    and `Some(empty)` (click-through) distinct per `wayland.xml`.
pub(crate) fn resolve_surface_input_region(
    inner_input_region: Option<Region>,
    shape_input_region: Option<Region>,
    is_dnd_icon: bool,
) -> Option<Region> {
    if is_dnd_icon {
        Some(Region::new())
    } else if shape_input_region.is_some() {
        shape_input_region
    } else {
        inner_input_region
    }
}

/// Normalizes an outer `wl_surface` opaque region.
///
/// Per `wayland.xml`, a surface's initial opaque region is empty and a NULL
/// `wl_region` resets it to empty, so regions without a positive-area `Add`
/// rectangle collapse to `None`. When an X11 bounding shape masks outer pixels
/// to `alpha = 0`, the opaque region is cleared to `None` so the host
/// compositor blends the masked `ARGB8888` alpha channel accurately.
pub(crate) fn normalize_surface_opaque_region(
    inner_opaque_region: Option<Region>,
    has_bounding_shape: bool,
) -> Option<Region> {
    if has_bounding_shape {
        None
    } else {
        inner_opaque_region.filter(Region::has_positive_add_rect)
    }
}

#[derive(Debug)]
pub struct XWaylandSurface {
    pub(crate) x11_surface: Option<X11Surface>,
    pub(crate) buffer: Option<XWaylandBuffer>,
    pub(crate) retained_buffer: Option<RetainedBuffer>,
    /// Latest unmasked inner pixels retained ONLY while an X11 `SK::BOUNDING`
    /// shape is active so dynamic reshapes or unshapes update outer pixels even
    /// if the X11 client does not repaint.
    pub(crate) unmasked_buffer: Option<RetainedBuffer>,
    pub(crate) buffer_attached: bool,
    pub(crate) buffer_scale: i32,
    pub(crate) buffer_transform: SctkTransform,
    pub(crate) inner_input_region: Option<Region>,
    pub(crate) inner_opaque_region: Option<Region>,
    pub(crate) input_region: Option<Region>,
    pub(crate) opaque_region: Option<Region>,
    // None when the surface is owned by a role object (e.g., a Window).
    pub(crate) local_surface: Option<Surface>,
    pub(crate) role: Option<Role>,
    pub(crate) parent_id: Option<CompositorObjectId>,
    pub(crate) children: HashSet<CompositorObjectId>,
    pub(crate) output_ids: HashSet<u32>,
    pub(crate) damage: FrameDamage,
}

impl Default for XWaylandSurface {
    fn default() -> Self {
        Self {
            x11_surface: None,
            buffer: None,
            retained_buffer: None,
            unmasked_buffer: None,
            buffer_attached: false,
            buffer_scale: 1,
            buffer_transform: SctkTransform::Normal,
            inner_input_region: None,
            inner_opaque_region: None,
            input_region: None,
            opaque_region: None,
            local_surface: None,
            role: None,
            parent_id: None,
            children: HashSet::new(),
            output_ids: HashSet::new(),
            damage: FrameDamage::Empty,
        }
    }
}

impl XWaylandSurface {
    pub fn get_x11_surface(&self) -> Result<&X11Surface> {
        self.x11_surface
            .as_ref()
            .ok_or(anyhow!("x11_surface was None"))
    }

    pub fn new(
        compositor_wl_surface: &CompositorWlSurface,
        compositor_state: &CompositorState,
        qh: &QueueHandle<WprsState>,
        surface_bimap: &mut BiMap<CompositorObjectId, ClientObjectId>,
    ) -> Result<Self> {
        let local_surface = Surface::new(compositor_state, qh).location(loc!())?;
        surface_bimap.insert(compositor_wl_surface.id(), local_surface.wl_surface().id());

        Ok(Self {
            local_surface: Some(local_surface),
            ..Self::default()
        })
    }

    pub(crate) fn has_client_surface(&self) -> bool {
        self.local_surface.is_some()
            || matches!(
                self.role,
                Some(Role::XdgToplevel(_) | Role::XdgPopup(_) | Role::SubSurface(_))
            )
    }

    pub(crate) fn sync_buffer_scale_and_transform(
        &mut self,
        buffer_scale: i32,
        buffer_transform: SctkTransform,
    ) {
        let buffer_scale = buffer_scale.max(1);
        let scale_changed = self.buffer_scale != buffer_scale;
        let transform_changed = self.buffer_transform != buffer_transform;
        self.buffer_scale = buffer_scale;
        self.buffer_transform = buffer_transform;

        if !self.has_client_surface() {
            return;
        }
        let wl_surface = self.wl_surface();
        if scale_changed {
            wl_surface.set_buffer_scale(buffer_scale);
        }
        if transform_changed {
            wl_surface.set_buffer_transform(buffer_transform);
        }
    }

    pub(crate) fn is_dnd_icon(&self) -> bool {
        self.x11_surface
            .as_ref()
            .is_some_and(|surface| surface.window_type() == Some(WmWindowType::Dnd))
    }

    pub(crate) fn sync_input_region(
        &mut self,
        shape_input_region: Option<Region>,
        compositor_state: Option<&CompositorState>,
    ) -> Result<bool> {
        let region = resolve_surface_input_region(
            self.inner_input_region.clone(),
            shape_input_region,
            self.is_dnd_icon(),
        );
        if self.input_region == region {
            return Ok(false);
        }

        if self.has_client_surface()
            && let Some(compositor_state) = compositor_state
        {
            if let Some(region) = &region {
                let compositor_region = region
                    .create_compositor_region(compositor_state)
                    .location(loc!())?;
                self.wl_surface()
                    .set_input_region(Some(compositor_region.wl_region()));
            } else {
                self.wl_surface().set_input_region(None);
            }
        }
        self.input_region = region;
        Ok(true)
    }

    pub(crate) fn sync_opaque_region(
        &mut self,
        has_bounding_shape: bool,
        compositor_state: Option<&CompositorState>,
    ) -> Result<bool> {
        let region =
            normalize_surface_opaque_region(self.inner_opaque_region.clone(), has_bounding_shape);
        if self.opaque_region == region {
            return Ok(false);
        }

        if self.has_client_surface()
            && let Some(compositor_state) = compositor_state
        {
            if let Some(region) = &region {
                let compositor_region = region
                    .create_compositor_region(compositor_state)
                    .location(loc!())?;
                self.wl_surface()
                    .set_opaque_region(Some(compositor_region.wl_region()));
            } else {
                self.wl_surface().set_opaque_region(None);
            }
        }
        self.opaque_region = region;
        Ok(true)
    }

    pub(crate) fn sync_effective_regions(
        &mut self,
        shape_input_region: Option<Region>,
        has_bounding_shape: bool,
        compositor_state: Option<&CompositorState>,
    ) -> Result<bool> {
        let input_changed = self
            .sync_input_region(shape_input_region, compositor_state)
            .location(loc!())?;
        let opaque_changed = self
            .sync_opaque_region(has_bounding_shape, compositor_state)
            .location(loc!())?;
        Ok(input_changed || opaque_changed)
    }

    fn update_local_surface(
        &mut self,
        compositor_wl_surface: &CompositorWlSurface,
        parent: Option<&ClientWlSurface>,
        compositor_state: &CompositorState,
        qh: &QueueHandle<WprsState>,
        surface_bimap: &mut BiMap<CompositorObjectId, ClientObjectId>,
    ) -> Result<()> {
        let local_surface =
            Surface::with_data(compositor_state, qh, parent.cloned(), 1, ()).location(loc!())?;
        if self.buffer_scale != 1 {
            local_surface
                .wl_surface()
                .set_buffer_scale(self.buffer_scale);
        }
        if self.buffer_transform != SctkTransform::Normal {
            local_surface
                .wl_surface()
                .set_buffer_transform(self.buffer_transform);
        }
        if let Some(input_region) = &self.input_region {
            let compositor_region = input_region
                .create_compositor_region(compositor_state)
                .location(loc!())?;
            local_surface
                .wl_surface()
                .set_input_region(Some(compositor_region.wl_region()));
        }
        if let Some(opaque_region) = &self.opaque_region {
            let compositor_region = opaque_region
                .create_compositor_region(compositor_state)
                .location(loc!())?;
            local_surface
                .wl_surface()
                .set_opaque_region(Some(compositor_region.wl_region()));
        }

        surface_bimap.insert(compositor_wl_surface.id(), local_surface.wl_surface().id());
        self.local_surface = Some(local_surface);

        Ok(())
    }

    fn ready(&self) -> bool {
        if !self.has_client_surface() {
            return false;
        }
        match &self.role {
            Some(Role::XdgToplevel(toplevel)) if !toplevel.configured => false,
            Some(Role::XdgPopup(popup)) if !popup.configured => false,
            _ => self.x11_surface.is_some() || matches!(self.role, Some(Role::Cursor)),
        }
    }

    fn try_draw_buffer(&mut self) {
        if !self.buffer_attached
            && let Some(buffer) = &self.buffer
        {
            let surface = self.wl_surface().clone();
            // The only possible error here is AlreadyActive, which we can
            // ignore.
            _ = buffer.active_buffer.attach_to(&surface);
            self.damage.apply_and_clear(&surface);

            self.buffer_attached = true;
        }
    }

    fn commit_buffer(&mut self, qh: &QueueHandle<WprsState>) {
        if !self.buffer_attached && self.buffer.is_some() {
            self.try_draw_buffer();

            if !matches!(&self.role, Some(Role::SubSurface(subsurface)) if subsurface.pending_frame_callback)
            {
                self.frame(qh);
            }
            self.commit();
        }
    }

    #[instrument(skip(compositor_state, xdg_shell_state, qh), level = "debug")]
    fn update_x11_surface(
        &mut self,
        x11_surface: X11Surface,
        wayland_window_type: WaylandWindowType,
        parent: Option<X11Parent>,
        shape_input_region: Option<Region>,
        has_bounding_shape: bool,
        compositor_state: &CompositorState,
        xdg_shell_state: &XdgShell,
        shm_state: &Shm,
        subcompositor_state: Arc<SubcompositorState>,
        qh: &QueueHandle<WprsState>,
        decoration_behavior: DecorationBehavior,
    ) -> Result<()> {
        self.x11_surface = Some(x11_surface);
        if self.role.is_some() {
            return Ok(());
        }

        // Apply X11 drag-icon click-through (`_NET_WM_WINDOW_TYPE_DND`) and
        // any active X11 SHAPE input/opaque regions before `set_role` issues
        // the initial `wl_surface.commit`.
        self.sync_effective_regions(
            shape_input_region,
            has_bounding_shape,
            Some(compositor_state),
        )
        .log_and_ignore(loc!());

        match wayland_window_type {
            WaylandWindowType::Toplevel => {
                debug!("creating xdg_toplevel for {self:?}");
                self.parent_id = None;
                XWaylandXdgToplevel::set_role(
                    self,
                    xdg_shell_state,
                    shm_state,
                    subcompositor_state,
                    qh,
                    decoration_behavior,
                )
                .location(loc!())?;
            },
            WaylandWindowType::Popup => match parent {
                None => {
                    debug!(
                        "creating xdg_toplevel for {self:?} instead of popup because parent was None"
                    );
                    self.parent_id = None;
                    XWaylandXdgToplevel::set_role(
                        self,
                        xdg_shell_state,
                        shm_state,
                        subcompositor_state,
                        qh,
                        decoration_behavior,
                    )
                    .location(loc!())?;
                },
                Some(X11Parent {
                    for_popup: Some(popup_parent),
                    ..
                }) => {
                    debug!("creating xdg_popup for {self:?}");
                    self.parent_id = Some(popup_parent.surface_id.clone());
                    XWaylandXdgPopup::set_role(self, &popup_parent, xdg_shell_state, qh)
                        .location(loc!())?;
                },
                Some(X11Parent {
                    surface_id,
                    for_popup: None,
                    for_subsurface,
                }) => {
                    debug!(
                        "creating subsurface for {self:?} instead of popup because parent has no xdg_surface ancestor"
                    );
                    self.parent_id = Some(surface_id);
                    XWaylandSubSurface::set_role(
                        self,
                        for_subsurface,
                        shm_state,
                        subcompositor_state,
                        qh,
                        decoration_behavior,
                    )
                    .location(loc!())?;
                },
            },
            WaylandWindowType::SubSurface => match parent {
                Some(parent) => {
                    debug!("creating subsurface for {self:?}");
                    self.parent_id = Some(parent.surface_id);
                    XWaylandSubSurface::set_role(
                        self,
                        parent.for_subsurface,
                        shm_state,
                        subcompositor_state,
                        qh,
                        decoration_behavior,
                    )
                    .location(loc!())?;
                },
                None => {
                    debug!(
                        "creating xdg_toplevel for {self:?} instead of subsurface because parent was None"
                    );
                    self.parent_id = None;
                    XWaylandXdgToplevel::set_role(
                        self,
                        xdg_shell_state,
                        shm_state,
                        subcompositor_state,
                        qh,
                        decoration_behavior,
                    )
                    .location(loc!())?;
                },
            },
            // TODO: do we need a None for hidden helper windows?
        }

        Ok(())
    }
}

impl WaylandSurface for XWaylandSurface {
    fn wl_surface(&self) -> &ClientWlSurface {
        match &self.role {
            None | Some(Role::Cursor) => self.local_surface.as_ref().unwrap().wl_surface(),
            Some(Role::XdgToplevel(remote_xdg_toplevel)) => {
                remote_xdg_toplevel.local_window.wl_surface()
            },
            Some(Role::XdgPopup(remote_xdg_popup)) => remote_xdg_popup.local_popup.wl_surface(),
            Some(Role::SubSurface(remote_subsurface)) => remote_subsurface.wl_surface(),
        }
    }
}

/// Ephemeral outer Wayland connection state torn down on outer compositor
/// disconnect and recreated on reconnect while inner `Xwayland` state persists.
#[derive(Debug)]
pub struct OuterWaylandSession {
    pub client_state: XwaylandClientState,
    pub(crate) session_id: u64,
    pub(crate) initial_sync_done: bool,
    pub(crate) session_tokens: Vec<RegistrationToken>,
    // Declared LAST so outer `wl_fixes.destroy_registry`, `wl_fixes.destroy`,
    // and the final `Connection::flush` run strictly after every outer proxy,
    // manager global, seat, buffer, and surface in `client_state` has dropped.
    _outer_registry_teardown: HostRegistryTeardown,
}

#[derive(Debug)]
pub struct WprsState {
    pub dh: DisplayHandle,
    pub event_loop_handle: LoopHandle<'static, Self>,
    pub registration_tokens: Vec<RegistrationToken>,
    pub compositor_state: WprsCompositorState,
    pub pipe_pump: PipePump<Self>,
    pub surface_bimap: BiMap<CompositorObjectId, ClientObjectId>,
    // Declared ahead of `surfaces` and `outer` so outer
    // `zwp_keyboard_shortcuts_inhibitor_v1` proxies drop strictly before outer
    // `wl_surface`s, `XwaylandClientState`, and `HostRegistryTeardown`.
    pub(crate) keyboard_shortcuts_inhibit_bridge: XWaylandKeyboardGrabBridge<
        CompositorObjectId,
        ClientObjectId,
        OuterKeyboardShortcutsInhibitor,
    >,
    // Declared ahead of `outer` so outer roles, `wl_surface`s, and `wl_buffer`s
    // drop strictly before `XwaylandClientState` (`SlotPool`, seats, managers) and
    // `HostRegistryTeardown`.
    pub surfaces: HashMap<CompositorObjectId, XWaylandSurface>,
    pub outer: Option<OuterWaylandSession>,
    pub(crate) outer_reconnect_driver: Option<OuterReconnectDriver>,
    pub(crate) stale_cached_output_ids: HashSet<u32>,
    systemd_notifier: SystemdNotifier,
    notified_ready: bool,
}

impl PipePumpHost for WprsState {
    fn pipe_pump_mut(&mut self) -> &mut PipePump<Self> {
        &mut self.pipe_pump
    }
}

impl WprsState {
    #[cfg(all(test, not(miri)))]
    pub(crate) fn new_detached_for_test(
        dh: DisplayHandle,
        event_loop_handle: LoopHandle<'static, Self>,
        decoration_behavior: DecorationBehavior,
    ) -> Result<Self> {
        Ok(Self {
            dh: dh.clone(),
            event_loop_handle: event_loop_handle.clone(),
            registration_tokens: Vec::new(),
            compositor_state: WprsCompositorState::new_for_test(dh, decoration_behavior)
                .location(loc!())?,
            pipe_pump: PipePump::new(event_loop_handle),
            surface_bimap: BiMap::new(),
            keyboard_shortcuts_inhibit_bridge: XWaylandKeyboardGrabBridge::new(),
            surfaces: HashMap::new(),
            outer: None,
            outer_reconnect_driver: None,
            stale_cached_output_ids: HashSet::new(),
            systemd_notifier: SystemdNotifier::default(),
            notified_ready: false,
        })
    }

    #[cfg(all(test, not(miri)))]
    pub(crate) fn new_for_test(
        dh: DisplayHandle,
        globals: GlobalList,
        qh: QueueHandle<Self>,
        conn: Connection,
        event_loop_handle: LoopHandle<'static, Self>,
        decoration_behavior: DecorationBehavior,
    ) -> Result<Self> {
        let mut state = Self::new_detached_for_test(dh, event_loop_handle, decoration_behavior)
            .location(loc!())?;
        state
            .attach_outer_session_without_source(globals, qh, conn, 1)
            .location(loc!())?;
        Ok(state)
    }

    /// Creates a `WprsState` with persistent inner `Xwayland` state and no
    /// outer Wayland connection yet (for standalone reconnectable startup).
    pub fn new_detached<K, V, I>(
        dh: DisplayHandle,
        event_loop_handle: LoopHandle<'static, Self>,
        decoration_behavior: DecorationBehavior,
        xwayland_options: XwaylandOptions<K, V, I>,
    ) -> Result<Self>
    where
        I: IntoIterator<Item = (K, V)>,
        K: AsRef<OsStr>,
        V: AsRef<OsStr>,
    {
        let mut registration_tokens = Vec::new();
        let compositor_state = WprsCompositorState::new(
            dh.clone(),
            &event_loop_handle,
            decoration_behavior,
            xwayland_options,
            &mut registration_tokens,
        )
        .location(loc!())?;
        Ok(Self {
            dh,
            event_loop_handle: event_loop_handle.clone(),
            registration_tokens,
            compositor_state,
            pipe_pump: PipePump::new(event_loop_handle),
            surface_bimap: BiMap::new(),
            keyboard_shortcuts_inhibit_bridge: XWaylandKeyboardGrabBridge::new(),
            surfaces: HashMap::new(),
            outer: None,
            outer_reconnect_driver: None,
            stale_cached_output_ids: HashSet::new(),
            systemd_notifier: SystemdNotifier::default(),
            notified_ready: false,
        })
    }

    pub fn new<K, V, I>(
        dh: DisplayHandle,
        globals: GlobalList,
        qh: QueueHandle<Self>,
        conn: Connection,
        event_loop_handle: LoopHandle<'static, Self>,
        decoration_behavior: DecorationBehavior,
        xwayland_options: XwaylandOptions<K, V, I>,
    ) -> Result<Self>
    where
        I: IntoIterator<Item = (K, V)>,
        K: AsRef<OsStr>,
        V: AsRef<OsStr>,
    {
        let mut state =
            Self::new_detached(dh, event_loop_handle, decoration_behavior, xwayland_options)
                .location(loc!())?;
        state
            .attach_outer_session_without_source(globals, qh, conn, 1)
            .location(loc!())?;
        Ok(state)
    }

    pub fn client_state(&self) -> Option<&XwaylandClientState> {
        self.outer.as_ref().map(|outer| &outer.client_state)
    }

    pub fn client_state_mut(&mut self) -> Option<&mut XwaylandClientState> {
        self.outer.as_mut().map(|outer| &mut outer.client_state)
    }

    pub(crate) fn expect_client_state(&self) -> &XwaylandClientState {
        &self
            .outer
            .as_ref()
            .expect("Outer Wayland callback invoked while detached.")
            .client_state
    }

    pub(crate) fn expect_client_state_mut(&mut self) -> &mut XwaylandClientState {
        &mut self
            .outer
            .as_mut()
            .expect("Outer Wayland callback invoked while detached.")
            .client_state
    }

    pub fn set_systemd_notifier(&mut self, notifier: SystemdNotifier) {
        self.systemd_notifier = notifier;
    }

    pub(crate) fn format_systemd_status(&self) -> String {
        let display_suffix = self
            .compositor_state
            .x11_display_number
            .map(|num| format!(" (X11 :{num})"))
            .unwrap_or_default();
        if self.outer.is_some() {
            format!("Connected{display_suffix}")
        } else if self.connected_outer_sessions() > 0 {
            format!("Reconnecting to Wayland compositor{display_suffix}...")
        } else {
            format!("Waiting for Wayland compositor{display_suffix}...")
        }
    }

    pub(crate) fn update_systemd_status(&self) {
        if self.notified_ready {
            self.systemd_notifier
                .notify_status(&self.format_systemd_status());
        }
    }

    pub(crate) fn stop_x11_shape_mirror(&mut self) {
        if let Some(mut mirror) = self.compositor_state.x11_shape_mirror.take()
            && let Some(token) = mirror.take_source_token()
        {
            self.event_loop_handle.remove(token);
        }
    }

    pub(crate) fn on_xwayland_ready(&mut self, display_number: u32) {
        self.compositor_state.x11_display_number = Some(display_number);
        self.stop_x11_shape_mirror();
        self.compositor_state.x11_shape_mirror =
            X11ShapeMirror::connect_and_register(display_number, &self.event_loop_handle);
        let status = self.format_systemd_status();
        if !self.notified_ready {
            self.notified_ready = true;
            self.systemd_notifier.notify_ready(&status);
        } else {
            self.systemd_notifier.notify_status(&status);
        }
    }

    pub(crate) fn on_xwayland_error(&mut self) {
        let _ = self.compositor_state.xwm.take();
        self.stop_x11_shape_mirror();
    }

    fn apply_x11_shape_to_surface(&mut self, client_win: u32) {
        let Some(surface_id) = self.surfaces.iter().find_map(|(id, xws)| {
            xws.x11_surface
                .as_ref()
                .is_some_and(|s| s.window_id() == client_win)
                .then(|| id.clone())
        }) else {
            return;
        };

        let (bounding_rects, input_rects) = self
            .compositor_state
            .x11_shape_mirror
            .as_ref()
            .and_then(|mirror| mirror.window_shape(client_win))
            .unwrap_or((None, None));
        let Some(xwayland_surface) = self.surfaces.get_mut(&surface_id) else {
            return;
        };

        let shape_input_region =
            x11_shape_input_region(bounding_rects, input_rects, xwayland_surface.buffer_scale);
        let regions_changed = xwayland_surface
            .sync_effective_regions(
                shape_input_region,
                bounding_rects.is_some(),
                self.outer
                    .as_ref()
                    .map(|outer| &outer.client_state.compositor_state),
            )
            .unwrap_or_else(|err| {
                warn!("Failed to sync outer regions after X11 SHAPE update: {err:#}");
                false
            });

        let mut buffer_changed = false;
        if let Some(bounding_rects) = bounding_rects {
            if let Some(outer) = self.outer.as_mut()
                && let Some(pool) = outer.client_state.pool.as_mut()
            {
                if xwayland_surface.unmasked_buffer.is_none()
                    && let Some(buffer) = &xwayland_surface.buffer
                {
                    let slot = buffer.active_buffer.slot();
                    let raw = pool.raw_data_mut(&slot);
                    xwayland_surface.unmasked_buffer =
                        RetainedBuffer::from_slice(buffer.metadata, raw);
                }
                if let Some(unmasked) = xwayland_surface.unmasked_buffer.take() {
                    if let Err(err) =
                        xwayland_surface.update_shaped_buffer(&unmasked, bounding_rects, pool)
                    {
                        warn!("Failed to update shaped buffer on X11 SHAPE change: {err:#}");
                    } else {
                        xwayland_surface.damage = FrameDamage::Full;
                        xwayland_surface.buffer_attached = false;
                        buffer_changed = true;
                    }
                    xwayland_surface.unmasked_buffer = Some(unmasked);
                }
            } else {
                if xwayland_surface.unmasked_buffer.is_none()
                    && let Some(retained) = xwayland_surface.retained_buffer.clone()
                {
                    xwayland_surface.unmasked_buffer = Some(retained);
                }
                if let Some(unmasked) = &xwayland_surface.unmasked_buffer {
                    xwayland_surface.retained_buffer =
                        masked_retained_buffer(unmasked, bounding_rects);
                }
            }
        } else if let Some(unmasked) = xwayland_surface.unmasked_buffer.take() {
            if let Some(outer) = self.outer.as_mut()
                && let Some(pool) = outer.client_state.pool.as_mut()
            {
                match XWaylandBuffer::from_slice(unmasked.metadata, &unmasked.pixels, pool) {
                    Ok(buffer) => {
                        xwayland_surface.buffer = Some(buffer);
                        xwayland_surface.damage = FrameDamage::Full;
                        xwayland_surface.buffer_attached = false;
                        buffer_changed = true;
                    },
                    Err(err) => {
                        warn!("Failed to restore unmasked buffer on X11 SHAPE clear: {err:#}");
                    },
                }
            } else {
                xwayland_surface.retained_buffer = Some(unmasked);
            }
        }

        if (regions_changed || buffer_changed)
            && xwayland_surface.ready()
            && let Some(outer) = self.outer.as_ref()
        {
            if buffer_changed {
                xwayland_surface.try_draw_buffer();
            }
            xwayland_surface.commit();
            let _ = outer.client_state.conn.flush();
        }
    }

    pub(crate) fn dispatch_x11_shape_events(&mut self, readiness_error: bool) -> PostAction {
        let outcome = if let Some(mirror) = self.compositor_state.x11_shape_mirror.as_mut() {
            match mirror.drain_events() {
                Ok(changed) => Some(changed),
                Err(err) => {
                    debug!("X11 SHAPE mirror connection closed: {err}");
                    None
                },
            }
        } else {
            None
        };

        let Some(changed_windows) = outcome else {
            if let Some(mut mirror) = self.compositor_state.x11_shape_mirror.take() {
                // Returning `PostAction::Remove` removes the source from calloop.
                let _ = mirror.take_source_token();
            }
            return PostAction::Remove;
        };

        for client_win in changed_windows {
            self.apply_x11_shape_to_surface(client_win);
        }

        if readiness_error {
            if let Some(mut mirror) = self.compositor_state.x11_shape_mirror.take() {
                let _ = mirror.take_source_token();
            }
            PostAction::Remove
        } else {
            PostAction::Continue
        }
    }

    pub(crate) fn track_x11_window_shape(&mut self, window: &X11Surface) {
        let client_win = window.window_id();
        let frame_win = window
            .mapped_window_id()
            .filter(|&frame| frame != client_win);
        let changed = match self.compositor_state.x11_shape_mirror.as_mut() {
            Some(mirror) => match mirror.track_window(client_win, frame_win) {
                Some(changed) => changed,
                None => {
                    self.stop_x11_shape_mirror();
                    return;
                },
            },
            None => return,
        };
        for win_id in changed {
            self.apply_x11_shape_to_surface(win_id);
        }
    }

    pub(crate) fn ensure_x11_window_shape_tracked(&mut self, window: &X11Surface) {
        let already_tracked = self
            .compositor_state
            .x11_shape_mirror
            .as_ref()
            .is_some_and(|mirror| mirror.is_tracking(window.window_id()));
        if !already_tracked {
            self.track_x11_window_shape(window);
        }
    }

    pub(crate) fn untrack_x11_window_shape(&mut self, client_win: u32) {
        let changed = match self.compositor_state.x11_shape_mirror.as_mut() {
            Some(mirror) => match mirror.untrack_window(client_win) {
                Some(changed) => changed,
                None => {
                    self.stop_x11_shape_mirror();
                    return;
                },
            },
            None => return,
        };
        for win_id in changed {
            self.apply_x11_shape_to_surface(win_id);
        }
    }

    fn teardown_outer_session_for_drop(&mut self) {
        // Destroy all outer DnD (`wl_data_source` / `wl_data_offer`) and
        // `zwp_keyboard_shortcuts_inhibitor_v1` proxies strictly BEFORE outer
        // surfaces, manager `destroy()`, outer `wl_data_device.release()`,
        // outer `wl_seat.release()`, and `HostRegistryTeardown`.
        self.teardown_dnd();
        self.clear_all_outer_keyboard_shortcuts_inhibitors();
        self.surfaces.clear();
        self.surface_bimap.clear();
        if let Some(mut outer) = self.outer.take() {
            for token in outer.session_tokens.drain(..) {
                self.event_loop_handle.remove(token);
            }
            drop(outer);
        }
    }

    #[instrument(skip(self), level = "debug")]
    pub fn remove_surface(&mut self, surface_id: &CompositorObjectId) {
        let children = match self.surfaces.get(surface_id) {
            Some(surface) => surface.children.clone(),
            None => HashSet::new(),
        };

        for child in children {
            self.remove_surface(&child);
        }

        // Tear down any active outer DnD state and `zwp_keyboard_shortcuts_inhibitor_v1`
        // proxies strictly BEFORE dropping `XWaylandSurface` (which destroys the
        // outer `wl_surface`).
        self.on_dnd_surface_removed(surface_id);
        self.drop_outer_keyboard_shortcuts_inhibitors_for_surface(surface_id);

        let removed_parent_id = self
            .surfaces
            .remove(surface_id)
            .and_then(|xwayland_surface| xwayland_surface.parent_id);

        if let Some(parent_id) = &removed_parent_id
            && let Some(parent_xwayland_surface) = self.surfaces.get_mut(parent_id)
        {
            parent_xwayland_surface
                .children
                .retain(|child_surface_id| child_surface_id != surface_id);
        }

        let fallback_focus = removed_parent_id.filter(|id| self.surfaces.contains_key(id));
        if let Some(client_state) = self.client_state_mut() {
            if client_state.last_pointer_surface.as_ref() == Some(surface_id) {
                client_state.last_pointer_surface = fallback_focus.clone();
            }
            if client_state.last_pointer_press_surface.as_ref() == Some(surface_id) {
                client_state.last_pointer_press_surface = None;
            }
            if client_state.last_keyboard_surface.as_ref() == Some(surface_id) {
                client_state.last_keyboard_surface = fallback_focus;
            }
        }

        // this MUST come after removing xwayland_surface, because xwayland_surface's role needs
        // to be destroyed before it's client wl_surface.
        // ultimately, the wayland object should be destroyed in order from:
        // xdg_popup/xdg_toplevel -> xdg_surface -> wl_surface
        self.surface_bimap.remove_by_left(surface_id);
    }

    #[instrument(
        skip(self, keycode, state),
        fields(keycode = "<redacted>", state = "<redacted>"),
        level = "debug"
    )]
    pub(crate) fn set_key_state(
        &mut self,
        keycode: u32,
        state: KeyState,
        serial: Serial,
    ) -> Result<()> {
        let keyboard = self.compositor_state.seat.get_keyboard().location(loc!())?;

        if args::get_log_priv_data() {
            Span::current().record("keycode", field::debug(&keycode));
            Span::current().record("state", field::debug(&state));
        }

        fn filter(
            _: &mut WprsState,
            modifiers_state: &ModifiersState,
            keysym: KeysymHandle,
        ) -> FilterResult<()> {
            if args::get_log_priv_data() {
                Span::current().record("modifiers_state", field::debug(&modifiers_state));
                Span::current().record("keysym", field::debug(&keysym));
            }
            FilterResult::Forward
        }

        // our keycode is getting offset by 8 for reasons
        // see https://github.com/Smithay/smithay/pull/1536
        let x11_keycode = keycode
            .checked_add(8)
            .context(loc!(), "keycode overflow")?
            .into();
        let time =
            InputTime::from_millis(self.compositor_state.start_time.elapsed().as_millis() as u32);
        match state {
            KeyState::Pressed => {
                if !self.compositor_state.pressed_keys.insert(keycode) {
                    return Ok(());
                }
                keyboard.input::<(), _>(
                    self,
                    x11_keycode,
                    SmithayKeyState::Pressed,
                    serial,
                    time,
                    filter,
                );
            },
            KeyState::Released => {
                if !self.compositor_state.pressed_keys.remove(&keycode) {
                    return Ok(());
                }
                keyboard.input::<(), _>(
                    self,
                    x11_keycode,
                    SmithayKeyState::Released,
                    serial,
                    time,
                    filter,
                );
            },
            KeyState::Repeated => {
                // TODO: Forward `wl_keyboard::KeyState::Repeated` directly once
                // upstream Smithay supports `wl_seat` v10; until then,
                // synthesize `Released` + `Pressed`.
                if self.compositor_state.pressed_keys.contains(&keycode) {
                    keyboard.input::<(), _>(
                        self,
                        x11_keycode,
                        SmithayKeyState::Released,
                        serial,
                        time,
                        filter,
                    );
                }
                keyboard.input::<(), _>(
                    self,
                    x11_keycode,
                    SmithayKeyState::Pressed,
                    serial,
                    time,
                    filter,
                );
                self.compositor_state.pressed_keys.insert(keycode);
            },
        }

        Ok(())
    }

    pub(crate) fn release_all_pressed_keys(&mut self) -> Result<()> {
        let pressed: Vec<u32> = self.compositor_state.pressed_keys.iter().copied().collect();
        for keycode in pressed {
            self.set_key_state(keycode, KeyState::Released, SERIAL_COUNTER.next_serial())
                .location(loc!())?;
        }
        Ok(())
    }

    pub(crate) fn compositor_surface_from_id(
        &self,
        compositor_surface_id: &CompositorObjectId,
    ) -> Option<CompositorWlSurface> {
        let client = self.dh.get_client(compositor_surface_id.clone()).ok()?;
        client
            .object_from_protocol_id(&self.dh, compositor_surface_id.protocol_id())
            .ok()
    }

    pub fn compositor_surface_from_client_surface(
        &self,
        client_surface: &ClientWlSurface,
    ) -> Option<CompositorWlSurface> {
        let compositor_surface_id = self.surface_bimap.get_by_right(&client_surface.id())?;
        self.compositor_surface_from_id(compositor_surface_id)
    }

    pub(crate) fn enter_surfaces_on_output(&self, output_id: u32, output: &Output) {
        for (surface_id, xwayland_surface) in &self.surfaces {
            if xwayland_surface.output_ids.contains(&output_id)
                && let Some(surface) = self.compositor_surface_from_id(surface_id)
            {
                output.enter(&surface);
            }
        }
    }

    pub(crate) fn remove_output_from_surfaces(&mut self, output_id: u32, output: Option<&Output>) {
        let surface_ids: Vec<_> = self.surfaces.keys().cloned().collect();
        for surface_id in surface_ids {
            if let Some(output) = output
                && let Some(surface) = self.compositor_surface_from_id(&surface_id)
            {
                output.leave(&surface);
            }
            if let Some(xwayland_surface) = self.surfaces.get_mut(&surface_id) {
                xwayland_surface.output_ids.remove(&output_id);
            }
        }
    }

    pub fn sync_surface_outputs(&mut self, surface: &ClientWlSurface) {
        let (Some(compositor_surface), Some(outputs)) = (
            self.compositor_surface_from_client_surface(surface),
            surface.data::<SurfaceData<()>>().map(SurfaceData::outputs),
        ) else {
            return;
        };

        let new_ids: HashSet<u32> = HashSet::from_iter(outputs.filter_map(|output| {
            output
                .data::<OutputData>()
                .map(|data| data.with_output_info(|info| info.id))
        }));

        let output_rects = self.compositor_state.output_logical_rects();
        let Some(xwayland_surface) =
            xsurface_from_client_surface(&self.surface_bimap, &mut self.surfaces, surface)
        else {
            return;
        };

        compositor_utils::update_surface_outputs(
            &compositor_surface,
            &new_ids,
            &xwayland_surface.output_ids,
            |id| {
                self.compositor_state
                    .outputs
                    .get(id)
                    .map(|(output, _)| output)
            },
        );

        xwayland_surface.output_ids = new_ids;

        // When a configured toplevel with no active child popups/subsurfaces
        // moves onto a different output, move its X11 geometry into that output
        // so RandR-aware apps query the right monitor bounds.
        if let Some(Role::XdgToplevel(toplevel)) = &xwayland_surface.role
            && toplevel.configured
            && xwayland_surface.children.is_empty()
            && let Some(x11_surface) = &xwayland_surface.x11_surface
        {
            let geo = x11_surface.geometry();
            if compositor::toplevel_needs_output_reposition(
                &output_rects,
                &xwayland_surface.output_ids,
                geo,
            ) {
                let new_loc = compositor::compute_toplevel_x11_location(
                    &output_rects,
                    &xwayland_surface.output_ids,
                    (geo.size.w, geo.size.h),
                    false,
                );
                x11_surface
                    .configure(Rectangle::new(new_loc.into(), geo.size))
                    .log_and_ignore(loc!());
            }
        }
    }
}

impl Drop for WprsState {
    fn drop(&mut self) {
        self.stop_outer_reconnect_driver();
        self.stop_x11_shape_mirror();
        self.teardown_outer_session_for_drop();
        for token in self.registration_tokens.drain(..) {
            self.event_loop_handle.remove(token);
        }
    }
}

pub fn xsurface_from_client_surface<'a>(
    surface_bimap: &BiMap<CompositorObjectId, ClientObjectId>,
    surfaces: &'a mut HashMap<CompositorObjectId, XWaylandSurface>,
    surface: &ClientWlSurface,
) -> Option<&'a mut XWaylandSurface> {
    debug!(
        "xsurface_from_client_surface, {:?}, {:?}",
        surface.id(),
        surfaces
    );
    let compositor_surface_id = surface_bimap.get_by_right(&surface.id())?;
    surfaces.get_mut(compositor_surface_id)
}

pub fn xsurface_from_x11_surface<'a>(
    surfaces: &'a mut HashMap<CompositorObjectId, XWaylandSurface>,
    surface: &X11Surface,
) -> Option<&'a mut XWaylandSurface> {
    surfaces.values_mut().find(|xws| {
        xws.x11_surface
            .as_ref()
            .map(|s| s == surface)
            .unwrap_or(false)
    })
}

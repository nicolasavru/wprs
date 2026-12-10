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
use std::hash::Hash;
use std::hash::Hasher;
use std::mem;
use std::time::Duration;
use std::time::Instant;

use smithay_client_toolkit::output::OutputState;
use smithay_client_toolkit::reexports::client::QueueHandle;
use smithay_client_toolkit::reexports::client::protocol::wl_buffer::WlBuffer;
use smithay_client_toolkit::reexports::client::protocol::wl_output::WlOutput;
use smithay_client_toolkit::reexports::client::protocol::wl_seat::WlSeat;
use smithay_client_toolkit::reexports::client::protocol::wl_surface::WlSurface;
use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_positioner;
use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_surface;
use smithay_client_toolkit::reexports::protocols::xdg::toplevel_icon::v1::client::xdg_toplevel_icon_manager_v1::XdgToplevelIconManagerV1;
use smithay_client_toolkit::reexports::protocols::xdg::toplevel_icon::v1::client::xdg_toplevel_icon_v1::XdgToplevelIconV1;
use smithay_client_toolkit::shell::WaylandSurface;
use smithay_client_toolkit::shell::xdg;
use smithay_client_toolkit::shell::xdg::XdgShell;
use smithay_client_toolkit::shell::xdg::XdgSurface;
use smithay_client_toolkit::shell::xdg::popup;
use smithay_client_toolkit::shell::xdg::window::Window;
use smithay_client_toolkit::shell::xdg::window::WindowDecorations;
use smithay_client_toolkit::shm::Shm;

use crate::client::HostToplevelTagManager;
use crate::client::HostXdgDialog;
use crate::client::HostXdgSession;
use crate::client::HostXdgToplevelSession;
use crate::client::HostXdgToplevelSessionData;
use crate::client::HostXdgWmDialog;
use crate::client::IconShmBufferData;
use crate::client::RemoteSurface;
use crate::client::Role;
use crate::client::WprsClientState;
use crate::client::find_output;
use crate::client::host_color::Rgba8;
use crate::client::icon_badge::composite_icon_badge;
use crate::client::shm_pool::PortableRawPool;
use crate::client::toplevel_tag::ToplevelTagAction;
use crate::client::toplevel_tag::plan_toplevel_tag_update;
use crate::client::window_border::BorderSyncContext;
use crate::client::window_border::WindowBorder;
use crate::client::window_border::plan_border_strips;
use crate::client::xdg_dialog::XdgDialogAction;
use crate::client::xdg_dialog::plan_xdg_dialog_update;
use crate::client::xdg_session::format_surface_session_key;
use crate::proto_conv::IntoSctk;
use wprs_proto::prelude::*;
use wprs_proto::serialization::ClientId;
use wprs_proto::serialization::geometry::Rectangle;
use wprs_proto::serialization::geometry::Size;
use wprs_proto::serialization::wayland::BufferAssignment;
use wprs_proto::serialization::wayland::ClientSurface;
use wprs_proto::serialization::wayland::SurfaceState;
use wprs_proto::serialization::wayland::ToplevelIcon;
use wprs_proto::serialization::wayland::ToplevelIconUpdate;
use wprs_proto::serialization::wayland::WlSurfaceId;
use wprs_proto::serialization::xdg_shell::DecorationMode;
use wprs_proto::serialization::xdg_shell::DialogHint;
use wprs_proto::serialization::xdg_shell::FullscreenState;
use wprs_proto::serialization::xdg_shell::ToplevelConfigure;
use wprs_proto::serialization::xdg_shell::ToplevelSessionBinding;
use wprs_proto::serialization::xdg_shell::ToplevelSessionMode;
use wprs_proto::serialization::xdg_shell::XdgPositioner;
use wprs_proto::serialization::xdg_shell::normalize_toplevel_tag_string;

/// Maximum duration a drag-resize configure remains in flight before a newer
/// resizing configure is dispatched anyway (safeguards against clamped or
/// fixed-size apps whose identical-pixel commit is elided by `wprsd`).
pub const RESIZE_IN_FLIGHT_TIMEOUT: Duration = Duration::from_millis(250);

/// Paces host drag-resize `xdg_toplevel.configure` events to at most one
/// resize round-trip in flight per toplevel.
///
/// While `WindowState::RESIZING` is active and a resize configure is already in
/// flight, newer resizing configures coalesce to the latest configure and flush
/// once the remote surface commits a new buffer (or once
/// [`RESIZE_IN_FLIGHT_TIMEOUT`] elapses). Initial configures and non-resizing
/// configures (e.g., drag release, activation, maximize/fullscreen, decoration
/// change) bypass pacing and drop any queued resize immediately.
#[derive(Debug, Default, Copy, Clone, Eq, PartialEq)]
pub struct DragResizePacer {
    in_flight_since: Option<Instant>,
    pending: Option<ToplevelConfigure>,
}

impl Hash for DragResizePacer {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.in_flight_since.hash(state);
        self.pending.is_some().hash(state);
        if let Some(cfg) = self.pending {
            cfg.surface_id.hash(state);
            cfg.new_size.w.hash(state);
            cfg.new_size.h.hash(state);
            cfg.suggested_bounds.map(|s| (s.w, s.h)).hash(state);
            mem::discriminant(&cfg.decoration_mode).hash(state);
            cfg.state.bits().hash(state);
            cfg.session_restored.hash(state);
        }
    }
}

impl DragResizePacer {
    #[inline]
    pub fn has_in_flight(&self) -> bool {
        self.in_flight_since.is_some()
    }

    #[inline]
    pub fn has_pending(&self) -> bool {
        self.pending.is_some()
    }

    pub fn on_configure(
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

    pub fn on_commit(
        &mut self,
        buffer: Option<&BufferAssignment>,
        now: Instant,
    ) -> Option<ToplevelConfigure> {
        match buffer {
            Some(
                BufferAssignment::New(_)
                | BufferAssignment::LocalShm(_)
                | BufferAssignment::LocalDmabuf(_)
                | BufferAssignment::SinglePixel(_),
            ) => match self.pending.take() {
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

/// Owned host `xdg_toplevel_icon_v1` and its immutable `wl_shm` backing
/// buffers.
///
/// Destroys the icon before its `wl_buffer`s and `wl_shm_pool` so the host
/// compositor never observes a destroyed buffer on a live icon (`no_buffer`).
#[derive(Debug)]
struct HostToplevelIcon {
    icon: XdgToplevelIconV1,
    buffers: Vec<WlBuffer>,
    _pool: Option<PortableRawPool>,
}

impl HostToplevelIcon {
    #[instrument(skip_all, level = "debug")]
    fn new(
        icon: &ToplevelIcon,
        badge_color: Option<Rgba8>,
        icon_manager: &XdgToplevelIconManagerV1,
        shm_state: &Shm,
        qh: &QueueHandle<WprsClientState>,
    ) -> Result<Self> {
        icon.validate().location(loc!())?;
        let apply_badge = badge_color.filter(|color| color.a > 0 && !icon.buffers.is_empty());
        let total_bytes: usize = icon.buffers.iter().map(|b| b.data.len()).sum();
        let mut pool = if total_bytes > 0 {
            Some(
                PortableRawPool::new(total_bytes, shm_state)
                    .context(loc!(), "failed to create shm pool for toplevel icon")?,
            )
        } else {
            None
        };

        if let Some(pool) = &mut pool {
            let mmap = pool.mmap();
            let mut offset = 0usize;
            for buffer in &icon.buffers {
                let end = offset + buffer.data.len();
                let dst = &mut mmap[offset..end];
                dst.copy_from_slice(&buffer.data);
                if let Some(color) = apply_badge {
                    composite_icon_badge(dst, buffer.size, buffer.format, color);
                }
                offset = end;
            }
        }

        let host_icon = icon_manager.create_icon(qh, ());
        // Per `xdg-toplevel-icon-v1.xml`, a compositor theme-icon name takes
        // precedence over attached pixel buffers, so omit `set_name` whenever
        // we composite a host badge onto buffer-bearing icons.
        if apply_badge.is_none()
            && let Some(name) = &icon.name
        {
            host_icon.set_name(name.clone());
        }

        let mut buffers = Vec::with_capacity(icon.buffers.len());
        if let Some(pool) = &mut pool {
            let mut offset = 0usize;
            for buffer in &icon.buffers {
                let size = buffer.size as i32;
                let stride = size * 4;
                let wl_buffer = pool.create_buffer(
                    offset as i32,
                    size,
                    size,
                    stride,
                    buffer.format.into_sctk(),
                    IconShmBufferData,
                    qh,
                );
                host_icon.add_buffer(&wl_buffer, buffer.scale as i32);
                buffers.push(wl_buffer);
                offset += buffer.data.len();
            }
        }

        Ok(Self {
            icon: host_icon,
            buffers,
            _pool: pool,
        })
    }
}

impl Drop for HostToplevelIcon {
    fn drop(&mut self) {
        self.icon.destroy();
        for buffer in &self.buffers {
            buffer.destroy();
        }
    }
}

/// Prefix prepended to preserved host toplevel titles while `wprsc` is
/// detached and reconnecting to `wprsd`.
pub(crate) const RECONNECTING_TITLE_PREFIX: &str = "[reconnecting] ";

/// Suffix appended to host toplevel titles when the local escape chord has
/// forced host keyboard-shortcuts inhibition on the window.
pub(crate) const GRABBED_TITLE_SUFFIX: &str = "[grabbed]";

/// Suffix appended to host toplevel titles when the local escape chord has
/// released host shortcuts inhibition and pointer constraints on the window.
pub(crate) const UNGRABBED_TITLE_SUFFIX: &str = "[ungrabbed]";

/// Host window title suffix reflecting local escape-chord grab override state.
#[derive(Debug, Default, Copy, Clone, Eq, PartialEq, Hash)]
pub(crate) enum GrabTitleStatus {
    #[default]
    None,
    Grabbed,
    Ungrabbed,
}

/// Formats the host `xdg_toplevel` window title from `title_prefix`, the
/// remote application's `title`, whether the surface is currently detached and
/// reconnecting, and any local escape-chord grab status.
pub(crate) fn format_toplevel_title(
    title_prefix: &str,
    title: Option<&str>,
    reconnecting: bool,
    grab_status: GrabTitleStatus,
) -> String {
    let base_title = title.unwrap_or("");
    let mut out = if reconnecting {
        format!("{RECONNECTING_TITLE_PREFIX}{title_prefix}{base_title}")
    } else {
        format!("{title_prefix}{base_title}")
    };
    let suffix = match grab_status {
        GrabTitleStatus::None => "",
        GrabTitleStatus::Grabbed => GRABBED_TITLE_SUFFIX,
        GrabTitleStatus::Ungrabbed => UNGRABBED_TITLE_SUFFIX,
    };
    if !suffix.is_empty() {
        if !out.is_empty() && !out.ends_with(' ') {
            out.push(' ');
        }
        out.push_str(suffix);
    }
    out
}

/// Returns `true` when `wprsc` should issue a single follow-up
/// `xdg_toplevel.set_fullscreen(None)` after `xdg_toplevel_session_v1.restored`
/// delivered an initial configure without `Fullscreen` state (for example, on
/// compositors whose session restore overrides pre-commit fullscreen state).
#[inline]
pub fn should_retry_post_restore_fullscreen(
    client_fullscreen: bool,
    pending_session_restored: bool,
    was_configured: bool,
    configure_is_fullscreen: bool,
    remote_fullscreen: Option<FullscreenState>,
    already_retried: bool,
) -> bool {
    client_fullscreen
        && pending_session_restored
        && !was_configured
        && !configure_is_fullscreen
        && remote_fullscreen != Some(FullscreenState::Unset)
        && !already_retried
}

/// Spatial metadata for a host `wl_output` used to compute deterministic
/// left-to-right, top-to-bottom fullscreen monitor pinning.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct HostOutputLayoutEntry {
    pub id: u32,
    pub x: i32,
    pub y: i32,
    pub name: String,
}

/// Returns host output IDs sorted deterministically in spatial layout order
/// (`x`, then `y`, then output `name`, then global `id`).
pub fn ordered_host_output_ids(outputs: &[HostOutputLayoutEntry]) -> Vec<u32> {
    let mut sorted: Vec<&HostOutputLayoutEntry> = outputs.iter().collect();
    sorted
        .sort_by(|a, b| (a.x, a.y, a.name.as_str(), a.id).cmp(&(b.x, b.y, b.name.as_str(), b.id)));
    sorted.into_iter().map(|entry| entry.id).collect()
}

/// Selects the host output ID for a client-driven `--fullscreen` toplevel.
///
/// Picks the first host output in `ordered_outputs` not already occupied by
/// another pinned toplevel; when all outputs are already occupied, wraps around
/// deterministically by `occupied_count % ordered_outputs.len()`.
pub fn select_client_fullscreen_output_id(
    ordered_outputs: &[u32],
    occupied_output_ids: &[u32],
) -> Option<u32> {
    if ordered_outputs.is_empty() {
        return None;
    }
    if let Some(&free_id) = ordered_outputs
        .iter()
        .find(|id| !occupied_output_ids.contains(id))
    {
        return Some(free_id);
    }
    Some(ordered_outputs[occupied_output_ids.len() % ordered_outputs.len()])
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
pub struct WindowGeometryTracker {
    applied: Option<Rectangle<i32>>,
    pending: Option<Rectangle<i32>>,
}

impl Hash for WindowGeometryTracker {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.applied
            .map(|r| (r.loc.x, r.loc.y, r.size.w, r.size.h))
            .hash(state);
        self.pending
            .map(|r| (r.loc.x, r.loc.y, r.size.w, r.size.h))
            .hash(state);
    }
}

impl WindowGeometryTracker {
    pub fn stage(&mut self, geometry: Rectangle<i32>) {
        if self.applied == Some(geometry) {
            self.pending = None;
        } else {
            self.pending = Some(geometry);
        }
    }

    /// Consumes and records any staged window geometry as applied, returning
    /// the geometry to emit via `xdg_surface.set_window_geometry`.
    pub fn take_pending(&mut self) -> Option<Rectangle<i32>> {
        let geometry = self.pending.take()?;
        self.applied = Some(geometry);
        Some(geometry)
    }

    fn flush(&mut self, xdg_surface: &xdg_surface::XdgSurface) {
        let Some(geometry) = self.take_pending() else {
            return;
        };
        xdg_surface.set_window_geometry(
            geometry.loc.x,
            geometry.loc.y,
            geometry.size.w,
            geometry.size.h,
        );
    }

    pub fn clear_pending(&mut self) {
        self.pending = None;
    }

    pub fn reset(&mut self) {
        self.applied = None;
        self.pending = None;
    }

    pub fn current(&self) -> Option<Rectangle<i32>> {
        self.pending.or(self.applied)
    }

    #[inline]
    pub fn applied(&self) -> Option<Rectangle<i32>> {
        self.applied
    }

    #[inline]
    pub fn pending(&self) -> Option<Rectangle<i32>> {
        self.pending
    }
}

#[derive(Debug)]
pub struct RemoteXdgToplevel {
    // Declared ahead of `local_window` so `WindowBorder::drop`,
    // `HostXdgToplevelSession::drop`, and `HostXdgDialog::drop` send
    // border `wp_viewport`/`wl_subsurface`/`wl_surface.destroy`,
    // `xdg_toplevel_session_v1.destroy`, and `xdg_dialog_v1.destroy` strictly
    // before `Window` drops and sends `xdg_toplevel.destroy` /
    // `xdg_surface.destroy` / `wl_surface.destroy`.
    window_border: Option<WindowBorder>,
    host_toplevel_session: Option<HostXdgToplevelSession>,
    host_dialog: Option<HostXdgDialog>,
    pub local_window: Window,
    pub(crate) session_restored: bool,
    pub(crate) pending_session_restored: bool,
    pub(crate) post_restore_fullscreen_retried: bool,
    pub configured: bool,
    pub(crate) reconnecting: bool,
    grab_title_status: GrabTitleStatus,
    pub(crate) last_host_configure: Option<ToplevelConfigure>,
    pub(crate) last_host_suspended: bool,
    pub(crate) pending_close: bool,
    pub(crate) maximized: Option<bool>,
    pub(crate) fullscreen: Option<FullscreenState>,
    pub(crate) pinned_fullscreen_output_id: Option<u32>,
    pending_fullscreen_request: Option<bool>,
    pub(crate) resize_pacer: DragResizePacer,
    pub(crate) desired_parent: Option<ClientSurface>,
    pub(crate) applied_parent: Option<ClientSurface>,
    pub title: Option<String>,
    pub title_prefix: String,
    pub app_id: Option<String>,
    desired_tag: Option<String>,
    applied_tag: Option<String>,
    desired_description: Option<String>,
    applied_description: Option<String>,
    desired_dialog_hint: DialogHint,
    applied_dialog_hint: DialogHint,
    pub decoration_mode: Option<DecorationMode>,
    window_geometry: WindowGeometryTracker,
    pub max_size: Size<i32>,
    pub min_size: Size<i32>,
    applied_icon: Option<ToplevelIcon>,
    applied_icon_badge_color: Option<Rgba8>,
    host_icon: Option<HostToplevelIcon>,
}

impl RemoteXdgToplevel {
    pub(crate) fn has_host_toplevel_session(&self) -> bool {
        self.host_toplevel_session.is_some()
    }

    pub(crate) fn apply_parent_update(
        &mut self,
        desired_parent: Option<ClientSurface>,
        parent_window: Option<&Window>,
    ) {
        self.desired_parent = desired_parent;
        let next_applied = desired_parent.filter(|_| parent_window.is_some());
        if self.applied_parent != next_applied {
            self.local_window.set_parent(parent_window);
            self.applied_parent = next_applied;
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn set_role(
        client_id: ClientId,
        surface_state: &SurfaceState,
        surface_id: WlSurfaceId,
        desired_parent: Option<ClientSurface>,
        parent_window: Option<&Window>,
        surfaces: &mut HashMap<WlSurfaceId, RemoteSurface>,
        xdg_shell_state: &XdgShell,
        output_state: &OutputState,
        server_instance_id: Option<[u8; 16]>,
        host_session: Option<&mut HostXdgSession>,
        qh: &QueueHandle<WprsClientState>,
        title_prefix: &str,
        client_fullscreen: bool,
        pinned_fullscreen_output: Option<(u32, WlOutput)>,
    ) -> Result<Option<String>> {
        {
            let surface = surfaces.get(&surface_id).location(loc!())?;
            if matches!(surface.role, Some(Role::XdgToplevel(_))) {
                return Ok(None);
            }
            if surface.role.is_some() {
                bail!("surface {surface_id:?} already has a non-toplevel role");
            }
        }
        let toplevel_state = surface_state.xdg_toplevel().location(loc!())?;
        let applied_parent = desired_parent.filter(|_| parent_window.is_some());

        let local_surface = surfaces
            .get_mut(&surface_id)
            .location(loc!())?
            .local_surface
            .take()
            .location(loc!())?;

        let local_window =
            xdg_shell_state.create_window(local_surface, WindowDecorations::ServerDefault, qh);

        let udata = HostXdgToplevelSessionData {
            client_id,
            surface_id,
        };
        let (host_toplevel_session, registered_session_key) = match host_session {
            Some(session) => match &toplevel_state.session_binding {
                Some(ToplevelSessionBinding { key, mode }) => {
                    let ts = match mode {
                        ToplevelSessionMode::Restore => session.restore_toplevel(
                            local_window.xdg_toplevel(),
                            key.clone(),
                            udata,
                            qh,
                        ),
                        ToplevelSessionMode::Add => session.add_toplevel(
                            local_window.xdg_toplevel(),
                            key.clone(),
                            udata,
                            qh,
                        ),
                    };
                    match ts {
                        Some(toplevel_session) => (Some(toplevel_session), Some(key.clone())),
                        None => (None, None),
                    }
                },
                None => match server_instance_id {
                    Some(inst_id) => {
                        let key = format_surface_session_key(inst_id, surface_id);
                        match session.restore_toplevel(
                            local_window.xdg_toplevel(),
                            key.clone(),
                            udata,
                            qh,
                        ) {
                            Some(toplevel_session) => (Some(toplevel_session), Some(key)),
                            None => (None, None),
                        }
                    },
                    None => (None, None),
                },
            },
            None => (None, None),
        };

        if let Some(parent_window) = parent_window {
            local_window.set_parent(Some(parent_window));
        }

        if let Some(maximized) = toplevel_state.maximized {
            if maximized {
                local_window.set_maximized();
            } else {
                local_window.unset_maximized();
            }
        }

        let (pending_fullscreen_request, pinned_fullscreen_output_id) =
            match toplevel_state.fullscreen {
                Some(FullscreenState::Set(output_id)) => {
                    let output = output_id.and_then(|id| find_output(output_state, id));
                    local_window.set_fullscreen(output.as_ref());
                    (Some(true), None)
                },
                Some(FullscreenState::Unset) => {
                    local_window.unset_fullscreen();
                    (Some(false), None)
                },
                None if client_fullscreen => {
                    if host_toplevel_session.is_some() {
                        // Pass `None` for output when `xdg_session_manager_v1` is
                        // restoring placement so saved monitor placement is kept.
                        local_window.set_fullscreen(None);
                        (Some(true), None)
                    } else if let Some((output_id, output)) = pinned_fullscreen_output {
                        local_window.set_fullscreen(Some(&output));
                        (Some(true), Some(output_id))
                    } else {
                        local_window.set_fullscreen(None);
                        (Some(true), None)
                    }
                },
                None => (None, None),
            };

        let new_toplevel = Self {
            window_border: None,
            host_toplevel_session,
            host_dialog: None,
            local_window,
            session_restored: false,
            pending_session_restored: false,
            post_restore_fullscreen_retried: false,
            configured: false,
            reconnecting: false,
            grab_title_status: GrabTitleStatus::None,
            last_host_configure: None,
            last_host_suspended: false,
            pending_close: false,
            maximized: toplevel_state.maximized,
            fullscreen: toplevel_state.fullscreen,
            pinned_fullscreen_output_id,
            pending_fullscreen_request,
            resize_pacer: DragResizePacer::default(),
            desired_parent,
            applied_parent,
            title: None,
            title_prefix: title_prefix.to_owned(),
            app_id: None,
            desired_tag: None,
            applied_tag: None,
            desired_description: None,
            applied_description: None,
            desired_dialog_hint: DialogHint::None,
            applied_dialog_hint: DialogHint::None,
            decoration_mode: None,
            window_geometry: WindowGeometryTracker::default(),
            max_size: (0, 0).into(),
            min_size: (0, 0).into(),
            applied_icon: None,
            applied_icon_badge_color: None,
            host_icon: None,
        };

        let surface = surfaces.get_mut(&surface_id).location(loc!())?;
        surface.role = Some(Role::XdgToplevel(new_toplevel));
        Ok(registered_session_key)
    }

    pub(crate) fn host_toplevel_session(&self) -> Option<&HostXdgToplevelSession> {
        self.host_toplevel_session.as_ref()
    }

    pub(crate) fn host_toplevel_session_mut(&mut self) -> Option<&mut HostXdgToplevelSession> {
        self.host_toplevel_session.as_mut()
    }

    pub(crate) fn set_host_toplevel_session(&mut self, session: HostXdgToplevelSession) {
        self.host_toplevel_session = Some(session);
    }

    pub(crate) fn clear_host_toplevel_session(&mut self) -> Option<String> {
        self.host_toplevel_session.take().map(|session| {
            let name = session.name().to_owned();
            drop(session);
            name
        })
    }

    pub(crate) fn enter_reconnecting_state(&mut self) {
        self.resize_pacer = DragResizePacer::default();
        self.window_geometry.clear_pending();
        let grab_cleared = mem::replace(&mut self.grab_title_status, GrabTitleStatus::None)
            != GrabTitleStatus::None;
        if !self.reconnecting || grab_cleared {
            self.reconnecting = true;
            self.local_window.set_title(format_toplevel_title(
                &self.title_prefix,
                self.title.as_deref(),
                true,
                self.grab_title_status,
            ));
        }
    }

    pub(crate) fn set_grab_title_status(&mut self, status: GrabTitleStatus) -> bool {
        if self.grab_title_status == status {
            return false;
        }
        self.grab_title_status = status;
        self.local_window.set_title(format_toplevel_title(
            &self.title_prefix,
            self.title.as_deref(),
            self.reconnecting,
            self.grab_title_status,
        ));
        true
    }

    fn set_title(&mut self, title: Option<String>, force_update: bool) {
        let changed = self.title != title;
        if changed {
            self.title = title;
        }
        if force_update || (changed && self.title.is_some()) {
            self.local_window.set_title(format_toplevel_title(
                &self.title_prefix,
                self.title.as_deref(),
                self.reconnecting,
                self.grab_title_status,
            ));
        }
    }

    fn sync_maximized_and_fullscreen(
        &mut self,
        maximized: Option<bool>,
        fullscreen: Option<FullscreenState>,
        output_state: &OutputState,
    ) {
        if self.maximized != maximized {
            self.maximized = maximized;
            if let Some(is_maximized) = maximized {
                if is_maximized {
                    self.local_window.set_maximized();
                } else {
                    self.local_window.unset_maximized();
                }
            }
        }
        if self.fullscreen != fullscreen {
            self.fullscreen = fullscreen;
            match fullscreen {
                Some(FullscreenState::Set(output_id)) => {
                    self.pinned_fullscreen_output_id = None;
                    self.pending_fullscreen_request = Some(true);
                    let output = output_id.and_then(|id| find_output(output_state, id));
                    self.local_window.set_fullscreen(output.as_ref());
                },
                Some(FullscreenState::Unset) => {
                    self.pinned_fullscreen_output_id = None;
                    self.pending_fullscreen_request = Some(false);
                    self.local_window.unset_fullscreen();
                },
                // Intentionally leave host fullscreen untouched on `None` so
                // client-driven `--fullscreen` / `SetFullscreen` survives
                // reconnect resyncs.
                None => {},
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

    pub(crate) fn sync_tag(&mut self, tag_manager: Option<&HostToplevelTagManager>) {
        let Some(tag_manager) = tag_manager else {
            return;
        };
        if let ToplevelTagAction::Send(value) =
            plan_toplevel_tag_update(self.applied_tag.as_deref(), self.desired_tag.as_deref())
        {
            tag_manager.set_toplevel_tag(self.local_window.xdg_toplevel(), value);
            self.applied_tag.clone_from(&self.desired_tag);
        }
    }

    pub(crate) fn sync_description(&mut self, tag_manager: Option<&HostToplevelTagManager>) {
        let Some(tag_manager) = tag_manager else {
            return;
        };
        if let ToplevelTagAction::Send(value) = plan_toplevel_tag_update(
            self.applied_description.as_deref(),
            self.desired_description.as_deref(),
        ) {
            tag_manager.set_toplevel_description(self.local_window.xdg_toplevel(), value);
            self.applied_description
                .clone_from(&self.desired_description);
        }
    }

    pub(crate) fn set_tag(
        &mut self,
        tag: Option<String>,
        tag_manager: Option<&HostToplevelTagManager>,
    ) {
        self.desired_tag = tag.and_then(normalize_toplevel_tag_string);
        self.sync_tag(tag_manager);
    }

    pub(crate) fn set_description(
        &mut self,
        description: Option<String>,
        tag_manager: Option<&HostToplevelTagManager>,
    ) {
        self.desired_description = description.and_then(normalize_toplevel_tag_string);
        self.sync_description(tag_manager);
    }

    pub(crate) fn clear_applied_tags(&mut self) {
        self.applied_tag = None;
        self.applied_description = None;
    }

    pub(crate) fn sync_dialog_hint(
        &mut self,
        dialog_manager: Option<&HostXdgWmDialog>,
        qh: &QueueHandle<WprsClientState>,
    ) {
        let Some(dialog_manager) = dialog_manager else {
            return;
        };
        match plan_xdg_dialog_update(self.applied_dialog_hint, self.desired_dialog_hint) {
            XdgDialogAction::Noop => {},
            XdgDialogAction::CreateDialog => {
                assert!(
                    self.host_dialog.is_none(),
                    "DialogHint::None must not have an active HostXdgDialog",
                );
                self.host_dialog =
                    Some(dialog_manager.get_xdg_dialog(self.local_window.xdg_toplevel(), qh));
                self.applied_dialog_hint = DialogHint::Dialog;
            },
            XdgDialogAction::CreateModalDialog => {
                assert!(
                    self.host_dialog.is_none(),
                    "DialogHint::None must not have an active HostXdgDialog",
                );
                let dialog = dialog_manager.get_xdg_dialog(self.local_window.xdg_toplevel(), qh);
                dialog.set_modal();
                self.host_dialog = Some(dialog);
                self.applied_dialog_hint = DialogHint::Modal;
            },
            XdgDialogAction::SetModal => {
                self.host_dialog
                    .as_ref()
                    .expect("applied DialogHint::Dialog must have an active HostXdgDialog")
                    .set_modal();
                self.applied_dialog_hint = DialogHint::Modal;
            },
            XdgDialogAction::UnsetModal => {
                self.host_dialog
                    .as_ref()
                    .expect("applied DialogHint::Modal must have an active HostXdgDialog")
                    .unset_modal();
                self.applied_dialog_hint = DialogHint::Dialog;
            },
            XdgDialogAction::DestroyDialog => {
                self.host_dialog = None;
                self.applied_dialog_hint = DialogHint::None;
            },
        }
    }

    pub(crate) fn set_dialog_hint(
        &mut self,
        hint: DialogHint,
        dialog_manager: Option<&HostXdgWmDialog>,
        qh: &QueueHandle<WprsClientState>,
    ) {
        self.desired_dialog_hint = hint;
        self.sync_dialog_hint(dialog_manager, qh);
    }

    pub(crate) fn clear_host_dialog(&mut self) {
        self.host_dialog = None;
        self.applied_dialog_hint = DialogHint::None;
    }

    pub(crate) fn current_window_geometry(&self) -> Option<Rectangle<i32>> {
        self.window_geometry.current()
    }

    pub(crate) fn is_fullscreen(&self) -> bool {
        self.last_host_configure
            .is_some_and(|configure| configure.state.is_fullscreen())
            || self.pending_fullscreen_request == Some(true)
    }

    pub(crate) fn on_fullscreen_request(&mut self, fullscreen: bool) {
        self.pending_fullscreen_request = Some(fullscreen);
    }

    pub(crate) fn record_host_configure(
        &mut self,
        configure: ToplevelConfigure,
        is_suspended: bool,
    ) {
        let was_host_fullscreen = self
            .last_host_configure
            .is_some_and(|prev| prev.state.is_fullscreen());
        let now_host_fullscreen = configure.state.is_fullscreen();
        if was_host_fullscreen != now_host_fullscreen
            || self.pending_fullscreen_request == Some(now_host_fullscreen)
        {
            self.pending_fullscreen_request = None;
        }
        self.last_host_configure = Some(configure);
        self.last_host_suspended = is_suspended;
    }

    pub(crate) fn has_window_border(&self) -> bool {
        self.window_border.is_some()
    }

    pub(crate) fn mark_border_z_order_dirty(&mut self) {
        if let Some(border) = self.window_border.as_mut() {
            border.mark_z_order_dirty();
        }
    }

    pub(crate) fn clear_window_border(&mut self) {
        self.window_border = None;
    }

    pub(crate) fn ensure_border_above_anchor(&mut self, anchor: &WlSurface) {
        if let Some(border) = self.window_border.as_mut() {
            border.ensure_above_anchor(anchor);
        }
    }

    pub(crate) fn sync_window_border(
        &mut self,
        border_rect: Option<Rectangle<i32>>,
        top_anchor: &WlSurface,
        ctx: &BorderSyncContext<'_>,
    ) -> bool {
        let Some(color) = ctx.color else {
            return false;
        };
        let desired_strips = if self.is_fullscreen() {
            [None; 4]
        } else {
            border_rect
                .map(|rect| plan_border_strips(rect, ctx.width))
                .unwrap_or([None; 4])
        };
        let any_visible = desired_strips.iter().any(Option::is_some);
        if !any_visible && self.window_border.is_none() {
            return false;
        }
        let border = match self.window_border.as_mut() {
            Some(border) => border,
            None => match WindowBorder::new(self.local_window.wl_surface(), color, ctx) {
                Ok(border) => self.window_border.insert(border),
                Err(err) => {
                    warn!("Failed to initialize window border overlay: {err:#}");
                    return false;
                },
            },
        };
        border.sync(
            color,
            desired_strips,
            any_visible.then_some(top_anchor),
            ctx,
        )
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
        self.post_restore_fullscreen_retried = false;
        self.pinned_fullscreen_output_id = None;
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

    #[instrument(skip_all, level = "debug")]
    fn set_icon(
        &mut self,
        update: ToplevelIconUpdate,
        badge_color: Option<Rgba8>,
        icon_manager: Option<&XdgToplevelIconManagerV1>,
        shm_state: &Shm,
        qh: &QueueHandle<WprsClientState>,
    ) -> Result<bool> {
        let desired = match update {
            ToplevelIconUpdate::Unchanged => return Ok(false),
            ToplevelIconUpdate::Clear => None,
            ToplevelIconUpdate::Set(icon) if icon.is_empty() => None,
            ToplevelIconUpdate::Set(icon) => Some(icon),
        };
        let effective_badge = desired
            .as_ref()
            .and_then(|icon| badge_color.filter(|color| color.a > 0 && !icon.buffers.is_empty()));
        if self.applied_icon == desired && self.applied_icon_badge_color == effective_badge {
            return Ok(false);
        }
        let Some(icon_manager) = icon_manager else {
            self.applied_icon = desired;
            self.applied_icon_badge_color = effective_badge;
            return Ok(false);
        };
        let new_host_icon = desired
            .as_ref()
            .map(|icon| HostToplevelIcon::new(icon, effective_badge, icon_manager, shm_state, qh))
            .transpose()
            .location(loc!())?;
        icon_manager.set_icon(
            self.local_window.xdg_toplevel(),
            new_host_icon.as_ref().map(|icon| &icon.icon),
        );
        self.host_icon = new_host_icon;
        self.applied_icon = desired;
        self.applied_icon_badge_color = effective_badge;
        Ok(true)
    }

    #[instrument(skip_all, level = "debug")]
    pub(crate) fn refresh_icon_badge(
        &mut self,
        badge_color: Option<Rgba8>,
        icon_manager: Option<&XdgToplevelIconManagerV1>,
        shm_state: &Shm,
        qh: &QueueHandle<WprsClientState>,
    ) -> Result<bool> {
        let Some(icon) = self.applied_icon.as_ref() else {
            return Ok(false);
        };
        if icon.buffers.is_empty() {
            return Ok(false);
        }
        let effective_badge = badge_color.filter(|color| color.a > 0);
        if self.applied_icon_badge_color == effective_badge {
            return Ok(false);
        }
        let Some(icon_manager) = icon_manager else {
            self.applied_icon_badge_color = effective_badge;
            return Ok(false);
        };
        let new_host_icon =
            HostToplevelIcon::new(icon, effective_badge, icon_manager, shm_state, qh)
                .location(loc!())?;
        icon_manager.set_icon(self.local_window.xdg_toplevel(), Some(&new_host_icon.icon));
        self.host_icon = Some(new_host_icon);
        self.applied_icon_badge_color = effective_badge;
        Ok(true)
    }

    pub(crate) fn update(
        surface_state: SurfaceState,
        surface_id: WlSurfaceId,
        desired_parent: Option<ClientSurface>,
        parent_window: Option<&Window>,
        surfaces: &mut HashMap<WlSurfaceId, RemoteSurface>,
        output_state: &OutputState,
        icon_manager: Option<&XdgToplevelIconManagerV1>,
        icon_badge_color: Option<Rgba8>,
        tag_manager: Option<&HostToplevelTagManager>,
        dialog_manager: Option<&HostXdgWmDialog>,
        shm_state: &Shm,
        qh: &QueueHandle<WprsClientState>,
        rebound_from_preserve: bool,
    ) -> Result<bool> {
        let toplevel_state = surface_state
            .role
            .location(loc!())?
            .into_xdg_toplevel()
            // The error type is the enum. :(
            .map_err(|_| anyhow!("role wasn't xdg toplevel"))
            .location(loc!())?;

        let remote_toplevel = surfaces
            .get_mut(&surface_id)
            .location(loc!())?
            .role
            .as_mut()
            .location(loc!())?
            .as_xdg_toplevel_mut()
            .location(loc!())?;

        let exited_reconnecting = mem::replace(&mut remote_toplevel.reconnecting, false);
        remote_toplevel.apply_parent_update(desired_parent, parent_window);
        if rebound_from_preserve {
            remote_toplevel.sync_maximized_and_fullscreen(
                toplevel_state.maximized,
                toplevel_state.fullscreen,
                output_state,
            );
        }

        if let Some(xdg_surface_state) = &surface_state.xdg_surface_state {
            if let Some(window_geometry) = xdg_surface_state.window_geometry {
                remote_toplevel.window_geometry.stage(window_geometry);
            }
            remote_toplevel.set_max_size(xdg_surface_state.max_size);
            remote_toplevel.set_min_size(xdg_surface_state.min_size);
        }

        remote_toplevel.set_title(
            toplevel_state.title,
            exited_reconnecting || rebound_from_preserve,
        );
        remote_toplevel.set_app_id(toplevel_state.app_id);
        remote_toplevel.set_tag(toplevel_state.tag, tag_manager);
        remote_toplevel.set_description(toplevel_state.description, tag_manager);
        remote_toplevel.set_dialog_hint(toplevel_state.dialog_hint, dialog_manager, qh);
        remote_toplevel.set_decoration_mode(toplevel_state.decoration_mode);
        let icon_updated = remote_toplevel
            .set_icon(
                toplevel_state.icon,
                icon_badge_color,
                icon_manager,
                shm_state,
                qh,
            )
            .warn(loc!())
            .unwrap_or(false);

        Ok(icon_updated)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn apply(
        client_id: ClientId,
        surface_state: SurfaceState,
        surface_id: WlSurfaceId,
        desired_parent: Option<ClientSurface>,
        parent_window: Option<&Window>,
        surfaces: &mut HashMap<WlSurfaceId, RemoteSurface>,
        xdg_shell_state: &XdgShell,
        output_state: &OutputState,
        icon_manager: Option<&XdgToplevelIconManagerV1>,
        icon_badge_color: Option<Rgba8>,
        tag_manager: Option<&HostToplevelTagManager>,
        dialog_manager: Option<&HostXdgWmDialog>,
        shm_state: &Shm,
        server_instance_id: Option<[u8; 16]>,
        host_session: Option<&mut HostXdgSession>,
        qh: &QueueHandle<WprsClientState>,
        title_prefix: &str,
        client_fullscreen: bool,
        pinned_fullscreen_output: Option<(u32, WlOutput)>,
        rebound_from_preserve: bool,
    ) -> Result<(bool, Option<String>)> {
        let registered_session_key = Self::set_role(
            client_id,
            &surface_state,
            surface_id,
            desired_parent,
            parent_window,
            surfaces,
            xdg_shell_state,
            output_state,
            server_instance_id,
            host_session,
            qh,
            title_prefix,
            client_fullscreen,
            pinned_fullscreen_output,
        )
        .location(loc!())?;
        let icon_updated = Self::update(
            surface_state,
            surface_id,
            desired_parent,
            parent_window,
            surfaces,
            output_state,
            icon_manager,
            icon_badge_color,
            tag_manager,
            dialog_manager,
            shm_state,
            qh,
            rebound_from_preserve,
        )?;
        Ok((icon_updated, registered_session_key))
    }
}

#[derive(Debug)]
pub struct RemoteXdgPopup {
    pub local_popup: popup::Popup,
    pub(crate) parent: WlSurfaceId,
    pub configured: bool,
    window_geometry: WindowGeometryTracker,
    pub positioner: XdgPositioner,
    pub last_reposition_token: Option<u32>,
}

impl RemoteXdgPopup {
    pub fn new_positioner(
        xdg_shell_state: &XdgShell,
        positioner: &XdgPositioner,
    ) -> Result<xdg::XdgPositioner> {
        let new_positioner = xdg::XdgPositioner::new(xdg_shell_state).location(loc!())?;
        new_positioner.set_size(positioner.width, positioner.height);
        new_positioner.set_anchor_rect(
            positioner.anchor_rect.loc.x,
            positioner.anchor_rect.loc.y,
            positioner.anchor_rect.size.w,
            positioner.anchor_rect.size.h,
        );
        new_positioner.set_anchor(
            xdg_positioner::Anchor::try_from(positioner.anchor_edges)
                // The error type is (). :(
                .map_err(|_| anyhow!("invalid anchor"))
                .location(loc!())?,
        );
        new_positioner.set_gravity(
            xdg_positioner::Gravity::try_from(positioner.gravity)
                // The error type is (). :(
                .map_err(|_| anyhow!("invalid anchor"))
                .location(loc!())?,
        );
        new_positioner.set_constraint_adjustment(
            xdg_positioner::ConstraintAdjustment::from_bits_retain(
                positioner.constraint_adjustment,
            ),
        );
        new_positioner.set_offset(positioner.offset.x, positioner.offset.y);
        if positioner.reactive {
            new_positioner.set_reactive();
        }
        if let Some(parent_size) = &positioner.parent_size {
            new_positioner.set_parent_size(parent_size.w, parent_size.h);
        };
        if let Some(parent_configure) = positioner.parent_configure {
            new_positioner.set_parent_configure(parent_configure);
        };
        Ok(new_positioner)
    }

    pub(crate) fn set_role(
        surface_state: &SurfaceState,
        surface_id: WlSurfaceId,
        surfaces: &mut HashMap<WlSurfaceId, RemoteSurface>,
        xdg_shell_state: &XdgShell,
        seat: Option<&WlSeat>,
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
            .xdg_surface();

        let positioner =
            Self::new_positioner(xdg_shell_state, &popup_state.positioner).location(loc!())?;

        let local_surface = surfaces
            .get_mut(&surface_id)
            .location(loc!())?
            .local_surface
            .take()
            .location(loc!())?;

        let local_popup = popup::Popup::from_surface(
            parent.as_ref(),
            &positioner,
            qh,
            local_surface,
            xdg_shell_state,
        )
        .location(loc!())?;

        if let (Some(grab_serial), Some(seat)) = (popup_state.grab_serial, seat) {
            local_popup.xdg_popup().grab(seat, grab_serial);
        }

        let new_popup = Self {
            local_popup,
            parent: popup_state.parent_surface_id,
            configured: false,
            window_geometry: WindowGeometryTracker::default(),
            positioner: popup_state.positioner,
            last_reposition_token: popup_state.reposition_token,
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
            remote_popup.window_geometry.stage(window_geometry);
        }

        let popup_state = surface_state.xdg_popup().location(loc!())?;
        let reposition_changed = remote_popup.positioner != popup_state.positioner
            || (popup_state.reposition_token.is_some()
                && remote_popup.last_reposition_token != popup_state.reposition_token);
        if reposition_changed {
            let positioner =
                Self::new_positioner(xdg_shell_state, &popup_state.positioner).location(loc!())?;
            remote_popup
                .local_popup
                .reposition(&positioner, popup_state.reposition_token.unwrap_or(0));
            remote_popup.positioner = popup_state.positioner;
            remote_popup.last_reposition_token = popup_state.reposition_token;
        }

        Ok(())
    }

    pub fn apply(
        surface_state: SurfaceState,
        surface_id: WlSurfaceId,
        surfaces: &mut HashMap<WlSurfaceId, RemoteSurface>,
        xdg_shell_state: &XdgShell,
        seat: Option<&WlSeat>,
        qh: &QueueHandle<WprsClientState>,
    ) -> Result<()> {
        Self::set_role(
            &surface_state,
            surface_id,
            surfaces,
            xdg_shell_state,
            seat,
            qh,
        )
        .location(loc!())?;
        let surface = surfaces.get_mut(&surface_id).location(loc!())?;
        Self::update(surface_state, surface, xdg_shell_state)
    }
}

#[cfg(kani)]
#[path = "xdg_shell_kani.rs"]
mod kani_proofs;

#[cfg(test)]
#[path = "xdg_shell_tests.rs"]
mod tests;

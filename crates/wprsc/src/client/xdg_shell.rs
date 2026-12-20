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

use smithay_client_toolkit::globals::ProvidesBoundGlobal;
use smithay_client_toolkit::output::OutputState;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::QueueHandle;
use smithay_client_toolkit::reexports::client::protocol::wl_buffer::WlBuffer;
use smithay_client_toolkit::reexports::client::protocol::wl_output::WlOutput;
use smithay_client_toolkit::reexports::client::protocol::wl_seat::WlSeat;
use smithay_client_toolkit::reexports::client::protocol::wl_surface::WlSurface;
use smithay_client_toolkit::reexports::protocols::xdg::decoration::zv1::client::zxdg_decoration_manager_v1::ZxdgDecorationManagerV1;
use smithay_client_toolkit::reexports::protocols::xdg::decoration::zv1::client::zxdg_toplevel_decoration_v1;
use smithay_client_toolkit::reexports::protocols::xdg::decoration::zv1::client::zxdg_toplevel_decoration_v1::ZxdgToplevelDecorationV1;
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
use wprs_protocol::host_color::Rgba8;
use wprs_protocol::prelude::*;
use wprs_protocol::serialization::ClientId;
use wprs_protocol::serialization::geometry::Rectangle;
use wprs_protocol::serialization::geometry::Size;
use wprs_protocol::serialization::wayland::BufferAssignment;
use wprs_protocol::serialization::wayland::ClientSurface;
use wprs_protocol::serialization::wayland::SurfaceState;
use wprs_protocol::serialization::wayland::ToplevelIcon;
use wprs_protocol::serialization::wayland::ToplevelIconUpdate;
use wprs_protocol::serialization::wayland::WlSurfaceId;
use wprs_protocol::serialization::xdg_shell::DecorationIntent;
use wprs_protocol::serialization::xdg_shell::DecorationMode;
use wprs_protocol::serialization::xdg_shell::DialogHint;
use wprs_protocol::serialization::xdg_shell::FullscreenState;
use wprs_protocol::serialization::xdg_shell::ToplevelConfigure;
use wprs_protocol::serialization::xdg_shell::ToplevelSessionBinding;
use wprs_protocol::serialization::xdg_shell::ToplevelSessionMode;
use wprs_protocol::serialization::xdg_shell::WindowState;
use wprs_protocol::serialization::xdg_shell::WmCapabilities;
use wprs_protocol::serialization::xdg_shell::XdgPositioner;
use wprs_protocol::serialization::xdg_shell::normalize_toplevel_tag_string;

/// Maximum duration a drag-resize configure remains in flight before a newer
/// resizing configure is dispatched anyway (safeguards against clamped or
/// fixed-size apps whose identical-pixel commit is elided by `wprsd`).
pub const RESIZE_IN_FLIGHT_TIMEOUT: Duration = Duration::from_millis(250);

/// Commit signal passed to [`DragResizePacer::on_commit`].
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub enum ResizeCommitOutcome {
    /// The surface presented a visual or geometry update (new buffer on the
    /// toplevel or a synchronized child subsurface, or changed viewport /
    /// window geometry), completing any in-flight resize step.
    Presented,
    /// The surface unmapped (`BufferAssignment::Removed`), cancelling any
    /// queued resize configure.
    Unmapped,
    /// No buffer or geometry progress occurred (e.g. title-only update).
    NoVisualChange,
}

impl ResizeCommitOutcome {
    pub fn from_commit(
        buffer: Option<&BufferAssignment>,
        presented_without_own_buffer: bool,
    ) -> Self {
        match buffer {
            Some(
                BufferAssignment::New(_)
                | BufferAssignment::LocalShm(_)
                | BufferAssignment::LocalDmabuf(_)
                | BufferAssignment::SinglePixel(_),
            ) => Self::Presented,
            Some(BufferAssignment::Removed) => Self::Unmapped,
            None if presented_without_own_buffer => Self::Presented,
            None => Self::NoVisualChange,
        }
    }
}

/// Non-size configure fields that must bypass drag-resize coalescing whenever
/// they change so state transitions (`SUSPENDED`, `ACTIVATED`, `MAXIMIZED`,
/// `FULLSCREEN`, `TILED_*`, decoration mode, bounds, capabilities, or session
/// restore) are never swallowed behind an in-flight resize step.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
struct NonSizeConfigureKey {
    states_without_resizing: WindowState,
    decoration_mode: DecorationMode,
    suggested_bounds: Option<Size<u32>>,
    capabilities: WmCapabilities,
    session_restored: bool,
}

impl NonSizeConfigureKey {
    fn from_configure(configure: &ToplevelConfigure) -> Self {
        Self {
            states_without_resizing: WindowState::from_bits_truncate(
                configure.state.bits() & !WindowState::RESIZING.bits(),
            ),
            decoration_mode: configure.decoration_mode,
            suggested_bounds: configure.suggested_bounds,
            capabilities: configure.capabilities,
            session_restored: configure.session_restored,
        }
    }
}

/// Paces host drag-resize `xdg_toplevel.configure` events to at most one
/// resize round-trip in flight per toplevel.
///
/// While `WindowState::RESIZING` is active and a resize configure is already in
/// flight, newer pure-size resizing configures coalesce to the latest configure
/// and flush once the remote surface commits a visual/geometry update (or once
/// [`RESIZE_IN_FLIGHT_TIMEOUT`] elapses). Initial configures, non-resizing
/// configures, and configures changing any non-size state bypass pacing and
/// drop any queued resize immediately.
#[derive(Debug, Default, Copy, Clone, Eq, PartialEq)]
pub struct DragResizePacer {
    in_flight_since: Option<Instant>,
    pending: Option<ToplevelConfigure>,
    last_sent_non_size: Option<NonSizeConfigureKey>,
    generation: u64,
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
            cfg.capabilities.bits().hash(state);
            cfg.session_restored.hash(state);
        }
        self.last_sent_non_size.is_some().hash(state);
        if let Some(key) = self.last_sent_non_size {
            key.states_without_resizing.bits().hash(state);
            mem::discriminant(&key.decoration_mode).hash(state);
            key.suggested_bounds.map(|s| (s.w, s.h)).hash(state);
            key.capabilities.bits().hash(state);
            key.session_restored.hash(state);
        }
        self.generation.hash(state);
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
        let non_size_key = NonSizeConfigureKey::from_configure(&configure);
        let non_size_changed = self
            .last_sent_non_size
            .is_some_and(|prev| prev != non_size_key);
        let send_now = is_initial
            || !is_resizing
            || non_size_changed
            || self.in_flight_since.is_none_or(|sent_at| {
                now.saturating_duration_since(sent_at) >= RESIZE_IN_FLIGHT_TIMEOUT
            });
        if send_now {
            self.in_flight_since = is_resizing.then_some(now);
            self.last_sent_non_size = Some(non_size_key);
            if self.pending.take().is_some() {
                self.generation = self.generation.wrapping_add(1);
            }
            Some(configure)
        } else {
            if self.pending.is_none() {
                self.generation = self.generation.wrapping_add(1);
            }
            self.pending = Some(configure);
            None
        }
    }

    pub fn on_commit(
        &mut self,
        outcome: ResizeCommitOutcome,
        now: Instant,
    ) -> Option<ToplevelConfigure> {
        match outcome {
            ResizeCommitOutcome::Presented => match self.pending.take() {
                Some(next) => {
                    self.in_flight_since = Some(now);
                    self.last_sent_non_size = Some(NonSizeConfigureKey::from_configure(&next));
                    self.generation = self.generation.wrapping_add(1);
                    Some(next)
                },
                None => {
                    self.in_flight_since = None;
                    None
                },
            },
            ResizeCommitOutcome::Unmapped => {
                self.in_flight_since = None;
                if self.pending.take().is_some() {
                    self.generation = self.generation.wrapping_add(1);
                }
                None
            },
            ResizeCommitOutcome::NoVisualChange => None,
        }
    }

    pub fn pending_deadline(&self) -> Option<(u64, Instant)> {
        if self.pending.is_some() {
            self.in_flight_since
                .map(|sent_at| (self.generation, sent_at + RESIZE_IN_FLIGHT_TIMEOUT))
        } else {
            None
        }
    }

    pub fn flush_if_timed_out(
        &mut self,
        generation: u64,
        now: Instant,
    ) -> Option<ToplevelConfigure> {
        if self.generation != generation {
            return None;
        }
        let sent_at = self.in_flight_since?;
        if now.saturating_duration_since(sent_at) < RESIZE_IN_FLIGHT_TIMEOUT {
            return None;
        }
        let next = self.pending.take()?;
        self.in_flight_since = Some(now);
        self.last_sent_non_size = Some(NonSizeConfigureKey::from_configure(&next));
        self.generation = self.generation.wrapping_add(1);
        Some(next)
    }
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
    pub fn stage(&mut self, geometry: Rectangle<i32>) -> bool {
        let effective = self.pending.or(self.applied);
        let changed = effective != Some(geometry);
        if self.applied == Some(geometry) {
            self.pending = None;
        } else {
            self.pending = Some(geometry);
        }
        changed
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

/// User data attached to a host `zxdg_toplevel_decoration_v1` proxy so its
/// `configure` events update the owning [`RemoteXdgToplevel`].
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) struct HostToplevelDecorationData(pub(crate) ClientSurface);

/// RAII wrapper around a host `zxdg_toplevel_decoration_v1` proxy.
///
/// Must always be dropped strictly before the associated `xdg_toplevel` is
/// destroyed.
#[derive(Debug)]
struct HostToplevelDecoration(ZxdgToplevelDecorationV1);

impl Drop for HostToplevelDecoration {
    fn drop(&mut self) {
        self.0.destroy();
    }
}

#[derive(Debug)]
pub struct RemoteXdgToplevel {
    // Declared ahead of `local_window` so `WindowBorder::drop`,
    // `HostXdgToplevelSession::drop`, `HostXdgDialog::drop`, and
    // `HostToplevelDecoration::drop` send border
    // `wp_viewport`/`wl_subsurface`/`wl_surface.destroy`,
    // `xdg_toplevel_session_v1.destroy`, `xdg_dialog_v1.destroy`, and
    // `zxdg_toplevel_decoration_v1.destroy` strictly before `Window` drops and
    // sends `xdg_toplevel.destroy` / `xdg_surface.destroy` /
    // `wl_surface.destroy`.
    window_border: Option<WindowBorder>,
    host_toplevel_session: Option<HostXdgToplevelSession>,
    host_dialog: Option<HostXdgDialog>,
    host_decoration: Option<HostToplevelDecoration>,
    pending_host_decoration_mode: Option<DecorationMode>,
    pub local_window: Window,
    pub(crate) session_restored: bool,
    pub(crate) pending_session_restored: bool,
    pub(crate) post_restore_fullscreen_retried: bool,
    pub configured: bool,
    needs_remap_state_resync: bool,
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
    pub decoration_intent: DecorationIntent,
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

        // Create the SCTK window without an implicit `zxdg_toplevel_decoration_v1`
        // so `NoDecorationObject` never triggers host SSD frames on SSD-default
        // compositors, and so post-map creation/destruction of the decoration
        // object can be managed directly via `host_decoration`.
        let local_window =
            xdg_shell_state.create_window(local_surface, WindowDecorations::None, qh);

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
            host_decoration: None,
            pending_host_decoration_mode: None,
            local_window,
            session_restored: false,
            pending_session_restored: false,
            post_restore_fullscreen_retried: false,
            configured: false,
            needs_remap_state_resync: false,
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
            decoration_intent: DecorationIntent::NoDecorationObject,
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

    pub(crate) fn remove_host_toplevel_session(&mut self) -> Option<String> {
        self.host_toplevel_session
            .take()
            .map(HostXdgToplevelSession::remove_and_destroy)
    }

    /// Tears down the host toplevel session handle when a remote window closes
    /// or its remote client disconnects: calls `remove_and_destroy` for
    /// `wprsc`-native `"surf:..."` keys (sending `xx_toplevel_session_v1.remove`
    /// on `xx` hosts) while only sending `destroy()` for `"app:..."` keys so
    /// app-owned placement survives close/crash until `wprsd` removes it.
    pub(crate) fn detach_or_remove_host_toplevel_session(&mut self) -> Option<String> {
        self.host_toplevel_session.take().map(|session| {
            if crate::client::xdg_session::is_surface_session_key(session.name()) {
                session.remove_and_destroy()
            } else {
                let name = session.name().to_owned();
                drop(session);
                name
            }
        })
    }

    pub(crate) fn enter_reconnecting_state(&mut self) {
        self.resize_pacer = DragResizePacer::default();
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
        if title.as_deref().is_some_and(|t| t.contains('\0')) {
            warn!("Ignoring xdg_toplevel title containing an interior NUL byte.");
            return;
        }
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
        if app_id.as_deref().is_some_and(|a| a.contains('\0')) {
            warn!("Ignoring xdg_toplevel app_id containing an interior NUL byte.");
            return;
        }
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

    pub(crate) fn pending_host_decoration_mode(&self) -> Option<DecorationMode> {
        self.pending_host_decoration_mode
    }

    pub(crate) fn on_host_decoration_configure(
        &mut self,
        proxy: &ZxdgToplevelDecorationV1,
        mode: DecorationMode,
    ) {
        if self
            .host_decoration
            .as_ref()
            .is_some_and(|active| &active.0 == proxy)
        {
            self.pending_host_decoration_mode = Some(mode);
        }
    }

    /// Applies `intent` to the host `zxdg_toplevel_decoration_v1` proxy and
    /// returns `true` if an existing host decoration object was destroyed
    /// (which takes effect on the host compositor on the next
    /// `wl_surface.commit()`).
    pub(crate) fn set_decoration_intent(
        &mut self,
        intent: DecorationIntent,
        decoration_manager: Option<&ZxdgDecorationManagerV1>,
        client_surface: ClientSurface,
        qh: &QueueHandle<WprsClientState>,
    ) -> bool {
        if self.decoration_intent == intent {
            return false;
        }
        self.decoration_intent = intent;
        match intent {
            DecorationIntent::NoDecorationObject => {
                let destroyed = self.host_decoration.take().is_some();
                self.pending_host_decoration_mode = None;
                destroyed
            },
            DecorationIntent::ServerDefault
            | DecorationIntent::Client
            | DecorationIntent::Server => {
                let Some(manager) = decoration_manager else {
                    return false;
                };
                let created = self.host_decoration.is_none();
                let decoration = self.host_decoration.get_or_insert_with(|| {
                    HostToplevelDecoration(manager.get_toplevel_decoration(
                        self.local_window.xdg_toplevel(),
                        qh,
                        HostToplevelDecorationData(client_surface),
                    ))
                });
                match intent {
                    DecorationIntent::NoDecorationObject => unreachable!(),
                    DecorationIntent::ServerDefault => {
                        if !created {
                            decoration.0.unset_mode();
                        }
                    },
                    DecorationIntent::Client => {
                        decoration
                            .0
                            .set_mode(zxdg_toplevel_decoration_v1::Mode::ClientSide);
                    },
                    DecorationIntent::Server => {
                        decoration
                            .0
                            .set_mode(zxdg_toplevel_decoration_v1::Mode::ServerSide);
                    },
                }
                false
            },
        }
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

    pub(crate) fn flush_pending_window_geometry(&mut self) {
        if self.configured {
            self.window_geometry.flush(self.local_window.xdg_surface());
        }
    }

    pub(crate) fn reset_on_unmap(&mut self) {
        self.configured = false;
        self.needs_remap_state_resync = true;
        self.post_restore_fullscreen_retried = false;
        self.pinned_fullscreen_output_id = None;
        self.window_geometry.reset();
        self.applied_parent = None;
        self.maximized = None;
        self.fullscreen = None;
        self.title = None;
        self.app_id = None;
        self.applied_tag = None;
        self.applied_description = None;
        self.applied_dialog_hint = DialogHint::None;
        self.host_dialog = None;
        self.host_decoration = None;
        self.pending_host_decoration_mode = None;
        self.decoration_intent = DecorationIntent::NoDecorationObject;
        self.min_size = (0, 0).into();
        self.max_size = (0, 0).into();
        self.applied_icon = None;
        self.host_icon = None;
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
        client_id: ClientId,
        surface_state: SurfaceState,
        surface_id: WlSurfaceId,
        desired_parent: Option<ClientSurface>,
        parent_window: Option<&Window>,
        surfaces: &mut HashMap<WlSurfaceId, RemoteSurface>,
        output_state: &OutputState,
        decoration_manager: Option<&ZxdgDecorationManagerV1>,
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
        let remap_resync = mem::replace(&mut remote_toplevel.needs_remap_state_resync, false);
        remote_toplevel.apply_parent_update(desired_parent, parent_window);
        if rebound_from_preserve || remap_resync {
            remote_toplevel.sync_maximized_and_fullscreen(
                toplevel_state.maximized,
                toplevel_state.fullscreen,
                output_state,
            );
        }

        let mut window_geometry_changed = false;
        if let Some(xdg_surface_state) = &surface_state.xdg_surface_state {
            if let Some(window_geometry) = xdg_surface_state.window_geometry {
                window_geometry_changed = remote_toplevel.window_geometry.stage(window_geometry);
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
        remote_toplevel.set_decoration_intent(
            toplevel_state.decoration_intent,
            decoration_manager,
            ClientSurface {
                client: client_id,
                surface: surface_id,
            },
            qh,
        );
        let _icon_updated = remote_toplevel
            .set_icon(
                toplevel_state.icon,
                icon_badge_color,
                icon_manager,
                shm_state,
                qh,
            )
            .warn(loc!())
            .unwrap_or(false);

        Ok(window_geometry_changed)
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
        let decoration_manager =
            <XdgShell as ProvidesBoundGlobal<ZxdgDecorationManagerV1, 1>>::bound_global(
                xdg_shell_state,
            )
            .ok();
        let window_geometry_changed = Self::update(
            client_id,
            surface_state,
            surface_id,
            desired_parent,
            parent_window,
            surfaces,
            output_state,
            decoration_manager.as_ref(),
            icon_manager,
            icon_badge_color,
            tag_manager,
            dialog_manager,
            shm_state,
            qh,
            rebound_from_preserve,
        )?;
        Ok((window_geometry_changed, registered_session_key))
    }
}

#[derive(Debug)]
pub struct RemoteXdgPopup {
    pub local_popup: popup::Popup,
    pub(crate) parent: WlSurfaceId,
    pub configured: bool,
    window_geometry: WindowGeometryTracker,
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
        if new_positioner.version() >= xdg_positioner::REQ_SET_REACTIVE_SINCE {
            if positioner.reactive {
                new_positioner.set_reactive();
            }
            if let Some(parent_size) = &positioner.parent_size {
                new_positioner.set_parent_size(parent_size.w, parent_size.h);
            }
            if let Some(parent_configure) = positioner.parent_configure {
                new_positioner.set_parent_configure(parent_configure);
            }
        }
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

    pub fn update(surface_state: SurfaceState, surface: &mut RemoteSurface) -> Result<()> {
        let remote_popup = surface.xdg_popup_mut().location(loc!())?;
        if let Some(xdg_surface_state) = surface_state.xdg_surface_state
            && let Some(window_geometry) = xdg_surface_state.window_geometry
        {
            remote_popup.window_geometry.stage(window_geometry);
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
        Self::update(surface_state, surface)
    }
}

#[cfg(kani)]
#[path = "xdg_shell_kani.rs"]
mod kani_proofs;

#[cfg(test)]
#[path = "xdg_shell_tests.rs"]
mod tests;

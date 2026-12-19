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

//! Wayland presenter client for `wprsd` built on `smithay-client-toolkit` 0.21.
//!
//! Creates one `xdg_toplevel` window per captured monitor, presents PipeWire
//! SHM or zero-copy DMA-BUF frames (bridging `wp_linux_drm_syncobj_v1`
//! explicit synchronization when advertised by `wprsd` and enforcing
//! hybrid-GPU PCI checks), renders divergent remote cursors onto a desync,
//! click-through `wl_subsurface`, and captures pointer, relative-pointer,
//! keyboard, and touch input for EIS injection.

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::collections::VecDeque;
use std::env;
use std::ffi::OsStr;
use std::os::fd::AsFd;
use std::os::unix::net::UnixStream;
use std::path::PathBuf;

use anyhow::Context as _;
use anyhow::Result;
use anyhow::bail;
use smithay_client_toolkit::compositor::CompositorHandler;
use smithay_client_toolkit::compositor::CompositorState;
use smithay_client_toolkit::compositor::Region;
use smithay_client_toolkit::delegate_dispatch2;
use smithay_client_toolkit::delegate_registry;
use smithay_client_toolkit::dispatch2::Dispatch2;
use smithay_client_toolkit::dmabuf::DmabufFeedback;
use smithay_client_toolkit::dmabuf::DmabufHandler;
use smithay_client_toolkit::dmabuf::DmabufState;
use smithay_client_toolkit::output::OutputHandler;
use smithay_client_toolkit::output::OutputState;
use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::EventQueue;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::QueueHandle;
use smithay_client_toolkit::reexports::client::WEnum;
use smithay_client_toolkit::reexports::client::backend::ObjectId;
use smithay_client_toolkit::reexports::client::globals::registry_queue_init;
use smithay_client_toolkit::reexports::client::protocol::wl_buffer;
use smithay_client_toolkit::reexports::client::protocol::wl_keyboard;
use smithay_client_toolkit::reexports::client::protocol::wl_output;
use smithay_client_toolkit::reexports::client::protocol::wl_pointer;
use smithay_client_toolkit::reexports::client::protocol::wl_seat;
use smithay_client_toolkit::reexports::client::protocol::wl_shm;
use smithay_client_toolkit::reexports::client::protocol::wl_subsurface;
use smithay_client_toolkit::reexports::client::protocol::wl_surface;
use smithay_client_toolkit::reexports::client::protocol::wl_touch;
use smithay_client_toolkit::reexports::protocols::wp::linux_dmabuf::zv1::client::zwp_linux_buffer_params_v1;
use smithay_client_toolkit::reexports::protocols::wp::linux_dmabuf::zv1::client::zwp_linux_dmabuf_feedback_v1;
use smithay_client_toolkit::reexports::protocols::wp::linux_drm_syncobj::v1::client::wp_linux_drm_syncobj_manager_v1::WpLinuxDrmSyncobjManagerV1;
use smithay_client_toolkit::reexports::protocols::wp::linux_drm_syncobj::v1::client::wp_linux_drm_syncobj_surface_v1::WpLinuxDrmSyncobjSurfaceV1;
use smithay_client_toolkit::reexports::protocols::wp::linux_drm_syncobj::v1::client::wp_linux_drm_syncobj_timeline_v1::WpLinuxDrmSyncobjTimelineV1;
use smithay_client_toolkit::reexports::protocols::wp::relative_pointer::zv1::client::zwp_relative_pointer_v1;
use smithay_client_toolkit::reexports::protocols::wp::viewporter::client::wp_viewport::WpViewport;
use smithay_client_toolkit::reexports::protocols::wp::viewporter::client::wp_viewporter::WpViewporter;
use smithay_client_toolkit::registry::ProvidesRegistryState;
use smithay_client_toolkit::registry::RegistryState;
use smithay_client_toolkit::registry_handlers;
use smithay_client_toolkit::seat::Capability;
use smithay_client_toolkit::seat::SeatHandler;
use smithay_client_toolkit::seat::SeatState;
use smithay_client_toolkit::seat::pointer::PointerEvent;
use smithay_client_toolkit::seat::pointer::PointerEventKind;
use smithay_client_toolkit::seat::pointer::PointerHandler;
use smithay_client_toolkit::seat::relative_pointer::RelativeMotionEvent;
use smithay_client_toolkit::seat::relative_pointer::RelativePointerHandler;
use smithay_client_toolkit::seat::relative_pointer::RelativePointerState;
use smithay_client_toolkit::seat::touch::TouchHandler;
use smithay_client_toolkit::shell::WaylandSurface;
use smithay_client_toolkit::shell::xdg::XdgShell;
use smithay_client_toolkit::shell::xdg::window::Window;
use smithay_client_toolkit::shell::xdg::window::WindowConfigure;
use smithay_client_toolkit::shell::xdg::window::WindowDecorations;
use smithay_client_toolkit::shell::xdg::window::WindowHandler;
use smithay_client_toolkit::shm::Shm;
use smithay_client_toolkit::shm::ShmHandler;
use smithay_client_toolkit::shm::slot::Buffer as ShmBuffer;
use smithay_client_toolkit::shm::slot::SlotPool;
use smithay_client_toolkit::subcompositor::SubcompositorState;
use tracing::debug;
use tracing::info;
use tracing::warn;

use crate::gpu::DRM_FORMAT_MOD_INVALID;
use crate::gpu::can_forward_dmabuf_for_devices;
use crate::input::ScrollFramePlan;
use crate::input::map_cursor_to_surface;
use crate::input::plan_scroll_frame;
use crate::pipewire::BufferRelease;
use crate::pipewire::DmaBufPlane;
use crate::pipewire::FrameSyncTimeline;
use crate::portal::PortalStream;
use crate::spa_pod::CursorBitmap;
use crate::spa_pod::DamageRect;
use crate::spa_pod::MetaCursor;
use crate::spa_pod::PixelFormat;
use crate::syncobj::BufferLease;
use crate::syncobj::ReleaseDisposition;
use crate::syncobj::split_timeline_point;

#[cfg(test)]
#[path = "wayland_tests.rs"]
mod tests;

const APP_ID: &str = "org.wprs.shadow";
const DEFAULT_WINDOW_WIDTH: u32 = 1280;
const DEFAULT_WINDOW_HEIGHT: u32 = 720;

/// Resolves an optional `--wayland-display` override into a Unix socket path
/// without mutating process environment variables.
///
/// Returns `Ok(None)` when `display` is `None` (caller should use
/// [`Connection::connect_to_env`]).
pub fn resolve_wayland_socket_path(
    display: Option<&str>,
    runtime_dir: Option<&OsStr>,
) -> Result<Option<PathBuf>> {
    let Some(name) = display else {
        return Ok(None);
    };
    if name.is_empty() {
        bail!("--wayland-display must not be empty.");
    }
    let path = PathBuf::from(name);
    if path.is_absolute() {
        return Ok(Some(path));
    }
    let dir = runtime_dir
        .filter(|d| !d.is_empty())
        .context("Cannot resolve relative --wayland-display because XDG_RUNTIME_DIR is unset.")?;
    Ok(Some(PathBuf::from(dir).join(path)))
}

/// Maps a [`PixelFormat`] to the matching little-endian `wl_shm::Format`.
pub const fn pixel_format_to_wl_shm(format: PixelFormat) -> wl_shm::Format {
    match format {
        PixelFormat::Bgra => wl_shm::Format::Argb8888,
        PixelFormat::Bgrx => wl_shm::Format::Xrgb8888,
        PixelFormat::Rgba => wl_shm::Format::Abgr8888,
        PixelFormat::Rgbx => wl_shm::Format::Xbgr8888,
    }
}

/// Clips a signed [`DamageRect`] to the buffer bounds `[0..width, 0..height]`.
///
/// Returns `None` if the clipped rectangle is empty.
pub fn clamp_damage_rect(
    rect: DamageRect,
    width: u32,
    height: u32,
) -> Option<(i32, i32, i32, i32)> {
    let max_x = i64::from(width.min(i32::MAX as u32));
    let max_y = i64::from(height.min(i32::MAX as u32));
    let x0 = i64::from(rect.x).clamp(0, max_x);
    let y0 = i64::from(rect.y).clamp(0, max_y);
    let x1 = (i64::from(rect.x) + i64::from(rect.width)).clamp(0, max_x);
    let y1 = (i64::from(rect.y) + i64::from(rect.height)).clamp(0, max_y);
    let w = x1 - x0;
    let h = y1 - y0;
    if w <= 0 || h <= 0 {
        return None;
    }
    Some((x0 as i32, y0 as i32, w as i32, h as i32))
}

/// Probed Wayland host capabilities used to configure PipeWire negotiation.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct HostCapabilities {
    /// Bound `zwp_linux_dmabuf_v1` protocol version, if advertised.
    pub dmabuf_version: Option<u32>,
    /// Whether `wp_linux_drm_syncobj_manager_v1` is advertised.
    pub syncobj_supported: bool,
    /// `dev_t` of `wprsd`'s main DRM device from v4+ DMA-BUF feedback, if available.
    pub host_main_device: Option<u64>,
    /// Supported DRM modifiers keyed by little-endian DRM fourcc.
    pub dmabuf_formats: HashMap<u32, Vec<u64>>,
}

impl HostCapabilities {
    /// Returns deduplicated DRM modifiers supported by the Wayland host across
    /// all [`PixelFormat`] variants.
    pub fn dmabuf_modifiers_for_supported_formats(&self) -> Vec<u64> {
        let supported_fourccs = [
            PixelFormat::Bgra.to_drm_fourcc(),
            PixelFormat::Bgrx.to_drm_fourcc(),
            PixelFormat::Rgba.to_drm_fourcc(),
            PixelFormat::Rgbx.to_drm_fourcc(),
        ];
        let mut mods = Vec::new();
        for fourcc in supported_fourccs {
            if let Some(list) = self.dmabuf_formats.get(&fourcc) {
                mods.extend(list.iter().copied());
            }
        }
        mods.sort_unstable();
        mods.dedup();
        mods
    }

    /// Returns whether the host advertised `(format, modifier)` for DMA-BUF import.
    pub fn supports_dmabuf_format(&self, format: PixelFormat, modifier: u64) -> bool {
        if self.dmabuf_version.is_none() {
            return false;
        }
        let Some(list) = self.dmabuf_formats.get(&format.to_drm_fourcc()) else {
            return false;
        };
        list.contains(&modifier) || (modifier == DRM_FORMAT_MOD_INVALID && !list.is_empty())
    }
}

/// Events produced by [`WaylandState`] for consumption by [`crate::bridge`].
#[derive(Debug)]
pub enum WaylandEvent {
    /// The compositor requested closing the window for `stream_id`.
    WindowClosed { stream_id: u32 },
    /// A PipeWire DMA-BUF buffer lease is ready to be returned.
    ReleaseBuffer(BufferRelease),
    /// Pointer entered `stream_id`'s window.
    PointerEnter {
        stream_id: u32,
        position: (f64, f64),
        surface_size: (u32, u32),
        buffer_size: (u32, u32),
    },
    /// Pointer left `stream_id`'s window.
    PointerLeave { stream_id: u32 },
    /// Pointer moved inside `stream_id`'s window.
    PointerMotion {
        stream_id: u32,
        position: (f64, f64),
        surface_size: (u32, u32),
        buffer_size: (u32, u32),
    },
    /// Relative pointer motion delivered via `zwp_relative_pointer_v1`.
    PointerRelativeMotion {
        stream_id: Option<u32>,
        dx: f64,
        dy: f64,
    },
    /// Pointer button pressed or released.
    PointerButton {
        stream_id: u32,
        button: u32,
        pressed: bool,
    },
    /// Pointer scroll frame.
    PointerAxis {
        stream_id: u32,
        plan: ScrollFramePlan,
    },
    /// Keyboard focus entered `stream_id`'s window.
    KeyboardEnter { stream_id: u32 },
    /// Keyboard focus left all shadowed windows.
    KeyboardLeave,
    /// Raw Linux evdev keyboard key press or release.
    KeyboardKey { evdev_key: u32, pressed: bool },
    /// Touch down inside `stream_id`'s window.
    TouchDown {
        stream_id: u32,
        touch_id: i32,
        position: (f64, f64),
        surface_size: (u32, u32),
    },
    /// Touch motion inside `stream_id`'s window.
    TouchMotion {
        stream_id: u32,
        touch_id: i32,
        position: (f64, f64),
        surface_size: (u32, u32),
    },
    /// Touch point lifted.
    TouchUp { touch_id: i32 },
    /// Active touch sequence cancelled by compositor.
    TouchCancel,
}

/// Outcome of [`WaylandState::present_dmabuf_frame`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DmabufPresentOutcome {
    /// Buffer was committed to `wprsd`.
    Presented,
    /// Window has not completed its initial `xdg_surface.configure`; caller
    /// should release the buffer unused without falling back to SHM.
    WindowNotConfigured,
    /// Cross-GPU tiled DMA-BUF rejected by PCI bus ID check.
    RejectedCrossGpu,
    /// Host lacks DMA-BUF support or did not advertise this format/modifier.
    Unsupported,
}

struct SyncobjManagerData;
struct SyncobjSurfaceData;
struct SyncobjTimelineData;
struct ViewporterData;
struct ViewportData;

struct KeyboardUserData;

struct PendingDmabuf {
    buffer: wl_buffer::WlBuffer,
    lease: BufferLease,
    disposition: ReleaseDisposition,
}

struct StashedShmFrame {
    format: PixelFormat,
    width: u32,
    height: u32,
    stride: u32,
    pixels: Vec<u8>,
    damage: Vec<DamageRect>,
}

struct CachedCursorBitmap {
    format: PixelFormat,
    width: u32,
    height: u32,
    stride: u32,
    pixels: Vec<u8>,
}

struct CursorSubsurface {
    subsurface: wl_subsurface::WlSubsurface,
    surface: wl_surface::WlSurface,
    viewport: Option<WpViewport>,
    pool: SlotPool,
    active_buffer: Option<ShmBuffer>,
    bitmap: Option<CachedCursorBitmap>,
    remote_x: i32,
    remote_y: i32,
    hotspot_x: i32,
    hotspot_y: i32,
    bitmap_dirty: bool,
    mapped: bool,
}

impl Drop for CursorSubsurface {
    fn drop(&mut self) {
        if let Some(vp) = self.viewport.take() {
            vp.destroy();
        }
        self.subsurface.destroy();
        self.surface.destroy();
    }
}

struct StreamWindow {
    window: Window,
    viewport: Option<WpViewport>,
    syncobj_surface: Option<WpLinuxDrmSyncobjSurfaceV1>,
    shm_pool: SlotPool,
    active_shm_buffer: Option<ShmBuffer>,
    last_explicit_dmabuf: Option<wl_buffer::WlBuffer>,
    cursor: Option<CursorSubsurface>,
    configured: bool,
    surface_width: u32,
    surface_height: u32,
    buffer_width: u32,
    buffer_height: u32,
    stashed_shm: Option<StashedShmFrame>,
}

impl StreamWindow {
    fn destroy_syncobj_surface(&mut self) {
        if let Some(sync_surf) = self.syncobj_surface.take() {
            sync_surf.destroy();
        }
    }

    fn update_viewport(&self) {
        let Some(vp) = &self.viewport else {
            return;
        };
        if self.buffer_width == 0
            || self.buffer_height == 0
            || self.surface_width == 0
            || self.surface_height == 0
        {
            return;
        }
        if self.surface_width != self.buffer_width || self.surface_height != self.buffer_height {
            vp.set_source(-1.0, -1.0, -1.0, -1.0);
            vp.set_destination(self.surface_width as i32, self.surface_height as i32);
        } else {
            vp.set_source(-1.0, -1.0, -1.0, -1.0);
            vp.set_destination(-1, -1);
        }
    }
}

impl Drop for StreamWindow {
    fn drop(&mut self) {
        self.cursor = None;
        self.destroy_syncobj_surface();
        if let Some(buf) = self.last_explicit_dmabuf.take() {
            buf.destroy();
        }
        if let Some(vp) = self.viewport.take() {
            vp.destroy();
        }
    }
}

struct SeatDevices {
    pointer: Option<wl_pointer::WlPointer>,
    relative_pointer: Option<zwp_relative_pointer_v1::ZwpRelativePointerV1>,
    keyboard: Option<wl_keyboard::WlKeyboard>,
    touch: Option<wl_touch::WlTouch>,
}

impl Drop for SeatDevices {
    fn drop(&mut self) {
        if let Some(rel) = self.relative_pointer.take() {
            rel.destroy();
        }
        if let Some(ptr) = self.pointer.take() {
            ptr.release();
        }
        if let Some(kbd) = self.keyboard.take() {
            kbd.release();
        }
        if let Some(touch) = self.touch.take() {
            touch.release();
        }
    }
}

/// Wayland client state implementing SCTK 0.21 handlers for `wprs-shadow`.
pub struct WaylandState {
    conn: Connection,
    qh: QueueHandle<Self>,
    registry_state: RegistryState,
    compositor_state: CompositorState,
    subcompositor_state: Option<SubcompositorState>,
    xdg_shell: XdgShell,
    shm: Shm,
    dmabuf_state: DmabufState,
    output_state: OutputState,
    seat_state: SeatState,
    relative_pointer_state: RelativePointerState,
    syncobj_manager: Option<WpLinuxDrmSyncobjManagerV1>,
    viewporter: Option<WpViewporter>,
    capabilities: HostCapabilities,
    allow_cross_gpu_dmabuf: bool,
    windows: HashMap<u32, StreamWindow>,
    surface_to_stream: HashMap<ObjectId, u32>,
    pending_dmabufs: HashMap<ObjectId, PendingDmabuf>,
    seats: HashMap<ObjectId, SeatDevices>,
    pointer_focus_stream: Option<u32>,
    keyboard_focus_stream: Option<u32>,
    touch_stream: HashMap<i32, u32>,
    events: VecDeque<WaylandEvent>,
}

impl WaylandState {
    /// Connects to `wprsd` using `wayland_display` (or `$WAYLAND_DISPLAY` when
    /// `None`) and probes initial host globals and DMA-BUF capabilities.
    pub fn connect(
        wayland_display: Option<&str>,
        allow_cross_gpu_dmabuf: bool,
    ) -> Result<(Self, Connection, EventQueue<Self>)> {
        let conn = match resolve_wayland_socket_path(
            wayland_display,
            env::var_os("XDG_RUNTIME_DIR").as_deref(),
        )? {
            Some(path) => {
                let stream = UnixStream::connect(&path).with_context(|| {
                    format!("Failed to connect to Wayland socket {}.", path.display())
                })?;
                Connection::from_socket(stream).with_context(|| {
                    format!(
                        "Failed to initialize Wayland connection on {}.",
                        path.display(),
                    )
                })?
            },
            None => Connection::connect_to_env().context(
                "Failed to connect to Wayland display (check WAYLAND_DISPLAY or pass --wayland-display).",
            )?,
        };
        Self::from_connection(conn, allow_cross_gpu_dmabuf)
    }

    /// Connects over an already-open Unix socket (useful for mock Wayland host tests).
    pub fn connect_socket(
        stream: UnixStream,
        allow_cross_gpu_dmabuf: bool,
    ) -> Result<(Self, Connection, EventQueue<Self>)> {
        let conn = Connection::from_socket(stream)
            .context("Failed to initialize Wayland connection from socket.")?;
        Self::from_connection(conn, allow_cross_gpu_dmabuf)
    }

    fn from_connection(
        conn: Connection,
        allow_cross_gpu_dmabuf: bool,
    ) -> Result<(Self, Connection, EventQueue<Self>)> {
        let (globals, mut event_queue) = registry_queue_init::<Self>(&conn)
            .context("Wayland registry initialization failed.")?;
        let qh = event_queue.handle();

        let compositor_state = CompositorState::bind(&globals, &qh)
            .context("Wayland host does not advertise wl_compositor.")?;
        let subcompositor_state =
            SubcompositorState::bind(compositor_state.wl_compositor().clone(), &globals, &qh).ok();
        let xdg_shell = XdgShell::bind(&globals, &qh)
            .context("Wayland host does not advertise xdg_wm_base.")?;
        let shm = Shm::bind(&globals, &qh).context("Wayland host does not advertise wl_shm.")?;
        let dmabuf_state = DmabufState::new(&globals, &qh);
        let output_state = OutputState::new(&globals, &qh);
        let seat_state = SeatState::new(&globals, &qh);
        let relative_pointer_state = RelativePointerState::bind(&globals, &qh);
        let syncobj_manager = globals
            .bind::<WpLinuxDrmSyncobjManagerV1, _, _>(&qh, 1..=1, SyncobjManagerData)
            .ok();
        let viewporter = globals
            .bind::<WpViewporter, _, _>(&qh, 1..=1, ViewporterData)
            .ok();

        let dmabuf_version = dmabuf_state.version();
        let syncobj_supported = syncobj_manager.is_some();

        let mut state = Self {
            conn: conn.clone(),
            qh: qh.clone(),
            registry_state: RegistryState::new(&globals),
            compositor_state,
            subcompositor_state,
            xdg_shell,
            shm,
            dmabuf_state,
            output_state,
            seat_state,
            relative_pointer_state,
            syncobj_manager,
            viewporter,
            capabilities: HostCapabilities {
                dmabuf_version,
                syncobj_supported,
                host_main_device: None,
                dmabuf_formats: HashMap::new(),
            },
            allow_cross_gpu_dmabuf,
            windows: HashMap::new(),
            surface_to_stream: HashMap::new(),
            pending_dmabufs: HashMap::new(),
            seats: HashMap::new(),
            pointer_focus_stream: None,
            keyboard_focus_stream: None,
            touch_stream: HashMap::new(),
            events: VecDeque::new(),
        };

        // First roundtrip receives v3 dmabuf modifiers, seat capabilities, and outputs.
        event_queue
            .roundtrip(&mut state)
            .context("Initial Wayland roundtrip failed.")?;

        match state.capabilities.dmabuf_version {
            Some(3) => {
                for entry in state.dmabuf_state.modifiers() {
                    let list = state
                        .capabilities
                        .dmabuf_formats
                        .entry(entry.format)
                        .or_default();
                    if !list.contains(&entry.modifier) {
                        list.push(entry.modifier);
                    }
                }
            },
            Some(ver) if ver >= 4 => {
                if let Ok(feedback_proxy) = state.dmabuf_state.get_default_feedback(&qh) {
                    event_queue
                        .roundtrip(&mut state)
                        .context("Wayland DMA-BUF feedback roundtrip failed.")?;
                    feedback_proxy.destroy();
                    let _ = conn.flush();
                }
            },
            _ => {},
        }

        info!(
            dmabuf_version = ?state.capabilities.dmabuf_version,
            syncobj_supported = state.capabilities.syncobj_supported,
            host_main_device = ?state.capabilities.host_main_device,
            dmabuf_modifiers = state.capabilities.dmabuf_modifiers_for_supported_formats().len(),
            "Probed Wayland host capabilities.",
        );

        Ok((state, conn, event_queue))
    }

    /// Returns the probed Wayland host capabilities.
    pub fn capabilities(&self) -> &HostCapabilities {
        &self.capabilities
    }

    /// Returns the number of currently open monitor windows.
    pub fn window_count(&self) -> usize {
        self.windows.len()
    }

    /// Returns `true` if `stream_id`'s cursor subsurface is currently mapped.
    pub fn is_cursor_subsurface_mapped(&self, stream_id: u32) -> bool {
        self.windows
            .get(&stream_id)
            .and_then(|w| w.cursor.as_ref())
            .is_some_and(|c| c.mapped)
    }

    /// Drains all queued [`WaylandEvent`]s.
    pub fn drain_events(&mut self) -> Vec<WaylandEvent> {
        self.events.drain(..).collect()
    }

    /// Opens an `xdg_toplevel` window (plus a desync click-through cursor
    /// `wl_subsurface`) for `stream`.
    pub fn open_stream_window(&mut self, stream: &PortalStream) -> Result<()> {
        let stream_id = stream.node_id;
        if self.windows.contains_key(&stream_id) {
            return Ok(());
        }

        let (init_w, init_h) = stream
            .size
            .filter(|&(w, h)| w > 0 && h > 0)
            .unwrap_or((DEFAULT_WINDOW_WIDTH, DEFAULT_WINDOW_HEIGHT));

        let surface = self.compositor_state.create_surface(&self.qh);
        let surface_id = surface.id();
        let window = self.xdg_shell.create_window(
            surface.clone(),
            WindowDecorations::RequestServer,
            &self.qh,
        );
        window.set_app_id(APP_ID);
        window.set_title(format!("wprs-shadow: {}", stream.display_label()));
        window.set_min_size(Some((1, 1)));

        let viewport = self
            .viewporter
            .as_ref()
            .map(|vp| vp.get_viewport(&surface, &self.qh, ViewportData));

        let shm_pool = SlotPool::new(64 * 1024, &self.shm)
            .context("Failed to create Wayland SHM slot pool for stream window.")?;

        let cursor = if let Some(subcomp) = &self.subcompositor_state {
            let (subsurface, cursor_surface) = subcomp.create_subsurface(surface, &self.qh);
            // Desync lets remote cursor moves commit without dirtying or
            // re-committing the parent video surface.
            subsurface.set_desync();
            // Empty input region keeps the cursor subsurface click-through so
            // pointer events always land on the parent video surface.
            if let Ok(empty_region) = Region::new(&self.compositor_state) {
                cursor_surface.set_input_region(Some(empty_region.wl_region()));
            }
            let cursor_vp = self
                .viewporter
                .as_ref()
                .map(|vp| vp.get_viewport(&cursor_surface, &self.qh, ViewportData));
            let cursor_pool = SlotPool::new(64 * 64 * 4, &self.shm)
                .context("Failed to create Wayland SHM slot pool for cursor subsurface.")?;
            Some(CursorSubsurface {
                subsurface,
                surface: cursor_surface,
                viewport: cursor_vp,
                pool: cursor_pool,
                active_buffer: None,
                bitmap: None,
                remote_x: 0,
                remote_y: 0,
                hotspot_x: 0,
                hotspot_y: 0,
                bitmap_dirty: false,
                mapped: false,
            })
        } else {
            None
        };

        window.commit();
        let _ = self.conn.flush();

        self.surface_to_stream.insert(surface_id, stream_id);
        self.windows.insert(
            stream_id,
            StreamWindow {
                window,
                viewport,
                syncobj_surface: None,
                shm_pool,
                active_shm_buffer: None,
                last_explicit_dmabuf: None,
                cursor,
                configured: false,
                surface_width: init_w,
                surface_height: init_h,
                buffer_width: init_w,
                buffer_height: init_h,
                stashed_shm: None,
            },
        );
        Ok(())
    }

    /// Closes `stream_id`'s window and returns any pending DMA-BUF leases tied to it.
    pub fn close_stream_window(&mut self, stream_id: u32) -> Vec<BufferRelease> {
        if let Some(win) = self.windows.remove(&stream_id) {
            self.surface_to_stream.remove(&win.window.wl_surface().id());
        }
        if self.pointer_focus_stream == Some(stream_id) {
            self.pointer_focus_stream = None;
        }
        if self.keyboard_focus_stream == Some(stream_id) {
            self.keyboard_focus_stream = None;
        }
        self.touch_stream.retain(|_, sid| *sid != stream_id);

        let mut releases = Vec::new();
        let mut remaining = HashMap::new();
        for (id, pending) in self.pending_dmabufs.drain() {
            if pending.lease.stream_id == stream_id {
                pending.buffer.destroy();
                releases.push(BufferRelease {
                    lease: pending.lease,
                    disposition: pending.disposition,
                    consumer_fences: Vec::new(),
                });
            } else {
                remaining.insert(id, pending);
            }
        }
        self.pending_dmabufs = remaining;
        let _ = self.conn.flush();
        releases
    }

    /// Drains all pending DMA-BUF leases across all windows for clean shutdown.
    pub fn drain_pending_leases(&mut self) -> Vec<BufferRelease> {
        let mut releases = Vec::new();
        for (_, pending) in self.pending_dmabufs.drain() {
            pending.buffer.destroy();
            releases.push(BufferRelease {
                lease: pending.lease,
                disposition: pending.disposition,
                consumer_fences: Vec::new(),
            });
        }
        releases
    }

    /// Presents a copied PipeWire SHM frame to `stream_id`'s window.
    pub fn present_shm_frame(
        &mut self,
        stream_id: u32,
        format: PixelFormat,
        width: u32,
        height: u32,
        stride: u32,
        pixels: Vec<u8>,
        damage: Vec<DamageRect>,
    ) -> Result<()> {
        let Some(win) = self.windows.get_mut(&stream_id) else {
            return Ok(());
        };
        if width == 0 || height == 0 || stride == 0 {
            return Ok(());
        }
        win.buffer_width = width;
        win.buffer_height = height;

        if !win.configured {
            win.stashed_shm = Some(StashedShmFrame {
                format,
                width,
                height,
                stride,
                pixels,
                damage,
            });
            return Ok(());
        }

        present_shm_on_window(win, format, width, height, stride, &pixels, &damage)?;
        let _ = self.conn.flush();
        Ok(())
    }

    /// Presents a zero-copy PipeWire DMA-BUF frame (with optional explicit
    /// `wp_linux_drm_syncobj_v1` timeline points) to `stream_id`'s window.
    pub fn present_dmabuf_frame(
        &mut self,
        stream_id: u32,
        lease: BufferLease,
        format: PixelFormat,
        width: u32,
        height: u32,
        modifier: u64,
        capture_device: Option<u64>,
        planes: &[DmaBufPlane],
        damage: &[DamageRect],
        sync_timeline: Option<&FrameSyncTimeline>,
    ) -> Result<DmabufPresentOutcome> {
        if planes.is_empty() || width == 0 || height == 0 {
            return Ok(DmabufPresentOutcome::Unsupported);
        }
        if !can_forward_dmabuf_for_devices(
            capture_device,
            self.capabilities.host_main_device,
            modifier,
            self.allow_cross_gpu_dmabuf,
        ) {
            return Ok(DmabufPresentOutcome::RejectedCrossGpu);
        }
        if !self.capabilities.supports_dmabuf_format(format, modifier) {
            return Ok(DmabufPresentOutcome::Unsupported);
        }

        let Some(win) = self.windows.get_mut(&stream_id) else {
            return Ok(DmabufPresentOutcome::WindowNotConfigured);
        };
        win.buffer_width = width;
        win.buffer_height = height;
        if !win.configured {
            return Ok(DmabufPresentOutcome::WindowNotConfigured);
        }

        let Ok(params) = self.dmabuf_state.create_params(&self.qh) else {
            return Ok(DmabufPresentOutcome::Unsupported);
        };
        for (idx, plane) in planes.iter().enumerate() {
            params.add(
                plane.fd.as_fd(),
                idx as u32,
                plane.offset,
                plane.stride,
                modifier,
            );
        }
        let (wl_buf, params_proxy) = params.create_immed(
            width as i32,
            height as i32,
            format.to_drm_fourcc(),
            zwp_linux_buffer_params_v1::Flags::empty(),
            &self.qh,
        );
        params_proxy.destroy();

        let surface = win.window.wl_surface().clone();
        let mut scheduled_explicit = false;
        if let (Some(tl), Some(syncobj_mgr)) = (sync_timeline, self.syncobj_manager.as_ref()) {
            let sync_surf = win.syncobj_surface.get_or_insert_with(|| {
                syncobj_mgr.get_surface(&surface, &self.qh, SyncobjSurfaceData)
            });
            let acq_tl =
                syncobj_mgr.import_timeline(tl.acquire_fd.as_fd(), &self.qh, SyncobjTimelineData);
            let rel_tl =
                syncobj_mgr.import_timeline(tl.release_fd.as_fd(), &self.qh, SyncobjTimelineData);
            let (acq_hi, acq_lo) = split_timeline_point(tl.acquire_point);
            let (rel_hi, rel_lo) = split_timeline_point(tl.release_point);
            sync_surf.set_acquire_point(&acq_tl, acq_hi, acq_lo);
            sync_surf.set_release_point(&rel_tl, rel_hi, rel_lo);

            surface.attach(Some(&wl_buf), 0, 0);
            apply_damage(&surface, width, height, damage);
            win.update_viewport();
            surface.commit();

            // `wp_linux_drm_syncobj_timeline_v1.destroy` preserves already-set points.
            acq_tl.destroy();
            rel_tl.destroy();
            scheduled_explicit = true;
        } else {
            // Destroy any prior explicit-sync surface before committing an
            // implicitly synchronized buffer to avoid `no_acquire_point` errors.
            win.destroy_syncobj_surface();
            surface.attach(Some(&wl_buf), 0, 0);
            apply_damage(&surface, width, height, damage);
            win.update_viewport();
            surface.commit();
        }

        let _ = self.conn.flush();

        if scheduled_explicit {
            if let Some(prev) = win.last_explicit_dmabuf.replace(wl_buf) {
                prev.destroy();
            }
            self.events
                .push_back(WaylandEvent::ReleaseBuffer(BufferRelease {
                    lease,
                    disposition: ReleaseDisposition::ScheduledExternally,
                    consumer_fences: Vec::new(),
                }));
        } else {
            let disposition = if sync_timeline.is_some() {
                ReleaseDisposition::SignalNow
            } else {
                ReleaseDisposition::Unused
            };
            self.pending_dmabufs.insert(
                wl_buf.id(),
                PendingDmabuf {
                    buffer: wl_buf,
                    lease,
                    disposition,
                },
            );
        }

        Ok(DmabufPresentOutcome::Presented)
    }

    /// Updates the remote cursor metadata for `stream_id` and synchronizes its
    /// `wl_subsurface` visibility according to `show_subsurface`.
    pub fn update_remote_cursor(
        &mut self,
        stream_id: u32,
        cursor: MetaCursor,
        show_subsurface: bool,
    ) {
        let Some(win) = self.windows.get_mut(&stream_id) else {
            return;
        };
        let Some(cur) = win.cursor.as_mut() else {
            return;
        };
        cur.remote_x = cursor.x;
        cur.remote_y = cursor.y;
        cur.hotspot_x = cursor.hotspot_x;
        cur.hotspot_y = cursor.hotspot_y;
        match cursor.bitmap {
            Some(CursorBitmap::Hidden) => {
                cur.bitmap = None;
                cur.bitmap_dirty = false;
            },
            Some(CursorBitmap::Image {
                format,
                width,
                height,
                stride,
                pixels,
            }) => {
                cur.bitmap = Some(CachedCursorBitmap {
                    format,
                    width,
                    height,
                    stride,
                    pixels,
                });
                cur.bitmap_dirty = true;
            },
            None => {},
        }
        sync_cursor_subsurface(
            cur,
            (win.buffer_width, win.buffer_height),
            (win.surface_width, win.surface_height),
            show_subsurface,
        );
        let _ = self.conn.flush();
    }

    /// Shows or hides `stream_id`'s remote-cursor `wl_subsurface` using the
    /// cached remote cursor state.
    pub fn set_cursor_subsurface_visible(&mut self, stream_id: u32, visible: bool) {
        let Some(win) = self.windows.get_mut(&stream_id) else {
            return;
        };
        let Some(cur) = win.cursor.as_mut() else {
            return;
        };
        sync_cursor_subsurface(
            cur,
            (win.buffer_width, win.buffer_height),
            (win.surface_width, win.surface_height),
            visible,
        );
        let _ = self.conn.flush();
    }

    /// Returns whether a cached remote cursor bitmap exists for `stream_id`.
    pub fn has_visible_remote_cursor(&self, stream_id: u32) -> bool {
        self.windows
            .get(&stream_id)
            .and_then(|w| w.cursor.as_ref())
            .is_some_and(|c| c.bitmap.is_some())
    }

    fn stream_for_surface(&self, surface: &wl_surface::WlSurface) -> Option<u32> {
        self.surface_to_stream.get(&surface.id()).copied()
    }

    fn window_sizes(&self, stream_id: u32) -> ((u32, u32), (u32, u32)) {
        match self.windows.get(&stream_id) {
            Some(win) => (
                (win.surface_width, win.surface_height),
                (win.buffer_width, win.buffer_height),
            ),
            None => ((0, 0), (0, 0)),
        }
    }
}

fn apply_damage(surface: &wl_surface::WlSurface, width: u32, height: u32, damage: &[DamageRect]) {
    if damage.is_empty() {
        surface.damage_buffer(0, 0, width as i32, height as i32);
        return;
    }
    let mut applied = false;
    for &rect in damage {
        if let Some((x, y, w, h)) = clamp_damage_rect(rect, width, height) {
            surface.damage_buffer(x, y, w, h);
            applied = true;
        }
    }
    if !applied {
        surface.damage_buffer(0, 0, width as i32, height as i32);
    }
}

fn present_shm_on_window(
    win: &mut StreamWindow,
    format: PixelFormat,
    width: u32,
    height: u32,
    stride: u32,
    pixels: &[u8],
    damage: &[DamageRect],
) -> Result<()> {
    // Destroy any explicit-sync surface before attaching an SHM buffer so
    // `wp_linux_drm_syncobj_surface_v1` never raises `unsupported_buffer`.
    win.destroy_syncobj_surface();
    if let Some(prev) = win.last_explicit_dmabuf.take() {
        prev.destroy();
    }

    let shm_format = pixel_format_to_wl_shm(format);
    let (buffer, canvas) = win
        .shm_pool
        .create_buffer(width as i32, height as i32, stride as i32, shm_format)
        .context("Failed to allocate Wayland SHM buffer for frame.")?;
    let copy_len = pixels.len().min(canvas.len());
    canvas[..copy_len].copy_from_slice(&pixels[..copy_len]);

    let surface = win.window.wl_surface();
    buffer
        .attach_to(surface)
        .context("Failed to attach Wayland SHM buffer to stream surface.")?;
    apply_damage(surface, width, height, damage);
    win.update_viewport();
    surface.commit();
    win.active_shm_buffer = Some(buffer);
    Ok(())
}

fn sync_cursor_subsurface(
    cur: &mut CursorSubsurface,
    buffer_size: (u32, u32),
    surface_size: (u32, u32),
    visible: bool,
) {
    let Some(bmp) = cur.bitmap.as_ref().filter(|_| visible) else {
        if cur.mapped {
            cur.surface.attach(None, 0, 0);
            cur.surface.commit();
            cur.mapped = false;
        }
        return;
    };

    let (sx, sy) = map_cursor_to_surface(
        cur.remote_x,
        cur.remote_y,
        cur.hotspot_x,
        cur.hotspot_y,
        buffer_size,
        surface_size,
    );
    cur.subsurface.set_position(sx, sy);

    if cur.bitmap_dirty || !cur.mapped {
        let shm_fmt = pixel_format_to_wl_shm(bmp.format);
        match cur.pool.create_buffer(
            bmp.width as i32,
            bmp.height as i32,
            bmp.stride as i32,
            shm_fmt,
        ) {
            Ok((buffer, canvas)) => {
                let copy_len = bmp.pixels.len().min(canvas.len());
                canvas[..copy_len].copy_from_slice(&bmp.pixels[..copy_len]);
                if let Err(err) = buffer.attach_to(&cur.surface) {
                    warn!("Failed to attach cursor subsurface SHM buffer: {err}.");
                    return;
                }
                cur.surface
                    .damage_buffer(0, 0, bmp.width as i32, bmp.height as i32);
                if let Some(vp) = &cur.viewport {
                    let (bw, bh) = buffer_size;
                    let (sw, sh) = surface_size;
                    if bw > 0 && bh > 0 && sw > 0 && sh > 0 && (sw != bw || sh != bh) {
                        let dst_w = ((f64::from(bmp.width) * f64::from(sw)) / f64::from(bw))
                            .round()
                            .max(1.0) as i32;
                        let dst_h = ((f64::from(bmp.height) * f64::from(sh)) / f64::from(bh))
                            .round()
                            .max(1.0) as i32;
                        vp.set_source(-1.0, -1.0, -1.0, -1.0);
                        vp.set_destination(dst_w, dst_h);
                    } else {
                        vp.set_source(-1.0, -1.0, -1.0, -1.0);
                        vp.set_destination(-1, -1);
                    }
                }
                cur.active_buffer = Some(buffer);
                cur.bitmap_dirty = false;
                cur.mapped = true;
            },
            Err(err) => {
                warn!("Failed to allocate cursor subsurface SHM buffer: {err}.");
                return;
            },
        }
    }

    cur.surface.commit();
}

impl CompositorHandler for WaylandState {
    fn scale_factor_changed(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _surface: &wl_surface::WlSurface,
        _new_factor: i32,
    ) {
    }

    fn transform_changed(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _surface: &wl_surface::WlSurface,
        _new_transform: wl_output::Transform,
    ) {
    }

    fn frame(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _surface: &wl_surface::WlSurface,
        _time: u32,
    ) {
    }

    fn surface_enter(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _surface: &wl_surface::WlSurface,
        _output: &wl_output::WlOutput,
    ) {
    }

    fn surface_leave(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _surface: &wl_surface::WlSurface,
        _output: &wl_output::WlOutput,
    ) {
    }
}

impl OutputHandler for WaylandState {
    fn output_state(&mut self) -> &mut OutputState {
        &mut self.output_state
    }

    fn new_output(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _output: wl_output::WlOutput,
    ) {
    }

    fn update_output(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _output: wl_output::WlOutput,
    ) {
    }

    fn output_destroyed(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _output: wl_output::WlOutput,
    ) {
    }
}

impl ShmHandler for WaylandState {
    fn shm_state(&mut self) -> &mut Shm {
        &mut self.shm
    }
}

impl DmabufHandler for WaylandState {
    fn dmabuf_state(&mut self) -> &mut DmabufState {
        &mut self.dmabuf_state
    }

    fn dmabuf_feedback(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _proxy: &zwp_linux_dmabuf_feedback_v1::ZwpLinuxDmabufFeedbackV1,
        feedback: DmabufFeedback,
    ) {
        let main_dev = feedback.main_device();
        if main_dev != 0 {
            self.capabilities.host_main_device = Some(main_dev);
        }
        let table = feedback.format_table();
        let mut formats: HashMap<u32, Vec<u64>> = HashMap::new();
        for tranche in feedback.tranches() {
            for &idx in &tranche.formats {
                if let Some(entry) = table.get(usize::from(idx)) {
                    let list = formats.entry(entry.format).or_default();
                    if !list.contains(&entry.modifier) {
                        list.push(entry.modifier);
                    }
                }
            }
        }
        if !formats.is_empty() {
            self.capabilities.dmabuf_formats = formats;
        }
    }

    fn created(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _params: &zwp_linux_buffer_params_v1::ZwpLinuxBufferParamsV1,
        buffer: wl_buffer::WlBuffer,
    ) {
        buffer.destroy();
    }

    fn failed(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _params: &zwp_linux_buffer_params_v1::ZwpLinuxBufferParamsV1,
    ) {
    }

    fn released(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        buffer: &wl_buffer::WlBuffer,
    ) {
        let id = buffer.id();
        if let Some(pending) = self.pending_dmabufs.remove(&id) {
            pending.buffer.destroy();
            self.events
                .push_back(WaylandEvent::ReleaseBuffer(BufferRelease {
                    lease: pending.lease,
                    disposition: pending.disposition,
                    consumer_fences: Vec::new(),
                }));
            return;
        }
        for win in self.windows.values_mut() {
            if win
                .last_explicit_dmabuf
                .as_ref()
                .is_some_and(|b| b.id() == id)
                && let Some(buf) = win.last_explicit_dmabuf.take()
            {
                buf.destroy();
                break;
            }
        }
    }
}

impl WindowHandler for WaylandState {
    fn request_close(&mut self, _conn: &Connection, _qh: &QueueHandle<Self>, window: &Window) {
        if let Some(stream_id) = self.stream_for_surface(window.wl_surface()) {
            self.events
                .push_back(WaylandEvent::WindowClosed { stream_id });
        }
    }

    fn configure(
        &mut self,
        conn: &Connection,
        _qh: &QueueHandle<Self>,
        window: &Window,
        configure: WindowConfigure,
        _serial: u32,
    ) {
        let Some(stream_id) = self.stream_for_surface(window.wl_surface()) else {
            return;
        };
        let Some(win) = self.windows.get_mut(&stream_id) else {
            return;
        };
        if let (Some(w), Some(h)) = configure.new_size {
            win.surface_width = w.get();
            win.surface_height = h.get();
        }
        let first_configure = !win.configured;
        win.configured = true;

        if let Some(stashed) = win.stashed_shm.take() {
            if let Err(err) = present_shm_on_window(
                win,
                stashed.format,
                stashed.width,
                stashed.height,
                stashed.stride,
                &stashed.pixels,
                &stashed.damage,
            ) {
                warn!(
                    stream_id,
                    "Failed to present stashed initial SHM frame: {err:#}"
                );
            }
        } else if !first_configure {
            win.update_viewport();
            win.window.wl_surface().commit();
        }
        let _ = conn.flush();
    }
}

impl SeatHandler for WaylandState {
    fn seat_state(&mut self) -> &mut SeatState {
        &mut self.seat_state
    }

    fn new_seat(&mut self, _conn: &Connection, _qh: &QueueHandle<Self>, seat: wl_seat::WlSeat) {
        self.seats.entry(seat.id()).or_insert(SeatDevices {
            pointer: None,
            relative_pointer: None,
            keyboard: None,
            touch: None,
        });
    }

    fn new_capability(
        &mut self,
        _conn: &Connection,
        qh: &QueueHandle<Self>,
        seat: wl_seat::WlSeat,
        capability: Capability,
    ) {
        let seat_id = seat.id();
        let entry = self.seats.entry(seat_id).or_insert(SeatDevices {
            pointer: None,
            relative_pointer: None,
            keyboard: None,
            touch: None,
        });
        match capability {
            Capability::Pointer if entry.pointer.is_none() => {
                match self.seat_state.get_pointer(qh, &seat) {
                    Ok(ptr) => {
                        let rel = self
                            .relative_pointer_state
                            .get_relative_pointer(&ptr, qh)
                            .ok();
                        entry.pointer = Some(ptr);
                        entry.relative_pointer = rel;
                    },
                    Err(err) => {
                        debug!("Failed to bind wl_pointer on seat: {err}.");
                    },
                }
            },
            Capability::Keyboard if entry.keyboard.is_none() => {
                let kbd = seat.get_keyboard(qh, KeyboardUserData);
                entry.keyboard = Some(kbd);
            },
            Capability::Touch if entry.touch.is_none() => {
                match self.seat_state.get_touch(qh, &seat) {
                    Ok(touch) => {
                        entry.touch = Some(touch);
                    },
                    Err(err) => {
                        debug!("Failed to bind wl_touch on seat: {err}.");
                    },
                }
            },
            _ => {},
        }
    }

    fn remove_capability(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        seat: wl_seat::WlSeat,
        capability: Capability,
    ) {
        let Some(entry) = self.seats.get_mut(&seat.id()) else {
            return;
        };
        match capability {
            Capability::Pointer => {
                if let Some(rel) = entry.relative_pointer.take() {
                    rel.destroy();
                }
                if let Some(ptr) = entry.pointer.take() {
                    ptr.release();
                }
            },
            Capability::Keyboard => {
                if let Some(kbd) = entry.keyboard.take() {
                    kbd.release();
                }
                self.keyboard_focus_stream = None;
                self.events.push_back(WaylandEvent::KeyboardLeave);
            },
            Capability::Touch => {
                if let Some(touch) = entry.touch.take() {
                    touch.release();
                }
            },
            _ => {},
        }
    }

    fn remove_seat(&mut self, _conn: &Connection, _qh: &QueueHandle<Self>, seat: wl_seat::WlSeat) {
        self.seats.remove(&seat.id());
    }
}

impl PointerHandler for WaylandState {
    fn pointer_frame(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _pointer: &wl_pointer::WlPointer,
        events: &[PointerEvent],
    ) {
        for ev in events {
            let Some(stream_id) = self.stream_for_surface(&ev.surface) else {
                continue;
            };
            let (surface_size, buffer_size) = self.window_sizes(stream_id);
            match ev.kind {
                PointerEventKind::Enter { .. } => {
                    self.pointer_focus_stream = Some(stream_id);
                    self.events.push_back(WaylandEvent::PointerEnter {
                        stream_id,
                        position: ev.position,
                        surface_size,
                        buffer_size,
                    });
                },
                PointerEventKind::Leave { .. } => {
                    if self.pointer_focus_stream == Some(stream_id) {
                        self.pointer_focus_stream = None;
                    }
                    self.events
                        .push_back(WaylandEvent::PointerLeave { stream_id });
                },
                PointerEventKind::Motion { .. } => {
                    self.pointer_focus_stream = Some(stream_id);
                    self.events.push_back(WaylandEvent::PointerMotion {
                        stream_id,
                        position: ev.position,
                        surface_size,
                        buffer_size,
                    });
                },
                PointerEventKind::Press { button, .. } => {
                    self.events.push_back(WaylandEvent::PointerButton {
                        stream_id,
                        button,
                        pressed: true,
                    });
                },
                PointerEventKind::Release { button, .. } => {
                    self.events.push_back(WaylandEvent::PointerButton {
                        stream_id,
                        button,
                        pressed: false,
                    });
                },
                PointerEventKind::Axis {
                    horizontal,
                    vertical,
                    ..
                } => {
                    let plan = plan_scroll_frame(
                        horizontal.absolute,
                        vertical.absolute,
                        horizontal.value120,
                        vertical.value120,
                        horizontal.discrete,
                        vertical.discrete,
                        horizontal.stop,
                        vertical.stop,
                    );
                    self.events
                        .push_back(WaylandEvent::PointerAxis { stream_id, plan });
                },
            }
        }
    }
}

impl RelativePointerHandler for WaylandState {
    fn relative_pointer_motion(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _relative_pointer: &zwp_relative_pointer_v1::ZwpRelativePointerV1,
        _pointer: &wl_pointer::WlPointer,
        event: RelativeMotionEvent,
    ) {
        self.events.push_back(WaylandEvent::PointerRelativeMotion {
            stream_id: self.pointer_focus_stream,
            dx: event.delta.0,
            dy: event.delta.1,
        });
    }
}

impl TouchHandler for WaylandState {
    fn down(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _touch: &wl_touch::WlTouch,
        _serial: u32,
        _time: u32,
        surface: wl_surface::WlSurface,
        id: i32,
        position: (f64, f64),
    ) {
        let Some(stream_id) = self.stream_for_surface(&surface) else {
            return;
        };
        let (surface_size, _) = self.window_sizes(stream_id);
        self.touch_stream.insert(id, stream_id);
        self.events.push_back(WaylandEvent::TouchDown {
            stream_id,
            touch_id: id,
            position,
            surface_size,
        });
    }

    fn up(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _touch: &wl_touch::WlTouch,
        _serial: u32,
        _time: u32,
        id: i32,
    ) {
        self.touch_stream.remove(&id);
        self.events
            .push_back(WaylandEvent::TouchUp { touch_id: id });
    }

    fn motion(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _touch: &wl_touch::WlTouch,
        _time: u32,
        id: i32,
        position: (f64, f64),
    ) {
        let Some(&stream_id) = self.touch_stream.get(&id) else {
            return;
        };
        let (surface_size, _) = self.window_sizes(stream_id);
        self.events.push_back(WaylandEvent::TouchMotion {
            stream_id,
            touch_id: id,
            position,
            surface_size,
        });
    }

    fn shape(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _touch: &wl_touch::WlTouch,
        _id: i32,
        _major: f64,
        _minor: f64,
    ) {
    }

    fn orientation(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _touch: &wl_touch::WlTouch,
        _id: i32,
        _orientation: f64,
    ) {
    }

    fn cancel(&mut self, _conn: &Connection, _qh: &QueueHandle<Self>, _touch: &wl_touch::WlTouch) {
        self.touch_stream.clear();
        self.events.push_back(WaylandEvent::TouchCancel);
    }
}

impl Dispatch2<wl_keyboard::WlKeyboard, WaylandState> for KeyboardUserData {
    fn event(
        &self,
        state: &mut WaylandState,
        _proxy: &wl_keyboard::WlKeyboard,
        event: wl_keyboard::Event,
        _conn: &Connection,
        _qh: &QueueHandle<WaylandState>,
    ) {
        match event {
            wl_keyboard::Event::Enter { surface, .. } => {
                if let Some(stream_id) = state.stream_for_surface(&surface) {
                    state.keyboard_focus_stream = Some(stream_id);
                    state
                        .events
                        .push_back(WaylandEvent::KeyboardEnter { stream_id });
                }
            },
            wl_keyboard::Event::Leave { .. } => {
                state.keyboard_focus_stream = None;
                state.events.push_back(WaylandEvent::KeyboardLeave);
            },
            wl_keyboard::Event::Key {
                key,
                state: key_state,
                ..
            } => {
                let pressed = match key_state {
                    WEnum::Value(wl_keyboard::KeyState::Pressed) => true,
                    WEnum::Value(wl_keyboard::KeyState::Released) => false,
                    _ => return,
                };
                state.events.push_back(WaylandEvent::KeyboardKey {
                    evdev_key: key,
                    pressed,
                });
            },
            wl_keyboard::Event::Keymap { .. }
            | wl_keyboard::Event::Modifiers { .. }
            | wl_keyboard::Event::RepeatInfo { .. } => {},
            _ => {},
        }
    }
}

impl Dispatch2<WpLinuxDrmSyncobjManagerV1, WaylandState> for SyncobjManagerData {
    fn event(
        &self,
        _state: &mut WaylandState,
        _proxy: &WpLinuxDrmSyncobjManagerV1,
        _event: <WpLinuxDrmSyncobjManagerV1 as Proxy>::Event,
        _conn: &Connection,
        _qh: &QueueHandle<WaylandState>,
    ) {
    }
}

impl Dispatch2<WpLinuxDrmSyncobjSurfaceV1, WaylandState> for SyncobjSurfaceData {
    fn event(
        &self,
        _state: &mut WaylandState,
        _proxy: &WpLinuxDrmSyncobjSurfaceV1,
        _event: <WpLinuxDrmSyncobjSurfaceV1 as Proxy>::Event,
        _conn: &Connection,
        _qh: &QueueHandle<WaylandState>,
    ) {
    }
}

impl Dispatch2<WpLinuxDrmSyncobjTimelineV1, WaylandState> for SyncobjTimelineData {
    fn event(
        &self,
        _state: &mut WaylandState,
        _proxy: &WpLinuxDrmSyncobjTimelineV1,
        _event: <WpLinuxDrmSyncobjTimelineV1 as Proxy>::Event,
        _conn: &Connection,
        _qh: &QueueHandle<WaylandState>,
    ) {
    }
}

impl Dispatch2<WpViewporter, WaylandState> for ViewporterData {
    fn event(
        &self,
        _state: &mut WaylandState,
        _proxy: &WpViewporter,
        _event: <WpViewporter as Proxy>::Event,
        _conn: &Connection,
        _qh: &QueueHandle<WaylandState>,
    ) {
    }
}

impl Dispatch2<WpViewport, WaylandState> for ViewportData {
    fn event(
        &self,
        _state: &mut WaylandState,
        _proxy: &WpViewport,
        _event: <WpViewport as Proxy>::Event,
        _conn: &Connection,
        _qh: &QueueHandle<WaylandState>,
    ) {
    }
}

impl ProvidesRegistryState for WaylandState {
    fn registry(&mut self) -> &mut RegistryState {
        &mut self.registry_state
    }

    registry_handlers![OutputState, SeatState];
}

delegate_registry!(WaylandState);
delegate_dispatch2!(WaylandState);

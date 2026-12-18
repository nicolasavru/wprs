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

//! Reconnectable outer Wayland connection driver, zero-steady-state-overhead
//! pixel retention, and topological window re-materialization for
//! `xwayland-xdg-shell`.

use std::collections::HashMap;
use std::collections::HashSet;
use std::ffi::OsStr;
use std::fmt;
use std::hash::Hash;
use std::io;
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;
use std::thread;
use std::time::Duration;

use calloop::EventSource;
use calloop::Interest;
use calloop::LoopSignal;
use calloop::Mode;
use calloop::Poll;
use calloop::PostAction;
use calloop::Readiness;
use calloop::RegistrationToken;
use calloop::Token;
use calloop::TokenFactory;
use calloop::channel;
use calloop::channel::Event as ChannelEvent;
use calloop::generic::Generic;
use calloop::timer::TimeoutAction;
use calloop::timer::Timer;
use smithay::backend::input::ButtonState;
use smithay::backend::input::InputTime;
use smithay::input::pointer::ButtonEvent;
use smithay::input::pointer::MotionEvent;
use smithay::reexports::wayland_server::backend::ObjectId as CompositorObjectId;
use smithay::utils::IsAlive;
use smithay::utils::SERIAL_COUNTER;
use smithay::wayland::compositor;
use smithay::wayland::compositor::SurfaceAttributes;
use smithay::wayland::selection::SelectionTarget;
use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::Dispatch;
use smithay_client_toolkit::reexports::client::DispatchError;
use smithay_client_toolkit::reexports::client::EventQueue;
use smithay_client_toolkit::reexports::client::QueueHandle;
use smithay_client_toolkit::reexports::client::backend::ReadEventsGuard;
use smithay_client_toolkit::reexports::client::backend::WaylandError;
use smithay_client_toolkit::reexports::client::globals::GlobalList;
use smithay_client_toolkit::reexports::client::globals::registry_queue_init;
use smithay_client_toolkit::reexports::client::protocol::wl_callback;
use smithay_client_toolkit::reexports::client::protocol::wl_callback::WlCallback;

use crate::buffer_pointer::BufferPointer;
use crate::client::reconnect::DEFAULT_INITIAL_BACKOFF;
use crate::client::reconnect::DEFAULT_MAX_BACKOFF;
use crate::client::reconnect::DEFAULT_STABILITY_WINDOW;
use crate::client::reconnect::ReconnectBackoff;
use crate::client_utils::FrameDamage;
use crate::client_utils::HostRegistryTeardown;
use crate::filtering;
use crate::prelude::*;
use crate::serialization::geometry::Rectangle as SerRectangle;
use crate::serialization::wayland::BufferMetadata;
use crate::time::BootTime;
use crate::xwayland_xdg_shell::OuterWaylandSession;
use crate::xwayland_xdg_shell::WaylandWindowRole;
use crate::xwayland_xdg_shell::WprsState;
use crate::xwayland_xdg_shell::classify_x11_surface_role;
use crate::xwayland_xdg_shell::client::Role;
use crate::xwayland_xdg_shell::client::XwaylandClientState;
use crate::xwayland_xdg_shell::client::copy_row_bands_or_full;
use crate::xwayland_xdg_shell::client::normalize_mime_set;
use crate::xwayland_xdg_shell::compositor::associate_x11_surface;
use crate::xwayland_xdg_shell::compositor::clear_seat_focus_and_selection;
use crate::xwayland_xdg_shell::sanitize_wayland_mimes;

/// Result of establishing a fresh outer Wayland connection and completing
/// initial `wl_registry` global enumeration.
pub type OuterWaylandConnectResult = Result<(Connection, GlobalList, EventQueue<WprsState>)>;

/// Pluggable factory that connects to the outer Wayland compositor and runs
/// `registry_queue_init`.
pub type OuterWaylandConnector = Arc<dyn Fn() -> OuterWaylandConnectResult + Send + Sync + 'static>;

/// Snapshot of an `XWaylandSurface`'s latest committed pixels held ONLY while
/// detached from the outer Wayland compositor (`None` during steady-state
/// connected operation).
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct RetainedBuffer {
    pub metadata: BufferMetadata,
    pub pixels: Vec<u8>,
}

impl RetainedBuffer {
    /// Returns `stride * height` in bytes for `metadata`, or `None` if any
    /// dimension is non-positive or overflows `usize`.
    pub fn byte_len(metadata: BufferMetadata) -> Option<usize> {
        let _width = usize::try_from(metadata.width).ok().filter(|&w| w > 0)?;
        let stride = usize::try_from(metadata.stride).ok().filter(|&s| s > 0)?;
        let height = usize::try_from(metadata.height).ok().filter(|&h| h > 0)?;
        stride.checked_mul(height)
    }

    /// Copies the first `stride * height` bytes from `raw` into a
    /// [`RetainedBuffer`], returning `None` if `raw` is shorter or empty.
    pub fn from_slice(metadata: BufferMetadata, raw: &[u8]) -> Option<Self> {
        let len = Self::byte_len(metadata)?;
        if len == 0 || raw.len() < len {
            return None;
        }
        Some(Self {
            metadata,
            pixels: raw[..len].to_vec(),
        })
    }

    /// Copies a full frame from `data` into a newly allocated
    /// [`RetainedBuffer`].
    pub fn from_buffer_pointer(metadata: BufferMetadata, data: BufferPointer<u8>) -> Result<Self> {
        metadata.validate().location(loc!())?;
        let len = Self::byte_len(metadata).context(loc!(), "Retained buffer size overflow.")?;
        if data.len() < len {
            bail!(
                "Buffer data shorter than metadata ({} < {len}).",
                data.len()
            );
        }
        let mut pixels = vec![0u8; len];
        let (src, _) = data.split_at(len);
        src.copy_to_nonoverlapping(&mut pixels);
        Ok(Self { metadata, pixels })
    }

    /// Updates `self` in place from `data` when `metadata` matches (copying
    /// only dirty row bands when partial damage applies), or reallocates on
    /// dimension, stride, or format changes.
    pub fn update_from_buffer_pointer(
        &mut self,
        metadata: BufferMetadata,
        data: BufferPointer<u8>,
        damage: &[SerRectangle<i32>],
    ) -> Result<()> {
        metadata.validate().location(loc!())?;
        let len = Self::byte_len(metadata).context(loc!(), "Retained buffer size overflow.")?;
        if data.len() < len {
            bail!(
                "Buffer data shorter than metadata ({} < {len}).",
                data.len()
            );
        }
        let (src, _) = data.split_at(len);
        if self.metadata == metadata && self.pixels.len() == len {
            let bands =
                filtering::compute_partial_row_bands(damage, metadata.width, metadata.height);
            copy_row_bands_or_full(
                src,
                bands.as_deref(),
                metadata.stride as usize,
                &mut self.pixels,
            );
        } else {
            self.metadata = metadata;
            self.pixels.resize(len, 0);
            src.copy_to_nonoverlapping(&mut self.pixels);
        }
        Ok(())
    }
}

/// Descriptor of a surviving X11 surface used to compute deterministic
/// parent-before-child topological re-materialization order.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct RematerializeNode<Id> {
    pub surface_id: Id,
    pub x11_window_id: u32,
    pub transient_for: Option<u32>,
    pub is_popup: bool,
}

/// Orders surviving X11 surfaces deterministically for outer re-materialization:
///
/// 1. Root toplevels without a surviving `WM_TRANSIENT_FOR` parent (sorted by
///    `x11_window_id`).
/// 2. Iterative passes for all explicit-parent dependents (transient toplevels,
///    nested dialog chains, and explicit-parent popups) whose surviving
///    `WM_TRANSIENT_FOR` parent is already materialized.
/// 3. Implicit-parent popups (override-redirect or popup types with no
///    surviving `WM_TRANSIENT_FOR` parent), followed by any explicit-parent
///    dependents whose parent was an implicit popup.
/// 4. Any remaining nodes (such as a mutual `WM_TRANSIENT_FOR` cycle), emitted
///    in ascending `x11_window_id` order so the first materializes unparented.
pub fn order_surfaces_for_rematerialization<Id>(mut nodes: Vec<RematerializeNode<Id>>) -> Vec<Id> {
    nodes.sort_by_key(|node| node.x11_window_id);

    let known_windows: HashSet<u32> = nodes.iter().map(|node| node.x11_window_id).collect();
    let mut ordered = Vec::with_capacity(nodes.len());
    let mut materialized_windows = HashSet::with_capacity(nodes.len());

    struct PendingNode<Id> {
        surface_id: Id,
        x11_window_id: u32,
        explicit_parent_window: Option<u32>,
    }

    fn drain_ready<Id>(
        pending: &mut Vec<PendingNode<Id>>,
        materialized_windows: &mut HashSet<u32>,
        ordered: &mut Vec<Id>,
    ) {
        loop {
            let mut progressed = false;
            let mut next_pending = Vec::new();
            for node in pending.drain(..) {
                if node
                    .explicit_parent_window
                    .is_some_and(|parent| materialized_windows.contains(&parent))
                {
                    materialized_windows.insert(node.x11_window_id);
                    ordered.push(node.surface_id);
                    progressed = true;
                } else {
                    next_pending.push(node);
                }
            }
            *pending = next_pending;
            if !progressed || pending.is_empty() {
                break;
            }
        }
    }

    let mut explicit_dependents = Vec::new();
    let mut implicit_popups = Vec::new();

    for node in nodes {
        let explicit_parent_window = node
            .transient_for
            .filter(|&parent| parent != node.x11_window_id && known_windows.contains(&parent));
        if explicit_parent_window.is_some() {
            explicit_dependents.push(PendingNode {
                surface_id: node.surface_id,
                x11_window_id: node.x11_window_id,
                explicit_parent_window,
            });
        } else if !node.is_popup {
            materialized_windows.insert(node.x11_window_id);
            ordered.push(node.surface_id);
        } else {
            implicit_popups.push(PendingNode {
                surface_id: node.surface_id,
                x11_window_id: node.x11_window_id,
                explicit_parent_window: None,
            });
        }
    }

    // Resolve nested explicit `WM_TRANSIENT_FOR` chains iteratively.
    drain_ready(
        &mut explicit_dependents,
        &mut materialized_windows,
        &mut ordered,
    );

    // Emit implicit-parent popups after root toplevels and explicit-parent
    // dialogs, then resolve any explicit dependents of those implicit popups.
    for node in implicit_popups {
        materialized_windows.insert(node.x11_window_id);
        ordered.push(node.surface_id);
    }
    if !explicit_dependents.is_empty() {
        drain_ready(
            &mut explicit_dependents,
            &mut materialized_windows,
            &mut ordered,
        );
    }

    // Fallback for cyclic or unresolved `WM_TRANSIENT_FOR` chains.
    for node in explicit_dependents {
        ordered.push(node.surface_id);
    }

    ordered
}

/// Descriptor of a tracked outer surface used to compute deterministic
/// deepest-children-first teardown order across both disconnect and drop.
#[derive(Debug, Clone, Eq, PartialEq)]
pub(crate) struct TeardownSurfaceNode<Id> {
    pub(crate) surface_id: Id,
    pub(crate) parent_id: Option<Id>,
    pub(crate) is_popup: bool,
    pub(crate) sort_key: u32,
}

/// Orders surfaces for outer Wayland teardown strictly deepest-children-first:
/// all `xdg_popup` surfaces deepest-first, followed by toplevel/other surfaces
/// deepest-first (with deterministic `sort_key` tie-breaking).
///
/// Prevents destroying a parent `xdg_popup` or `xdg_toplevel` before a nested
/// child `xdg_popup` (`xdg_wm_base::Error::DefunctSurfaces` /
/// `NotTheTopmostPopup`).
pub(crate) fn order_surfaces_for_teardown<Id: Clone + Eq + Hash>(
    nodes: Vec<TeardownSurfaceNode<Id>>,
) -> Vec<Id> {
    let parent_by_id: HashMap<&Id, Option<&Id>> = nodes
        .iter()
        .map(|node| (&node.surface_id, node.parent_id.as_ref()))
        .collect();
    let max_hops = nodes.len();

    let mut ranked: Vec<(bool, usize, u32, Id)> = nodes
        .iter()
        .map(|node| {
            let mut depth = 0usize;
            let mut cursor = node.parent_id.as_ref();
            let mut visited = HashSet::new();
            visited.insert(&node.surface_id);
            while let Some(parent) = cursor {
                if depth >= max_hops || !visited.insert(parent) {
                    break;
                }
                depth += 1;
                cursor = parent_by_id.get(parent).copied().flatten();
            }
            (node.is_popup, depth, node.sort_key, node.surface_id.clone())
        })
        .collect();

    ranked.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    ranked.into_iter().map(|(_, _, _, id)| id).collect()
}

/// Resolves an outer Wayland display name (from `--outer-wayland-display` or
/// `$WAYLAND_DISPLAY`) and optional `$XDG_RUNTIME_DIR` into a Unix socket path.
pub fn resolve_outer_wayland_socket_path(
    outer_wayland_display: Option<&str>,
    env_wayland_display: Option<&OsStr>,
    xdg_runtime_dir: Option<&OsStr>,
) -> Result<PathBuf> {
    let display = outer_wayland_display
        .filter(|s| !s.is_empty())
        .map(OsStr::new)
        .or_else(|| env_wayland_display.filter(|s| !s.is_empty()))
        .context(
            loc!(),
            "Neither --outer-wayland-display nor WAYLAND_DISPLAY is set.",
        )?;

    let path = PathBuf::from(display);
    if path.is_absolute() {
        return Ok(path);
    }

    let runtime_dir = xdg_runtime_dir
        .filter(|d| !d.is_empty())
        .map(PathBuf::from)
        .with_context(loc!(), || {
            format!(
                "Cannot resolve relative outer Wayland display {display:?}: XDG_RUNTIME_DIR is not set."
            )
        })?;
    if !runtime_dir.is_absolute() {
        bail!(
            "Cannot resolve relative outer Wayland display {display:?}: XDG_RUNTIME_DIR {runtime_dir:?} is not absolute."
        );
    }
    Ok(runtime_dir.join(path))
}

/// Connects to an outer Wayland compositor at `socket_path` and completes the
/// initial `wl_registry` global enumeration roundtrip.
#[instrument(level = "debug")]
pub fn connect_outer_wayland_path(socket_path: &Path) -> OuterWaylandConnectResult {
    let stream = UnixStream::connect(socket_path).with_context(loc!(), || {
        format!(
            "Failed to connect to outer Wayland socket {}.",
            socket_path.display()
        )
    })?;
    let conn = Connection::from_socket(stream).with_context(loc!(), || {
        format!(
            "Failed to initialize Wayland client backend on {}.",
            socket_path.display()
        )
    })?;
    let (globals, event_queue) = registry_queue_init(&conn).with_context(loc!(), || {
        format!(
            "Failed to enumerate globals on outer Wayland socket {}.",
            socket_path.display()
        )
    })?;
    Ok((conn, globals, event_queue))
}

/// Builds an [`OuterWaylandConnector`] that connects to `socket_path`.
pub fn connector_for_socket_path(socket_path: PathBuf) -> OuterWaylandConnector {
    Arc::new(move || connect_outer_wayland_path(&socket_path))
}

/// Event yielded by [`ReconnectableWaylandSource`].
#[derive(Debug)]
pub enum OuterWaylandEvent {
    Dispatch,
    Disconnected(String),
}

/// `calloop` [`EventSource`] driving an outer Wayland [`Connection`] /
/// [`EventQueue`] so outer compositor disconnects and protocol errors deliver
/// [`OuterWaylandEvent::Disconnected`] and remove only this source instead of
/// aborting the event loop, while dynamically toggling [`Interest::WRITE`] on
/// `WouldBlock` flushes so buffered requests drain without busy-spinning.
#[derive(Debug)]
pub struct ReconnectableWaylandSource<D> {
    queue: EventQueue<D>,
    connection_source: Generic<Connection>,
    read_guard: Option<ReadEventsGuard>,
    disconnect_token: Option<Token>,
    pending_disconnect: Option<String>,
    disconnected: bool,
    desired_write_interest: bool,
    registered_write_interest: bool,
}

impl<D> ReconnectableWaylandSource<D> {
    pub fn new(conn: Connection, queue: EventQueue<D>) -> Self {
        Self {
            queue,
            connection_source: Generic::new(conn, Interest::READ, Mode::Level),
            read_guard: None,
            disconnect_token: None,
            pending_disconnect: None,
            disconnected: false,
            desired_write_interest: false,
            registered_write_interest: false,
        }
    }

    fn flush_queue(&mut self) -> std::result::Result<(), String> {
        loop {
            match self.queue.flush() {
                Ok(()) => {
                    self.desired_write_interest = false;
                    return Ok(());
                },
                Err(WaylandError::Io(err)) if err.kind() == io::ErrorKind::Interrupted => {
                    continue;
                },
                Err(WaylandError::Io(err)) if err.kind() == io::ErrorKind::WouldBlock => {
                    self.desired_write_interest = true;
                    return Ok(());
                },
                Err(err) => {
                    return Err(err.to_string());
                },
            }
        }
    }

    fn needs_reregister(&self) -> bool {
        self.desired_write_interest != self.registered_write_interest
    }

    fn desired_interest(&self) -> Interest {
        if self.desired_write_interest {
            Interest::BOTH
        } else {
            Interest::READ
        }
    }
}

impl<D> EventSource for ReconnectableWaylandSource<D> {
    type Event = OuterWaylandEvent;
    type Metadata = EventQueue<D>;
    type Ret = std::result::Result<usize, DispatchError>;
    type Error = calloop::Error;

    const NEEDS_EXTRA_LIFECYCLE_EVENTS: bool = true;

    fn process_events<F>(
        &mut self,
        _readiness: Readiness,
        _token: Token,
        mut callback: F,
    ) -> calloop::Result<PostAction>
    where
        F: FnMut(Self::Event, &mut Self::Metadata) -> Self::Ret,
    {
        if self.disconnected {
            return Ok(PostAction::Remove);
        }

        if let Some(reason) = self.pending_disconnect.take() {
            self.disconnected = true;
            let _ = callback(OuterWaylandEvent::Disconnected(reason), &mut self.queue);
            return Ok(PostAction::Remove);
        }

        let mut disconnect_reason = None;
        loop {
            match callback(OuterWaylandEvent::Dispatch, &mut self.queue) {
                Ok(0) => break,
                Ok(_) => continue,
                Err(err) => {
                    disconnect_reason = Some(err.to_string());
                    break;
                },
            }
        }

        if disconnect_reason.is_none()
            && let Err(reason) = self.flush_queue()
        {
            disconnect_reason = Some(reason);
        }

        if disconnect_reason.is_none() {
            disconnect_reason = self
                .connection_source
                .get_ref()
                .backend()
                .last_error()
                .map(|err| err.to_string());
        }

        if let Some(reason) = disconnect_reason {
            self.disconnected = true;
            let _ = callback(OuterWaylandEvent::Disconnected(reason), &mut self.queue);
            return Ok(PostAction::Remove);
        }

        if self.needs_reregister() {
            Ok(PostAction::Reregister)
        } else {
            Ok(PostAction::Continue)
        }
    }

    fn register(
        &mut self,
        poll: &mut Poll,
        token_factory: &mut TokenFactory,
    ) -> calloop::Result<()> {
        self.disconnect_token = Some(token_factory.token());
        self.connection_source.interest = self.desired_interest();
        self.connection_source.register(poll, token_factory)?;
        self.registered_write_interest = self.desired_write_interest;
        Ok(())
    }

    fn reregister(
        &mut self,
        poll: &mut Poll,
        token_factory: &mut TokenFactory,
    ) -> calloop::Result<()> {
        self.disconnect_token = Some(token_factory.token());
        self.connection_source.interest = self.desired_interest();
        self.connection_source.reregister(poll, token_factory)?;
        self.registered_write_interest = self.desired_write_interest;
        Ok(())
    }

    fn unregister(&mut self, poll: &mut Poll) -> calloop::Result<()> {
        self.disconnect_token = None;
        self.connection_source.unregister(poll)
    }

    fn before_sleep(&mut self) -> calloop::Result<Option<(Readiness, Token)>> {
        if self.disconnected {
            return Ok(None);
        }
        let synthetic_token = self
            .disconnect_token
            .expect("ReconnectableWaylandSource registered before before_sleep");
        if let Some(err) = self.connection_source.get_ref().backend().last_error() {
            self.pending_disconnect = Some(err.to_string());
            return Ok(Some((Readiness::EMPTY, synthetic_token)));
        }
        if let Err(reason) = self.flush_queue() {
            self.pending_disconnect = Some(reason);
            return Ok(Some((Readiness::EMPTY, synthetic_token)));
        }
        if self.needs_reregister() {
            return Ok(Some((Readiness::EMPTY, synthetic_token)));
        }
        self.read_guard = self.queue.prepare_read();
        match self.read_guard {
            Some(_) => Ok(None),
            None => Ok(Some((Readiness::EMPTY, synthetic_token))),
        }
    }

    fn before_handle_events(&mut self, events: calloop::EventIterator<'_>) {
        let guard = self.read_guard.take();
        if self.disconnected || self.pending_disconnect.is_some() {
            return;
        }
        // `calloop 0.14.5` hardcodes `Readiness::error = false` on all FDs and
        // maps `EPOLLERR|EPOLLHUP` into `readable`.
        let should_read = events.into_iter().any(|(readiness, _)| readiness.readable);
        if should_read && let Some(guard) = guard {
            match guard.read() {
                Ok(_) => {},
                Err(WaylandError::Io(err))
                    if matches!(
                        err.kind(),
                        io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted
                    ) => {},
                Err(err) => {
                    self.pending_disconnect = Some(err.to_string());
                },
            }
        }
    }
}

/// Configuration for `xwayland-xdg-shell`'s outer Wayland reconnect driver.
#[derive(Clone)]
pub struct OuterReconnectConfig {
    pub connector: OuterWaylandConnector,
    pub target_description: String,
    pub auto_reconnect: bool,
    pub initial_backoff: Duration,
    pub max_backoff: Duration,
    pub stability_window: Duration,
}

impl fmt::Debug for OuterReconnectConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OuterReconnectConfig")
            .field("target_description", &self.target_description)
            .field("auto_reconnect", &self.auto_reconnect)
            .field("initial_backoff", &self.initial_backoff)
            .field("max_backoff", &self.max_backoff)
            .field("stability_window", &self.stability_window)
            .finish_non_exhaustive()
    }
}

impl OuterReconnectConfig {
    /// Creates an [`OuterReconnectConfig`] with the default exponential
    /// backoff parameters (`200 ms` initial, `5 s` max, `5 s` stability
    /// window).
    pub fn new(
        connector: OuterWaylandConnector,
        target_description: impl Into<String>,
        auto_reconnect: bool,
    ) -> Self {
        Self {
            connector,
            target_description: target_description.into(),
            auto_reconnect,
            initial_backoff: DEFAULT_INITIAL_BACKOFF,
            max_backoff: DEFAULT_MAX_BACKOFF,
            stability_window: DEFAULT_STABILITY_WINDOW,
        }
    }

    /// Creates an [`OuterReconnectConfig`] targeting `socket_path`.
    pub fn for_socket_path(socket_path: PathBuf, auto_reconnect: bool) -> Self {
        let description = socket_path.display().to_string();
        Self::new(
            connector_for_socket_path(socket_path),
            description,
            auto_reconnect,
        )
    }
}

#[derive(Debug)]
enum OuterConnectionPhase {
    Connected {
        session_id: u64,
        wayland_source_token: RegistrationToken,
    },
    WaitingBackoff {
        backoff_id: u64,
        timer_token: RegistrationToken,
    },
    Connecting {
        attempt_id: u64,
        result_token: RegistrationToken,
        cancelled: Arc<AtomicBool>,
    },
    Stopped,
}

#[derive(Debug)]
pub(crate) struct OuterReconnectDriver {
    config: OuterReconnectConfig,
    backoff: ReconnectBackoff,
    phase: OuterConnectionPhase,
    next_generation: u64,
    connected_sessions: u64,
    reconnect_attempts: u64,
    stop_loop_signal: Option<LoopSignal>,
    terminal_error: Option<anyhow::Error>,
}

impl OuterReconnectDriver {
    fn new(config: OuterReconnectConfig, stop_loop_signal: Option<LoopSignal>) -> Self {
        let backoff = ReconnectBackoff::new(
            config.initial_backoff,
            config.max_backoff,
            config.stability_window,
        );
        Self {
            config,
            backoff,
            phase: OuterConnectionPhase::Stopped,
            next_generation: 1,
            connected_sessions: 0,
            reconnect_attempts: 0,
            stop_loop_signal,
            terminal_error: None,
        }
    }

    fn next_generation(&mut self) -> u64 {
        let generation = self.next_generation;
        self.next_generation = self
            .next_generation
            .checked_add(1)
            .expect("OuterReconnectDriver generation overflowed u64");
        generation
    }

    fn is_stopped(&self) -> bool {
        matches!(self.phase, OuterConnectionPhase::Stopped)
    }
}

/// Callback user data for the non-blocking `wl_display.sync` issued right after
/// attaching a new outer Wayland connection or when the first post-sync output
/// arrives while stale cached outputs remain.
#[derive(Debug, Copy, Clone)]
pub(crate) struct InitialOuterSyncData {
    pub(crate) session_id: u64,
}

impl Dispatch<WlCallback, InitialOuterSyncData> for WprsState {
    fn event(
        state: &mut Self,
        _proxy: &WlCallback,
        event: wl_callback::Event,
        data: &InitialOuterSyncData,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if matches!(event, wl_callback::Event::Done { .. }) {
            state.on_initial_outer_sync_done(data.session_id);
        }
    }
}

impl WprsState {
    fn is_active_outer_session(&self, expected_session_id: u64) -> bool {
        self.outer_reconnect_driver.as_ref().is_some_and(|driver| {
            matches!(
                driver.phase,
                OuterConnectionPhase::Connected { session_id, .. }
                    if session_id == expected_session_id
            )
        })
    }

    /// Records that at least one outer Wayland protocol event was dispatched at
    /// `now`, resetting reconnect backoff once the stability window elapses.
    pub(crate) fn note_outer_wayland_message(&mut self, now: BootTime) {
        if let Some(driver) = self.outer_reconnect_driver.as_mut() {
            driver.backoff.on_server_message(now);
        }
    }

    /// Prunes every cached pre-disconnect inner output ID still present in
    /// `stale_cached_output_ids` except any ID in `keep_ids`.
    pub(crate) fn prune_stale_cached_outputs(&mut self, keep_ids: &HashSet<u32>) {
        if self.stale_cached_output_ids.is_empty() {
            return;
        }
        let stale: Vec<u32> = self
            .stale_cached_output_ids
            .iter()
            .copied()
            .filter(|id| !keep_ids.contains(id))
            .collect();
        self.stale_cached_output_ids.clear();
        let pruned_any = !stale.is_empty();
        for output_id in stale {
            let removed = self.compositor_state.destroy_output_by_id(output_id);
            self.remove_output_from_surfaces(output_id, removed.as_ref());
        }
        if pruned_any {
            self.sync_x11_outputs_metadata();
        }
    }

    fn on_initial_outer_sync_done(&mut self, session_id: u64) {
        let live_output_ids: HashSet<u32> = {
            let Some(outer) = self.outer.as_mut() else {
                return;
            };
            if outer.session_id != session_id {
                return;
            }
            outer.initial_sync_done = true;
            outer.pending_output_prune_sync = false;
            outer
                .client_state
                .output_state
                .outputs()
                .filter_map(|output| {
                    outer
                        .client_state
                        .output_state
                        .info(&output)
                        .map(|info| info.id)
                })
                .collect()
        };

        // Only prune cached pre-disconnect outputs once the new outer
        // compositor advertises at least one real output so Xwayland does not
        // collapse RandR to 0 outputs while a restarted compositor is waiting
        // for a client to attach.
        if !live_output_ids.is_empty() {
            self.prune_stale_cached_outputs(&live_output_ids);
        }
        self.recompute_xwayland_client_scale();
    }

    /// Computes deepest-children-first teardown order across all currently
    /// tracked surfaces (`xdg_popup`s deepest-first, then toplevels).
    pub(crate) fn ordered_surface_ids_for_teardown(&self) -> Vec<CompositorObjectId> {
        let nodes = self
            .surfaces
            .iter()
            .map(|(surface_id, surface)| TeardownSurfaceNode {
                surface_id: surface_id.clone(),
                parent_id: surface.parent_id.clone(),
                is_popup: matches!(surface.role, Some(Role::XdgPopup(_))),
                sort_key: surface_id.protocol_id(),
            })
            .collect();
        order_surfaces_for_teardown(nodes)
    }

    /// Publishes the cached X11-owned selection for `selection` onto the active
    /// outer seat if one is bound.
    pub(crate) fn publish_x11_owned_selection_to_outer(
        &mut self,
        selection: SelectionTarget,
        clear_pending_on_publish: bool,
    ) {
        let mime_types = match selection {
            SelectionTarget::Clipboard => self.x11_owned_clipboard_mimes.as_ref(),
            SelectionTarget::Primary => self.x11_owned_primary_mimes.as_ref(),
        };
        let Some(mime_types) = mime_types.cloned() else {
            return;
        };
        let Some(client_state) = self.client_state_mut() else {
            return;
        };
        if client_state.selection_seat().is_none() {
            return;
        }

        let mut advertised = sanitize_wayland_mimes(mime_types.iter().map(String::as_str));
        let has_string = advertised.iter().any(|m| m == "STRING");
        let has_plain_text = advertised
            .iter()
            .any(|m| m == "text/plain;charset=utf-8" || m == "text/plain");
        let synthesized_utf8 = has_string && !has_plain_text;
        if synthesized_utf8 {
            advertised.push("text/plain;charset=utf-8".to_string());
        }
        let own_mime_set = normalize_mime_set(&advertised);
        let advertised_refs: Vec<&str> = advertised.iter().map(String::as_str).collect();
        let serial = client_state.last_implicit_grab_serial;

        let published = match selection {
            SelectionTarget::Clipboard => {
                let source = client_state
                    .data_device_manager_state
                    .create_copy_paste_source(&client_state.qh, advertised_refs);
                if let Some(seat_obj) = client_state.selection_seat() {
                    source.set_selection(&seat_obj.data_device, serial);
                }
                client_state.selection_offer = None;
                client_state.selection_source = Some(source);
                client_state.selection_source_mimes = Some(own_mime_set);
                true
            },
            SelectionTarget::Primary => {
                let source = if let Some(primary_selection_manager_state) =
                    &client_state.primary_selection_manager_state
                    && let Some(primary_selection_device) = client_state
                        .selection_seat()
                        .and_then(|s| s.primary_selection_device.as_ref())
                {
                    let source = primary_selection_manager_state
                        .create_selection_source(&client_state.qh, advertised_refs);
                    source.set_selection(primary_selection_device, serial);
                    Some(source)
                } else {
                    None
                };
                client_state.primary_selection_offer = None;
                if let Some(source) = source {
                    client_state.primary_selection_source = Some(source);
                    client_state.primary_selection_source_mimes = Some(own_mime_set);
                    true
                } else {
                    false
                }
            },
        };

        match selection {
            SelectionTarget::Clipboard => {
                self.x11_clipboard_synthesized_utf8 = synthesized_utf8;
                if published && clear_pending_on_publish {
                    self.x11_clipboard_pending_republish = false;
                }
            },
            SelectionTarget::Primary => {
                self.x11_primary_synthesized_utf8 = synthesized_utf8;
                if published && clear_pending_on_publish {
                    self.x11_primary_pending_republish = false;
                }
            },
        }
    }

    /// Records an X11-owned selection update (even while detached) and publishes
    /// it to the outer compositor if an outer seat is currently bound.
    pub(crate) fn on_x11_new_selection(
        &mut self,
        selection: SelectionTarget,
        mime_types: Vec<String>,
    ) {
        let mime_types = sanitize_wayland_mimes(mime_types.iter().map(String::as_str));
        match selection {
            SelectionTarget::Clipboard => {
                self.x11_owned_clipboard_mimes = Some(mime_types);
                self.x11_clipboard_pending_republish = true;
            },
            SelectionTarget::Primary => {
                self.x11_owned_primary_mimes = Some(mime_types);
                self.x11_primary_pending_republish = true;
            },
        }
        self.publish_x11_owned_selection_to_outer(selection, true);
    }

    /// Clears a cached X11-owned selection and unsets the matching outer
    /// Wayland selection source if connected.
    pub(crate) fn on_x11_cleared_selection(&mut self, selection: SelectionTarget) {
        match selection {
            SelectionTarget::Clipboard => {
                self.x11_owned_clipboard_mimes = None;
                self.x11_clipboard_synthesized_utf8 = false;
                self.x11_clipboard_pending_republish = false;
            },
            SelectionTarget::Primary => {
                self.x11_owned_primary_mimes = None;
                self.x11_primary_synthesized_utf8 = false;
                self.x11_primary_pending_republish = false;
            },
        }
        let Some(client_state) = self.client_state_mut() else {
            return;
        };
        let serial = client_state.last_implicit_grab_serial;
        match selection {
            SelectionTarget::Clipboard => {
                client_state.selection_source_mimes = None;
                if let Some(source) = client_state.selection_source.take() {
                    if let Some(seat_obj) = client_state.selection_seat() {
                        seat_obj.data_device.unset_selection(serial);
                    }
                    drop(source);
                }
            },
            SelectionTarget::Primary => {
                client_state.primary_selection_source_mimes = None;
                if let Some(source) = client_state.primary_selection_source.take() {
                    if let Some(seat_obj) = client_state.selection_seat()
                        && let Some(primary_selection_device) = &seat_obj.primary_selection_device
                    {
                        primary_selection_device.unset_selection(serial);
                    }
                    drop(source);
                }
            },
        }
    }

    /// Re-publishes any surviving X11-owned selections pending after an outer
    /// reconnect or detached selection update.
    pub(crate) fn republish_pending_x11_selections(&mut self, clear_pending_on_publish: bool) {
        if self.x11_clipboard_pending_republish {
            self.publish_x11_owned_selection_to_outer(
                SelectionTarget::Clipboard,
                clear_pending_on_publish,
            );
        }
        if self.x11_primary_pending_republish {
            self.publish_x11_owned_selection_to_outer(
                SelectionTarget::Primary,
                clear_pending_on_publish,
            );
        }
    }

    fn drain_inner_surface_frame_callbacks(&self) {
        let elapsed_ms = self.compositor_state.start_time.elapsed().as_millis() as u32;
        for surface_id in self.surfaces.keys() {
            if let Some(wl_surface) = self.compositor_surface_from_id(surface_id) {
                compositor::with_states(&wl_surface, |surface_data| {
                    for callback in surface_data
                        .cached_state
                        .get::<SurfaceAttributes>()
                        .current()
                        .frame_callbacks
                        .drain(..)
                    {
                        callback.done(elapsed_ms);
                    }
                });
            }
        }
    }

    /// Detaches and tears down the active outer Wayland session while keeping
    /// persistent inner `Xwayland`, `X11Wm`, surviving `XWaylandSurface` pixel
    /// snapshots, live inner keyboard grabs, and cached inner outputs alive.
    #[instrument(skip(self), level = "debug")]
    pub(crate) fn detach_outer_session(&mut self) {
        if self.outer.is_none() {
            return;
        }

        // 1. Cancel active DnD grabs and destroy outer DnD proxies strictly
        //    before releasing seats, surfaces, and managers.
        self.teardown_dnd();
        self.release_inner_dnd_grab_and_buttons();

        // 2. Drop all outer `zwp_keyboard_shortcuts_inhibitor_v1`,
        //    pointer-constraint, tablet, touch, per-pointer, and activation
        //    token proxies strictly before dropping outer surfaces, seats, and
        //    managers, while keeping live inner handles.
        self.clear_all_outer_keyboard_shortcuts_inhibitors();
        self.clear_all_outer_pointer_constraints();
        self.clear_all_outer_tablet_proxies();
        self.clear_all_outer_dmabuf_and_syncobj();
        self.cancel_all_outer_touches();
        self.clear_outer_client_proxy_caches();

        // 3. Release pressed keys/buttons and clear inner focus so X11 apps do
        //    not observe stuck input across disconnect.
        self.release_all_pressed_keys().log_and_ignore(loc!());
        self.clear_depressed_and_latched_modifiers();
        if let Some(pointer) = self.compositor_state.seat.get_pointer() {
            let time = InputTime::from_millis(
                self.compositor_state.start_time.elapsed().as_millis() as u32,
            );
            if !self.compositor_state.pressed_buttons.is_empty() {
                let serial = SERIAL_COUNTER.next_serial();
                let buttons: Vec<u32> = self.compositor_state.pressed_buttons.drain().collect();
                for button in buttons {
                    pointer.button(
                        self,
                        &ButtonEvent {
                            time,
                            button,
                            serial,
                            state: ButtonState::Released,
                        },
                    );
                }
            }
            pointer.motion(
                self,
                None,
                &MotionEvent {
                    location: (0.0, 0.0).into(),
                    serial: SERIAL_COUNTER.next_serial(),
                    time,
                },
            );
            pointer.frame(self);
        }
        let dh = self.compositor_state.dh.clone();
        let seat = self.compositor_state.seat.clone();
        clear_seat_focus_and_selection(&dh, &seat, self);

        // 4. Clear forwarded outer selection offers on XWM ONLY when an outer
        //    offer was active so X11-owned selections remain intact.
        let (had_clipboard_offer, had_primary_offer) =
            self.outer.as_ref().map_or((false, false), |outer| {
                (
                    outer.client_state.selection_offer.is_some(),
                    outer.client_state.primary_selection_offer.is_some(),
                )
            });
        if had_clipboard_offer && let Some(xwm) = &mut self.compositor_state.xwm {
            xwm.new_selection(SelectionTarget::Clipboard, None)
                .log_and_ignore(loc!());
        }
        if had_primary_offer && let Some(xwm) = &mut self.compositor_state.xwm {
            xwm.new_selection(SelectionTarget::Primary, None)
                .log_and_ignore(loc!());
        }
        if self.x11_owned_clipboard_mimes.is_some() {
            self.x11_clipboard_pending_republish = true;
        }
        if self.x11_owned_primary_mimes.is_some() {
            self.x11_primary_pending_republish = true;
        }

        // 5. Remember cached inner outputs so they stay alive during reconnect
        //    and get reconciled against the new outer compositor's outputs.
        self.stale_cached_output_ids
            .extend(self.compositor_state.outputs.keys().copied());

        // 6. Drain pending inner frame callbacks so apps waiting on an outer
        //    frame event from the dead compositor do not stall.
        self.drain_inner_surface_frame_callbacks();

        // 7. Snapshot pixels from the old `SlotPool` into `RetainedBuffer` for
        //    every surviving non-cursor surface and clear all outer surface
        //    resources strictly BEFORE dropping `XwaylandClientState` (`SlotPool`,
        //    seats, managers) and `HostRegistryTeardown`.
        let drop_ids: Vec<CompositorObjectId> = self
            .ordered_surface_ids_for_teardown()
            .into_iter()
            .filter(|surface_id| {
                let Some(xwayland_surface) = self.surfaces.get(surface_id) else {
                    return false;
                };
                let inner_alive = self
                    .compositor_surface_from_id(surface_id)
                    .is_some_and(|surface| surface.alive());
                let x11_dead = xwayland_surface
                    .x11_surface
                    .as_ref()
                    .is_some_and(|surface| !surface.alive());
                matches!(xwayland_surface.role, Some(Role::Cursor)) || !inner_alive || x11_dead
            })
            .collect();
        for surface_id in drop_ids {
            let _ = self.surfaces.remove(&surface_id);
        }

        let mut old_pool = self
            .outer
            .as_mut()
            .and_then(|outer| outer.client_state.pool.take());
        let surface_ids = self.ordered_surface_ids_for_teardown();
        for surface_id in surface_ids {
            let inner_surface = self.compositor_surface_from_id(&surface_id);
            let Some(xwayland_surface) = self.surfaces.get_mut(&surface_id) else {
                continue;
            };
            if let Some(x11_surface) = &xwayland_surface.x11_surface {
                x11_surface.set_activated(false).log_and_ignore(loc!());
            }
            if let Some(inner_surface) = inner_surface {
                for output_id in xwayland_surface.output_ids.drain() {
                    if let Some((output, _)) = self.compositor_state.outputs.get(&output_id) {
                        output.leave(&inner_surface);
                    }
                }
            } else {
                xwayland_surface.output_ids.clear();
            }

            if !xwayland_surface.pending_frame_commit
                && let Some(buffer) = &xwayland_surface.buffer
                && let Some(pool) = old_pool.as_mut()
            {
                // TODO: Use a read-only `SlotPool` accessor once upstream
                // `smithay-client-toolkit` exposes non-mutating reads for
                // active slots (`SlotPool::canvas` returns `None` for active
                // unreleased buffers on a dead compositor, leaving
                // `raw_data_mut(&slot)` as the only safe readback path).
                let slot = buffer.active_buffer.slot();
                let raw = pool.raw_data_mut(&slot);
                if let Some(retained) = RetainedBuffer::from_slice(buffer.metadata, raw) {
                    xwayland_surface.retained_buffer = Some(retained);
                }
            }

            // Destroy outer role (`xdg_toplevel`/`xdg_popup`, including any
            // `xdg_dialog_v1` proxy), outer `wl_surface`, and outer `wl_buffer`
            // strictly before dropping the old `SlotPool` and
            // `XwaylandClientState`.
            xwayland_surface.alpha_modifier = None;
            xwayland_surface.applied_alpha_multiplier = None;
            xwayland_surface.outer_viewport = None;
            xwayland_surface.outer_fractional_scale = None;
            xwayland_surface.outer_syncobj_surface = None;
            xwayland_surface.discard_pending_dmabuf();
            xwayland_surface.current_dmabuf = None;
            xwayland_surface.dmabuf_force_zero_alpha = false;
            xwayland_surface.preferred_fractional_scale = None;
            xwayland_surface.applied_outer_buffer_scale = 1;
            xwayland_surface.role = None;
            xwayland_surface.local_surface = None;
            xwayland_surface.buffer = None;
            xwayland_surface.buffer_attached = false;
            xwayland_surface.frame_callback_pending = false;
            xwayland_surface.pending_frame_commit = false;
            xwayland_surface.parent_id = None;
            xwayland_surface.children.clear();
            xwayland_surface.damage = FrameDamage::Empty;
        }
        drop(old_pool);

        // 8. Clear the inner<->outer surface bimap and drop the outer session.
        self.compositor_state.cleanup_outputs();
        self.surface_bimap.clear();
        if let Some(mut outer) = self.outer.take() {
            for token in outer.session_tokens.drain(..) {
                self.event_loop_handle.remove(token);
            }
            drop(outer);
        }
        self.compositor_state.output_fractional_scales.clear();
        self.sync_dynamic_input_inner_globals();
        self.sync_dynamic_tablet_inner_global();
        self.sync_dynamic_viewporter_inner_global();
        self.sync_dynamic_dmabuf_inner_globals();
        self.sync_inner_touch_capability();
    }

    /// Re-materializes every surviving mapped X11 surface in topological
    /// parent-before-child order onto the newly attached outer Wayland session.
    #[instrument(skip(self), level = "debug")]
    pub(crate) fn rematerialize_surfaces(&mut self) {
        if self.outer.is_none() {
            return;
        }

        // Prune surfaces whose inner `wl_surface` or `X11Surface` died while
        // detached.
        let mut dead_ids = Vec::new();
        for (surface_id, xwayland_surface) in &self.surfaces {
            let inner_alive = self
                .compositor_surface_from_id(surface_id)
                .is_some_and(|surface| surface.alive());
            let x11_dead = xwayland_surface
                .x11_surface
                .as_ref()
                .is_some_and(|surface| !surface.alive());
            if !inner_alive || x11_dead {
                dead_ids.push(surface_id.clone());
            }
        }
        for surface_id in dead_ids {
            let _ = self.surfaces.remove(&surface_id);
        }

        let output_sizes: Vec<(i32, i32)> = self
            .compositor_state
            .output_logical_rects()
            .into_iter()
            .map(|(_, r)| (r.size.w, r.size.h))
            .collect();
        let nodes: Vec<RematerializeNode<CompositorObjectId>> = self
            .surfaces
            .iter()
            .filter_map(|(surface_id, xwayland_surface)| {
                if xwayland_surface.hidden_dummy {
                    return None;
                }
                let x11_surface = xwayland_surface.x11_surface.as_ref()?;
                let is_popup = matches!(
                    classify_x11_surface_role(x11_surface, &output_sizes),
                    WaylandWindowRole::Popup
                );
                Some(RematerializeNode {
                    surface_id: surface_id.clone(),
                    x11_window_id: x11_surface.window_id(),
                    transient_for: x11_surface.is_transient_for(),
                    is_popup,
                })
            })
            .collect();

        let ordered_ids = order_surfaces_for_rematerialization(nodes);
        debug!(
            surface_count = ordered_ids.len(),
            "Re-materializing surviving X11 surfaces on outer Wayland session."
        );

        for surface_id in ordered_ids {
            let Some(inner_surface) = self.compositor_surface_from_id(&surface_id) else {
                continue;
            };
            let Some(x11_surface) = self
                .surfaces
                .get(&surface_id)
                .and_then(|surface| surface.x11_surface.clone())
            else {
                continue;
            };
            associate_x11_surface(self, &inner_surface, x11_surface).log_and_ignore(loc!());
        }

        self.materialize_all_outer_keyboard_shortcuts_inhibitors();
        self.materialize_all_outer_pointer_constraints();
        self.materialize_all_dmabuf_feedback();
        self.on_outer_seat_added_tablet();
    }

    /// Installs an outer Wayland connection without starting the reconnect
    /// driver (used by synchronous construction and existing unit/wire tests).
    #[instrument(skip(self, globals, qh, conn), level = "debug")]
    pub(crate) fn attach_outer_session_without_source(
        &mut self,
        globals: GlobalList,
        qh: QueueHandle<Self>,
        conn: Connection,
        session_id: u64,
    ) -> Result<()> {
        if self.outer.is_some() {
            self.detach_outer_session();
        }

        let outer_registry_teardown = HostRegistryTeardown::new(globals, conn.clone());
        let mut session_tokens = Vec::new();
        let client_state = match XwaylandClientState::new(
            outer_registry_teardown.globals(),
            qh.clone(),
            conn.clone(),
            &self.event_loop_handle,
            &mut session_tokens,
        ) {
            Ok(client_state) => client_state,
            Err(err) => {
                for token in session_tokens {
                    self.event_loop_handle.remove(token);
                }
                return Err(err).location(loc!());
            },
        };

        // Issue a non-blocking `wl_display.sync` right after binding
        // `OutputState` and `SeatState` so initial output reconciliation runs
        // once all initial `wl_output` events have arrived.
        let _initial_sync = conn
            .display()
            .sync(&qh, InitialOuterSyncData { session_id });

        self.outer = Some(OuterWaylandSession {
            client_state,
            session_id,
            initial_sync_done: false,
            pending_output_prune_sync: false,
            session_tokens,
            _outer_registry_teardown: outer_registry_teardown,
        });

        self.sync_dynamic_input_inner_globals();
        self.sync_dynamic_tablet_inner_global();
        self.sync_dynamic_viewporter_inner_global();
        self.sync_dynamic_dmabuf_inner_globals();
        self.sync_inner_touch_capability();
        self.recompute_xwayland_client_scale();
        self.rematerialize_surfaces();
        let _ = conn.flush();
        Ok(())
    }

    #[instrument(skip(self, conn, globals, event_queue, now), level = "debug")]
    fn attach_outer_session_with_driver(
        &mut self,
        conn: Connection,
        globals: GlobalList,
        event_queue: EventQueue<Self>,
        now: BootTime,
        is_reconnect: bool,
    ) -> Result<()> {
        let session_id = self
            .outer_reconnect_driver
            .as_mut()
            .context(loc!(), "Outer reconnect driver is not initialized.")?
            .next_generation();

        let qh = event_queue.handle();
        self.attach_outer_session_without_source(globals, qh, conn.clone(), session_id)
            .location(loc!())?;

        let source = ReconnectableWaylandSource::new(conn, event_queue);
        let wayland_source_token = match self.event_loop_handle.insert_source(
            source,
            move |event, queue, state: &mut Self| {
                if !state.is_active_outer_session(session_id) {
                    return Ok(0);
                }
                match event {
                    OuterWaylandEvent::Dispatch => {
                        let count = queue.dispatch_pending(state)?;
                        if count > 0 {
                            state.note_outer_wayland_message(BootTime::now());
                        }
                        Ok(count)
                    },
                    OuterWaylandEvent::Disconnected(reason) => {
                        state.handle_outer_wayland_disconnect(session_id, reason, BootTime::now());
                        Ok(0)
                    },
                }
            },
        ) {
            Ok(token) => token,
            Err(err) => {
                self.detach_outer_session();
                return Err(anyhow!(
                    "Failed to register outer Wayland event source: {err}"
                ))
                .location(loc!());
            },
        };

        let (connected_sessions, target) = {
            let driver = self
                .outer_reconnect_driver
                .as_mut()
                .expect("Outer reconnect driver initialized above.");
            driver.backoff.on_connected(now);
            driver.connected_sessions = driver
                .connected_sessions
                .checked_add(1)
                .expect("connected_sessions counter overflowed u64");
            driver.phase = OuterConnectionPhase::Connected {
                session_id,
                wayland_source_token,
            };
            (
                driver.connected_sessions,
                driver.config.target_description.clone(),
            )
        };

        if is_reconnect {
            info!(
                session = connected_sessions,
                target = %target,
                "Reconnected to outer Wayland compositor.",
            );
        } else {
            info!(
                session = connected_sessions,
                target = %target,
                "Connected to outer Wayland compositor.",
            );
        }
        self.update_systemd_status();
        Ok(())
    }

    #[instrument(skip(self, now), level = "debug")]
    fn schedule_outer_reconnect_backoff(&mut self, now: BootTime, reason: &str) {
        let (delay, attempt, backoff_id, target) = {
            let Some(driver) = self.outer_reconnect_driver.as_mut() else {
                return;
            };
            let delay = driver.backoff.on_disconnect_or_failure(now);
            let attempt = driver.backoff.attempts();
            let backoff_id = driver.next_generation();
            (
                delay,
                attempt,
                backoff_id,
                driver.config.target_description.clone(),
            )
        };

        if attempt == 1 {
            info!(
                delay = ?delay,
                target = %target,
                %reason,
                "Outer Wayland compositor unavailable; scheduling automatic reconnect.",
            );
        } else {
            debug!(
                attempt,
                delay = ?delay,
                target = %target,
                %reason,
                "Outer Wayland reconnect attempt failed; scheduling retry.",
            );
        }
        self.update_systemd_status();

        match self.event_loop_handle.insert_source(
            Timer::from_duration(delay),
            move |_deadline, _metadata, state: &mut Self| {
                state.on_outer_backoff_timer_fired(backoff_id);
                TimeoutAction::Drop
            },
        ) {
            Ok(timer_token) => {
                if let Some(driver) = self.outer_reconnect_driver.as_mut() {
                    driver.phase = OuterConnectionPhase::WaitingBackoff {
                        backoff_id,
                        timer_token,
                    };
                }
            },
            Err(err) => {
                error!("Failed to register outer Wayland reconnect backoff timer: {err}");
                if let Some(driver) = self.outer_reconnect_driver.as_mut() {
                    driver.terminal_error = Some(anyhow!(
                        "Failed to register outer Wayland reconnect backoff timer: {err}"
                    ));
                }
                self.stop_outer_reconnect_driver();
            },
        }
    }

    fn spawn_outer_connect_worker(&mut self) {
        let Some((attempt_id, connector)) = self.outer_reconnect_driver.as_mut().map(|driver| {
            driver.reconnect_attempts = driver
                .reconnect_attempts
                .checked_add(1)
                .expect("reconnect_attempts counter overflowed u64");
            let attempt_id = driver.next_generation();
            (attempt_id, Arc::clone(&driver.config.connector))
        }) else {
            return;
        };

        let (result_tx, result_rx) = channel::channel();
        let cancelled = Arc::new(AtomicBool::new(false));
        let worker_cancelled = Arc::clone(&cancelled);

        if let Err(err) = thread::Builder::new()
            .name("xwayland-outer-connect".to_string())
            .spawn(move || {
                let outcome = connector();
                if worker_cancelled.load(Ordering::Acquire) {
                    drop(outcome);
                    return;
                }
                if let Err(send_err) = result_tx.send(outcome) {
                    drop(send_err.0);
                }
            })
        {
            warn!("Failed to spawn outer Wayland connect worker thread: {err}");
            let reason = format!("Failed to spawn outer Wayland connect worker thread: {err}");
            let auto_reconnect = self
                .outer_reconnect_driver
                .as_ref()
                .is_some_and(|driver| driver.config.auto_reconnect);
            if auto_reconnect {
                self.schedule_outer_reconnect_backoff(BootTime::now(), &reason);
            } else {
                if let Some(driver) = self.outer_reconnect_driver.as_mut() {
                    driver.terminal_error = Some(anyhow!("{reason}"));
                }
                self.stop_outer_reconnect_driver();
            }
            return;
        }

        match self.event_loop_handle.insert_source(
            result_rx,
            move |event, _metadata, state: &mut Self| match event {
                ChannelEvent::Msg(outcome) => {
                    state.on_outer_connect_outcome(attempt_id, outcome, BootTime::now());
                },
                ChannelEvent::Closed => {
                    state.on_outer_connect_channel_closed(attempt_id, BootTime::now());
                },
            },
        ) {
            Ok(result_token) => {
                if let Some(driver) = self.outer_reconnect_driver.as_mut() {
                    driver.phase = OuterConnectionPhase::Connecting {
                        attempt_id,
                        result_token,
                        cancelled,
                    };
                }
            },
            Err(err) => {
                cancelled.store(true, Ordering::Release);
                error!("Failed to register outer Wayland connect result channel: {err}");
                if let Some(driver) = self.outer_reconnect_driver.as_mut() {
                    driver.terminal_error = Some(anyhow!(
                        "Failed to register outer Wayland connect result channel: {err}"
                    ));
                }
                self.stop_outer_reconnect_driver();
            },
        }
    }

    #[instrument(skip(self), level = "debug")]
    fn on_outer_backoff_timer_fired(&mut self, expected_backoff_id: u64) {
        let should_connect = self.outer_reconnect_driver.as_mut().is_some_and(|driver| {
            if !matches!(
                driver.phase,
                OuterConnectionPhase::WaitingBackoff { backoff_id, .. }
                    if backoff_id == expected_backoff_id
            ) {
                return false;
            }
            // Timer callback returns `TimeoutAction::Drop`, so calloop
            // removes `timer_token` itself.
            driver.phase = OuterConnectionPhase::Stopped;
            true
        });
        if should_connect {
            self.spawn_outer_connect_worker();
        }
    }

    #[instrument(skip(self, outcome, now), level = "debug")]
    fn on_outer_connect_outcome(
        &mut self,
        expected_attempt_id: u64,
        outcome: OuterWaylandConnectResult,
        now: BootTime,
    ) {
        let Some((result_token, auto_reconnect, is_reconnect)) =
            self.outer_reconnect_driver.as_mut().and_then(|driver| {
                if !matches!(
                    driver.phase,
                    OuterConnectionPhase::Connecting { attempt_id, .. }
                        if attempt_id == expected_attempt_id
                ) {
                    return None;
                }
                let OuterConnectionPhase::Connecting { result_token, .. } =
                    std::mem::replace(&mut driver.phase, OuterConnectionPhase::Stopped)
                else {
                    unreachable!("phase matched OuterConnectionPhase::Connecting");
                };
                Some((
                    result_token,
                    driver.config.auto_reconnect,
                    driver.connected_sessions > 0,
                ))
            })
        else {
            drop(outcome);
            return;
        };
        self.event_loop_handle.remove(result_token);

        match outcome {
            Ok((conn, globals, event_queue)) => {
                if let Err(err) = self.attach_outer_session_with_driver(
                    conn,
                    globals,
                    event_queue,
                    now,
                    is_reconnect,
                ) {
                    self.detach_outer_session();
                    if auto_reconnect {
                        warn!("Failed to initialize reconnected outer Wayland session: {err:#}");
                        self.schedule_outer_reconnect_backoff(now, &err.to_string());
                    } else {
                        error!("Failed to initialize outer Wayland session: {err:#}");
                        if let Some(driver) = self.outer_reconnect_driver.as_mut() {
                            driver.terminal_error = Some(err);
                        }
                        self.stop_outer_reconnect_driver();
                    }
                }
            },
            Err(err) => {
                if auto_reconnect {
                    self.schedule_outer_reconnect_backoff(now, &err.to_string());
                } else {
                    if let Some(driver) = self.outer_reconnect_driver.as_mut() {
                        driver.terminal_error = Some(err);
                    }
                    self.stop_outer_reconnect_driver();
                }
            },
        }
    }

    fn on_outer_connect_channel_closed(&mut self, expected_attempt_id: u64, now: BootTime) {
        let Some(auto_reconnect) = self.outer_reconnect_driver.as_mut().and_then(|driver| {
            if !matches!(
                driver.phase,
                OuterConnectionPhase::Connecting { attempt_id, .. }
                    if attempt_id == expected_attempt_id
            ) {
                return None;
            }
            driver.phase = OuterConnectionPhase::Stopped;
            Some(driver.config.auto_reconnect)
        }) else {
            return;
        };

        let reason = "Outer Wayland connect worker exited without reporting an outcome.";
        if auto_reconnect {
            self.schedule_outer_reconnect_backoff(now, reason);
        } else {
            if let Some(driver) = self.outer_reconnect_driver.as_mut() {
                driver.terminal_error = Some(anyhow!("{reason}"));
            }
            self.stop_outer_reconnect_driver();
        }
    }

    #[instrument(skip(self, now), level = "debug")]
    fn handle_outer_wayland_disconnect(
        &mut self,
        expected_session_id: u64,
        reason: String,
        now: BootTime,
    ) {
        let Some(auto_reconnect) = self.outer_reconnect_driver.as_mut().and_then(|driver| {
            if !matches!(
                driver.phase,
                OuterConnectionPhase::Connected { session_id, .. }
                    if session_id == expected_session_id
            ) {
                return None;
            }
            // `ReconnectableWaylandSource` returned `PostAction::Remove`, so
            // calloop already removes `wayland_source_token`.
            driver.phase = OuterConnectionPhase::Stopped;
            Some(driver.config.auto_reconnect)
        }) else {
            return;
        };

        self.detach_outer_session();

        if auto_reconnect {
            warn!(%reason, "Outer Wayland compositor disconnected; keeping Xwayland alive and reconnecting.");
            self.schedule_outer_reconnect_backoff(now, &reason);
        } else {
            info!(%reason, "Outer Wayland compositor disconnected; stopping event loop.");
            if let Some(driver) = self.outer_reconnect_driver.as_mut() {
                driver.terminal_error =
                    Some(anyhow!("Outer Wayland compositor disconnected: {reason}"));
            }
            self.stop_outer_reconnect_driver();
        }
    }

    /// Cancels any active outer reconnect timer, worker, or Wayland source, and
    /// signals the event loop to stop if a [`LoopSignal`] was configured.
    pub(crate) fn stop_outer_reconnect_driver(&mut self) {
        let Some(driver) = self.outer_reconnect_driver.as_mut() else {
            return;
        };
        let old_phase = std::mem::replace(&mut driver.phase, OuterConnectionPhase::Stopped);
        let stop_signal = driver.stop_loop_signal.clone();
        match old_phase {
            OuterConnectionPhase::Connected {
                wayland_source_token,
                ..
            } => {
                self.event_loop_handle.remove(wayland_source_token);
            },
            OuterConnectionPhase::WaitingBackoff { timer_token, .. } => {
                self.event_loop_handle.remove(timer_token);
            },
            OuterConnectionPhase::Connecting {
                result_token,
                cancelled,
                ..
            } => {
                cancelled.store(true, Ordering::Release);
                self.event_loop_handle.remove(result_token);
            },
            OuterConnectionPhase::Stopped => {},
        }
        if let Some(signal) = stop_signal {
            signal.stop();
        }
    }

    /// Registers an already-connected outer Wayland session with the reconnect
    /// driver (`auto_reconnect` controls whether later disconnects retry or
    /// stop the event loop).
    #[instrument(
        skip(self, conn, globals, event_queue, config, stop_loop_signal, now),
        level = "debug"
    )]
    pub fn start_outer_wayland_connected(
        &mut self,
        conn: Connection,
        globals: GlobalList,
        event_queue: EventQueue<Self>,
        config: OuterReconnectConfig,
        stop_loop_signal: Option<LoopSignal>,
        now: BootTime,
    ) -> Result<()> {
        assert!(
            self.outer_reconnect_driver.is_none(),
            "Outer reconnect driver was already started.",
        );
        self.outer_reconnect_driver = Some(OuterReconnectDriver::new(config, stop_loop_signal));
        self.attach_outer_session_with_driver(conn, globals, event_queue, now, false)
    }

    /// Starts the non-blocking outer Wayland connector immediately in detached
    /// mode (allowing `Xwayland` to run while waiting for the outer compositor).
    #[instrument(skip(self, config, stop_loop_signal), level = "debug")]
    pub fn start_outer_wayland_reconnect(
        &mut self,
        config: OuterReconnectConfig,
        stop_loop_signal: Option<LoopSignal>,
    ) {
        assert!(
            self.outer_reconnect_driver.is_none(),
            "Outer reconnect driver was already started.",
        );
        self.outer_reconnect_driver = Some(OuterReconnectDriver::new(config, stop_loop_signal));
        self.update_systemd_status();
        self.spawn_outer_connect_worker();
    }

    /// Stops the outer reconnect driver cleanly for local shutdown
    /// (`SIGINT`/`SIGTERM`).
    pub fn stop_for_shutdown(&mut self) {
        self.stop_portal_settings_watcher();
        self.stop_outer_reconnect_driver();
    }

    /// Takes any terminal outer connection/disconnect error recorded when
    /// running with `auto_reconnect == false`.
    pub fn take_outer_terminal_error(&mut self) -> Option<anyhow::Error> {
        self.outer_reconnect_driver
            .as_mut()
            .and_then(|driver| driver.terminal_error.take())
    }

    /// Returns whether the outer reconnect driver has permanently stopped.
    pub fn is_outer_reconnect_stopped(&self) -> bool {
        self.outer_reconnect_driver
            .as_ref()
            .is_some_and(OuterReconnectDriver::is_stopped)
    }

    /// Returns the total number of outer Wayland sessions established (`1`
    /// after initial connect, `2` after the first reconnect, etc.).
    pub fn connected_outer_sessions(&self) -> u64 {
        self.outer_reconnect_driver
            .as_ref()
            .map_or(0, |driver| driver.connected_sessions)
    }

    /// Returns the number of background connect attempts initiated by the outer
    /// reconnect driver.
    pub fn outer_reconnect_attempts(&self) -> u64 {
        self.outer_reconnect_driver
            .as_ref()
            .map_or(0, |driver| driver.reconnect_attempts)
    }
}

#[cfg(test)]
#[path = "reconnect_tests.rs"]
mod tests;

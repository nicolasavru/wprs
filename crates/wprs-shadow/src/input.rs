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

//! Emulated Input Server (EIS) client via `reis` and divergent remote-cursor
//! visibility tracking.
//!
//! Translates Wayland pointer, relative-pointer, scroll, keyboard, and touch
//! events received from `wprsd` into libei sender requests over the socket
//! descriptor returned by `org.freedesktop.portal.RemoteDesktop.ConnectToEIS`,
//! and tracks whether the compositor's `SPA_META_Cursor` position has diverged
//! from the last locally injected position so the remote-cursor `wl_subsurface`
//! is shown only when needed.

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::collections::HashSet;
use std::collections::VecDeque;
use std::io;
use std::os::fd::OwnedFd;
use std::os::unix::net::UnixStream;
use std::time::Duration;

use anyhow::Context as _;
use anyhow::Result;
use reis::PendingRequestResult;
use reis::ei;
use reis::ei::button::ButtonState;
use reis::ei::handshake::ContextType;
use reis::ei::keyboard::KeyState;
use reis::enumflags2::BitFlags;
use reis::event::Device;
use reis::event::DeviceCapability;
use reis::event::EiEvent;
use reis::event::EiEventConverter;
use reis::event::Region;
use reis::handshake::EiHandshaker;
use tracing::debug;
use tracing::info;
use tracing::warn;

use crate::portal::PortalStream;
use crate::time::BootTime;

#[cfg(test)]
#[path = "input_tests.rs"]
mod tests;

/// Default Euclidean distance threshold (in stream buffer pixels) below which
/// the remote cursor is treated as matching the last injected local position.
pub const DEFAULT_DIVERGENCE_THRESHOLD_PX: f64 = 4.0;

/// Default pipeline RTT grace window during which a remote cursor position
/// matching any recently injected local position does not trigger divergence.
pub const DEFAULT_SETTLE_GRACE: Duration = Duration::from_millis(80);

const MAX_RECENT_INJECTIONS: usize = 16;

/// Pure-Rust mirror of an EIS device [`Region`] for coordinate mapping and tests.
#[derive(Clone, Debug, PartialEq)]
pub struct EiRegionInfo {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
    pub scale: f32,
    pub mapping_id: Option<String>,
}

impl From<&Region> for EiRegionInfo {
    fn from(region: &Region) -> Self {
        Self {
            x: region.x,
            y: region.y,
            width: region.width,
            height: region.height,
            scale: region.scale,
            mapping_id: region.mapping_id.clone(),
        }
    }
}

/// Portal stream layout metadata used to pair a monitor window with an EIS region.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StreamMapping {
    pub stream_id: u32,
    pub stream_index: usize,
    pub mapping_id: Option<String>,
    pub portal_position: Option<(i32, i32)>,
    pub portal_size: Option<(u32, u32)>,
}

impl StreamMapping {
    /// Builds a [`StreamMapping`] from a [`PortalStream`] and its index in `Start()`.
    pub fn from_portal_stream(stream_index: usize, stream: &PortalStream) -> Self {
        Self {
            stream_id: stream.node_id,
            stream_index,
            mapping_id: stream.mapping_id.clone(),
            portal_position: stream.position,
            portal_size: stream.size,
        }
    }
}

/// Resolves the best matching EIS [`EiRegionInfo`] for `stream`.
///
/// Matches in priority order:
/// 1. Exact non-empty `mapping_id` match (`PortalStream.mapping_id` == `Region.mapping_id`).
/// 2. Matching compositor logical `(position, size)`.
/// 3. Single-region fallback, or `stream_index` fallback when multiple regions exist.
pub fn resolve_stream_region<'a>(
    stream: &StreamMapping,
    regions: &'a [EiRegionInfo],
) -> Option<&'a EiRegionInfo> {
    if regions.is_empty() {
        return None;
    }

    if let Some(target_id) = stream.mapping_id.as_deref().filter(|s| !s.is_empty())
        && let Some(found) = regions
            .iter()
            .find(|r| r.mapping_id.as_deref() == Some(target_id))
    {
        return Some(found);
    }

    if let (Some((px, py)), Some((pw, ph))) = (stream.portal_position, stream.portal_size)
        && let (Ok(rx), Ok(ry)) = (u32::try_from(px), u32::try_from(py))
        && let Some(found) = regions
            .iter()
            .find(|r| r.x == rx && r.y == ry && r.width == pw && r.height == ph)
    {
        return Some(found);
    }

    if regions.len() == 1 {
        return regions.first();
    }

    regions.get(stream.stream_index)
}

/// Maps surface-local coordinates `(sx, sy)` within `surface_size` into absolute
/// EIS coordinates inside `region`.
pub fn map_surface_to_region(
    surface_pos: (f64, f64),
    surface_size: (u32, u32),
    region: &EiRegionInfo,
) -> Option<(f32, f32)> {
    let (sw, sh) = surface_size;
    if sw == 0 || sh == 0 || region.width == 0 || region.height == 0 {
        return None;
    }
    if !surface_pos.0.is_finite() || !surface_pos.1.is_finite() {
        return None;
    }
    let u = (surface_pos.0 / f64::from(sw)).clamp(0.0, 1.0);
    let v = (surface_pos.1 / f64::from(sh)).clamp(0.0, 1.0);
    let ex = f64::from(region.x) + u * f64::from(region.width);
    let ey = f64::from(region.y) + v * f64::from(region.height);
    Some((ex as f32, ey as f32))
}

/// Maps surface-local coordinates `(sx, sy)` within `surface_size` into stream
/// buffer pixel coordinates (matching `SPA_META_Cursor` `(x, y)`).
pub fn map_surface_to_stream_pixels(
    surface_pos: (f64, f64),
    surface_size: (u32, u32),
    buffer_size: (u32, u32),
) -> Option<(f64, f64)> {
    let (sw, sh) = surface_size;
    let (bw, bh) = buffer_size;
    if sw == 0 || sh == 0 || bw == 0 || bh == 0 {
        return None;
    }
    if !surface_pos.0.is_finite() || !surface_pos.1.is_finite() {
        return None;
    }
    let u = (surface_pos.0 / f64::from(sw)).clamp(0.0, 1.0);
    let v = (surface_pos.1 / f64::from(sh)).clamp(0.0, 1.0);
    Some((u * f64::from(bw), v * f64::from(bh)))
}

/// Maps a remote `SPA_META_Cursor` position and hotspot (in stream buffer
/// pixels) to parent-surface-local subsurface coordinates `(x, y)`.
pub fn map_cursor_to_surface(
    cursor_x: i32,
    cursor_y: i32,
    hotspot_x: i32,
    hotspot_y: i32,
    buffer_size: (u32, u32),
    surface_size: (u32, u32),
) -> (i32, i32) {
    let top_left_x = f64::from(cursor_x) - f64::from(hotspot_x);
    let top_left_y = f64::from(cursor_y) - f64::from(hotspot_y);
    let (bw, bh) = buffer_size;
    let (sw, sh) = surface_size;
    if bw == 0 || bh == 0 || sw == 0 || sh == 0 {
        return (
            cursor_x.saturating_sub(hotspot_x),
            cursor_y.saturating_sub(hotspot_y),
        );
    }
    let sx = (top_left_x * f64::from(sw) / f64::from(bw)).round();
    let sy = (top_left_y * f64::from(sh) / f64::from(bh)).round();
    (
        sx.clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32,
        sy.clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32,
    )
}

/// Protocol-compliant EI scroll requests planned for a single Wayland axis frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScrollFramePlan {
    /// Discrete scroll in 120-unit wheel ticks (`ei_scroll.scroll_discrete`),
    /// mutually exclusive with `continuous`.
    pub discrete: Option<(i32, i32)>,
    /// Continuous scroll delta (`ei_scroll.scroll`), mutually exclusive with `discrete`.
    pub continuous: Option<(f32, f32)>,
    /// Scroll stop flags `(stop_x, stop_y)` masked so no axis that moved in this
    /// frame also emits `ei_scroll.scroll_stop`.
    pub stop: Option<(bool, bool)>,
}

/// Plans EI scroll requests from a Wayland pointer axis event without violating
/// `ei_scroll` mutual-exclusion rules (`scroll` vs `scroll_discrete`, and
/// `scroll_stop` only on axes with zero motion in the same frame).
pub fn plan_scroll_frame(
    dx: f64,
    dy: f64,
    value120_x: i32,
    value120_y: i32,
    discrete_x: i32,
    discrete_y: i32,
    stop_x: bool,
    stop_y: bool,
) -> ScrollFramePlan {
    let disc_x = if value120_x != 0 {
        value120_x
    } else {
        discrete_x.saturating_mul(120)
    };
    let disc_y = if value120_y != 0 {
        value120_y
    } else {
        discrete_y.saturating_mul(120)
    };

    let (discrete, continuous, moved_x, moved_y) = if disc_x != 0 || disc_y != 0 {
        (Some((disc_x, disc_y)), None, disc_x != 0, disc_y != 0)
    } else {
        let fx = if dx.is_finite() { dx as f32 } else { 0.0 };
        let fy = if dy.is_finite() { dy as f32 } else { 0.0 };
        let has_x = fx != 0.0;
        let has_y = fy != 0.0;
        if has_x || has_y {
            (None, Some((fx, fy)), has_x, has_y)
        } else {
            (None, None, false, false)
        }
    };

    let emit_stop_x = stop_x && !moved_x;
    let emit_stop_y = stop_y && !moved_y;
    let stop = if emit_stop_x || emit_stop_y {
        Some((emit_stop_x, emit_stop_y))
    } else {
        None
    };

    ScrollFramePlan {
        discrete,
        continuous,
        stop,
    }
}

#[derive(Clone, Copy, Debug)]
struct InjectedPoint {
    x: f64,
    y: f64,
    at: BootTime,
}

#[derive(Clone, Debug, Default)]
struct StreamCursorState {
    pointer_inside: bool,
    recent_injections: VecDeque<InjectedPoint>,
    last_remote_pos: Option<(i32, i32)>,
    remote_visible: bool,
    diverged: bool,
}

/// Tracks whether the remote cursor (`SPA_META_Cursor`) has diverged from the
/// last locally injected pointer position on each monitor stream.
///
/// When the local pointer is inside a shadowed monitor window and the remote
/// cursor agrees with a recent locally injected position (within the configured
/// threshold and RTT settle grace window), the remote-cursor `wl_subsurface` is
/// kept hidden so the user sees zero RTT lag and zero double cursor. Whenever
/// the remote cursor moves independently (for example an application warp,
/// clamped grab, physical mouse input on the remote host, `--no-input` mode, or
/// when the local pointer leaves the window), the subsurface is shown.
#[derive(Clone, Debug)]
pub struct CursorDivergenceTracker {
    threshold_sq: f64,
    settle_grace: Duration,
    streams: HashMap<u32, StreamCursorState>,
}

impl Default for CursorDivergenceTracker {
    fn default() -> Self {
        Self::new(DEFAULT_DIVERGENCE_THRESHOLD_PX, DEFAULT_SETTLE_GRACE)
    }
}

impl CursorDivergenceTracker {
    /// Creates a tracker with Euclidean `threshold_px` tolerance and
    /// `settle_grace` RTT trail window.
    pub fn new(threshold_px: f64, settle_grace: Duration) -> Self {
        let clamped = if threshold_px.is_finite() && threshold_px >= 0.0 {
            threshold_px
        } else {
            DEFAULT_DIVERGENCE_THRESHOLD_PX
        };
        Self {
            threshold_sq: clamped * clamped,
            settle_grace,
            streams: HashMap::new(),
        }
    }

    fn within_threshold(&self, a: (f64, f64), b: (f64, f64)) -> bool {
        let dx = a.0 - b.0;
        let dy = a.1 - b.1;
        dx * dx + dy * dy <= self.threshold_sq
    }

    fn prune_old_injections(&self, state: &mut StreamCursorState, now: BootTime) {
        // Always retain the most recent injection even after `settle_grace`
        // elapses so static remote cursor checks compare against it.
        while state.recent_injections.len() > 1 {
            let Some(front) = state.recent_injections.front() else {
                break;
            };
            if now.saturating_duration_since(front.at) > self.settle_grace {
                state.recent_injections.pop_front();
            } else {
                break;
            }
        }
    }

    fn evaluate_divergence(&self, state: &mut StreamCursorState, now: BootTime) -> bool {
        if !state.remote_visible {
            state.diverged = false;
            return false;
        }
        if !state.pointer_inside {
            state.diverged = true;
            return true;
        }
        let Some((rx, ry)) = state.last_remote_pos else {
            state.diverged = false;
            return false;
        };
        self.prune_old_injections(state, now);
        let Some(&latest) = state.recent_injections.back() else {
            // Pointer is inside the window, but no absolute position has been
            // injected (for example `--no-input` mode or relative-only lock).
            state.diverged = true;
            return true;
        };

        let remote = (f64::from(rx), f64::from(ry));
        if self.within_threshold(remote, (latest.x, latest.y)) {
            state.diverged = false;
            return false;
        }

        // During the RTT settle grace window after recent local motion, check
        // whether the remote cursor matches any in-flight earlier injection.
        let in_grace = now.saturating_duration_since(latest.at) <= self.settle_grace;
        if in_grace
            && state
                .recent_injections
                .iter()
                .any(|pt| self.within_threshold(remote, (pt.x, pt.y)))
        {
            state.diverged = false;
            return false;
        }

        state.diverged = true;
        true
    }

    /// Records that the local pointer entered `stream_id`'s window.
    ///
    /// Returns whether the remote-cursor `wl_subsurface` should be shown.
    pub fn on_pointer_enter(&mut self, stream_id: u32, now: BootTime) -> bool {
        let mut state = self.streams.remove(&stream_id).unwrap_or_default();
        state.pointer_inside = true;
        let show = self.evaluate_divergence(&mut state, now);
        self.streams.insert(stream_id, state);
        show
    }

    /// Records that the local pointer left `stream_id`'s window.
    ///
    /// Returns whether the remote-cursor `wl_subsurface` should be shown.
    pub fn on_pointer_leave(&mut self, stream_id: u32, now: BootTime) -> bool {
        let mut state = self.streams.remove(&stream_id).unwrap_or_default();
        state.pointer_inside = false;
        let show = self.evaluate_divergence(&mut state, now);
        self.streams.insert(stream_id, state);
        show
    }

    /// Records an absolute pointer position injected into `stream_id` (in
    /// stream buffer pixels).
    ///
    /// Returns whether the remote-cursor `wl_subsurface` should be shown.
    pub fn record_injected_position(
        &mut self,
        stream_id: u32,
        x: f64,
        y: f64,
        now: BootTime,
    ) -> bool {
        let mut state = self.streams.remove(&stream_id).unwrap_or_default();
        state.pointer_inside = true;
        if state.recent_injections.len() == MAX_RECENT_INJECTIONS {
            state.recent_injections.pop_front();
        }
        state
            .recent_injections
            .push_back(InjectedPoint { x, y, at: now });
        let show = self.evaluate_divergence(&mut state, now);
        self.streams.insert(stream_id, state);
        show
    }

    /// Records that relative pointer motion was injected into `stream_id`,
    /// clearing absolute position predictions because pointer lock/relative
    /// deltas can move the remote cursor independently of local coordinates.
    pub fn record_relative_motion(&mut self, stream_id: u32, now: BootTime) -> bool {
        let mut state = self.streams.remove(&stream_id).unwrap_or_default();
        state.recent_injections.clear();
        let show = self.evaluate_divergence(&mut state, now);
        self.streams.insert(stream_id, state);
        show
    }

    /// Records a `SPA_META_Cursor` update for `stream_id`.
    ///
    /// `remote_visible` is `false` when the remote compositor explicitly hid
    /// the cursor bitmap (`CursorBitmap::Hidden`) or no bitmap has been sent.
    /// Returns whether the remote-cursor `wl_subsurface` should be shown.
    pub fn on_remote_cursor(
        &mut self,
        stream_id: u32,
        remote_x: i32,
        remote_y: i32,
        remote_visible: bool,
        now: BootTime,
    ) -> bool {
        let mut state = self.streams.remove(&stream_id).unwrap_or_default();
        state.last_remote_pos = Some((remote_x, remote_y));
        state.remote_visible = remote_visible;
        let show = self.evaluate_divergence(&mut state, now);
        self.streams.insert(stream_id, state);
        show
    }

    /// Re-evaluates whether `stream_id`'s cursor subsurface should be shown at `now`.
    pub fn should_show_subsurface(&mut self, stream_id: u32, now: BootTime) -> bool {
        let Some(mut state) = self.streams.remove(&stream_id) else {
            return false;
        };
        let show = self.evaluate_divergence(&mut state, now);
        self.streams.insert(stream_id, state);
        show
    }

    /// Removes tracking state for a closed stream.
    pub fn remove_stream(&mut self, stream_id: u32) {
        self.streams.remove(&stream_id);
    }
}

/// High-level connection status emitted by [`EisClient::poll_readable`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum EisPollStatus {
    /// Connection remains active.
    Active,
    /// Server disconnected or closed the EIS socket.
    Disconnected(String),
}

struct ManagedEiDevice {
    device: Device,
    regions: Vec<EiRegionInfo>,
    resumed: bool,
    emulating: bool,
}

enum EisPhase {
    Handshake(EiHandshaker<'static>),
    Connected(Box<EiEventConverter>),
    Disconnected,
}

/// Non-blocking libei sender client built on `reis` 0.7.
pub struct EisClient {
    context: ei::Context,
    phase: EisPhase,
    devices: Vec<ManagedEiDevice>,
    streams: HashMap<u32, StreamMapping>,
    sequence: u32,
    pressed_keys: HashSet<u32>,
    pressed_buttons: HashSet<u32>,
    active_touches: HashMap<i32, u32>,
    next_touch_id: u32,
}

impl EisClient {
    /// Wraps the EIS socket descriptor returned by `RemoteDesktop.ConnectToEIS`.
    pub fn new(eis_fd: OwnedFd, streams: Vec<StreamMapping>) -> Result<Self> {
        let socket = UnixStream::from(eis_fd);
        let context = ei::Context::new(socket)
            .context("Failed to initialize non-blocking reis EI context.")?;
        let stream_map = streams.into_iter().map(|s| (s.stream_id, s)).collect();
        Ok(Self {
            context,
            phase: EisPhase::Handshake(EiHandshaker::new("wprs-shadow", ContextType::Sender)),
            devices: Vec::new(),
            streams: stream_map,
            sequence: 1,
            pressed_keys: HashSet::new(),
            pressed_buttons: HashSet::new(),
            active_touches: HashMap::new(),
            next_touch_id: 1,
        })
    }

    /// Returns a cloneable handle to the underlying `ei::Context` (implementing
    /// `AsFd`) suitable for inserting into a `calloop::generic::Generic` source.
    pub fn context(&self) -> &ei::Context {
        &self.context
    }

    /// Returns whether the EI handshake completed and at least one resumed
    /// input device is available.
    pub fn has_resumed_devices(&self) -> bool {
        self.devices.iter().any(|d| d.resumed)
    }

    /// Reads and dispatches all pending events from the EIS socket.
    pub fn poll_readable(&mut self) -> EisPollStatus {
        match self.context.read() {
            Ok(_) => {},
            Err(err) if err.kind() == io::ErrorKind::WouldBlock => return EisPollStatus::Active,
            Err(err) if err.kind() == io::ErrorKind::UnexpectedEof => {
                self.phase = EisPhase::Disconnected;
                return EisPollStatus::Disconnected(
                    "EIS server closed the connection.".to_string(),
                );
            },
            Err(err) => {
                self.phase = EisPhase::Disconnected;
                return EisPollStatus::Disconnected(format!("EIS socket read error: {err}."));
            },
        }

        let mut disconnected_msg = None;
        while let Some(result) = self.context.pending_event() {
            let event = match result {
                PendingRequestResult::Request(ev) => ev,
                PendingRequestResult::ParseError(err) => {
                    warn!("EIS protocol parse error: {err}.");
                    disconnected_msg = Some(format!("EIS protocol parse error: {err}."));
                    break;
                },
                PendingRequestResult::InvalidObject(id) => {
                    debug!(object_id = id, "Ignoring EIS event for unknown object.");
                    continue;
                },
            };

            match &mut self.phase {
                EisPhase::Handshake(handshaker) => match handshaker.handle_event(event) {
                    Ok(Some(resp)) => {
                        info!("EIS sender handshake completed.");
                        let converter = EiEventConverter::new(&self.context, resp);
                        self.phase = EisPhase::Connected(Box::new(converter));
                    },
                    Ok(None) => {},
                    Err(err) => {
                        warn!("EIS handshake error: {err}.");
                        disconnected_msg = Some(format!("EIS handshake error: {err}."));
                        break;
                    },
                },
                EisPhase::Connected(converter) => {
                    if let Err(err) = converter.handle_event(event) {
                        warn!("EIS event conversion error: {err}.");
                        disconnected_msg = Some(format!("EIS protocol error: {err}."));
                        break;
                    }
                    let mut queued = Vec::new();
                    while let Some(ev) = converter.next_event() {
                        queued.push(ev);
                    }
                    for ev in queued {
                        if let Some(msg) = self.handle_ei_event(ev) {
                            disconnected_msg = Some(msg);
                            break;
                        }
                    }
                    if disconnected_msg.is_some() {
                        break;
                    }
                },
                EisPhase::Disconnected => break,
            }
        }

        if let Some(msg) = disconnected_msg {
            self.phase = EisPhase::Disconnected;
            return EisPollStatus::Disconnected(msg);
        }

        self.flush_best_effort();
        EisPollStatus::Active
    }

    fn current_serial(&self) -> u32 {
        match &self.phase {
            EisPhase::Connected(converter) => converter.connection().serial(),
            EisPhase::Handshake(_) | EisPhase::Disconnected => 0,
        }
    }

    fn next_sequence(&mut self) -> u32 {
        let seq = self.sequence;
        self.sequence = self.sequence.wrapping_add(1);
        seq
    }

    fn flush_best_effort(&self) {
        if let Err(err) = self.context.flush() {
            debug!("Non-fatal EIS flush error: {err}.");
        }
    }

    fn handle_ei_event(&mut self, event: EiEvent) -> Option<String> {
        match event {
            EiEvent::SeatAdded(added) => {
                let caps = BitFlags::from(DeviceCapability::Pointer)
                    | DeviceCapability::PointerAbsolute
                    | DeviceCapability::Keyboard
                    | DeviceCapability::Button
                    | DeviceCapability::Scroll
                    | DeviceCapability::Touch;
                debug!(seat = ?added.seat.name(), "Binding EIS seat input capabilities.");
                added.seat.bind_capabilities(caps);
                None
            },
            EiEvent::SeatRemoved(removed) => {
                debug!(seat = ?removed.seat.name(), "EIS seat removed.");
                None
            },
            EiEvent::DeviceAdded(added) => {
                let regions: Vec<EiRegionInfo> = added
                    .device
                    .regions()
                    .iter()
                    .map(EiRegionInfo::from)
                    .collect();
                debug!(
                    device = ?added.device.name(),
                    regions = regions.len(),
                    "EIS input device added.",
                );
                self.devices.push(ManagedEiDevice {
                    device: added.device,
                    regions,
                    resumed: false,
                    emulating: false,
                });
                None
            },
            EiEvent::DeviceRemoved(removed) => {
                self.devices.retain(|d| d.device != removed.device);
                debug!(device = ?removed.device.name(), "EIS input device removed.");
                None
            },
            EiEvent::DeviceResumed(resumed) => {
                let serial = resumed.serial;
                let seq = self.next_sequence();
                if let Some(entry) = self.devices.iter_mut().find(|d| d.device == resumed.device) {
                    entry.resumed = true;
                    if !entry.emulating {
                        entry.device.device().start_emulating(serial, seq);
                        entry.emulating = true;
                    }
                    debug!(device = ?entry.device.name(), serial, "EIS input device resumed.");
                }
                None
            },
            EiEvent::DevicePaused(paused) => {
                if let Some(entry) = self.devices.iter_mut().find(|d| d.device == paused.device) {
                    if entry.emulating {
                        entry.device.device().stop_emulating(paused.serial);
                        entry.emulating = false;
                    }
                    entry.resumed = false;
                    debug!(device = ?entry.device.name(), "EIS input device paused.");
                }
                None
            },
            EiEvent::Disconnected(disc) => Some(format!(
                "EIS server disconnected ({:?}: {}).",
                disc.reason,
                disc.explanation.as_deref().unwrap_or("no explanation"),
            )),
            _ => None,
        }
    }

    fn find_absolute_device(
        &self,
        stream_id: u32,
        capability: DeviceCapability,
    ) -> Option<(&ManagedEiDevice, &EiRegionInfo)> {
        let mapping = self.streams.get(&stream_id)?;
        // First pass: prefer a device with an exact `mapping_id` region match.
        if let Some(target_id) = mapping.mapping_id.as_deref().filter(|s| !s.is_empty()) {
            for dev in &self.devices {
                if !dev.resumed || !dev.device.has_capability(capability) {
                    continue;
                }
                if let Some(region) = dev
                    .regions
                    .iter()
                    .find(|r| r.mapping_id.as_deref() == Some(target_id))
                {
                    return Some((dev, region));
                }
            }
        }
        // Second pass: fall back to geometry/index matching.
        for dev in &self.devices {
            if !dev.resumed || !dev.device.has_capability(capability) {
                continue;
            }
            if let Some(region) = resolve_stream_region(mapping, &dev.regions) {
                return Some((dev, region));
            }
        }
        None
    }

    fn find_device(&self, capability: DeviceCapability) -> Option<&ManagedEiDevice> {
        self.devices
            .iter()
            .find(|d| d.resumed && d.device.has_capability(capability))
    }

    /// Injects absolute pointer motion on the EIS region corresponding to `stream_id`.
    ///
    /// Returns `true` if the motion was sent to a resumed EIS absolute pointer device.
    pub fn inject_pointer_motion_absolute(
        &mut self,
        stream_id: u32,
        surface_pos: (f64, f64),
        surface_size: (u32, u32),
        timestamp_us: u64,
    ) -> bool {
        let Some((dev, region)) =
            self.find_absolute_device(stream_id, DeviceCapability::PointerAbsolute)
        else {
            return false;
        };
        let Some((ex, ey)) = map_surface_to_region(surface_pos, surface_size, region) else {
            return false;
        };
        let Some(ptr_abs) = dev.device.interface::<ei::PointerAbsolute>() else {
            return false;
        };
        let serial = self.current_serial();
        ptr_abs.motion_absolute(ex, ey);
        dev.device.device().frame(serial, timestamp_us);
        self.flush_best_effort();
        true
    }

    /// Injects relative pointer motion deltas `(dx, dy)`.
    pub fn inject_pointer_motion_relative(&mut self, dx: f64, dy: f64, timestamp_us: u64) -> bool {
        if !dx.is_finite() || !dy.is_finite() {
            return false;
        }
        let Some(dev) = self.find_device(DeviceCapability::Pointer) else {
            return false;
        };
        let Some(ptr) = dev.device.interface::<ei::Pointer>() else {
            return false;
        };
        let serial = self.current_serial();
        ptr.motion_relative(dx as f32, dy as f32);
        dev.device.device().frame(serial, timestamp_us);
        self.flush_best_effort();
        true
    }

    /// Injects a Linux evdev mouse button press or release.
    pub fn inject_pointer_button(&mut self, button: u32, pressed: bool, timestamp_us: u64) -> bool {
        let Some(device) = self
            .find_device(DeviceCapability::Button)
            .map(|dev| dev.device.clone())
        else {
            return false;
        };
        let Some(btn) = device.interface::<ei::Button>() else {
            return false;
        };
        if pressed {
            self.pressed_buttons.insert(button);
        } else {
            self.pressed_buttons.remove(&button);
        }
        let serial = self.current_serial();
        let state = if pressed {
            ButtonState::Press
        } else {
            ButtonState::Released
        };
        btn.button(button, state);
        device.device().frame(serial, timestamp_us);
        self.flush_best_effort();
        true
    }

    /// Injects a planned scroll event frame via `ei_scroll`.
    pub fn inject_pointer_scroll(&mut self, plan: ScrollFramePlan, timestamp_us: u64) -> bool {
        if plan.discrete.is_none() && plan.continuous.is_none() && plan.stop.is_none() {
            return false;
        }
        let Some(dev) = self.find_device(DeviceCapability::Scroll) else {
            return false;
        };
        let Some(scroll) = dev.device.interface::<ei::Scroll>() else {
            return false;
        };
        if let Some((dx, dy)) = plan.discrete {
            scroll.scroll_discrete(dx, dy);
        } else if let Some((dx, dy)) = plan.continuous {
            scroll.scroll(dx, dy);
        }
        if let Some((stop_x, stop_y)) = plan.stop {
            scroll.scroll_stop(u32::from(stop_x), u32::from(stop_y), 0);
        }
        let serial = self.current_serial();
        dev.device.device().frame(serial, timestamp_us);
        self.flush_best_effort();
        true
    }

    /// Injects a Linux evdev keyboard key press or release.
    pub fn inject_keyboard_key(
        &mut self,
        evdev_key: u32,
        pressed: bool,
        timestamp_us: u64,
    ) -> bool {
        let Some(device) = self
            .find_device(DeviceCapability::Keyboard)
            .map(|dev| dev.device.clone())
        else {
            return false;
        };
        let Some(kbd) = device.interface::<ei::Keyboard>() else {
            return false;
        };
        if pressed {
            self.pressed_keys.insert(evdev_key);
        } else {
            self.pressed_keys.remove(&evdev_key);
        }
        let serial = self.current_serial();
        let state = if pressed {
            KeyState::Press
        } else {
            KeyState::Released
        };
        kbd.key(evdev_key, state);
        device.device().frame(serial, timestamp_us);
        self.flush_best_effort();
        true
    }

    /// Releases all currently held keyboard keys (called on Wayland keyboard
    /// leave or shutdown so modifiers and keys never stick on the remote host).
    pub fn release_all_keys(&mut self, timestamp_us: u64) {
        if self.pressed_keys.is_empty() {
            return;
        }
        let keys: Vec<u32> = self.pressed_keys.drain().collect();
        let Some(dev) = self.find_device(DeviceCapability::Keyboard) else {
            return;
        };
        let Some(kbd) = dev.device.interface::<ei::Keyboard>() else {
            return;
        };
        let serial = self.current_serial();
        for key in keys {
            kbd.key(key, KeyState::Released);
        }
        dev.device.device().frame(serial, timestamp_us);
        self.flush_best_effort();
    }

    /// Injects a touch down event mapped to `stream_id`'s EIS region.
    pub fn inject_touch_down(
        &mut self,
        stream_id: u32,
        wl_touch_id: i32,
        surface_pos: (f64, f64),
        surface_size: (u32, u32),
        timestamp_us: u64,
    ) -> bool {
        let Some((device, coords)) = self
            .find_absolute_device(stream_id, DeviceCapability::Touch)
            .and_then(|(dev, region)| {
                map_surface_to_region(surface_pos, surface_size, region)
                    .map(|c| (dev.device.clone(), c))
            })
        else {
            return false;
        };
        let Some(touch) = device.interface::<ei::Touchscreen>() else {
            return false;
        };
        let ei_id = self.next_touch_id;
        self.next_touch_id = self.next_touch_id.wrapping_add(1).max(1);
        let serial = self.current_serial();
        touch.down(ei_id, coords.0, coords.1);
        device.device().frame(serial, timestamp_us);
        self.active_touches.insert(wl_touch_id, ei_id);
        self.flush_best_effort();
        true
    }

    /// Injects a touch motion event mapped to `stream_id`'s EIS region.
    pub fn inject_touch_motion(
        &mut self,
        stream_id: u32,
        wl_touch_id: i32,
        surface_pos: (f64, f64),
        surface_size: (u32, u32),
        timestamp_us: u64,
    ) -> bool {
        let Some(&ei_id) = self.active_touches.get(&wl_touch_id) else {
            return false;
        };
        let Some((dev, region)) = self.find_absolute_device(stream_id, DeviceCapability::Touch)
        else {
            return false;
        };
        let Some((ex, ey)) = map_surface_to_region(surface_pos, surface_size, region) else {
            return false;
        };
        let Some(touch) = dev.device.interface::<ei::Touchscreen>() else {
            return false;
        };
        let serial = self.current_serial();
        touch.motion(ei_id, ex, ey);
        dev.device.device().frame(serial, timestamp_us);
        self.flush_best_effort();
        true
    }

    /// Injects a touch up event for `wl_touch_id`.
    pub fn inject_touch_up(&mut self, wl_touch_id: i32, timestamp_us: u64) -> bool {
        let Some(ei_id) = self.active_touches.remove(&wl_touch_id) else {
            return false;
        };
        let Some(dev) = self.find_device(DeviceCapability::Touch) else {
            return false;
        };
        let Some(touch) = dev.device.interface::<ei::Touchscreen>() else {
            return false;
        };
        let serial = self.current_serial();
        touch.up(ei_id);
        dev.device.device().frame(serial, timestamp_us);
        self.flush_best_effort();
        true
    }

    /// Cancels all active touch points.
    pub fn inject_touch_cancel_all(&mut self, timestamp_us: u64) {
        if self.active_touches.is_empty() {
            return;
        }
        let ids: Vec<u32> = self.active_touches.drain().map(|(_, id)| id).collect();
        let Some(dev) = self.find_device(DeviceCapability::Touch) else {
            return;
        };
        let Some(touch) = dev.device.interface::<ei::Touchscreen>() else {
            return;
        };
        let serial = self.current_serial();
        for ei_id in ids {
            touch.cancel(ei_id);
        }
        dev.device.device().frame(serial, timestamp_us);
        self.flush_best_effort();
    }

    /// Releases all held keys, buttons, and touches, stops emulating, and
    /// disconnects cleanly from EIS (idempotent).
    pub fn shutdown(&mut self, timestamp_us: u64) {
        self.release_all_keys(timestamp_us);
        if !self.pressed_buttons.is_empty() {
            let buttons: Vec<u32> = self.pressed_buttons.drain().collect();
            if let Some(dev) = self.find_device(DeviceCapability::Button)
                && let Some(btn) = dev.device.interface::<ei::Button>()
            {
                let serial = self.current_serial();
                for button in buttons {
                    btn.button(button, ButtonState::Released);
                }
                dev.device.device().frame(serial, timestamp_us);
            }
        }
        self.inject_touch_cancel_all(timestamp_us);

        let serial = self.current_serial();
        for entry in &mut self.devices {
            if entry.emulating {
                entry.device.device().stop_emulating(serial);
                entry.emulating = false;
            }
        }
        if let EisPhase::Connected(converter) = &self.phase {
            converter.connection().connection().disconnect();
        }
        self.phase = EisPhase::Disconnected;
        self.flush_best_effort();
    }
}

impl Drop for EisClient {
    fn drop(&mut self) {
        self.shutdown(BootTime::now().as_micros_saturating());
    }
}

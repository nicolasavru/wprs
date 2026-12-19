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

//! Outer `wp_viewporter` and `wp_fractional_scale_manager_v1` bindings,
//! spec-validated inner `wp_viewporter` proxying, and HiDPI `client_scale`
//! coordination for `Xwayland`.

#![forbid(unsafe_code)]

use std::collections::HashMap;

use smithay::reexports::wayland_protocols::wp::viewporter::server::wp_viewport as srv_viewport;
use smithay::reexports::wayland_protocols::wp::viewporter::server::wp_viewport::WpViewport as SrvWpViewport;
use smithay::reexports::wayland_protocols::wp::viewporter::server::wp_viewporter as srv_viewporter;
use smithay::reexports::wayland_protocols::wp::viewporter::server::wp_viewporter::WpViewporter as SrvWpViewporter;
use smithay::reexports::wayland_server::Client;
use smithay::reexports::wayland_server::DataInit;
use smithay::reexports::wayland_server::Dispatch;
use smithay::reexports::wayland_server::DisplayHandle;
use smithay::reexports::wayland_server::GlobalDispatch;
use smithay::reexports::wayland_server::New;
use smithay::reexports::wayland_server::Resource;
use smithay::reexports::wayland_server::backend::ClientId as BackendClientId;
use smithay::reexports::wayland_server::backend::ObjectId as CompositorObjectId;
use smithay::wayland::compositor::CompositorHandler as _;
use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::Dispatch as ClientDispatch;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::QueueHandle;
use smithay_client_toolkit::reexports::client::globals::GlobalList;
use smithay_client_toolkit::reexports::client::protocol::wl_output::Transform as SctkTransform;
use smithay_client_toolkit::reexports::client::protocol::wl_surface::WlSurface as ClientWlSurface;
use smithay_client_toolkit::reexports::csd_frame::DecorationsFrame;
use smithay_client_toolkit::reexports::protocols::wp::fractional_scale::v1::client::wp_fractional_scale_manager_v1::WpFractionalScaleManagerV1 as CliFractionalScaleManager;
use smithay_client_toolkit::reexports::protocols::wp::fractional_scale::v1::client::wp_fractional_scale_v1 as cli_frac;
use smithay_client_toolkit::reexports::protocols::wp::fractional_scale::v1::client::wp_fractional_scale_v1::WpFractionalScaleV1 as CliFractionalScale;
use smithay_client_toolkit::reexports::protocols::wp::viewporter::client::wp_viewport::WpViewport as CliWpViewport;
use smithay_client_toolkit::reexports::protocols::wp::viewporter::client::wp_viewporter::WpViewporter as CliWpViewporter;
use smithay_client_toolkit::registry::RegistryHandler;
use smithay_client_toolkit::registry::RegistryState;
use smithay_client_toolkit::shell::WaylandSurface;

use crate::prelude::*;
use crate::types::Rectangle as SerRectangle;
use crate::types::Size as SerSize;
use crate::types::ViewportState;
use crate::types::fractional_scale_to_f64;
use crate::xwayland_xdg_shell::WprsState;
use crate::xwayland_xdg_shell::client::Role;
use crate::xwayland_xdg_shell::global_output_scale;
use crate::xwayland_xdg_shell::input_proxies::can_view_xwayland_client;
use crate::xwayland_xdg_shell::input_proxies::find_global_name;
use crate::xwayland_xdg_shell::logical_buffer_size;
use crate::xwayland_xdg_shell::round_to_i32_half_up;

const SCALE_EPSILON: f64 = 1e-6;

/// Clamps an `Xwayland` `client_scale` factor to `[1.0, 8.0]` (defaulting to
/// `1.0` for non-finite values).
pub(crate) fn normalize_client_scale(scale: f64) -> f64 {
    if scale.is_finite() {
        scale.clamp(1.0, 8.0)
    } else {
        1.0
    }
}

/// Returns `true` when `scale` is effectively `1.0`.
pub(crate) fn is_identity_scale(scale: f64) -> bool {
    (normalize_client_scale(scale) - 1.0).abs() < SCALE_EPSILON
}

/// Returns the post-transform pixel dimensions of `(width, height)`.
pub(crate) const fn oriented_buffer_size(
    width: i32,
    height: i32,
    transform: SctkTransform,
) -> (i32, i32) {
    match transform {
        SctkTransform::_90
        | SctkTransform::_270
        | SctkTransform::Flipped90
        | SctkTransform::Flipped270 => (height, width),
        _ => (width, height),
    }
}

/// Double-buffered `wp_viewport` state received from an inner `Xwayland`
/// client.
#[derive(Debug, Default, Copy, Clone, PartialEq)]
pub struct InnerViewportState {
    pub src: Option<(f64, f64, f64, f64)>,
    pub dst: Option<(i32, i32)>,
}

impl InnerViewportState {
    pub(crate) const fn is_empty(&self) -> bool {
        self.src.is_none() && self.dst.is_none()
    }
}

/// Protocol `bad_value` error returned by [`validate_set_source`] and
/// [`validate_set_destination`].
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct ViewportBadValue;

/// Validates `wp_viewport.set_source` arguments per `viewporter.xml`.
///
/// All `-1.0` clears the source rectangle; otherwise all values must be finite
/// with `x >= 0`, `y >= 0`, `width > 0`, and `height > 0`.
pub fn validate_set_source(
    x: f64,
    y: f64,
    width: f64,
    height: f64,
) -> std::result::Result<Option<(f64, f64, f64, f64)>, ViewportBadValue> {
    if x == -1.0 && y == -1.0 && width == -1.0 && height == -1.0 {
        return Ok(None);
    }
    if !x.is_finite()
        || !y.is_finite()
        || !width.is_finite()
        || !height.is_finite()
        || x < 0.0
        || y < 0.0
        || width <= 0.0
        || height <= 0.0
    {
        return Err(ViewportBadValue);
    }
    Ok(Some((x, y, width, height)))
}

/// Validates `wp_viewport.set_destination` arguments per `viewporter.xml`.
///
/// `(-1, -1)` clears the destination size; otherwise both dimensions must be
/// strictly positive.
pub const fn validate_set_destination(
    width: i32,
    height: i32,
) -> std::result::Result<Option<(i32, i32)>, ViewportBadValue> {
    if width == -1 && height == -1 {
        return Ok(None);
    }
    if width <= 0 || height <= 0 {
        return Err(ViewportBadValue);
    }
    Ok(Some((width, height)))
}

/// Protocol error detected when latching a committed `wp_viewport` against a
/// surface's attached buffer.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum ViewportCommitError {
    BadSize,
    OutOfBuffer,
}

/// Validates a committed inner `wp_viewport` against an attached buffer of
/// `(buf_w, buf_h)` pixels, `buffer_scale`, and `transform` per
/// `viewporter.xml`.
pub fn validate_committed_viewport(
    vp: &InnerViewportState,
    buf_w: i32,
    buf_h: i32,
    buffer_scale: i32,
    transform: SctkTransform,
) -> std::result::Result<(), ViewportCommitError> {
    let Some((x, y, w, h)) = vp.src else {
        return Ok(());
    };
    let (ow, oh) = oriented_buffer_size(buf_w, buf_h, transform);
    if ow <= 0 || oh <= 0 {
        return Err(ViewportCommitError::OutOfBuffer);
    }
    let bs = f64::from(buffer_scale.max(1));
    let max_w = f64::from(ow) / bs;
    let max_h = f64::from(oh) / bs;
    if x < 0.0 || y < 0.0 || x + w > max_w + 1e-6 || y + h > max_h + 1e-6 {
        return Err(ViewportCommitError::OutOfBuffer);
    }
    if vp.dst.is_none() && (w.fract().abs() > 1e-9 || h.fract().abs() > 1e-9) {
        return Err(ViewportCommitError::BadSize);
    }
    Ok(())
}

/// Composed outer `wp_viewport` state applied on the outer `wl_surface` (always
/// paired with outer `wl_surface.set_buffer_scale(1)` so `src` is in oriented
/// buffer pixels and `dst` is in outer Wayland logical coordinates).
#[derive(Debug, Copy, Clone, PartialEq)]
pub(crate) struct EffectiveOuterViewport {
    pub(crate) src: Option<(f64, f64, f64, f64)>,
    pub(crate) dst: Option<(i32, i32)>,
}

/// Composes `inner_vp`, `buffer_scale`, `transform`, and `client_scale` into
/// `(outer_viewport, logical_surface_size)`.
///
/// Returns `(None, ...)` when `inner_vp` is empty and `client_scale == 1.0`
/// (preserving zero extra `wp_viewport` traffic at `1.0x`), or when the outer
/// compositor does not advertise `wp_viewporter`.
pub(crate) fn compute_effective_outer_viewport(
    inner_vp: &InnerViewportState,
    buf_dims: Option<(i32, i32)>,
    buffer_scale: i32,
    transform: SctkTransform,
    client_scale: f64,
    has_outer_viewporter: bool,
) -> (Option<EffectiveOuterViewport>, Option<(i32, i32)>) {
    let cs = normalize_client_scale(client_scale);
    if !has_outer_viewporter || (inner_vp.is_empty() && is_identity_scale(cs)) {
        let logical = buf_dims.map(|(w, h)| logical_buffer_size(w, h, buffer_scale, transform));
        return (None, logical);
    }
    let bs = f64::from(buffer_scale.max(1));
    let outer_src = inner_vp
        .src
        .map(|(x, y, w, h)| (x * bs, y * bs, w * bs, h * bs));
    let inner_size = match (inner_vp.dst, inner_vp.src, buf_dims) {
        (Some((dw, dh)), _, _) => Some((f64::from(dw.max(1)), f64::from(dh.max(1)))),
        (None, Some((_, _, sw, sh)), _) => Some((sw, sh)),
        (None, None, Some((w, h))) => {
            let (ow, oh) = oriented_buffer_size(w, h, transform);
            Some((f64::from(ow) / bs, f64::from(oh) / bs))
        },
        (None, None, None) => None,
    };
    let logical = inner_size.map(|(iw, ih)| {
        (
            round_to_i32_half_up(iw / cs).max(1),
            round_to_i32_half_up(ih / cs).max(1),
        )
    });
    if outer_src.is_none() && logical.is_none() {
        return (None, None);
    }
    (
        Some(EffectiveOuterViewport {
            src: outer_src,
            dst: logical,
        }),
        logical,
    )
}

/// Converts an [`EffectiveOuterViewport`] into a [`ViewportState`] suitable for
/// `compositor_utils::damage_to_buffer_rects` (called with `buffer_scale = 1`).
pub(crate) fn effective_viewport_for_damage(
    effective: Option<&EffectiveOuterViewport>,
) -> Option<ViewportState> {
    let vp = effective?;
    Some(ViewportState {
        src: vp.src.map(|(x, y, w, h)| SerRectangle::new(x, y, w, h)),
        dst: vp.dst.map(|(w, h)| SerSize { w, h }),
    })
}

/// Chooses the single global `Xwayland` `client_scale` without DPI flapping
/// when dragging windows across mixed-DPI outputs.
///
/// Only returns values `> 1.0` when the outer compositor advertises
/// `wp_viewporter` (without `wp_viewporter`, odd-pixel buffers fail
/// `wl_surface::Error::InvalidSize` on integer `set_buffer_scale` and
/// fractional scaling is impossible). Prefers the maximum across connected
/// outputs (substituting per-output cached fractional scales observed while a
/// surface occupied that single output), falling back to unattached surfaces'
/// preferred fractional scales only when no output is connected yet.
pub(crate) fn select_global_client_scale(
    output_scales: impl IntoIterator<Item = (u32, f64)>,
    output_fractional_scales: &HashMap<u32, f64>,
    unattached_surface_scales: impl IntoIterator<Item = f64>,
    has_outer_viewporter: bool,
) -> f64 {
    if !has_outer_viewporter {
        return 1.0;
    }
    let resolved_outputs: Vec<f64> = output_scales
        .into_iter()
        .map(|(id, int_scale)| {
            output_fractional_scales
                .get(&id)
                .copied()
                .unwrap_or(int_scale)
        })
        .collect();
    if !resolved_outputs.is_empty() {
        return normalize_client_scale(global_output_scale(resolved_outputs));
    }
    normalize_client_scale(global_output_scale(unattached_surface_scales))
}

// ---------------------------------------------------------------------------
// Outer Wayland proxies (wp_viewporter + wp_fractional_scale_manager_v1)
// ---------------------------------------------------------------------------

/// RAII wrapper around an outer `wp_viewport` proxy destroying strictly before
/// its owning `wl_surface`.
#[derive(Debug)]
pub(crate) struct OuterViewport {
    proxy: CliWpViewport,
    applied: Option<EffectiveOuterViewport>,
}

impl OuterViewport {
    fn new(proxy: CliWpViewport) -> Self {
        Self {
            proxy,
            applied: None,
        }
    }

    pub(crate) fn apply(&mut self, desired: EffectiveOuterViewport) -> bool {
        if self.applied == Some(desired) {
            return false;
        }
        let prev_src = self.applied.and_then(|a| a.src);
        let prev_dst = self.applied.and_then(|a| a.dst);
        if prev_src != desired.src {
            match desired.src {
                Some((x, y, w, h)) => self.proxy.set_source(x, y, w, h),
                None => self.proxy.set_source(-1.0, -1.0, -1.0, -1.0),
            }
        }
        if prev_dst != desired.dst {
            match desired.dst {
                Some((w, h)) => self.proxy.set_destination(w, h),
                None => self.proxy.set_destination(-1, -1),
            }
        }
        self.applied = Some(desired);
        true
    }
}

impl Drop for OuterViewport {
    fn drop(&mut self) {
        self.proxy.destroy();
    }
}

/// Bound outer `wp_viewporter` (v1) global.
#[derive(Debug)]
pub(crate) struct OuterViewporter {
    global_name: u32,
    manager: CliWpViewporter,
}

impl OuterViewporter {
    pub(crate) fn bind(globals: &GlobalList, qh: &QueueHandle<WprsState>) -> Option<Self> {
        let global_name = find_global_name(globals, CliWpViewporter::interface().name)?;
        match globals.bind::<CliWpViewporter, _, _>(qh, 1..=1, ()) {
            Ok(manager) => Some(Self {
                global_name,
                manager,
            }),
            Err(err) => {
                warn!("Outer wp_viewporter is not available: {err}");
                None
            },
        }
    }

    pub(crate) fn bind_runtime(
        registry: &RegistryState,
        qh: &QueueHandle<WprsState>,
        name: u32,
    ) -> Option<Self> {
        match registry.bind_specific::<CliWpViewporter, _, _>(qh, name, 1..=1, ()) {
            Ok(manager) => Some(Self {
                global_name: name,
                manager,
            }),
            Err(err) => {
                warn!(name, "Failed to bind runtime wp_viewporter: {err}");
                None
            },
        }
    }

    pub(crate) const fn global_name(&self) -> u32 {
        self.global_name
    }

    pub(crate) fn get_viewport(
        &self,
        surface: &ClientWlSurface,
        qh: &QueueHandle<WprsState>,
    ) -> OuterViewport {
        OuterViewport::new(self.manager.get_viewport(surface, qh, ()))
    }
}

impl Drop for OuterViewporter {
    fn drop(&mut self) {
        self.manager.destroy();
    }
}

impl RegistryHandler<WprsState> for OuterViewporter {
    fn new_global(
        data: &mut WprsState,
        _conn: &Connection,
        qh: &QueueHandle<WprsState>,
        name: u32,
        interface: &str,
        _version: u32,
    ) {
        if interface == CliWpViewporter::interface().name {
            data.on_outer_viewporter_added(qh, name);
        }
    }

    fn remove_global(
        data: &mut WprsState,
        _conn: &Connection,
        _qh: &QueueHandle<WprsState>,
        name: u32,
        interface: &str,
    ) {
        if interface == CliWpViewporter::interface().name {
            data.on_outer_viewporter_removed(name);
        }
    }
}

/// Per-proxy user data tagging an outer `wp_fractional_scale_v1` with its inner
/// compositor `wl_surface` `ObjectId`.
#[derive(Debug, Clone)]
pub(crate) struct OuterFractionalScaleData {
    surface_id: CompositorObjectId,
}

/// RAII wrapper around an outer `wp_fractional_scale_v1` proxy destroying
/// strictly before its owning `wl_surface`.
#[derive(Debug)]
pub(crate) struct OuterFractionalScale(CliFractionalScale);

impl Drop for OuterFractionalScale {
    fn drop(&mut self) {
        self.0.destroy();
    }
}

/// Bound outer `wp_fractional_scale_manager_v1` (v1) global.
#[derive(Debug)]
pub(crate) struct OuterFractionalScaleManager {
    global_name: u32,
    manager: CliFractionalScaleManager,
}

impl OuterFractionalScaleManager {
    pub(crate) fn bind(globals: &GlobalList, qh: &QueueHandle<WprsState>) -> Option<Self> {
        let global_name = find_global_name(globals, CliFractionalScaleManager::interface().name)?;
        match globals.bind::<CliFractionalScaleManager, _, _>(qh, 1..=1, ()) {
            Ok(manager) => Some(Self {
                global_name,
                manager,
            }),
            Err(err) => {
                warn!("Outer wp_fractional_scale_manager_v1 is not available: {err}");
                None
            },
        }
    }

    pub(crate) fn bind_runtime(
        registry: &RegistryState,
        qh: &QueueHandle<WprsState>,
        name: u32,
    ) -> Option<Self> {
        match registry.bind_specific::<CliFractionalScaleManager, _, _>(qh, name, 1..=1, ()) {
            Ok(manager) => Some(Self {
                global_name: name,
                manager,
            }),
            Err(err) => {
                warn!(
                    name,
                    "Failed to bind runtime wp_fractional_scale_manager_v1: {err}"
                );
                None
            },
        }
    }

    pub(crate) const fn global_name(&self) -> u32 {
        self.global_name
    }

    pub(crate) fn get_fractional_scale(
        &self,
        surface: &ClientWlSurface,
        surface_id: CompositorObjectId,
        qh: &QueueHandle<WprsState>,
    ) -> OuterFractionalScale {
        OuterFractionalScale(self.manager.get_fractional_scale(
            surface,
            qh,
            OuterFractionalScaleData { surface_id },
        ))
    }
}

impl Drop for OuterFractionalScaleManager {
    fn drop(&mut self) {
        self.manager.destroy();
    }
}

impl RegistryHandler<WprsState> for OuterFractionalScaleManager {
    fn new_global(
        data: &mut WprsState,
        _conn: &Connection,
        qh: &QueueHandle<WprsState>,
        name: u32,
        interface: &str,
        _version: u32,
    ) {
        if interface == CliFractionalScaleManager::interface().name {
            data.on_outer_fractional_scale_manager_added(qh, name);
        }
    }

    fn remove_global(
        data: &mut WprsState,
        _conn: &Connection,
        _qh: &QueueHandle<WprsState>,
        name: u32,
        interface: &str,
    ) {
        if interface == CliFractionalScaleManager::interface().name {
            data.on_outer_fractional_scale_manager_removed(name);
        }
    }
}

// ---------------------------------------------------------------------------
// Inner wp_viewporter bridge
// ---------------------------------------------------------------------------

/// Marker global data avoiding conflict with Smithay's `GlobalData` dispatch.
#[derive(Debug, Default, Copy, Clone)]
pub(crate) struct ViewporterGlobalData;

#[derive(Debug, Copy, Clone)]
pub(crate) struct InnerViewportData {
    handle: u64,
}

#[derive(Debug)]
struct InnerViewportEntry {
    surface_id: Option<CompositorObjectId>,
    resource: SrvWpViewport,
}

/// Tracks active inner `wp_viewport` resources (at most one per live inner
/// `wl_surface`) and detects `NoSurface` requests after surface destruction.
#[derive(Debug, Default)]
pub(crate) struct ViewportBridge {
    next_id: u64,
    by_handle: HashMap<u64, InnerViewportEntry>,
    by_surface: HashMap<CompositorObjectId, u64>,
}

impl ViewportBridge {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    fn allocate_handle(&mut self) -> u64 {
        self.next_id = self
            .next_id
            .checked_add(1)
            .expect("ViewportBridge handle counter overflowed u64");
        self.next_id
    }

    pub(crate) fn resource_for_surface(
        &self,
        surface_id: &CompositorObjectId,
    ) -> Option<&SrvWpViewport> {
        let handle = self.by_surface.get(surface_id)?;
        let entry = self.by_handle.get(handle)?;
        entry.resource.is_alive().then_some(&entry.resource)
    }

    pub(crate) fn on_surface_destroyed(&mut self, surface_id: &CompositorObjectId) {
        if let Some(handle) = self.by_surface.remove(surface_id)
            && let Some(entry) = self.by_handle.get_mut(&handle)
        {
            entry.surface_id = None;
        }
    }

    fn remove_handle(&mut self, handle: u64) -> Option<CompositorObjectId> {
        let entry = self.by_handle.remove(&handle)?;
        if let Some(sid) = &entry.surface_id
            && self.by_surface.get(sid) == Some(&handle)
        {
            let _ = self.by_surface.remove(sid);
        }
        entry.surface_id
    }
}

// ---------------------------------------------------------------------------
// WprsState integration
// ---------------------------------------------------------------------------

impl WprsState {
    pub(crate) fn sync_dynamic_viewporter_inner_global(&mut self) {
        let desired = self
            .client_state()
            .is_some_and(|cs| cs.viewporter.is_some())
            .then_some(1);
        let dh = self.compositor_state.dh.clone();
        if let Some(id) = self
            .compositor_state
            .viewporter_global
            .sync::<SrvWpViewporter, _>(&dh, desired, ViewporterGlobalData)
        {
            self.retire_inner_global(id);
        }
    }

    pub(crate) fn attach_outer_fractional_scale_for_surface(
        &mut self,
        surface_id: &CompositorObjectId,
    ) {
        let Some(outer) = self.outer.as_ref() else {
            return;
        };
        let Some(manager) = outer.client_state.fractional_scale_manager.as_ref() else {
            return;
        };
        let Some(xws) = self.surfaces.get_mut(surface_id) else {
            return;
        };
        if xws.outer_fractional_scale.is_some() || !xws.has_client_surface() {
            return;
        }
        let wl_surface = xws.wl_surface().clone();
        if wl_surface.is_alive() {
            xws.outer_fractional_scale = Some(manager.get_fractional_scale(
                &wl_surface,
                surface_id.clone(),
                &outer.client_state.qh,
            ));
        }
    }

    pub(crate) fn on_outer_viewporter_added(&mut self, qh: &QueueHandle<Self>, name: u32) {
        let Some(cs) = self.client_state_mut() else {
            return;
        };
        if cs.viewporter.is_some() {
            return;
        }
        let Some(manager) = OuterViewporter::bind_runtime(&cs.registry_state, qh, name) else {
            return;
        };
        cs.viewporter = Some(manager);
        self.sync_dynamic_viewporter_inner_global();
        self.recompute_xwayland_client_scale();
        self.resync_all_outer_viewports();
    }

    pub(crate) fn on_outer_viewporter_removed(&mut self, name: u32) {
        let matches = self
            .client_state()
            .and_then(|cs| cs.viewporter.as_ref())
            .is_some_and(|m| m.global_name() == name);
        if !matches {
            return;
        }
        for xws in self.surfaces.values_mut() {
            xws.clear_outer_viewport_and_restore_scale();
        }
        if let Some(cs) = self.client_state_mut() {
            cs.viewporter = None;
            let _ = cs.conn.flush();
        }
        self.sync_dynamic_viewporter_inner_global();
        self.recompute_xwayland_client_scale();
    }

    pub(crate) fn on_outer_fractional_scale_manager_added(
        &mut self,
        qh: &QueueHandle<Self>,
        name: u32,
    ) {
        let Some(cs) = self.client_state_mut() else {
            return;
        };
        if cs.fractional_scale_manager.is_some() {
            return;
        }
        let Some(manager) = OuterFractionalScaleManager::bind_runtime(&cs.registry_state, qh, name)
        else {
            return;
        };
        cs.fractional_scale_manager = Some(manager);
        let ids: Vec<CompositorObjectId> = self.surfaces.keys().cloned().collect();
        for id in ids {
            self.attach_outer_fractional_scale_for_surface(&id);
        }
    }

    pub(crate) fn on_outer_fractional_scale_manager_removed(&mut self, name: u32) {
        let matches = self
            .client_state()
            .and_then(|cs| cs.fractional_scale_manager.as_ref())
            .is_some_and(|m| m.global_name() == name);
        if !matches {
            return;
        }
        for xws in self.surfaces.values_mut() {
            xws.outer_fractional_scale = None;
            xws.preferred_fractional_scale = None;
        }
        self.compositor_state.output_fractional_scales.clear();
        if let Some(cs) = self.client_state_mut() {
            cs.fractional_scale_manager = None;
            let _ = cs.conn.flush();
        }
        self.recompute_xwayland_client_scale();
    }

    pub(crate) fn on_compositor_surface_destroyed_viewport(
        &mut self,
        surface_id: &CompositorObjectId,
    ) {
        self.viewport_bridge.on_surface_destroyed(surface_id);
    }

    pub(crate) fn resync_all_outer_viewports(&mut self) {
        let Some(outer) = self.outer.as_ref() else {
            return;
        };
        let cs = &outer.client_state;
        let client_scale = self.compositor_state.xwayland_client_scale();
        let mut flushed = false;
        let shape_updates: Vec<u32> = self
            .surfaces
            .values_mut()
            .filter_map(|xws| {
                let changed = xws.sync_outer_viewport(client_scale, cs.viewporter.as_ref(), &cs.qh);
                if changed && xws.ready() && !xws.pending_frame_commit {
                    xws.commit();
                    flushed = true;
                }
                xws.x11_surface
                    .as_ref()
                    .map(smithay::xwayland::X11Surface::window_id)
            })
            .collect();
        if flushed {
            let _ = cs.conn.flush();
        }
        for win_id in shape_updates {
            let has_shape = self
                .compositor_state
                .x11_shape_mirror
                .as_ref()
                .and_then(|m| m.window_shape(win_id))
                .is_some_and(|(b, i)| b.is_some() || i.is_some());
            if has_shape {
                self.apply_x11_shape_to_surface(win_id);
            }
        }
    }

    /// Recomputes and applies the consistent global `Xwayland` `client_scale`
    /// whenever outer `wp_viewporter`, outputs, or single-output fractional
    /// scales change.
    pub(crate) fn recompute_xwayland_client_scale(&mut self) {
        let Some(cs) = self.client_state() else {
            // Preserve `xwayland_client_scale` while detached so Xwayland does
            // not thrash geometry across transient reconnects.
            return;
        };
        let has_viewporter = cs.viewporter.is_some();
        let output_scales: Vec<(u32, f64)> = self
            .compositor_state
            .outputs
            .iter()
            .map(|(&id, (output, _))| (id, output.current_scale().fractional_scale()))
            .collect();
        let unattached_scales: Vec<f64> = self
            .surfaces
            .values()
            .filter_map(|s| s.preferred_fractional_scale)
            .collect();
        let new_scale = select_global_client_scale(
            output_scales,
            &self.compositor_state.output_fractional_scales,
            unattached_scales,
            has_viewporter,
        );
        if (new_scale - self.compositor_state.xwayland_client_scale).abs() < SCALE_EPSILON {
            return;
        }
        debug!(
            old_scale = self.compositor_state.xwayland_client_scale,
            new_scale, "Updating Xwayland global client_scale."
        );
        self.compositor_state.xwayland_client_scale = new_scale;
        if let Some(client) = self.compositor_state.xwayland_client.clone() {
            self.client_compositor_state(&client)
                .set_client_scale(new_scale);
        }
        for (output, _) in self.compositor_state.outputs.values() {
            output.change_current_state(None, None, None, None);
        }
        self.sync_x11_outputs_metadata();
        self.resync_all_outer_viewports();
        let toplevels: Vec<smithay::xwayland::X11Surface> = self
            .surfaces
            .values()
            .filter_map(|xws| match (&xws.role, &xws.x11_surface) {
                (Some(Role::XdgToplevel(tl)), Some(x11)) if tl.configured => Some(x11.clone()),
                _ => None,
            })
            .collect();
        for x11 in toplevels {
            let geo = crate::xwayland_xdg_shell::x11_root_geometry(&x11);
            x11.configure(geo).log_and_ignore(loc!());
        }
    }

    /// Validates and posts any `wp_viewport` protocol error for `surface_id`
    /// when a buffer of `(buf_w, buf_h)` is attached. Returns `false` if a
    /// fatal protocol error was posted (caller should skip outer forwarding).
    pub(crate) fn validate_inner_viewport_commit(
        &self,
        surface_id: &CompositorObjectId,
        vp: &InnerViewportState,
        buf_w: i32,
        buf_h: i32,
        buffer_scale: i32,
        transform: SctkTransform,
    ) -> bool {
        if vp.is_empty() {
            return true;
        }
        match validate_committed_viewport(vp, buf_w, buf_h, buffer_scale, transform) {
            Ok(()) => true,
            Err(err) => {
                if let Some(res) = self.viewport_bridge.resource_for_surface(surface_id) {
                    match err {
                        ViewportCommitError::BadSize => res.post_error(
                            srv_viewport::Error::BadSize,
                            "wp_viewport source size must be integer when destination is unset.",
                        ),
                        ViewportCommitError::OutOfBuffer => res.post_error(
                            srv_viewport::Error::OutOfBuffer,
                            "wp_viewport source rectangle exceeds buffer bounds.",
                        ),
                    }
                }
                false
            },
        }
    }
}

// ---------------------------------------------------------------------------
// Dispatch implementations
// ---------------------------------------------------------------------------

impl ClientDispatch<CliWpViewporter, ()> for WprsState {
    fn event(
        _: &mut Self,
        _: &CliWpViewporter,
        _: <CliWpViewporter as Proxy>::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl ClientDispatch<CliWpViewport, ()> for WprsState {
    fn event(
        _: &mut Self,
        _: &CliWpViewport,
        _: <CliWpViewport as Proxy>::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl ClientDispatch<CliFractionalScaleManager, ()> for WprsState {
    fn event(
        _: &mut Self,
        _: &CliFractionalScaleManager,
        _: <CliFractionalScaleManager as Proxy>::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl ClientDispatch<CliFractionalScale, OuterFractionalScaleData> for WprsState {
    fn event(
        state: &mut Self,
        _proxy: &CliFractionalScale,
        event: cli_frac::Event,
        data: &OuterFractionalScaleData,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        let cli_frac::Event::PreferredScale { scale } = event else {
            return;
        };
        let Some(scale_f64) = fractional_scale_to_f64(scale) else {
            return;
        };
        let scale_f64 = normalize_client_scale(scale_f64);
        let single_output_id = {
            let Some(xws) = state.surfaces.get_mut(&data.surface_id) else {
                return;
            };
            xws.preferred_fractional_scale = Some(scale_f64);
            let committed_size = xws.committed_logical_size();
            if let Some(Role::XdgToplevel(toplevel)) = &mut xws.role {
                let matches_committed = toplevel.frame_matches_size(committed_size);
                if let Some(frame) = toplevel.window_frame.as_mut() {
                    frame.set_scaling_factor(scale_f64);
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
            (xws.output_ids.len() == 1)
                .then(|| xws.output_ids.iter().next().copied())
                .flatten()
        };
        if let Some(output_id) = single_output_id {
            state
                .compositor_state
                .output_fractional_scales
                .insert(output_id, scale_f64);
        }
        state.recompute_xwayland_client_scale();
    }
}

impl GlobalDispatch<SrvWpViewporter, ViewporterGlobalData> for WprsState {
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &Client,
        resource: New<SrvWpViewporter>,
        _global_data: &ViewporterGlobalData,
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ViewporterGlobalData);
    }

    fn can_view(client: Client, _global_data: &ViewporterGlobalData) -> bool {
        can_view_xwayland_client(&client)
    }
}

impl Dispatch<SrvWpViewporter, ViewporterGlobalData> for WprsState {
    fn request(
        state: &mut Self,
        _client: &Client,
        manager: &SrvWpViewporter,
        request: srv_viewporter::Request,
        _data: &ViewporterGlobalData,
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            srv_viewporter::Request::GetViewport { id, surface } => {
                if !surface.is_alive() {
                    data_init.init(id, InnerViewportData { handle: 0 });
                    return;
                }
                let surface_id = surface.id();
                if state.viewport_bridge.by_surface.contains_key(&surface_id) {
                    manager.post_error(
                        srv_viewporter::Error::ViewportExists,
                        "The wl_surface already has a wp_viewport associated.",
                    );
                    data_init.init(id, InnerViewportData { handle: 0 });
                    return;
                }
                let handle = state.viewport_bridge.allocate_handle();
                let resource = data_init.init(id, InnerViewportData { handle });
                state.viewport_bridge.by_handle.insert(
                    handle,
                    InnerViewportEntry {
                        surface_id: Some(surface_id.clone()),
                        resource,
                    },
                );
                state
                    .viewport_bridge
                    .by_surface
                    .insert(surface_id.clone(), handle);
                let xws = state.surfaces.entry(surface_id).or_default();
                xws.pending_viewport = InnerViewportState::default();
            },
            srv_viewporter::Request::Destroy => {},
            _ => {},
        }
    }
}

impl Dispatch<SrvWpViewport, InnerViewportData> for WprsState {
    fn request(
        state: &mut Self,
        _client: &Client,
        resource: &SrvWpViewport,
        request: srv_viewport::Request,
        data: &InnerViewportData,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        if data.handle == 0 {
            return;
        }
        match request {
            srv_viewport::Request::Destroy => {
                if let Some(sid) = state.viewport_bridge.remove_handle(data.handle)
                    && let Some(xws) = state.surfaces.get_mut(&sid)
                {
                    xws.pending_viewport = InnerViewportState::default();
                }
            },
            srv_viewport::Request::SetSource {
                x,
                y,
                width,
                height,
            } => {
                let Some(sid) = state
                    .viewport_bridge
                    .by_handle
                    .get(&data.handle)
                    .and_then(|e| e.surface_id.clone())
                else {
                    resource.post_error(
                        srv_viewport::Error::NoSurface,
                        "The wl_surface associated with this wp_viewport was destroyed.",
                    );
                    return;
                };
                match validate_set_source(x, y, width, height) {
                    Ok(src) => {
                        state.surfaces.entry(sid).or_default().pending_viewport.src = src;
                    },
                    Err(ViewportBadValue) => {
                        resource.post_error(
                            srv_viewport::Error::BadValue,
                            "Invalid wp_viewport.set_source rectangle.",
                        );
                    },
                }
            },
            srv_viewport::Request::SetDestination { width, height } => {
                let Some(sid) = state
                    .viewport_bridge
                    .by_handle
                    .get(&data.handle)
                    .and_then(|e| e.surface_id.clone())
                else {
                    resource.post_error(
                        srv_viewport::Error::NoSurface,
                        "The wl_surface associated with this wp_viewport was destroyed.",
                    );
                    return;
                };
                match validate_set_destination(width, height) {
                    Ok(dst) => {
                        state.surfaces.entry(sid).or_default().pending_viewport.dst = dst;
                    },
                    Err(ViewportBadValue) => {
                        resource.post_error(
                            srv_viewport::Error::BadValue,
                            "Invalid wp_viewport.set_destination size.",
                        );
                    },
                }
            },
            _ => {},
        }
    }

    fn destroyed(
        state: &mut Self,
        _client: BackendClientId,
        _resource: &SrvWpViewport,
        data: &InnerViewportData,
    ) {
        if data.handle != 0
            && let Some(sid) = state.viewport_bridge.remove_handle(data.handle)
            && let Some(xws) = state.surfaces.get_mut(&sid)
        {
            xws.pending_viewport = InnerViewportState::default();
        }
    }
}

#[cfg(test)]
#[path = "scaling_tests.rs"]
mod tests;

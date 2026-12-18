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

//! Outer Wayland bridges for `xdg_activation_v1` (with same-PID serial gating),
//! `xdg_toplevel_icon_v1` (`_NET_WM_ICON`), `wp_alpha_modifier_v1`
//! (`_NET_WM_WINDOW_OPACITY`), and `wp_cursor_shape_v1` (XFixes cursor names
//! with bitmap fallback).

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::collections::hash_map::DefaultHasher;
use std::hash::Hash;
use std::hash::Hasher;

use smithay::reexports::wayland_server::Resource;
use smithay::reexports::wayland_server::backend::ObjectId as CompositorObjectId;
use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::Dispatch as ClientDispatch;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::QueueHandle;
use smithay_client_toolkit::reexports::client::globals::GlobalList;
use smithay_client_toolkit::reexports::client::protocol::wl_buffer::WlBuffer;
use smithay_client_toolkit::reexports::client::protocol::wl_pointer::WlPointer;
use smithay_client_toolkit::reexports::client::protocol::wl_seat::WlSeat;
use smithay_client_toolkit::reexports::client::protocol::wl_shm;
use smithay_client_toolkit::reexports::client::protocol::wl_surface::WlSurface;
use smithay_client_toolkit::reexports::protocols::wp::alpha_modifier::v1::client::wp_alpha_modifier_surface_v1::WpAlphaModifierSurfaceV1;
use smithay_client_toolkit::reexports::protocols::wp::alpha_modifier::v1::client::wp_alpha_modifier_v1::WpAlphaModifierV1;
use smithay_client_toolkit::reexports::protocols::wp::cursor_shape::v1::client::wp_cursor_shape_device_v1::Shape as WpCursorShape;
use smithay_client_toolkit::reexports::protocols::wp::cursor_shape::v1::client::wp_cursor_shape_device_v1::WpCursorShapeDeviceV1;
use smithay_client_toolkit::reexports::protocols::wp::cursor_shape::v1::client::wp_cursor_shape_manager_v1::WpCursorShapeManagerV1;
use smithay_client_toolkit::reexports::protocols::xdg::activation::v1::client::xdg_activation_token_v1;
use smithay_client_toolkit::reexports::protocols::xdg::activation::v1::client::xdg_activation_token_v1::XdgActivationTokenV1;
use smithay_client_toolkit::reexports::protocols::xdg::activation::v1::client::xdg_activation_v1::XdgActivationV1;
use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_toplevel::XdgToplevel;
use smithay_client_toolkit::reexports::protocols::xdg::toplevel_icon::v1::client::xdg_toplevel_icon_manager_v1;
use smithay_client_toolkit::reexports::protocols::xdg::toplevel_icon::v1::client::xdg_toplevel_icon_manager_v1::XdgToplevelIconManagerV1;
use smithay_client_toolkit::reexports::protocols::xdg::toplevel_icon::v1::client::xdg_toplevel_icon_v1::XdgToplevelIconV1;
use smithay_client_toolkit::registry::RegistryHandler;
use smithay_client_toolkit::registry::RegistryState;
use smithay_client_toolkit::seat::pointer::CursorIcon;
use smithay_client_toolkit::shell::WaylandSurface;
use smithay_client_toolkit::shm::Shm;
use smithay_client_toolkit::shm::raw::RawPool;

use crate::client::ToplevelIconSizeCollector;
use crate::client::proto_conv::CursorShapeExt;
use crate::client::proto_conv::IntoSctk;
use crate::prelude::*;
use crate::serialization::wayland::CursorShape;
use crate::serialization::wayland::MAX_TOPLEVEL_ICON_DIM;
use crate::serialization::wayland::normalize_alpha_multiplier;
use crate::xwayland_xdg_shell::MAX_WAYLAND_METADATA_BYTES;
use crate::xwayland_xdg_shell::WprsState;
use crate::xwayland_xdg_shell::client::Role;
use crate::xwayland_xdg_shell::input_proxies::find_global_name;
use crate::xwayland_xdg_shell::sanitize_wayland_string;

const MAX_PENDING_ACTIVATION_TOKENS: usize = 64;
const MAX_NET_WM_ICON_FRAMES: usize = 64;
const DEFAULT_ICON_TARGET_DIM: u32 = 128;
const MAX_DEFAULT_ICON_TARGET_DIM: u32 = 256;
const MAX_CURSOR_SHAPE_VERSION: u32 = 2;

// ---------------------------------------------------------------------------
// xdg_activation_v1
// ---------------------------------------------------------------------------

/// Returns whether an X11 `_NET_ACTIVE_WINDOW` request may attach the currently
/// focused window's `(surface, serial)` to its `xdg_activation_token_v1`.
///
/// Because every X11 window shares one Wayland client, lending a serial across
/// PIDs would let a background X11 process steal focus from another X11 app.
pub(crate) fn should_attach_activation_serial(
    target_pid: Option<u32>,
    focused_pid: Option<u32>,
    has_active_focus: bool,
) -> bool {
    has_active_focus
        && matches!((target_pid, focused_pid), (Some(target), Some(focused)) if target == focused)
}

/// Validates a `_NET_STARTUP_ID` or `xdg_activation_token_v1` token string.
pub(crate) fn validate_activation_token(raw: &str) -> Option<&str> {
    if raw.is_empty()
        || raw.len() > MAX_WAYLAND_METADATA_BYTES
        || raw.chars().any(|c| c == '\0' || c.is_control())
    {
        return None;
    }
    Some(raw)
}

#[derive(Debug, Copy, Clone)]
pub(crate) struct OuterActivationTokenData {
    request_id: u64,
}

#[derive(Debug)]
struct PendingActivation {
    token: XdgActivationTokenV1,
    target_surface: CompositorObjectId,
}

impl Drop for PendingActivation {
    fn drop(&mut self) {
        self.token.destroy();
    }
}

/// Bound outer `xdg_activation_v1` (v1) global and in-flight token requests.
#[derive(Debug)]
pub(crate) struct OuterXdgActivation {
    global_name: u32,
    next_request_id: u64,
    // Declared ahead of `activation` so pending tokens drop strictly before the
    // manager global.
    pending: HashMap<u64, PendingActivation>,
    activation: XdgActivationV1,
}

impl OuterXdgActivation {
    pub(crate) fn bind(globals: &GlobalList, qh: &QueueHandle<WprsState>) -> Option<Self> {
        let global_name = find_global_name(globals, XdgActivationV1::interface().name)?;
        match globals.bind::<XdgActivationV1, _, _>(qh, 1..=1, ()) {
            Ok(activation) => Some(Self {
                global_name,
                next_request_id: 1,
                pending: HashMap::new(),
                activation,
            }),
            Err(err) => {
                warn!("Outer xdg_activation_v1 is not available: {err}");
                None
            },
        }
    }

    pub(crate) fn bind_runtime(
        registry: &RegistryState,
        qh: &QueueHandle<WprsState>,
        name: u32,
    ) -> Option<Self> {
        match registry.bind_specific::<XdgActivationV1, _, _>(qh, name, 1..=1, ()) {
            Ok(activation) => Some(Self {
                global_name: name,
                next_request_id: 1,
                pending: HashMap::new(),
                activation,
            }),
            Err(err) => {
                warn!(name, "Failed to bind runtime xdg_activation_v1: {err}");
                None
            },
        }
    }

    pub(crate) const fn global_name(&self) -> u32 {
        self.global_name
    }

    pub(crate) fn clear_pending(&mut self) {
        self.pending.clear();
    }

    pub(crate) fn activate(&self, token: String, surface: &WlSurface) {
        self.activation.activate(token, surface);
    }

    fn request_token(
        &mut self,
        qh: &QueueHandle<WprsState>,
        target_surface: CompositorObjectId,
        serial_and_surface: Option<(u32, &WlSeat, &WlSurface)>,
        app_id: Option<String>,
    ) {
        if self.pending.len() >= MAX_PENDING_ACTIVATION_TOKENS {
            warn!("Dropping xdg_activation_v1 token request because pending queue is full.");
            return;
        }
        let request_id = self.next_request_id;
        self.next_request_id = self
            .next_request_id
            .checked_add(1)
            .expect("Activation request_id overflowed u64");
        let token = self
            .activation
            .get_activation_token(qh, OuterActivationTokenData { request_id });
        if let Some((serial, seat, surface)) = serial_and_surface {
            token.set_serial(serial, seat);
            token.set_surface(surface);
        }
        if let Some(app_id) = app_id
            && !app_id.is_empty()
        {
            token.set_app_id(app_id);
        }
        token.commit();
        self.pending.insert(
            request_id,
            PendingActivation {
                token,
                target_surface,
            },
        );
    }
}

impl Drop for OuterXdgActivation {
    fn drop(&mut self) {
        self.pending.clear();
        self.activation.destroy();
    }
}

impl RegistryHandler<WprsState> for OuterXdgActivation {
    fn new_global(
        data: &mut WprsState,
        _conn: &Connection,
        qh: &QueueHandle<WprsState>,
        name: u32,
        interface: &str,
        _version: u32,
    ) {
        if interface == XdgActivationV1::interface().name
            && let Some(cs) = data.client_state_mut()
            && cs.xdg_activation.is_none()
        {
            cs.xdg_activation = Self::bind_runtime(&cs.registry_state, qh, name);
        }
    }

    fn remove_global(
        data: &mut WprsState,
        _conn: &Connection,
        _qh: &QueueHandle<WprsState>,
        name: u32,
        interface: &str,
    ) {
        if interface == XdgActivationV1::interface().name
            && let Some(cs) = data.client_state_mut()
            && cs
                .xdg_activation
                .as_ref()
                .is_some_and(|a| a.global_name() == name)
        {
            cs.xdg_activation = None;
        }
    }
}

impl ClientDispatch<XdgActivationV1, ()> for WprsState {
    fn event(
        _state: &mut Self,
        _proxy: &XdgActivationV1,
        _event: <XdgActivationV1 as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl ClientDispatch<XdgActivationTokenV1, OuterActivationTokenData> for WprsState {
    fn event(
        state: &mut Self,
        _proxy: &XdgActivationTokenV1,
        event: xdg_activation_token_v1::Event,
        data: &OuterActivationTokenData,
        conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        let xdg_activation_token_v1::Event::Done { token } = event else {
            return;
        };
        let target_surface = state
            .client_state_mut()
            .and_then(|cs| cs.xdg_activation.as_mut())
            .and_then(|act| act.pending.remove(&data.request_id))
            .map(|pending| pending.target_surface.clone());
        let Some(target_surface) = target_surface else {
            return;
        };
        if validate_activation_token(&token).is_none() {
            warn!("Ignoring invalid xdg_activation_v1 token returned by outer compositor.");
            return;
        }
        let Some(outer_surface) = state
            .surfaces
            .get(&target_surface)
            .filter(|s| s.has_client_surface())
            .map(|s| s.wl_surface().clone())
            .filter(Proxy::is_alive)
        else {
            return;
        };
        if let Some(act) = state
            .client_state()
            .and_then(|cs| cs.xdg_activation.as_ref())
        {
            act.activate(token, &outer_surface);
            let _ = conn.flush();
        }
    }
}

// ---------------------------------------------------------------------------
// xdg_toplevel_icon_v1 (_NET_WM_ICON)
// ---------------------------------------------------------------------------

/// Converts a single EWMH non-premultiplied `0xAARRGGBB` pixel into
/// premultiplied `wl_shm::Format::Argb8888` `0xAARRGGBB`.
pub(crate) const fn argb_unpremul_to_premul(px: u32) -> u32 {
    let a = px >> 24;
    if a == 255 {
        return px;
    }
    if a == 0 {
        return 0;
    }
    let r = (((px >> 16) & 0xFF) * a + 127) / 255;
    let g = (((px >> 8) & 0xFF) * a + 127) / 255;
    let b = ((px & 0xFF) * a + 127) / 255;
    (a << 24) | (r << 16) | (g << 8) | b
}

/// Selected square icon extracted from an X11 `_NET_WM_ICON` `CARDINAL[]`
/// property, encoded as native-endian premultiplied `ARGB8888` bytes.
#[derive(Debug, Clone, Eq, PartialEq)]
pub(crate) struct ParsedWmIcon {
    pub(crate) size: u32,
    pub(crate) argb8888: Vec<u8>,
    pub(crate) digest: u64,
}

fn is_better_icon_size(candidate: u32, current: u32, target: u32) -> bool {
    match (candidate >= target, current >= target) {
        (true, false) => true,
        (false, true) => false,
        (true, true) => candidate < current,
        (false, false) => candidate > current,
    }
}

/// Parses `_NET_WM_ICON` (`[width, height, argb...]` frames) safely against
/// overflow/truncation, skips non-square or oversized frames (`>
/// MAX_TOPLEVEL_ICON_DIM`), scans at most 64 frames, and returns the best match
/// for `preferred_sizes` (smallest square `>= target`, else largest square).
pub(crate) fn parse_best_net_wm_icon(
    words: &[u32],
    preferred_sizes: Option<&[u32]>,
) -> Option<ParsedWmIcon> {
    let target = preferred_sizes
        .and_then(|sizes| sizes.iter().copied().filter(|&s| s > 0).max())
        .unwrap_or(DEFAULT_ICON_TARGET_DIM)
        .min(MAX_DEFAULT_ICON_TARGET_DIM)
        .min(MAX_TOPLEVEL_ICON_DIM);

    let mut offset = 0usize;
    let mut frames_seen = 0usize;
    let mut best: Option<(u32, usize, usize)> = None;

    while offset + 2 <= words.len() && frames_seen < MAX_NET_WM_ICON_FRAMES {
        let width = words[offset];
        let height = words[offset + 1];
        if width == 0 || height == 0 {
            break;
        }
        let Ok(w) = usize::try_from(width) else {
            break;
        };
        let Ok(h) = usize::try_from(height) else {
            break;
        };
        let Some(pixel_count) = w.checked_mul(h) else {
            break;
        };
        let data_start = offset + 2;
        let Some(data_end) = data_start.checked_add(pixel_count) else {
            break;
        };
        if data_end > words.len() {
            break;
        }
        frames_seen += 1;
        offset = data_end;

        if width != height || width > MAX_TOPLEVEL_ICON_DIM {
            continue;
        }
        let replace = match best {
            None => true,
            Some((cur, _, _)) => is_better_icon_size(width, cur, target),
        };
        if replace {
            best = Some((width, data_start, data_end));
        }
    }

    let (size, start, end) = best?;
    let pixels = &words[start..end];
    let byte_len = pixels.len().checked_mul(4)?;
    let mut argb8888 = Vec::with_capacity(byte_len);
    let mut hasher = DefaultHasher::new();
    size.hash(&mut hasher);
    for &px in pixels {
        let premul = argb_unpremul_to_premul(px);
        let bytes = premul.to_ne_bytes();
        argb8888.extend_from_slice(&bytes);
        bytes.hash(&mut hasher);
    }
    Some(ParsedWmIcon {
        size,
        argb8888,
        digest: hasher.finish(),
    })
}

#[derive(Debug, Default, Copy, Clone)]
struct XWaylandIconBufferData;

impl ClientDispatch<WlBuffer, XWaylandIconBufferData> for WprsState {
    fn event(
        _state: &mut Self,
        _proxy: &WlBuffer,
        _event: <WlBuffer as Proxy>::Event,
        _data: &XWaylandIconBufferData,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

/// Owned outer `xdg_toplevel_icon_v1` and its immutable `wl_shm` buffer.
///
/// Destroys the icon before its `wl_buffer` and `RawPool` so the outer host
/// never observes a destroyed buffer on a live icon.
#[derive(Debug)]
pub(crate) struct OuterToplevelIcon {
    digest: u64,
    icon: XdgToplevelIconV1,
    buffer: WlBuffer,
    _pool: RawPool,
}

impl OuterToplevelIcon {
    pub(crate) fn new(
        parsed: &ParsedWmIcon,
        manager: &OuterToplevelIconManager,
        shm: &Shm,
        qh: &QueueHandle<WprsState>,
    ) -> Result<Self> {
        let size = i32::try_from(parsed.size).context(loc!(), "Icon size overflows i32.")?;
        let stride = size
            .checked_mul(4)
            .context(loc!(), "Icon stride overflow.")?;
        let mut pool = RawPool::new(parsed.argb8888.len(), shm)
            .context(loc!(), "Failed to create SHM pool for X11 toplevel icon.")?;
        pool.mmap()[..parsed.argb8888.len()].copy_from_slice(&parsed.argb8888);
        let buffer = pool.create_buffer(
            0,
            size,
            size,
            stride,
            wl_shm::Format::Argb8888,
            XWaylandIconBufferData,
            qh,
        );
        let icon = manager.manager.create_icon(qh, ());
        icon.add_buffer(&buffer, 1);
        Ok(Self {
            digest: parsed.digest,
            icon,
            buffer,
            _pool: pool,
        })
    }

    pub(crate) const fn digest(&self) -> u64 {
        self.digest
    }
}

impl Drop for OuterToplevelIcon {
    fn drop(&mut self) {
        self.icon.destroy();
        self.buffer.destroy();
    }
}

/// Bound outer `xdg_toplevel_icon_manager_v1` (v1) global.
#[derive(Debug)]
pub(crate) struct OuterToplevelIconManager {
    global_name: u32,
    manager: XdgToplevelIconManagerV1,
    sizes: ToplevelIconSizeCollector,
}

impl OuterToplevelIconManager {
    pub(crate) fn bind(globals: &GlobalList, qh: &QueueHandle<WprsState>) -> Option<Self> {
        let global_name = find_global_name(globals, XdgToplevelIconManagerV1::interface().name)?;
        match globals.bind::<XdgToplevelIconManagerV1, _, _>(qh, 1..=1, ()) {
            Ok(manager) => Some(Self {
                global_name,
                manager,
                sizes: ToplevelIconSizeCollector::default(),
            }),
            Err(err) => {
                warn!("Outer xdg_toplevel_icon_manager_v1 is not available: {err}");
                None
            },
        }
    }

    pub(crate) fn bind_runtime(
        registry: &RegistryState,
        qh: &QueueHandle<WprsState>,
        name: u32,
    ) -> Option<Self> {
        match registry.bind_specific::<XdgToplevelIconManagerV1, _, _>(qh, name, 1..=1, ()) {
            Ok(manager) => Some(Self {
                global_name: name,
                manager,
                sizes: ToplevelIconSizeCollector::default(),
            }),
            Err(err) => {
                warn!(
                    name,
                    "Failed to bind runtime xdg_toplevel_icon_manager_v1: {err}"
                );
                None
            },
        }
    }

    pub(crate) const fn global_name(&self) -> u32 {
        self.global_name
    }

    pub(crate) fn preferred_sizes(&self) -> Option<&[u32]> {
        self.sizes.last_done()
    }

    pub(crate) fn set_icon(&self, toplevel: &XdgToplevel, icon: Option<&OuterToplevelIcon>) {
        self.manager.set_icon(toplevel, icon.map(|i| &i.icon));
    }
}

impl Drop for OuterToplevelIconManager {
    fn drop(&mut self) {
        self.manager.destroy();
    }
}

impl RegistryHandler<WprsState> for OuterToplevelIconManager {
    fn new_global(
        data: &mut WprsState,
        _conn: &Connection,
        qh: &QueueHandle<WprsState>,
        name: u32,
        interface: &str,
        _version: u32,
    ) {
        if interface == XdgToplevelIconManagerV1::interface().name {
            data.on_outer_toplevel_icon_manager_added(qh, name);
        }
    }

    fn remove_global(
        data: &mut WprsState,
        _conn: &Connection,
        _qh: &QueueHandle<WprsState>,
        name: u32,
        interface: &str,
    ) {
        if interface == XdgToplevelIconManagerV1::interface().name {
            data.on_outer_toplevel_icon_manager_removed(name);
        }
    }
}

impl ClientDispatch<XdgToplevelIconManagerV1, ()> for WprsState {
    fn event(
        state: &mut Self,
        proxy: &XdgToplevelIconManagerV1,
        event: xdg_toplevel_icon_manager_v1::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        let Some(mgr) = state
            .client_state_mut()
            .and_then(|cs| cs.toplevel_icon_manager.as_mut())
            .filter(|m| &m.manager == proxy)
        else {
            return;
        };
        match event {
            xdg_toplevel_icon_manager_v1::Event::IconSize { size } => mgr.sizes.on_icon_size(size),
            xdg_toplevel_icon_manager_v1::Event::Done => {
                let _ = mgr.sizes.on_done();
            },
            _ => {},
        }
    }
}

impl ClientDispatch<XdgToplevelIconV1, ()> for WprsState {
    fn event(
        _state: &mut Self,
        _proxy: &XdgToplevelIconV1,
        _event: <XdgToplevelIconV1 as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

// ---------------------------------------------------------------------------
// wp_alpha_modifier_v1 (_NET_WM_WINDOW_OPACITY)
// ---------------------------------------------------------------------------

/// Bound outer `wp_alpha_modifier_v1` (v1) global.
#[derive(Debug)]
pub(crate) struct OuterAlphaModifierManager {
    global_name: u32,
    manager: WpAlphaModifierV1,
}

impl OuterAlphaModifierManager {
    pub(crate) fn bind(globals: &GlobalList, qh: &QueueHandle<WprsState>) -> Option<Self> {
        let global_name = find_global_name(globals, WpAlphaModifierV1::interface().name)?;
        match globals.bind::<WpAlphaModifierV1, _, _>(qh, 1..=1, ()) {
            Ok(manager) => Some(Self {
                global_name,
                manager,
            }),
            Err(err) => {
                warn!("Outer wp_alpha_modifier_v1 is not available: {err}");
                None
            },
        }
    }

    pub(crate) fn bind_runtime(
        registry: &RegistryState,
        qh: &QueueHandle<WprsState>,
        name: u32,
    ) -> Option<Self> {
        match registry.bind_specific::<WpAlphaModifierV1, _, _>(qh, name, 1..=1, ()) {
            Ok(manager) => Some(Self {
                global_name: name,
                manager,
            }),
            Err(err) => {
                warn!(name, "Failed to bind runtime wp_alpha_modifier_v1: {err}");
                None
            },
        }
    }

    pub(crate) const fn global_name(&self) -> u32 {
        self.global_name
    }

    pub(crate) fn get_surface(
        &self,
        surface: &WlSurface,
        qh: &QueueHandle<WprsState>,
    ) -> OuterAlphaModifierSurface {
        OuterAlphaModifierSurface(self.manager.get_surface(surface, qh, ()))
    }
}

impl Drop for OuterAlphaModifierManager {
    fn drop(&mut self) {
        self.manager.destroy();
    }
}

/// RAII wrapper around `wp_alpha_modifier_surface_v1` destroying strictly
/// before its associated `wl_surface`.
#[derive(Debug)]
pub(crate) struct OuterAlphaModifierSurface(WpAlphaModifierSurfaceV1);

impl OuterAlphaModifierSurface {
    pub(crate) fn set_multiplier(&self, factor: u32) {
        self.0.set_multiplier(factor);
    }
}

impl Drop for OuterAlphaModifierSurface {
    fn drop(&mut self) {
        self.0.destroy();
    }
}

impl RegistryHandler<WprsState> for OuterAlphaModifierManager {
    fn new_global(
        data: &mut WprsState,
        _conn: &Connection,
        qh: &QueueHandle<WprsState>,
        name: u32,
        interface: &str,
        _version: u32,
    ) {
        if interface == WpAlphaModifierV1::interface().name {
            data.on_outer_alpha_modifier_added(qh, name);
        }
    }

    fn remove_global(
        data: &mut WprsState,
        _conn: &Connection,
        _qh: &QueueHandle<WprsState>,
        name: u32,
        interface: &str,
    ) {
        if interface == WpAlphaModifierV1::interface().name {
            data.on_outer_alpha_modifier_removed(name);
        }
    }
}

impl ClientDispatch<WpAlphaModifierV1, ()> for WprsState {
    fn event(
        _state: &mut Self,
        _proxy: &WpAlphaModifierV1,
        _event: <WpAlphaModifierV1 as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl ClientDispatch<WpAlphaModifierSurfaceV1, ()> for WprsState {
    fn event(
        _state: &mut Self,
        _proxy: &WpAlphaModifierSurfaceV1,
        _event: <WpAlphaModifierSurfaceV1 as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
enum AlphaModifierAction {
    Noop,
    SetMultiplier(u32),
    DestroySurface,
}

fn plan_alpha_modifier_update(applied: Option<u32>, desired: Option<u32>) -> AlphaModifierAction {
    let applied = normalize_alpha_multiplier(applied);
    let desired = normalize_alpha_multiplier(desired);
    match (applied, desired) {
        (a, d) if a == d => AlphaModifierAction::Noop,
        (_, Some(factor)) => AlphaModifierAction::SetMultiplier(factor),
        (Some(_), None) => AlphaModifierAction::DestroySurface,
        (None, None) => unreachable!(),
    }
}

/// Applies `desired_opacity` onto `slot`/`applied`, returning whether any
/// request was sent.
pub(crate) fn sync_surface_alpha_modifier(
    slot: &mut Option<OuterAlphaModifierSurface>,
    applied: &mut Option<u32>,
    desired_opacity: Option<u32>,
    surface: &WlSurface,
    manager: Option<&OuterAlphaModifierManager>,
    qh: &QueueHandle<WprsState>,
) -> bool {
    let Some(manager) = manager else {
        return false;
    };
    match plan_alpha_modifier_update(*applied, desired_opacity) {
        AlphaModifierAction::Noop => false,
        AlphaModifierAction::SetMultiplier(factor) => {
            let obj = slot.get_or_insert_with(|| manager.get_surface(surface, qh));
            obj.set_multiplier(factor);
            *applied = Some(factor);
            true
        },
        AlphaModifierAction::DestroySurface => {
            *slot = None;
            *applied = None;
            true
        },
    }
}

// ---------------------------------------------------------------------------
// wp_cursor_shape_v1
// ---------------------------------------------------------------------------

const ALL_CURSOR_SHAPES: [CursorShape; 36] = [
    CursorShape::Default,
    CursorShape::ContextMenu,
    CursorShape::Help,
    CursorShape::Pointer,
    CursorShape::Progress,
    CursorShape::Wait,
    CursorShape::Cell,
    CursorShape::Crosshair,
    CursorShape::Text,
    CursorShape::VerticalText,
    CursorShape::Alias,
    CursorShape::Copy,
    CursorShape::Move,
    CursorShape::NoDrop,
    CursorShape::NotAllowed,
    CursorShape::Grab,
    CursorShape::Grabbing,
    CursorShape::EResize,
    CursorShape::NResize,
    CursorShape::NeResize,
    CursorShape::NwResize,
    CursorShape::SResize,
    CursorShape::SeResize,
    CursorShape::SwResize,
    CursorShape::WResize,
    CursorShape::EwResize,
    CursorShape::NsResize,
    CursorShape::NeswResize,
    CursorShape::NwseResize,
    CursorShape::ColResize,
    CursorShape::RowResize,
    CursorShape::AllScroll,
    CursorShape::ZoomIn,
    CursorShape::ZoomOut,
    CursorShape::DndAsk,
    CursorShape::AllResize,
];

/// Maps a `CursorIcon` enum variant to the matching [`WpCursorShape`],
/// downgrading v2-only shapes cleanly when `version < 2`.
pub(crate) fn cursor_icon_to_wp_shape(icon: CursorIcon, version: u32) -> WpCursorShape {
    let shape = ALL_CURSOR_SHAPES
        .iter()
        .copied()
        .find(|&candidate| IntoSctk::<CursorIcon>::into_sctk(candidate) == icon)
        .unwrap_or(CursorShape::Default);
    shape.to_wp_shape(version)
}

/// Maps an XFixes / Xcursor name (such as `"left_ptr"`, `"xterm"`, `"hand2"`,
/// `"sb_h_double_arrow"`) to a [`WpCursorShape`] compatible with `version`,
/// returning `None` for empty or unrecognized custom cursor names so callers
/// fall back to `wl_pointer.set_cursor` with the cursor bitmap.
pub(crate) fn xcursor_name_to_wp_shape(raw_name: &str, version: u32) -> Option<WpCursorShape> {
    let name = raw_name.trim();
    if name.is_empty() {
        return None;
    }
    let extra = match name {
        "tcross" | "cross_reverse" | "diamond_cross" => Some(CursorShape::Crosshair),
        "dnd-copy" => Some(CursorShape::Copy),
        "dnd-move" => Some(CursorShape::Move),
        "dnd-link" => Some(CursorShape::Alias),
        "dnd-none" | "dnd-no-drop" => Some(CursorShape::NoDrop),
        "dnd-ask" => Some(CursorShape::DndAsk),
        "all-resize" => Some(CursorShape::AllResize),
        "fleur" => Some(CursorShape::Move),
        "sb_h_double_arrow" | "double_arrow" => Some(CursorShape::EwResize),
        "sb_v_double_arrow" => Some(CursorShape::NsResize),
        "ul_angle" => Some(CursorShape::NwResize),
        "ur_angle" => Some(CursorShape::NeResize),
        "ll_angle" => Some(CursorShape::SwResize),
        "lr_angle" => Some(CursorShape::SeResize),
        "zoom-in" => Some(CursorShape::ZoomIn),
        "zoom-out" => Some(CursorShape::ZoomOut),
        _ => None,
    };
    if let Some(shape) = extra {
        return Some(shape.to_wp_shape(version));
    }
    for &shape in &ALL_CURSOR_SHAPES {
        let icon: CursorIcon = shape.into_sctk();
        if icon.name() == name {
            return Some(shape.to_wp_shape(version));
        }
    }
    for &shape in &ALL_CURSOR_SHAPES {
        let icon: CursorIcon = shape.into_sctk();
        if icon.alt_names().contains(&name) {
            return Some(shape.to_wp_shape(version));
        }
    }
    None
}

/// RAII wrapper around `wp_cursor_shape_device_v1`.
#[derive(Debug)]
pub(crate) struct OuterCursorShapeDevice(WpCursorShapeDeviceV1);

impl OuterCursorShapeDevice {
    pub(crate) fn version(&self) -> u32 {
        self.0.version()
    }

    pub(crate) fn set_shape(&self, serial: u32, shape: WpCursorShape) {
        self.0.set_shape(serial, shape);
    }
}

impl Drop for OuterCursorShapeDevice {
    fn drop(&mut self) {
        self.0.destroy();
    }
}

/// Bound outer `wp_cursor_shape_manager_v1` (v1..=2) global.
#[derive(Debug)]
pub(crate) struct OuterCursorShapeManager {
    global_name: u32,
    manager: WpCursorShapeManagerV1,
}

impl OuterCursorShapeManager {
    pub(crate) fn bind(globals: &GlobalList, qh: &QueueHandle<WprsState>) -> Option<Self> {
        let global_name = find_global_name(globals, WpCursorShapeManagerV1::interface().name)?;
        match globals.bind::<WpCursorShapeManagerV1, _, _>(qh, 1..=MAX_CURSOR_SHAPE_VERSION, ()) {
            Ok(manager) => Some(Self {
                global_name,
                manager,
            }),
            Err(err) => {
                warn!("Outer wp_cursor_shape_manager_v1 is not available: {err}");
                None
            },
        }
    }

    pub(crate) fn bind_runtime(
        registry: &RegistryState,
        qh: &QueueHandle<WprsState>,
        name: u32,
    ) -> Option<Self> {
        match registry.bind_specific::<WpCursorShapeManagerV1, _, _>(
            qh,
            name,
            1..=MAX_CURSOR_SHAPE_VERSION,
            (),
        ) {
            Ok(manager) => Some(Self {
                global_name: name,
                manager,
            }),
            Err(err) => {
                warn!(
                    name,
                    "Failed to bind runtime wp_cursor_shape_manager_v1: {err}"
                );
                None
            },
        }
    }

    pub(crate) const fn global_name(&self) -> u32 {
        self.global_name
    }

    pub(crate) fn get_pointer(
        &self,
        pointer: &WlPointer,
        qh: &QueueHandle<WprsState>,
    ) -> OuterCursorShapeDevice {
        OuterCursorShapeDevice(self.manager.get_pointer(pointer, qh, ()))
    }
}

impl Drop for OuterCursorShapeManager {
    fn drop(&mut self) {
        self.manager.destroy();
    }
}

impl RegistryHandler<WprsState> for OuterCursorShapeManager {
    fn new_global(
        data: &mut WprsState,
        _conn: &Connection,
        qh: &QueueHandle<WprsState>,
        name: u32,
        interface: &str,
        _version: u32,
    ) {
        if interface == WpCursorShapeManagerV1::interface().name
            && let Some(cs) = data.client_state_mut()
            && cs.cursor_shape_manager.is_none()
            && let Some(manager) = Self::bind_runtime(&cs.registry_state, qh, name)
        {
            for seat_obj in &cs.seat_objects {
                if let Some(themed) = seat_obj.pointer.as_ref() {
                    let ptr = themed.pointer();
                    if ptr.is_alive() {
                        cs.cursor_shape_devices
                            .insert(ptr.id(), manager.get_pointer(ptr, qh));
                    }
                }
            }
            cs.cursor_shape_manager = Some(manager);
        }
    }

    fn remove_global(
        data: &mut WprsState,
        _conn: &Connection,
        _qh: &QueueHandle<WprsState>,
        name: u32,
        interface: &str,
    ) {
        if interface == WpCursorShapeManagerV1::interface().name
            && let Some(cs) = data.client_state_mut()
            && cs
                .cursor_shape_manager
                .as_ref()
                .is_some_and(|m| m.global_name() == name)
        {
            cs.cursor_shape_devices.clear();
            cs.cursor_shape_manager = None;
        }
    }
}

impl ClientDispatch<WpCursorShapeManagerV1, ()> for WprsState {
    fn event(
        _state: &mut Self,
        _proxy: &WpCursorShapeManagerV1,
        _event: <WpCursorShapeManagerV1 as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl ClientDispatch<WpCursorShapeDeviceV1, ()> for WprsState {
    fn event(
        _state: &mut Self,
        _proxy: &WpCursorShapeDeviceV1,
        _event: <WpCursorShapeDeviceV1 as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

// ---------------------------------------------------------------------------
// WprsState helpers
// ---------------------------------------------------------------------------

impl WprsState {
    pub(crate) fn request_surface_activation(
        &mut self,
        surface_id: &CompositorObjectId,
        target_pid: Option<u32>,
        app_id: Option<String>,
        allow_focus_steal_if_same_pid: bool,
    ) {
        let Some(outer_surface_alive) = self
            .surfaces
            .get(surface_id)
            .is_some_and(|s| s.has_client_surface() && s.wl_surface().is_alive())
            .then_some(())
        else {
            return;
        };
        let _ = outer_surface_alive;

        let (focused_pid, has_active_focus, focused_surface_id) = self
            .compositor_state
            .seat
            .get_keyboard()
            .and_then(|kbd| kbd.current_focus())
            .map_or((None, false, None), |focused| {
                (focused.pid(), true, focused.wl_surface().map(|s| s.id()))
            });

        let attach_serial = allow_focus_steal_if_same_pid
            && should_attach_activation_serial(target_pid, focused_pid, has_active_focus);

        let focused_outer_surface = if attach_serial {
            focused_surface_id
                .as_ref()
                .and_then(|id| self.surfaces.get(id))
                .filter(|s| s.has_client_surface())
                .map(|s| s.wl_surface().clone())
                .filter(Proxy::is_alive)
        } else {
            None
        };

        let Some(cs) = self.client_state_mut() else {
            return;
        };
        let grab_info = if attach_serial && focused_outer_surface.is_some() {
            cs.interactive_grab_seat_and_serial()
                .filter(|(_, serial)| *serial != 0)
        } else {
            None
        };
        let qh = cs.qh.clone();
        let conn = cs.conn.clone();
        let Some(act) = cs.xdg_activation.as_mut() else {
            return;
        };
        let serial_and_surface = match (&grab_info, &focused_outer_surface) {
            (Some((seat, serial)), Some(surf)) => Some((*serial, seat, surf)),
            _ => None,
        };
        act.request_token(
            &qh,
            surface_id.clone(),
            serial_and_surface,
            app_id.map(|s| sanitize_wayland_string(&s, MAX_WAYLAND_METADATA_BYTES)),
        );
        let _ = conn.flush();
    }

    pub(crate) fn activate_startup_id_if_present(&mut self, surface_id: &CompositorObjectId) {
        let startup_id = {
            let Some(xws) = self.surfaces.get(surface_id) else {
                return;
            };
            if xws.startup_id_activated || !xws.has_client_surface() {
                return;
            }
            xws.x11_surface
                .as_ref()
                .and_then(smithay::xwayland::X11Surface::startup_id)
        };
        let Some(raw) = startup_id else {
            return;
        };
        let Some(valid) = validate_activation_token(&raw).map(str::to_owned) else {
            if let Some(xws) = self.surfaces.get_mut(surface_id) {
                xws.startup_id_activated = true;
            }
            return;
        };
        let Some(outer_surface) = self
            .surfaces
            .get(surface_id)
            .filter(|s| s.has_client_surface())
            .map(|s| s.wl_surface().clone())
            .filter(Proxy::is_alive)
        else {
            return;
        };
        if let Some(cs) = self.client_state()
            && let Some(act) = cs.xdg_activation.as_ref()
        {
            act.activate(valid, &outer_surface);
            let _ = cs.conn.flush();
            if let Some(xws) = self.surfaces.get_mut(surface_id) {
                xws.startup_id_activated = true;
            }
        }
    }

    pub(crate) fn sync_surface_opacity(
        &mut self,
        surface_id: &CompositorObjectId,
        commit_if_ready: bool,
    ) {
        let Some(outer) = self.outer.as_ref() else {
            return;
        };
        let cs = &outer.client_state;
        let Some(xws) = self.surfaces.get_mut(surface_id) else {
            return;
        };
        if !xws.has_client_surface() {
            return;
        }
        let desired = xws
            .x11_surface
            .as_ref()
            .and_then(smithay::xwayland::X11Surface::opacity);
        let wl_surface = xws.wl_surface().clone();
        let changed = sync_surface_alpha_modifier(
            &mut xws.alpha_modifier,
            &mut xws.applied_alpha_multiplier,
            desired,
            &wl_surface,
            cs.alpha_modifier_manager.as_ref(),
            &cs.qh,
        );
        if changed && commit_if_ready && xws.ready() && !xws.pending_frame_commit {
            wl_surface.commit();
            let _ = cs.conn.flush();
        }
    }

    pub(crate) fn sync_toplevel_icon_from_words(
        &mut self,
        surface_id: &CompositorObjectId,
        words: Option<&[u32]>,
    ) {
        let Some(outer) = self.outer.as_ref() else {
            return;
        };
        let cs = &outer.client_state;
        let Some(manager) = cs.toplevel_icon_manager.as_ref() else {
            return;
        };
        let parsed = words.and_then(|w| parse_best_net_wm_icon(w, manager.preferred_sizes()));
        let Some(xws) = self.surfaces.get_mut(surface_id) else {
            return;
        };
        let Some(Role::XdgToplevel(toplevel)) = &mut xws.role else {
            return;
        };
        match parsed {
            Some(parsed) => {
                if toplevel.icon.as_ref().map(OuterToplevelIcon::digest) == Some(parsed.digest) {
                    return;
                }
                match OuterToplevelIcon::new(&parsed, manager, &cs.shm_state, &cs.qh) {
                    Ok(icon) => {
                        manager.set_icon(toplevel.local_window.xdg_toplevel(), Some(&icon));
                        toplevel.icon = Some(icon);
                        let _ = cs.conn.flush();
                    },
                    Err(err) => {
                        warn!("Failed to upload X11 _NET_WM_ICON buffer: {err:#}");
                    },
                }
            },
            None => {
                if toplevel.icon.is_some() {
                    manager.set_icon(toplevel.local_window.xdg_toplevel(), None);
                    toplevel.icon = None;
                    let _ = cs.conn.flush();
                }
            },
        }
    }

    pub(crate) fn sync_toplevel_icon(&mut self, surface_id: &CompositorObjectId) {
        let has_manager = self
            .client_state()
            .is_some_and(|cs| cs.toplevel_icon_manager.is_some());
        if !has_manager {
            return;
        }
        let window_id = self
            .surfaces
            .get(surface_id)
            .filter(|s| matches!(s.role, Some(Role::XdgToplevel(_))))
            .and_then(|s| s.x11_surface.as_ref())
            .map(smithay::xwayland::X11Surface::window_id);
        let Some(window_id) = window_id else {
            return;
        };
        let words = self
            .compositor_state
            .x11_aux
            .as_ref()
            .and_then(|aux| aux.read_wm_icon(window_id));
        self.sync_toplevel_icon_from_words(surface_id, words.as_deref());
    }

    pub(crate) fn on_outer_toplevel_icon_manager_added(
        &mut self,
        qh: &QueueHandle<Self>,
        name: u32,
    ) {
        let Some(cs) = self.client_state_mut() else {
            return;
        };
        if cs.toplevel_icon_manager.is_some() {
            return;
        }
        let Some(manager) = OuterToplevelIconManager::bind_runtime(&cs.registry_state, qh, name)
        else {
            return;
        };
        cs.toplevel_icon_manager = Some(manager);
        let ids: Vec<CompositorObjectId> = self.surfaces.keys().cloned().collect();
        for id in ids {
            self.sync_toplevel_icon(&id);
        }
    }

    pub(crate) fn on_outer_toplevel_icon_manager_removed(&mut self, name: u32) {
        let matches = self
            .client_state()
            .and_then(|cs| cs.toplevel_icon_manager.as_ref())
            .is_some_and(|m| m.global_name() == name);
        if !matches {
            return;
        }
        for xws in self.surfaces.values_mut() {
            if let Some(Role::XdgToplevel(toplevel)) = &mut xws.role {
                toplevel.icon = None;
            }
        }
        if let Some(cs) = self.client_state_mut() {
            cs.toplevel_icon_manager = None;
            let _ = cs.conn.flush();
        }
    }

    pub(crate) fn on_outer_alpha_modifier_added(&mut self, qh: &QueueHandle<Self>, name: u32) {
        let Some(cs) = self.client_state_mut() else {
            return;
        };
        if cs.alpha_modifier_manager.is_some() {
            return;
        }
        let Some(manager) = OuterAlphaModifierManager::bind_runtime(&cs.registry_state, qh, name)
        else {
            return;
        };
        cs.alpha_modifier_manager = Some(manager);
        let ids: Vec<CompositorObjectId> = self.surfaces.keys().cloned().collect();
        for id in ids {
            self.sync_surface_opacity(&id, true);
        }
    }

    pub(crate) fn on_outer_alpha_modifier_removed(&mut self, name: u32) {
        let matches = self
            .client_state()
            .and_then(|cs| cs.alpha_modifier_manager.as_ref())
            .is_some_and(|m| m.global_name() == name);
        if !matches {
            return;
        }
        for xws in self.surfaces.values_mut() {
            xws.alpha_modifier = None;
            xws.applied_alpha_multiplier = None;
        }
        if let Some(cs) = self.client_state_mut() {
            cs.alpha_modifier_manager = None;
            let _ = cs.conn.flush();
        }
    }
}

#[cfg(test)]
#[path = "window_extras_tests.rs"]
mod tests;

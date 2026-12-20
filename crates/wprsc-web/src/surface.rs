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

//! Remote Wayland surface, rootless toplevel, subsurface, popup, and cursor
//! state tracked inside the browser WASM core.

use std::collections::BTreeMap;

use anyhow::Context;
use anyhow::Result;
use anyhow::bail;
use serde_derive::Serialize;
use speshka::format::BufferFormat;
use speshka::format::BufferMetadata;
use speshka::format::CopyRect;
use speshka::format::TileRect;
use wprs_protocol::serialization::ClientId;
use wprs_protocol::serialization::geometry::Point;
use wprs_protocol::serialization::geometry::Rectangle;
use wprs_protocol::serialization::geometry::Size;
use wprs_protocol::serialization::wayland::BufferAssignment;
use wprs_protocol::serialization::wayland::ClientSurface;
use wprs_protocol::serialization::wayland::ContentType;
use wprs_protocol::serialization::wayland::Region;
use wprs_protocol::serialization::wayland::Role;
use wprs_protocol::serialization::wayland::SinglePixelBuffer;
use wprs_protocol::serialization::wayland::SubsurfacePosition;
use wprs_protocol::serialization::wayland::SurfaceState;
use wprs_protocol::serialization::wayland::Transform;
use wprs_protocol::serialization::wayland::ViewportState;
use wprs_protocol::serialization::wayland::WlSurfaceId;
use wprs_protocol::serialization::xdg_shell::PopupConfigure;
use wprs_protocol::serialization::xdg_shell::PopupConfigureKind;
use wprs_protocol::serialization::xdg_shell::XdgPopupState;
use wprs_protocol::serialization::xdg_shell::XdgPositioner;
use wprs_protocol::serialization::xdg_shell::XdgToplevelState;

/// Hard upper bound on simultaneously tracked surfaces (`S5`/`S14`).
pub const MAX_SURFACES: usize = 256;

/// Hard upper bound on aggregate CPU pixel memory across all surfaces (`512 MiB`).
pub const MAX_TOTAL_PIXEL_BYTES: usize = 512 * 1024 * 1024;

/// Unique key identifying a remote `wl_surface` across Wayland clients.
#[derive(Debug, Copy, Clone, Hash, Eq, PartialEq)]
pub struct SurfaceKey {
    pub client: ClientId,
    pub surface: WlSurfaceId,
}

impl Ord for SurfaceKey {
    #[inline]
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        (self.client.0, self.surface.0).cmp(&(other.client.0, other.surface.0))
    }
}

impl PartialOrd for SurfaceKey {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl SurfaceKey {
    #[inline]
    pub const fn new(client: ClientId, surface: WlSurfaceId) -> Self {
        Self { client, surface }
    }

    #[inline]
    pub const fn from_client_surface(cs: ClientSurface) -> Self {
        Self {
            client: cs.client,
            surface: cs.surface,
        }
    }

    #[inline]
    pub const fn to_client_surface(self) -> ClientSurface {
        ClientSurface {
            client: self.client,
            surface: self.surface,
        }
    }
}

/// Summary of a mapped rootless toplevel exposed to the browser tab bar.
#[derive(Debug, Clone, Eq, PartialEq, Serialize)]
pub struct ToplevelSummary {
    pub client_id: String,
    pub surface_id: String,
    pub title: String,
    pub app_id: String,
    pub active: bool,
    pub maximized: bool,
    pub fullscreen: bool,
}

/// Compositing layer entry returned in back-to-front Z-order for the browser
/// WebGPU/WebGL2 renderer.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CompositeLayer {
    pub client_id: String,
    pub surface_id: String,
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
    pub buf_width: u32,
    pub buf_height: u32,
    pub opaque: bool,
    pub alpha_multiplier: f32,
    pub is_popup: bool,
    /// Normalized source texture crop coordinates (`[0.0, 1.0]`).
    pub u0: f32,
    pub v0: f32,
    pub u1: f32,
    pub v1: f32,
    /// Wayland `wl_output::transform` index (`0..=7`).
    pub transform: u8,
    /// Presentation color space (`"srgb"` or `"display-p3"`, `CM4`).
    pub color_space: String,
}

/// Dirty rectangle list serialized alongside `SurfaceFrameReady` so the GPU
/// renderer only uploads changed sub-regions.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Serialize)]
pub struct DirtyRect {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
}

impl DirtyRect {
    #[inline]
    pub const fn from_tile(r: TileRect) -> Self {
        Self {
            x: r.x,
            y: r.y,
            w: r.w,
            h: r.h,
        }
    }

    #[inline]
    pub const fn from_copy_dst(c: CopyRect) -> Self {
        Self {
            x: c.dst_x,
            y: c.dst_y,
            w: c.w,
            h: c.h,
        }
    }
}

/// Surface role metadata retained for hit-testing, compositing, and window
/// management.
#[derive(Debug, Clone)]
pub enum TrackedRole {
    Toplevel {
        title: String,
        app_id: String,
        parent: Option<ClientSurface>,
        configured: bool,
        maximized: bool,
        fullscreen: bool,
    },
    Popup {
        parent: WlSurfaceId,
        position: Point<i32>,
        width: i32,
        height: i32,
        configured: bool,
    },
    SubSurface {
        parent: WlSurfaceId,
        location: Point<i32>,
    },
    Cursor {
        hotspot: Point<i32>,
    },
}

/// Per-surface pixel buffer and Wayland commit state.
pub struct SurfaceRecord {
    pub key: SurfaceKey,
    pub role: Option<TrackedRole>,
    pub buffer_scale: i32,
    pub buffer_transform: Transform,
    pub opaque_region: Option<Region>,
    pub viewport_state: Option<ViewportState>,
    pub content_type: ContentType,
    pub window_geometry: Option<Rectangle<i32>>,
    pub z_ordered_children: Vec<SubsurfacePosition>,
    pub alpha_multiplier: f32,
    pub is_display_p3: bool,
    pub metadata: Option<BufferMetadata>,
    pub pixels: Vec<u8>,
    pub has_buffer: bool,
    pub vram_resident: bool,
    pub video_active: bool,
    pub last_frame_seq: u64,
}

#[inline]
const fn transform_to_u8(t: Transform) -> u8 {
    match t {
        Transform::Normal => 0,
        Transform::_90 => 1,
        Transform::_180 => 2,
        Transform::_270 => 3,
        Transform::Flipped => 4,
        Transform::Flipped90 => 5,
        Transform::Flipped180 => 6,
        Transform::Flipped270 => 7,
    }
}

#[inline]
const fn transform_swaps_axes(t: Transform) -> bool {
    matches!(
        t,
        Transform::_90 | Transform::_270 | Transform::Flipped90 | Transform::Flipped270
    )
}

#[inline]
pub const fn content_type_str(ct: ContentType) -> &'static str {
    match ct {
        ContentType::None => "none",
        ContentType::Photo => "photo",
        ContentType::Video => "video",
        ContentType::Game => "game",
    }
}

impl SurfaceRecord {
    pub fn new(key: SurfaceKey) -> Self {
        Self {
            key,
            role: None,
            buffer_scale: 1,
            buffer_transform: Transform::Normal,
            opaque_region: None,
            viewport_state: None,
            content_type: ContentType::None,
            window_geometry: None,
            z_ordered_children: Vec::new(),
            alpha_multiplier: 1.0,
            is_display_p3: false,
            metadata: None,
            pixels: Vec::new(),
            has_buffer: false,
            vram_resident: false,
            video_active: false,
            last_frame_seq: 0,
        }
    }

    /// Logical width and height in surface coordinates.
    pub fn logical_size(&self) -> (i32, i32) {
        if let Some(dst) = self.viewport_state.and_then(|vp| vp.dst)
            && dst.w > 0
            && dst.h > 0
        {
            return (dst.w, dst.h);
        }
        if let Some(src) = self.viewport_state.and_then(|vp| vp.src)
            && src.size.w > 0.0
            && src.size.h > 0.0
        {
            return (
                src.size.w.round().max(1.0) as i32,
                src.size.h.round().max(1.0) as i32,
            );
        }
        if let Some(meta) = self.metadata {
            let scale = self.buffer_scale.max(1);
            let (raw_w, raw_h) = if transform_swaps_axes(self.buffer_transform) {
                (meta.height, meta.width)
            } else {
                (meta.width, meta.height)
            };
            return ((raw_w + scale - 1) / scale, (raw_h + scale - 1) / scale);
        }
        if let Some(wg) = self.window_geometry
            && wg.size.w > 0
            && wg.size.h > 0
        {
            return (wg.size.w, wg.size.h);
        }
        if let Some(TrackedRole::Popup { width, height, .. }) = self.role
            && width > 0
            && height > 0
        {
            return (width, height);
        }
        (0, 0)
    }

    /// Computes normalized source UV crop rectangle `(u0, v0, u1, v1)` honoring
    /// `wp_viewport.set_source` when present.
    pub fn source_uv_rect(&self) -> (f32, f32, f32, f32) {
        let Some(meta) = self.metadata else {
            return (0.0, 0.0, 1.0, 1.0);
        };
        let Some(src) = self.viewport_state.and_then(|vp| vp.src) else {
            return (0.0, 0.0, 1.0, 1.0);
        };
        let scale = f64::from(self.buffer_scale.max(1));
        let (raw_w, raw_h) = if transform_swaps_axes(self.buffer_transform) {
            (meta.height, meta.width)
        } else {
            (meta.width, meta.height)
        };
        let full_w = f64::from(raw_w.max(1)) / scale;
        let full_h = f64::from(raw_h.max(1)) / scale;
        let u0 = (src.loc.x / full_w).clamp(0.0, 1.0) as f32;
        let v0 = (src.loc.y / full_h).clamp(0.0, 1.0) as f32;
        let u1 = ((src.loc.x + src.size.w) / full_w).clamp(u0 as f64, 1.0) as f32;
        let v1 = ((src.loc.y + src.size.h) / full_h).clamp(v0 as f64, 1.0) as f32;
        (u0, v0, u1, v1)
    }

    /// Returns `true` when this surface is guaranteed opaque across its entire
    /// logical rectangle (either `Xrgb8888` format or an explicit
    /// `wl_surface.set_opaque_region` covering `(0, 0, logical_w, logical_h)`).
    pub fn is_opaque(&self) -> bool {
        if self.alpha_multiplier < 1.0 {
            return false;
        }
        if self
            .metadata
            .is_some_and(|m| m.format == BufferFormat::Xrgb8888)
        {
            return true;
        }
        let (lw, lh) = self.logical_size();
        if lw <= 0 || lh <= 0 {
            return false;
        }
        self.opaque_region
            .as_ref()
            .is_some_and(|region| region.covers_rect(Rectangle::new(0, 0, lw, lh)))
    }

    /// Tight BGRA byte stride (`width * 4`).
    #[inline]
    pub fn tight_stride(&self) -> usize {
        self.metadata.map_or(0, |m| (m.width as usize) * 4)
    }
}

/// Outcome of applying a `SurfaceRequestPayload::Commit`.
#[derive(Debug, Default)]
pub struct CommitOutcome {
    pub needs_initial_toplevel_configure: bool,
    pub popup_configure: Option<PopupConfigure>,
    pub single_pixel_updated: bool,
    pub toplevels_changed: bool,
    pub buffer_detached: bool,
    pub auto_activated_toplevel: Option<SurfaceKey>,
}

/// Computes an initial popup geometry inside `(stage_w, stage_h)` from an
/// `XdgPositioner` (Wayland `xdg_positioner` anchor + gravity + offset +
/// slide/flip clamping).
pub fn compute_popup_configure(
    surface_id: WlSurfaceId,
    serial: u32,
    positioner: &XdgPositioner,
    stage_w: i32,
    stage_h: i32,
    kind: PopupConfigureKind,
) -> PopupConfigure {
    let ar = positioner.anchor_rect;
    let ax = match positioner.anchor_edges {
        // Left, TopLeft, BottomLeft
        3 | 5 | 7 => ar.loc.x,
        // Right, TopRight, BottomRight
        4 | 6 | 8 => ar.loc.x.saturating_add(ar.size.w),
        // None, Top, Bottom -> horizontal center
        _ => ar.loc.x.saturating_add(ar.size.w / 2),
    };
    let ay = match positioner.anchor_edges {
        // Top, TopLeft, TopRight
        1 | 5 | 6 => ar.loc.y,
        // Bottom, BottomLeft, BottomRight
        2 | 7 | 8 => ar.loc.y.saturating_add(ar.size.h),
        // None, Left, Right -> vertical center
        _ => ar.loc.y.saturating_add(ar.size.h / 2),
    };

    let pw = positioner.width.max(1);
    let ph = positioner.height.max(1);
    let gx = match positioner.gravity {
        // Left, TopLeft, BottomLeft -> popup grows left from anchor
        3 | 5 | 7 => ax.saturating_sub(pw),
        // Right, TopRight, BottomRight -> popup grows right from anchor
        4 | 6 | 8 => ax,
        // Center
        _ => ax.saturating_sub(pw / 2),
    };
    let gy = match positioner.gravity {
        // Top, TopLeft, TopRight -> popup grows up from anchor
        1 | 5 | 6 => ay.saturating_sub(ph),
        // Bottom, BottomLeft, BottomRight -> popup grows down from anchor
        2 | 7 | 8 => ay,
        // Center
        _ => ay.saturating_sub(ph / 2),
    };

    let mut x = gx.saturating_add(positioner.offset.x);
    let mut y = gy.saturating_add(positioner.offset.y);

    if stage_w > 0 && pw <= stage_w {
        x = x.clamp(0, stage_w - pw);
    }
    if stage_h > 0 && ph <= stage_h {
        y = y.clamp(0, stage_h - ph);
    }

    PopupConfigure {
        surface_id,
        serial,
        position: Point { x, y },
        width: pw,
        height: ph,
        kind,
    }
}

/// Converts a 32-bit-per-channel Wayland `SinglePixelBuffer` into premultiplied
/// 8-bit `BGRA8888`.
#[inline]
fn single_pixel_to_bgra8(spb: SinglePixelBuffer) -> [u8; 4] {
    let r = (spb.r >> 24) as u8;
    let g = (spb.g >> 24) as u8;
    let b = (spb.b >> 24) as u8;
    let a = (spb.a >> 24) as u8;
    [b, g, r, a]
}

/// Stores all remote Wayland surfaces and computes compositing / hit-test state.
#[derive(Default)]
pub struct SurfaceStore {
    surfaces: BTreeMap<SurfaceKey, SurfaceRecord>,
    active_toplevel: Option<SurfaceKey>,
    total_pixel_bytes: usize,
}

impl SurfaceStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.surfaces.clear();
        self.active_toplevel = None;
        self.total_pixel_bytes = 0;
    }

    #[inline]
    pub fn total_pixel_bytes(&self) -> usize {
        self.total_pixel_bytes
    }

    #[inline]
    pub fn surface_count(&self) -> usize {
        self.surfaces.len()
    }

    #[inline]
    pub fn get(&self, key: SurfaceKey) -> Option<&SurfaceRecord> {
        self.surfaces.get(&key)
    }

    #[inline]
    pub fn get_mut(&mut self, key: SurfaceKey) -> Option<&mut SurfaceRecord> {
        self.surfaces.get_mut(&key)
    }

    pub fn ensure_surface(&mut self, key: SurfaceKey) -> Result<&mut SurfaceRecord> {
        if !self.surfaces.contains_key(&key) && self.surfaces.len() >= MAX_SURFACES {
            bail!("Surface count limit ({MAX_SURFACES}) exceeded.");
        }
        Ok(self
            .surfaces
            .entry(key)
            .or_insert_with(|| SurfaceRecord::new(key)))
    }

    /// Allocates or resizes `key`'s tight BGRA CPU pixel buffer while enforcing
    /// [`MAX_TOTAL_PIXEL_BYTES`].
    pub fn ensure_pixel_buffer(
        &mut self,
        key: SurfaceKey,
        meta: BufferMetadata,
    ) -> Result<(bool, usize)> {
        meta.validate()?;
        let tight_stride = (meta.width as usize)
            .checked_mul(4)
            .context("Surface row byte width overflow.")?;
        let byte_len = tight_stride
            .checked_mul(meta.height as usize)
            .context("Surface pixel buffer byte length overflow.")?;

        let (prev_bytes, size_changed) = {
            let surf = self.ensure_surface(key)?;
            let changed = surf
                .metadata
                .is_none_or(|prev| prev.width != meta.width || prev.height != meta.height)
                || surf.pixels.len() != byte_len;
            (surf.pixels.len(), changed)
        };

        let new_total = self
            .total_pixel_bytes
            .saturating_sub(prev_bytes)
            .checked_add(byte_len)
            .context("Aggregate surface pixel byte count overflow.")?;
        if new_total > MAX_TOTAL_PIXEL_BYTES {
            bail!(
                "Aggregate surface pixel bytes {new_total} exceeds limit {MAX_TOTAL_PIXEL_BYTES}."
            );
        }

        let surf = self.surfaces.get_mut(&key).expect("surface ensured above");
        if size_changed {
            surf.pixels.clear();
            surf.pixels.resize(byte_len, 0);
            self.total_pixel_bytes = new_total;
        }
        surf.metadata = Some(meta);
        surf.has_buffer = true;
        surf.vram_resident = false;
        Ok((size_changed, tight_stride))
    }

    /// Ensures `key` is registered as a VRAM-resident WebGPU surface with
    /// `meta`, reclaiming any previously allocated CPU pixel buffer (`0 B`
    /// WASM pixel RAM) and returning `true` when dimensions changed or the
    /// surface was not previously VRAM-resident.
    pub fn ensure_vram_surface(&mut self, key: SurfaceKey, meta: BufferMetadata) -> Result<bool> {
        meta.validate()?;
        let prev_bytes = {
            let surf = self.ensure_surface(key)?;
            surf.pixels.len()
        };
        let surf = self.surfaces.get_mut(&key).expect("surface ensured above");
        let changed = !surf.vram_resident
            || surf
                .metadata
                .is_none_or(|prev| prev.width != meta.width || prev.height != meta.height);
        if prev_bytes > 0 {
            surf.pixels = Vec::new();
            self.total_pixel_bytes = self.total_pixel_bytes.saturating_sub(prev_bytes);
        }
        surf.metadata = Some(meta);
        surf.has_buffer = true;
        surf.vram_resident = true;
        Ok(changed)
    }

    /// Marks every VRAM-resident surface as lost (for example after a WebGPU
    /// `device.lost` event) and returns their keys so the client can request
    /// full keyframes.
    pub fn mark_all_vram_lost(&mut self) -> Vec<SurfaceKey> {
        let mut lost = Vec::new();
        for (&key, surf) in &mut self.surfaces {
            if surf.vram_resident {
                surf.vram_resident = false;
                lost.push(key);
            }
        }
        lost
    }

    /// Releases `key`'s CPU pixel buffer (for example when switching to a
    /// resized WebCodecs video stream or detaching a buffer) and reclaims its
    /// [`Self::total_pixel_bytes`] accounting.
    pub fn clear_surface_pixels(&mut self, key: SurfaceKey) {
        if let Some(surf) = self.surfaces.get_mut(&key) {
            let prev = surf.pixels.len();
            if prev > 0 {
                surf.pixels = Vec::new();
                self.total_pixel_bytes = self.total_pixel_bytes.saturating_sub(prev);
            }
        }
    }

    /// Removes a surface and updates `active_toplevel` if the removed surface
    /// was active, returning `true` when the active toplevel changed.
    pub fn remove_surface(&mut self, key: SurfaceKey) -> bool {
        if let Some(removed) = self.surfaces.remove(&key) {
            self.total_pixel_bytes = self.total_pixel_bytes.saturating_sub(removed.pixels.len());
        }
        if self.active_toplevel == Some(key) {
            self.active_toplevel = self.first_toplevel_key();
            return true;
        }
        false
    }

    /// Removes all surfaces belonging to `client` and returns all removed keys
    /// plus whether `active_toplevel` changed.
    pub fn remove_client(&mut self, client: ClientId) -> (Vec<SurfaceKey>, bool) {
        let removed_keys: Vec<SurfaceKey> = self
            .surfaces
            .keys()
            .copied()
            .filter(|k| k.client == client)
            .collect();
        let mut active_changed = false;
        for key in &removed_keys {
            active_changed |= self.remove_surface(*key);
        }
        (removed_keys, active_changed)
    }

    #[inline]
    pub fn active_toplevel(&self) -> Option<SurfaceKey> {
        self.active_toplevel
    }

    /// Returns all currently tracked surface keys.
    pub fn all_keys(&self) -> Vec<SurfaceKey> {
        self.surfaces.keys().copied().collect()
    }

    /// Returns all currently tracked toplevel keys.
    pub fn toplevel_keys(&self) -> Vec<SurfaceKey> {
        self.surfaces
            .iter()
            .filter_map(|(&key, surf)| {
                matches!(surf.role, Some(TrackedRole::Toplevel { .. })).then_some(key)
            })
            .collect()
    }

    pub fn set_active_toplevel(&mut self, key: SurfaceKey) -> bool {
        if matches!(
            self.surfaces.get(&key).and_then(|s| s.role.as_ref()),
            Some(TrackedRole::Toplevel { .. })
        ) {
            let changed = self.active_toplevel != Some(key);
            self.active_toplevel = Some(key);
            return changed;
        }
        false
    }

    fn first_toplevel_key(&self) -> Option<SurfaceKey> {
        self.surfaces.iter().find_map(|(&key, surf)| {
            matches!(surf.role, Some(TrackedRole::Toplevel { .. })).then_some(key)
        })
    }

    /// Applies an incoming `SurfaceState` commit.
    pub fn apply_commit(
        &mut self,
        client_surface: ClientSurface,
        state: SurfaceState,
        stage_w: i32,
        stage_h: i32,
        initial_sync_done: bool,
    ) -> Result<CommitOutcome> {
        let key = SurfaceKey::from_client_surface(client_surface);
        let mut outcome = CommitOutcome::default();

        let prev_active = self.active_toplevel;
        let mut promote_to_active = false;
        let mut single_pixel_bgra: Option<[u8; 4]> = None;
        let mut detach_buffer = false;

        {
            let surf = self.ensure_surface(key)?;
            surf.buffer_scale = state.buffer_scale.max(1);
            surf.buffer_transform = state.buffer_transform.unwrap_or(Transform::Normal);
            surf.opaque_region = state.opaque_region;
            surf.viewport_state = state.viewport_state;
            surf.content_type = state.content_type;
            surf.window_geometry = state.xdg_surface_state.and_then(|s| s.window_geometry);
            surf.z_ordered_children = state.z_ordered_children;
            surf.alpha_multiplier = state
                .alpha_multiplier
                .map_or(1.0, |m| (f64::from(m) / f64::from(u32::MAX)) as f32);
            surf.is_display_p3 = state
                .color_description
                .as_ref()
                .is_some_and(|c| c.image_description.is_display_p3_sdr());

            if let Some(role) = state.role {
                match role {
                    Role::XdgToplevel(XdgToplevelState {
                        title,
                        app_id,
                        parent,
                        ..
                    }) => {
                        let was_toplevel = matches!(surf.role, Some(TrackedRole::Toplevel { .. }));
                        let (prev_configured, prev_max, prev_fs) = match &surf.role {
                            Some(TrackedRole::Toplevel {
                                configured,
                                maximized,
                                fullscreen,
                                ..
                            }) => (*configured, *maximized, *fullscreen),
                            _ => (false, false, false),
                        };
                        let title_str = title.unwrap_or_default();
                        let app_id_str = app_id.unwrap_or_default();
                        let meta_changed = match &surf.role {
                            Some(TrackedRole::Toplevel {
                                title: pt,
                                app_id: pa,
                                ..
                            }) => *pt != title_str || *pa != app_id_str,
                            _ => true,
                        };
                        if !was_toplevel || meta_changed {
                            outcome.toplevels_changed = true;
                        }
                        if !prev_configured {
                            outcome.needs_initial_toplevel_configure = true;
                        }
                        if !was_toplevel {
                            // Auto-activate child/modal toplevels of the active
                            // window, or newly launched toplevels after initial
                            // sync so dialogs and new apps appear immediately.
                            let is_child_of_active = prev_active
                                .is_some_and(|act| parent == Some(act.to_client_surface()));
                            if prev_active.is_none() || is_child_of_active || initial_sync_done {
                                promote_to_active = true;
                            }
                        }
                        surf.role = Some(TrackedRole::Toplevel {
                            title: title_str,
                            app_id: app_id_str,
                            parent,
                            configured: true,
                            maximized: prev_max,
                            fullscreen: prev_fs,
                        });
                    },
                    Role::XdgPopup(XdgPopupState {
                        parent_surface_id,
                        positioner,
                        ..
                    }) => {
                        let already_configured = matches!(
                            surf.role,
                            Some(TrackedRole::Popup {
                                configured: true,
                                ..
                            })
                        );
                        let cfg = compute_popup_configure(
                            client_surface.surface,
                            0,
                            &positioner,
                            stage_w,
                            stage_h,
                            PopupConfigureKind::Initial,
                        );
                        if !already_configured {
                            outcome.popup_configure = Some(cfg);
                        }
                        surf.role = Some(TrackedRole::Popup {
                            parent: parent_surface_id,
                            position: cfg.position,
                            width: cfg.width,
                            height: cfg.height,
                            configured: true,
                        });
                    },
                    Role::SubSurface(sub) => {
                        surf.role = Some(TrackedRole::SubSurface {
                            parent: sub.parent,
                            location: sub.location,
                        });
                    },
                    Role::Cursor(hotspot) => {
                        surf.role = Some(TrackedRole::Cursor { hotspot });
                    },
                }
            }

            if let Some(buf) = state.buffer {
                match buf {
                    BufferAssignment::Removed => {
                        surf.has_buffer = false;
                        surf.vram_resident = false;
                        surf.video_active = false;
                        surf.metadata = None;
                        detach_buffer = true;
                        outcome.buffer_detached = true;
                    },
                    BufferAssignment::SinglePixel(spb) => {
                        single_pixel_bgra = Some(single_pixel_to_bgra8(spb));
                    },
                    BufferAssignment::New(_)
                    | BufferAssignment::LocalShm(_)
                    | BufferAssignment::LocalDmabuf(_) => {},
                }
            }
        }

        if detach_buffer {
            self.clear_surface_pixels(key);
        } else if let Some(bgra) = single_pixel_bgra {
            let meta = BufferMetadata {
                width: 1,
                height: 1,
                stride: 4,
                format: if bgra[3] == 0xFF {
                    BufferFormat::Xrgb8888
                } else {
                    BufferFormat::Argb8888
                },
            };
            self.ensure_pixel_buffer(key, meta)?;
            let surf = self.surfaces.get_mut(&key).expect("surface ensured above");
            surf.pixels.copy_from_slice(&bgra);
            surf.video_active = false;
            outcome.single_pixel_updated = true;
        }

        if promote_to_active {
            if self.active_toplevel != Some(key) {
                self.active_toplevel = Some(key);
                outcome.toplevels_changed = true;
                outcome.auto_activated_toplevel = Some(key);
            }
        } else if self.active_toplevel.is_none()
            && matches!(
                self.surfaces.get(&key).and_then(|s| s.role.as_ref()),
                Some(TrackedRole::Toplevel { .. })
            )
        {
            self.active_toplevel = Some(key);
            outcome.toplevels_changed = true;
            outcome.auto_activated_toplevel = Some(key);
        }

        Ok(outcome)
    }

    pub fn update_toplevel_metadata(
        &mut self,
        key: SurfaceKey,
        title: Option<String>,
        app_id: Option<String>,
    ) -> bool {
        let Some(surf) = self.surfaces.get_mut(&key) else {
            return false;
        };
        if let Some(TrackedRole::Toplevel {
            title: cur_title,
            app_id: cur_app,
            ..
        }) = &mut surf.role
        {
            let mut changed = false;
            if let Some(t) = title
                && *cur_title != t
            {
                *cur_title = t;
                changed = true;
            }
            if let Some(a) = app_id
                && *cur_app != a
            {
                *cur_app = a;
                changed = true;
            }
            return changed;
        }
        false
    }

    pub fn set_toplevel_state(&mut self, key: SurfaceKey, maximized: bool, fullscreen: bool) {
        if let Some(surf) = self.surfaces.get_mut(&key)
            && let Some(TrackedRole::Toplevel {
                maximized: m,
                fullscreen: f,
                ..
            }) = &mut surf.role
        {
            *m = maximized;
            *f = fullscreen;
        }
    }

    pub fn set_popup_geometry(&mut self, key: SurfaceKey, cfg: PopupConfigure) {
        if let Some(surf) = self.surfaces.get_mut(&key)
            && let Some(TrackedRole::Popup {
                position,
                width,
                height,
                configured,
                ..
            }) = &mut surf.role
        {
            *position = cfg.position;
            *width = cfg.width;
            *height = cfg.height;
            *configured = true;
        }
    }

    /// Lists all mapped rootless toplevel windows for the browser tab bar.
    pub fn toplevel_summaries(&self) -> Vec<ToplevelSummary> {
        let mut out = Vec::new();
        for (&key, surf) in &self.surfaces {
            if let Some(TrackedRole::Toplevel {
                title,
                app_id,
                maximized,
                fullscreen,
                ..
            }) = &surf.role
            {
                out.push(ToplevelSummary {
                    client_id: key.client.0.to_string(),
                    surface_id: key.surface.0.to_string(),
                    title: if title.is_empty() {
                        if app_id.is_empty() {
                            format!("Window {}", key.surface.0)
                        } else {
                            app_id.clone()
                        }
                    } else {
                        title.clone()
                    },
                    app_id: app_id.clone(),
                    active: self.active_toplevel == Some(key),
                    maximized: *maximized,
                    fullscreen: *fullscreen,
                });
            }
        }
        out
    }

    /// Computes back-to-front compositing layers for the active rootless
    /// toplevel (including its subsurface tree and anchored popups).
    pub fn composite_layers(&self) -> Vec<CompositeLayer> {
        let Some(root_key) = self.active_toplevel else {
            return Vec::new();
        };
        let mut layers = Vec::new();
        let (root_ox, root_oy) = self
            .surfaces
            .get(&root_key)
            .and_then(|s| s.window_geometry)
            .map_or((0, 0), |wg| (-wg.loc.x, -wg.loc.y));
        self.collect_surface_tree(root_key, root_ox, root_oy, false, 0, &mut layers);

        // Append mapped popups belonging to the active toplevel (or chained
        // popups) anchored in their parent's window-geometry coordinate space.
        let mut popup_origins: BTreeMap<WlSurfaceId, (i32, i32)> = BTreeMap::new();
        popup_origins.insert(root_key.surface, (0, 0));
        loop {
            let mut progressed = false;
            for (&key, surf) in &self.surfaces {
                if key.client != root_key.client || popup_origins.contains_key(&key.surface) {
                    continue;
                }
                if let Some(TrackedRole::Popup {
                    parent, position, ..
                }) = &surf.role
                    && let Some(&(px, py)) = popup_origins.get(parent)
                {
                    let wg_off = surf
                        .window_geometry
                        .map_or((0, 0), |wg| (-wg.loc.x, -wg.loc.y));
                    let ox = px.saturating_add(position.x).saturating_add(wg_off.0);
                    let oy = py.saturating_add(position.y).saturating_add(wg_off.1);
                    let wg_stage_origin =
                        (px.saturating_add(position.x), py.saturating_add(position.y));
                    popup_origins.insert(key.surface, wg_stage_origin);
                    self.collect_surface_tree(key, ox, oy, true, 0, &mut layers);
                    progressed = true;
                }
            }
            if !progressed {
                break;
            }
        }

        layers
    }

    fn collect_surface_tree(
        &self,
        key: SurfaceKey,
        origin_x: i32,
        origin_y: i32,
        is_popup: bool,
        depth: usize,
        out: &mut Vec<CompositeLayer>,
    ) {
        if depth > 16 {
            return;
        }
        let Some(surf) = self.surfaces.get(&key) else {
            return;
        };
        if surf.z_ordered_children.is_empty() {
            self.push_layer(surf, origin_x, origin_y, is_popup, out);
            return;
        }
        let mut emitted_self = false;
        for child in &surf.z_ordered_children {
            if child.id == key.surface {
                self.push_layer(surf, origin_x, origin_y, is_popup, out);
                emitted_self = true;
            } else {
                let child_key = SurfaceKey::new(key.client, child.id);
                let cx = origin_x.saturating_add(child.position.x);
                let cy = origin_y.saturating_add(child.position.y);
                self.collect_surface_tree(child_key, cx, cy, is_popup, depth + 1, out);
            }
        }
        if !emitted_self {
            self.push_layer(surf, origin_x, origin_y, is_popup, out);
        }
    }

    fn push_layer(
        &self,
        surf: &SurfaceRecord,
        x: i32,
        y: i32,
        is_popup: bool,
        out: &mut Vec<CompositeLayer>,
    ) {
        if !surf.has_buffer && !surf.video_active {
            return;
        }
        let (lw, lh) = surf.logical_size();
        if lw <= 0 || lh <= 0 {
            return;
        }
        let (bw, bh) = surf.metadata.map_or((lw as u32, lh as u32), |m| {
            (m.width as u32, m.height as u32)
        });
        let (u0, v0, u1, v1) = surf.source_uv_rect();
        out.push(CompositeLayer {
            client_id: surf.key.client.0.to_string(),
            surface_id: surf.key.surface.0.to_string(),
            x,
            y,
            width: lw,
            height: lh,
            buf_width: bw,
            buf_height: bh,
            opaque: surf.is_opaque(),
            alpha_multiplier: surf.alpha_multiplier,
            is_popup,
            u0,
            v0,
            u1,
            v1,
            transform: transform_to_u8(surf.buffer_transform),
            color_space: if surf.is_display_p3 {
                "display-p3".to_string()
            } else {
                "srgb".to_string()
            },
        });
    }

    /// Hit-tests stage logical coordinates `(x, y)` against the active
    /// compositing tree from top-most to bottom-most, returning the hit
    /// `(WlSurfaceId, local_x, local_y, is_popup)`.
    pub fn hit_test(&self, x: f64, y: f64) -> Option<(WlSurfaceId, f64, f64, bool)> {
        let layers = self.composite_layers();
        for layer in layers.iter().rev() {
            let lx = x - f64::from(layer.x);
            let ly = y - f64::from(layer.y);
            if lx >= 0.0 && ly >= 0.0 && lx < f64::from(layer.width) && ly < f64::from(layer.height)
            {
                let sid = layer.surface_id.parse::<u64>().ok()?;
                return Some((WlSurfaceId(sid), lx, ly, layer.is_popup));
            }
        }
        self.active_toplevel.map(|k| {
            let (ox, oy) = self
                .surfaces
                .get(&k)
                .and_then(|s| s.window_geometry)
                .map_or((0.0, 0.0), |wg| (f64::from(wg.loc.x), f64::from(wg.loc.y)));
            (k.surface, (x + ox).max(0.0), (y + oy).max(0.0), false)
        })
    }

    /// Returns the active popup surface IDs for the active toplevel (used to
    /// dismiss grab popups when clicking outside).
    pub fn active_popups(&self) -> Vec<SurfaceKey> {
        let Some(root_key) = self.active_toplevel else {
            return Vec::new();
        };
        self.surfaces
            .iter()
            .filter_map(|(&key, surf)| {
                (key.client == root_key.client
                    && matches!(surf.role, Some(TrackedRole::Popup { .. })))
                .then_some(key)
            })
            .collect()
    }

    /// Returns `(buf_w, buf_h, logical_w, logical_h, scale, pixels)` for a
    /// custom cursor surface if it currently has a decoded pixel buffer.
    pub fn cursor_surface_pixels(
        &self,
        key: SurfaceKey,
    ) -> Option<(u32, u32, i32, i32, i32, &[u8])> {
        let surf = self.surfaces.get(&key)?;
        let meta = surf.metadata?;
        if surf.pixels.is_empty() {
            return None;
        }
        let (lw, lh) = surf.logical_size();
        Some((
            meta.width as u32,
            meta.height as u32,
            lw.max(1),
            lh.max(1),
            surf.buffer_scale.max(1),
            &surf.pixels,
        ))
    }

    /// Computes a clamped logical `Size<i32>` for initial toplevel configures.
    pub fn initial_configure_size(stage_w: i32, stage_h: i32) -> Size<i32> {
        Size {
            w: stage_w.max(320),
            h: stage_h.max(240),
        }
    }
}

#[cfg(test)]
#[path = "surface_tests.rs"]
mod tests;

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

//! Remote Wayland surface, toplevel, subsurface, popup, cursor, and BGRA pixel
//! backing-store state machine.

use std::collections::BTreeMap;
use std::collections::BTreeSet;

use anyhow::Context;
use anyhow::Result;
use anyhow::bail;
use serde_derive::Deserialize;
use serde_derive::Serialize;
use speshka::format::BufferFormat;
use speshka::format::BufferMetadata;
use wprs_proto::serialization::ClientId;
use wprs_proto::serialization::geometry::Point;
use wprs_proto::serialization::geometry::Rectangle;
use wprs_proto::serialization::geometry::Size;
use wprs_proto::serialization::wayland::BufferAssignment;
use wprs_proto::serialization::wayland::ClientSurface;
use wprs_proto::serialization::wayland::CursorImage;
use wprs_proto::serialization::wayland::CursorImageStatus;
use wprs_proto::serialization::wayland::Role;
use wprs_proto::serialization::wayland::SubsurfacePosition;
use wprs_proto::serialization::wayland::SurfaceState;
use wprs_proto::serialization::wayland::WlSurfaceId;
use wprs_proto::serialization::xdg_shell::FullscreenState;
use wprs_proto::serialization::xdg_shell::PopupConfigure;
use wprs_proto::serialization::xdg_shell::PopupConfigureKind;
use wprs_proto::serialization::xdg_shell::ToplevelRequestPayload;
use wprs_proto::serialization::xdg_shell::XdgPositioner;

/// Maximum per-surface BGRA pixel buffer allocation allowed in WASM memory
/// (128 MiB, covering an 8K 32-bit surface while guarding against OOM).
const MAX_SURFACE_BUFFER_BYTES: usize = 128 * 1024 * 1024;

/// Maximum subsurface/popup tree traversal depth to prevent cycles or stack
/// exhaustion on malformed hierarchies.
const MAX_TREE_DEPTH: usize = 32;

/// Unique composite surface key `(client_id, surface_id)`.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct SurfaceKey {
    pub client_id: u64,
    pub surface_id: u64,
}

impl SurfaceKey {
    pub const fn new(client: ClientId, surface: WlSurfaceId) -> Self {
        Self {
            client_id: client.0,
            surface_id: surface.0,
        }
    }

    pub const fn from_client_surface(cs: ClientSurface) -> Self {
        Self {
            client_id: cs.client.0,
            surface_id: cs.surface.0,
        }
    }

    pub const fn client(self) -> ClientId {
        ClientId(self.client_id)
    }

    pub const fn surface(self) -> WlSurfaceId {
        WlSurfaceId(self.surface_id)
    }
}

/// Metadata tracked for an `xdg_toplevel` surface.
#[derive(Debug, Default, Clone)]
pub struct ToplevelMeta {
    pub title: String,
    pub app_id: String,
    pub parent: Option<SurfaceKey>,
    pub maximized: bool,
    pub fullscreen: bool,
    pub initial_configure_sent: bool,
}

/// Metadata tracked for a `wl_subsurface`.
#[derive(Debug, Copy, Clone)]
pub struct SubsurfaceMeta {
    pub parent: WlSurfaceId,
    pub location: Point<i32>,
    pub sync: bool,
}

/// Metadata tracked for an `xdg_popup` surface.
#[derive(Debug, Copy, Clone)]
pub struct PopupMeta {
    pub parent_surface_id: WlSurfaceId,
    pub positioner: XdgPositioner,
    pub position: Point<i32>,
    pub width: i32,
    pub height: i32,
    pub initial_configure_sent: bool,
    pub last_reposition_token: Option<u32>,
}

/// Simplified role tracked per remote Wayland surface.
#[derive(Debug, Clone)]
pub enum WebRole {
    Toplevel(ToplevelMeta),
    Subsurface(SubsurfaceMeta),
    Popup(PopupMeta),
    Cursor(Point<i32>),
}

/// One remote `wl_surface` and its tightly packed BGRA8 pixel backing store.
#[derive(Debug)]
pub struct WebSurface {
    pub key: SurfaceKey,
    pub role: Option<WebRole>,
    pub buffer_scale: i32,
    pub buffer_metadata: Option<BufferMetadata>,
    pub pixels: Vec<u8>,
    pub z_ordered_children: Vec<SubsurfacePosition>,
    pub window_geometry: Option<Rectangle<i32>>,
    pub viewport_dst: Option<Size<i32>>,
    pub alpha_multiplier: Option<u32>,
    pub mapped: bool,
}

impl WebSurface {
    fn new(key: SurfaceKey) -> Self {
        Self {
            key,
            role: None,
            buffer_scale: 1,
            buffer_metadata: None,
            pixels: Vec::new(),
            z_ordered_children: Vec::new(),
            window_geometry: None,
            viewport_dst: None,
            alpha_multiplier: None,
            mapped: false,
        }
    }

    /// Logical width and height in CSS/Wayland surface coordinates.
    pub fn logical_size(&self) -> (u32, u32) {
        if let Some(dst) = self.viewport_dst
            && dst.w > 0
            && dst.h > 0
        {
            return (dst.w as u32, dst.h as u32);
        }
        if let Some(meta) = self.buffer_metadata
            && meta.width > 0
            && meta.height > 0
        {
            let scale = self.buffer_scale.max(1) as u32;
            return (
                (meta.width as u32).div_ceil(scale),
                (meta.height as u32).div_ceil(scale),
            );
        }
        (0, 0)
    }

    /// Ensures `self.pixels` is allocated to tightly packed `width * height * 4`
    /// BGRA bytes for `metadata`, returning the tightly packed row stride.
    pub fn ensure_pixel_buffer(&mut self, metadata: BufferMetadata) -> Result<usize> {
        let _ = metadata.validate().context("Invalid surface metadata.")?;
        let width = metadata.width as usize;
        let height = metadata.height as usize;
        let stride = width
            .checked_mul(4)
            .context("Surface pixel stride overflow.")?;
        let byte_len = height
            .checked_mul(stride)
            .context("Surface pixel buffer size overflow.")?;
        if byte_len > MAX_SURFACE_BUFFER_BYTES {
            bail!("Surface pixel buffer size {byte_len} exceeds limit {MAX_SURFACE_BUFFER_BYTES}.");
        }
        let needs_realloc = self
            .buffer_metadata
            .is_none_or(|m| m.width != metadata.width || m.height != metadata.height)
            || self.pixels.len() != byte_len;
        if needs_realloc {
            self.pixels.clear();
            self.pixels.resize(byte_len, 0);
        }
        self.buffer_metadata = Some(BufferMetadata {
            width: metadata.width,
            height: metadata.height,
            stride: stride as i32,
            format: metadata.format,
        });
        self.mapped = true;
        Ok(stride)
    }

    /// Returns `true` when `self` has a matching pixel buffer for incremental
    /// updates matching `metadata`.
    pub fn matches_incremental(&self, metadata: BufferMetadata) -> bool {
        let Some(existing) = self.buffer_metadata else {
            return false;
        };
        if existing.width != metadata.width
            || existing.height != metadata.height
            || existing.format != metadata.format
        {
            return false;
        }
        let expected_len = (metadata.width as usize)
            .saturating_mul(metadata.height as usize)
            .saturating_mul(4);
        self.pixels.len() == expected_len
    }
}

/// Summary of one mapped rootless toplevel for the browser top bar.
#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct ToplevelSummary {
    pub client_id: String,
    pub surface_id: String,
    pub title: String,
    pub app_id: String,
    pub width: u32,
    pub height: u32,
    pub active: bool,
    pub fullscreen: bool,
    pub maximized: bool,
}

/// One composited surface layer in bottom-to-top render order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompositeLayer {
    pub client_id: String,
    pub surface_id: String,
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
    pub buffer_width: u32,
    pub buffer_height: u32,
    pub opaque: bool,
    pub alpha: f64,
    pub is_popup: bool,
}

/// Result of committing a [`SurfaceState`] into [`SurfaceStore`].
#[derive(Debug, Default)]
pub struct CommitOutcome {
    pub needs_initial_toplevel_configure: bool,
    pub popup_configure: Option<PopupConfigure>,
    pub single_pixel_updated: bool,
    pub unmapped: bool,
    pub scene_changed: bool,
}

/// Computes popup `(x, y)` relative to its parent surface from `xdg_positioner`
/// rules, clamping within `(viewport_w, viewport_h)` when positive.
pub fn compute_popup_position(pos: &XdgPositioner, viewport_w: u32, viewport_h: u32) -> Point<i32> {
    let ar = pos.anchor_rect;
    // xdg_positioner::Anchor: 0=None, 1=Top, 2=Bottom, 3=Left, 4=Right,
    // 5=TopLeft, 6=BottomLeft, 7=TopRight, 8=BottomRight.
    let anchor_x = match pos.anchor_edges {
        3 | 5 | 6 => ar.loc.x,
        4 | 7 | 8 => ar.loc.x.saturating_add(ar.size.w),
        _ => ar.loc.x.saturating_add(ar.size.w / 2),
    };
    let anchor_y = match pos.anchor_edges {
        1 | 5 | 7 => ar.loc.y,
        2 | 6 | 8 => ar.loc.y.saturating_add(ar.size.h),
        _ => ar.loc.y.saturating_add(ar.size.h / 2),
    };

    // xdg_positioner::Gravity: same enum discriminants.
    let mut x = match pos.gravity {
        3 | 5 | 6 => anchor_x.saturating_sub(pos.width),
        4 | 7 | 8 => anchor_x,
        _ => anchor_x.saturating_sub(pos.width / 2),
    };
    let mut y = match pos.gravity {
        1 | 5 | 7 => anchor_y.saturating_sub(pos.height),
        2 | 6 | 8 => anchor_y,
        _ => anchor_y.saturating_sub(pos.height / 2),
    };

    x = x.saturating_add(pos.offset.x);
    y = y.saturating_add(pos.offset.y);

    if viewport_w > 0 && pos.width > 0 {
        let max_x = (viewport_w as i32).saturating_sub(pos.width).max(0);
        x = x.clamp(0, max_x);
    }
    if viewport_h > 0 && pos.height > 0 {
        let max_y = (viewport_h as i32).saturating_sub(pos.height).max(0);
        y = y.clamp(0, max_y);
    }
    Point { x, y }
}

/// Tracks all remote Wayland surfaces, active toplevel focus, composite layers,
/// and current cursor state.
#[derive(Debug, Default)]
pub struct SurfaceStore {
    surfaces: BTreeMap<SurfaceKey, WebSurface>,
    active_toplevel: Option<SurfaceKey>,
    cursor: Option<CursorImage>,
    last_cursor_seq: u64,
}

impl SurfaceStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn get(&self, key: SurfaceKey) -> Option<&WebSurface> {
        self.surfaces.get(&key)
    }

    pub fn get_mut(&mut self, key: SurfaceKey) -> Option<&mut WebSurface> {
        self.surfaces.get_mut(&key)
    }

    pub fn ensure_surface(&mut self, key: SurfaceKey) -> &mut WebSurface {
        self.surfaces
            .entry(key)
            .or_insert_with(|| WebSurface::new(key))
    }

    pub fn active_toplevel(&self) -> Option<SurfaceKey> {
        self.active_toplevel
    }

    pub fn set_active_toplevel(&mut self, key: SurfaceKey) -> bool {
        let is_toplevel = self
            .surfaces
            .get(&key)
            .is_some_and(|s| matches!(s.role, Some(WebRole::Toplevel(_))));
        if !is_toplevel {
            return false;
        }
        let changed = self.active_toplevel != Some(key);
        self.active_toplevel = Some(key);
        changed
    }

    pub fn current_cursor(&self) -> Option<CursorImage> {
        self.cursor
    }

    /// Updates tracked cursor state if `image.seq >= last_cursor_seq`, returning
    /// `true` when accepted.
    pub fn update_cursor(&mut self, image: CursorImage) -> bool {
        if image.seq < self.last_cursor_seq {
            return false;
        }
        self.last_cursor_seq = image.seq;
        if let CursorImageStatus::Surface {
            client_surface,
            hotspot,
        } = image.status
        {
            let surf = self.ensure_surface(SurfaceKey::from_client_surface(client_surface));
            surf.role = Some(WebRole::Cursor(hotspot));
        }
        self.cursor = Some(image);
        true
    }

    /// Returns `(width, height, hotspot, pixels)` when the current cursor is a
    /// custom pixel surface with an attached buffer.
    pub fn active_cursor_surface_pixels(&self) -> Option<(u32, u32, Point<i32>, &[u8])> {
        let CursorImageStatus::Surface {
            client_surface,
            hotspot,
        } = self.cursor?.status
        else {
            return None;
        };
        let surf = self
            .surfaces
            .get(&SurfaceKey::from_client_surface(client_surface))?;
        let meta = surf.buffer_metadata?;
        if surf.pixels.is_empty() || meta.width <= 0 || meta.height <= 0 {
            return None;
        }
        Some((
            meta.width as u32,
            meta.height as u32,
            hotspot,
            surf.pixels.as_slice(),
        ))
    }

    /// Applies an incoming `SurfaceRequest::Commit`.
    pub fn apply_commit(
        &mut self,
        client_surface: ClientSurface,
        state: SurfaceState,
        viewport_w: u32,
        viewport_h: u32,
    ) -> CommitOutcome {
        let key = SurfaceKey::from_client_surface(client_surface);
        let mut outcome = CommitOutcome::default();

        let surf = self.ensure_surface(key);
        surf.buffer_scale = state.buffer_scale.max(1);
        surf.z_ordered_children = state.z_ordered_children;
        surf.window_geometry = state.xdg_surface_state.and_then(|x| x.window_geometry);
        surf.viewport_dst = state.viewport_state.and_then(|v| v.dst);
        surf.alpha_multiplier = state.alpha_multiplier;

        match state.role {
            Some(Role::XdgToplevel(tl)) => {
                let is_new = !matches!(surf.role, Some(WebRole::Toplevel(_)));
                let meta = match &mut surf.role {
                    Some(WebRole::Toplevel(existing)) => existing,
                    slot => {
                        *slot = Some(WebRole::Toplevel(ToplevelMeta::default()));
                        let Some(WebRole::Toplevel(existing)) = slot else {
                            unreachable!();
                        };
                        existing
                    },
                };
                if let Some(title) = tl.title
                    && meta.title != title
                {
                    meta.title = title;
                    outcome.scene_changed = true;
                }
                if let Some(app_id) = tl.app_id
                    && meta.app_id != app_id
                {
                    meta.app_id = app_id;
                    outcome.scene_changed = true;
                }
                meta.parent = tl.parent.map(SurfaceKey::from_client_surface);
                if let Some(maximized) = tl.maximized {
                    meta.maximized = maximized;
                }
                if let Some(fs) = tl.fullscreen {
                    meta.fullscreen = matches!(fs, FullscreenState::Set(_));
                }
                if is_new || !meta.initial_configure_sent {
                    meta.initial_configure_sent = true;
                    outcome.needs_initial_toplevel_configure = true;
                    outcome.scene_changed = true;
                }
            },
            Some(Role::SubSurface(sub)) => {
                surf.role = Some(WebRole::Subsurface(SubsurfaceMeta {
                    parent: sub.parent,
                    location: sub.location,
                    sync: sub.sync,
                }));
                outcome.scene_changed = true;
            },
            Some(Role::XdgPopup(popup)) => {
                let pos = compute_popup_position(&popup.positioner, viewport_w, viewport_h);
                let width = popup.positioner.width.max(1);
                let height = popup.positioner.height.max(1);
                let (send_initial, send_reposition) = match &mut surf.role {
                    Some(WebRole::Popup(existing)) => {
                        existing.parent_surface_id = popup.parent_surface_id;
                        existing.positioner = popup.positioner;
                        existing.position = pos;
                        existing.width = width;
                        existing.height = height;
                        let init = !existing.initial_configure_sent;
                        existing.initial_configure_sent = true;
                        let repo = popup
                            .reposition_token
                            .filter(|&tok| existing.last_reposition_token != Some(tok));
                        if repo.is_some() {
                            existing.last_reposition_token = repo;
                        }
                        (init, repo)
                    },
                    slot => {
                        *slot = Some(WebRole::Popup(PopupMeta {
                            parent_surface_id: popup.parent_surface_id,
                            positioner: popup.positioner,
                            position: pos,
                            width,
                            height,
                            initial_configure_sent: true,
                            last_reposition_token: popup.reposition_token,
                        }));
                        (true, None)
                    },
                };
                if send_initial {
                    outcome.popup_configure = Some(PopupConfigure {
                        surface_id: key.surface(),
                        position: pos,
                        width,
                        height,
                        kind: PopupConfigureKind::Initial,
                    });
                } else if let Some(token) = send_reposition {
                    outcome.popup_configure = Some(PopupConfigure {
                        surface_id: key.surface(),
                        position: pos,
                        width,
                        height,
                        kind: PopupConfigureKind::Reposition { token },
                    });
                }
                outcome.scene_changed = true;
            },
            Some(Role::Cursor(hotspot)) => {
                surf.role = Some(WebRole::Cursor(hotspot));
            },
            None => {},
        }

        match state.buffer {
            Some(BufferAssignment::SinglePixel(spb)) => {
                let (bgra, format) = spb.to_bgra8();
                surf.pixels.clear();
                surf.pixels.extend_from_slice(&bgra);
                surf.buffer_metadata = Some(BufferMetadata {
                    width: 1,
                    height: 1,
                    stride: 4,
                    format,
                });
                surf.mapped = true;
                outcome.single_pixel_updated = true;
                outcome.scene_changed = true;
            },
            Some(BufferAssignment::Removed) => {
                if surf.mapped {
                    outcome.unmapped = true;
                    outcome.scene_changed = true;
                }
                surf.mapped = false;
                surf.buffer_metadata = None;
                surf.pixels.clear();
            },
            Some(
                BufferAssignment::New(_)
                | BufferAssignment::LocalShm(_)
                | BufferAssignment::LocalDmabuf(_),
            )
            | None => {},
        }

        let is_toplevel = matches!(surf.role, Some(WebRole::Toplevel(_)));
        let is_mapped = surf.mapped;
        if is_toplevel
            && (self.active_toplevel.is_none() || (is_mapped && self.active_is_unmapped()))
        {
            self.active_toplevel = Some(key);
            outcome.scene_changed = true;
        }
        if outcome.unmapped && self.active_toplevel == Some(key) {
            self.pick_fallback_active_toplevel();
        }
        outcome
    }

    /// Applies an incoming `ToplevelRequestPayload`, returning
    /// `(scene_changed, needs_reconfigure)`.
    pub fn apply_toplevel_request(
        &mut self,
        client_surface: ClientSurface,
        payload: &ToplevelRequestPayload,
    ) -> (bool, bool) {
        let key = SurfaceKey::from_client_surface(client_surface);
        match payload {
            ToplevelRequestPayload::Destroyed => {
                let removed = self.destroy_surface(key);
                (removed, false)
            },
            ToplevelRequestPayload::SetMaximized => {
                if let Some(WebRole::Toplevel(tl)) =
                    self.surfaces.get_mut(&key).and_then(|s| s.role.as_mut())
                {
                    tl.maximized = true;
                    return (true, true);
                }
                (false, false)
            },
            ToplevelRequestPayload::UnsetMaximized => {
                if let Some(WebRole::Toplevel(tl)) =
                    self.surfaces.get_mut(&key).and_then(|s| s.role.as_mut())
                {
                    tl.maximized = false;
                    return (true, true);
                }
                (false, false)
            },
            ToplevelRequestPayload::SetFullscreen(_) => {
                if let Some(WebRole::Toplevel(tl)) =
                    self.surfaces.get_mut(&key).and_then(|s| s.role.as_mut())
                {
                    tl.fullscreen = true;
                    return (true, true);
                }
                (false, false)
            },
            ToplevelRequestPayload::UnsetFullscreen => {
                if let Some(WebRole::Toplevel(tl)) =
                    self.surfaces.get_mut(&key).and_then(|s| s.role.as_mut())
                {
                    tl.fullscreen = false;
                    return (true, true);
                }
                (false, false)
            },
            ToplevelRequestPayload::SetParent(parent) => {
                if let Some(WebRole::Toplevel(tl)) =
                    self.surfaces.get_mut(&key).and_then(|s| s.role.as_mut())
                {
                    tl.parent = parent.map(SurfaceKey::from_client_surface);
                    return (true, false);
                }
                (false, false)
            },
            ToplevelRequestPayload::SetMinimized
            | ToplevelRequestPayload::Move(_)
            | ToplevelRequestPayload::Resize(_)
            | ToplevelRequestPayload::ShowWindowMenu { .. }
            | ToplevelRequestPayload::SetTag(_)
            | ToplevelRequestPayload::SetDescription(_)
            | ToplevelRequestPayload::SetDialogHint(_)
            | ToplevelRequestPayload::SetSessionBinding(_) => (false, false),
        }
    }

    /// Removes a surface and updates `active_toplevel` if needed.
    pub fn destroy_surface(&mut self, key: SurfaceKey) -> bool {
        let removed = self.surfaces.remove(&key).is_some();
        if self.active_toplevel == Some(key) {
            self.pick_fallback_active_toplevel();
        }
        removed
    }

    /// Removes all surfaces owned by `client_id`.
    pub fn destroy_client(&mut self, client_id: ClientId) -> Vec<SurfaceKey> {
        let keys: Vec<SurfaceKey> = self
            .surfaces
            .keys()
            .copied()
            .filter(|k| k.client_id == client_id.0)
            .collect();
        for key in &keys {
            self.surfaces.remove(key);
        }
        if self
            .active_toplevel
            .is_some_and(|k| k.client_id == client_id.0)
        {
            self.pick_fallback_active_toplevel();
        }
        keys
    }

    /// Updates `active_toplevel` when a toplevel receives its first pixel frame.
    pub fn note_surface_mapped(&mut self, key: SurfaceKey) -> bool {
        let is_toplevel = self
            .surfaces
            .get(&key)
            .is_some_and(|s| matches!(s.role, Some(WebRole::Toplevel(_))));
        if is_toplevel && (self.active_toplevel.is_none() || self.active_is_unmapped()) {
            self.active_toplevel = Some(key);
            return true;
        }
        false
    }

    fn active_is_unmapped(&self) -> bool {
        self.active_toplevel
            .is_none_or(|k| !self.surfaces.get(&k).is_some_and(|s| s.mapped))
    }

    fn pick_fallback_active_toplevel(&mut self) {
        self.active_toplevel = self
            .surfaces
            .values()
            .find(|s| s.mapped && matches!(s.role, Some(WebRole::Toplevel(_))))
            .or_else(|| {
                self.surfaces
                    .values()
                    .find(|s| matches!(s.role, Some(WebRole::Toplevel(_))))
            })
            .map(|s| s.key);
    }

    /// Lists all mapped `xdg_toplevel` windows in deterministic order.
    pub fn toplevel_summaries(&self) -> Vec<ToplevelSummary> {
        let mut out = Vec::new();
        for surf in self.surfaces.values() {
            let Some(WebRole::Toplevel(tl)) = &surf.role else {
                continue;
            };
            if !surf.mapped {
                continue;
            }
            let (width, height) = surf.logical_size();
            let title = if !tl.title.is_empty() {
                tl.title.clone()
            } else if !tl.app_id.is_empty() {
                tl.app_id.clone()
            } else {
                format!("Window {}", surf.key.surface_id)
            };
            out.push(ToplevelSummary {
                client_id: surf.key.client_id.to_string(),
                surface_id: surf.key.surface_id.to_string(),
                title,
                app_id: tl.app_id.clone(),
                width,
                height,
                active: self.active_toplevel == Some(surf.key),
                fullscreen: tl.fullscreen,
                maximized: tl.maximized,
            });
        }
        out
    }

    /// Returns the number of mapped toplevel windows.
    pub fn mapped_toplevel_count(&self) -> usize {
        self.surfaces
            .values()
            .filter(|s| s.mapped && matches!(s.role, Some(WebRole::Toplevel(_))))
            .count()
    }

    /// Returns the IDs of all mapped popups currently attached to the active
    /// toplevel tree.
    pub fn active_popup_ids(&self) -> Vec<WlSurfaceId> {
        let Some(root) = self.active_toplevel else {
            return Vec::new();
        };
        let mut ids = Vec::new();
        for surf in self.surfaces.values() {
            if surf.key.client_id == root.client_id
                && matches!(surf.role, Some(WebRole::Popup(_)))
                && self.popup_offset_relative_to(surf.key, root).is_some()
            {
                ids.push(surf.key.surface());
            }
        }
        ids
    }

    fn popup_offset_relative_to(
        &self,
        popup_key: SurfaceKey,
        root: SurfaceKey,
    ) -> Option<Point<i32>> {
        let mut cur = popup_key;
        let mut total_x = 0i32;
        let mut total_y = 0i32;
        for _ in 0..MAX_TREE_DEPTH {
            if cur == root {
                return Some(Point {
                    x: total_x,
                    y: total_y,
                });
            }
            let surf = self.surfaces.get(&cur)?;
            match &surf.role {
                Some(WebRole::Popup(meta)) => {
                    total_x = total_x.saturating_add(meta.position.x);
                    total_y = total_y.saturating_add(meta.position.y);
                    cur = SurfaceKey {
                        client_id: cur.client_id,
                        surface_id: meta.parent_surface_id.0,
                    };
                },
                Some(WebRole::Subsurface(meta)) => {
                    total_x = total_x.saturating_add(meta.location.x);
                    total_y = total_y.saturating_add(meta.location.y);
                    cur = SurfaceKey {
                        client_id: cur.client_id,
                        surface_id: meta.parent.0,
                    };
                },
                _ => return None,
            }
        }
        None
    }

    fn emit_surface_tree(
        &self,
        key: SurfaceKey,
        origin_x: i32,
        origin_y: i32,
        is_popup: bool,
        depth: usize,
        visited: &mut BTreeSet<SurfaceKey>,
        out: &mut Vec<CompositeLayer>,
    ) {
        if depth >= MAX_TREE_DEPTH || !visited.insert(key) {
            return;
        }
        let Some(surf) = self.surfaces.get(&key) else {
            return;
        };

        let self_layer = |surf: &WebSurface| -> Option<CompositeLayer> {
            if !surf.mapped {
                return None;
            }
            let meta = surf.buffer_metadata?;
            let (width, height) = surf.logical_size();
            if width == 0 || height == 0 || meta.width <= 0 || meta.height <= 0 {
                return None;
            }
            let alpha = surf
                .alpha_multiplier
                .map_or(1.0, |m| f64::from(m) / f64::from(u32::MAX));
            Some(CompositeLayer {
                client_id: surf.key.client_id.to_string(),
                surface_id: surf.key.surface_id.to_string(),
                x: origin_x,
                y: origin_y,
                width,
                height,
                buffer_width: meta.width as u32,
                buffer_height: meta.height as u32,
                opaque: meta.format == BufferFormat::Xrgb8888,
                alpha,
                is_popup,
            })
        };

        let self_listed = surf
            .z_ordered_children
            .iter()
            .any(|c| c.id == key.surface());
        if !self_listed && let Some(layer) = self_layer(surf) {
            out.push(layer);
        }

        for child in &surf.z_ordered_children {
            if child.id == key.surface() {
                if let Some(layer) = self_layer(surf) {
                    out.push(layer);
                }
            } else {
                let child_key = SurfaceKey {
                    client_id: key.client_id,
                    surface_id: child.id.0,
                };
                self.emit_surface_tree(
                    child_key,
                    origin_x.saturating_add(child.position.x),
                    origin_y.saturating_add(child.position.y),
                    is_popup,
                    depth + 1,
                    visited,
                    out,
                );
            }
        }
    }

    /// Computes bottom-to-top composite layers for the active toplevel, its
    /// subsurfaces, and any mapped popups belonging to it.
    pub fn composite_layers(&self) -> Vec<CompositeLayer> {
        let Some(root) = self.active_toplevel else {
            return Vec::new();
        };
        let mut visited = BTreeSet::new();
        let mut layers = Vec::new();
        self.emit_surface_tree(root, 0, 0, false, 0, &mut visited, &mut layers);

        // Render mapped popups above the active toplevel tree.
        let mut popups: Vec<(SurfaceKey, Point<i32>)> = self
            .surfaces
            .values()
            .filter_map(|surf| {
                if surf.key.client_id != root.client_id
                    || !matches!(surf.role, Some(WebRole::Popup(_)))
                {
                    return None;
                }
                let offset = self.popup_offset_relative_to(surf.key, root)?;
                Some((surf.key, offset))
            })
            .collect();
        popups.sort_by_key(|(k, _)| k.surface_id);

        for (popup_key, offset) in popups {
            self.emit_surface_tree(
                popup_key,
                offset.x,
                offset.y,
                true,
                0,
                &mut visited,
                &mut layers,
            );
        }
        layers
    }

    /// Resolves a canvas logical `(x, y)` point to the topmost mapped surface
    /// layer and surface-local `(local_x, local_y)` coordinates.
    pub fn hit_test(&self, x: f64, y: f64) -> Option<(WlSurfaceId, f64, f64, bool)> {
        let layers = self.composite_layers();
        for layer in layers.iter().rev() {
            let lx = f64::from(layer.x);
            let ly = f64::from(layer.y);
            let lw = f64::from(layer.width);
            let lh = f64::from(layer.height);
            if x >= lx && x < lx + lw && y >= ly && y < ly + lh {
                let surface_id: u64 = layer.surface_id.parse().ok()?;
                return Some((WlSurfaceId(surface_id), x - lx, y - ly, layer.is_popup));
            }
        }
        // Fall back to the active toplevel if pointer is slightly outside bounds
        // (e.g. during canvas resize or fast drag).
        self.active_toplevel
            .map(|root| (root.surface(), x.max(0.0), y.max(0.0), false))
    }
}

#[cfg(test)]
#[path = "surface_tests.rs"]
mod tests;

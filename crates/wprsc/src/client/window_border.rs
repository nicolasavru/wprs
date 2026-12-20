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

//! Inset 4-strip click-through `wl_subsurface` border overlay for remote
//! `xdg_toplevel` windows in `wprsc`.

use std::collections::HashMap;
use std::mem;

use smithay_client_toolkit::reexports::protocols::wp::viewporter::client::wp_viewport::WpViewport;
use smithay_client_toolkit::reexports::protocols::wp::viewporter::client::wp_viewporter::WpViewporter;
use smithay_client_toolkit::compositor::CompositorState;
use smithay_client_toolkit::compositor::Region as SctkRegion;
use smithay_client_toolkit::compositor::Surface;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::QueueHandle;
use smithay_client_toolkit::reexports::client::backend::ObjectId as SctkObjectId;
use smithay_client_toolkit::reexports::client::protocol::wl_buffer::WlBuffer;
use smithay_client_toolkit::reexports::client::protocol::wl_output::Transform;
use smithay_client_toolkit::reexports::client::protocol::wl_shm;
use smithay_client_toolkit::reexports::client::protocol::wl_subcompositor::WlSubcompositor;
use smithay_client_toolkit::reexports::client::protocol::wl_subsurface::WlSubsurface;
use smithay_client_toolkit::reexports::client::protocol::wl_surface::WlSurface;
use smithay_client_toolkit::reexports::protocols::wp::single_pixel_buffer::v1::client::wp_single_pixel_buffer_manager_v1::WpSinglePixelBufferManagerV1;
use smithay_client_toolkit::shell::WaylandSurface;
use smithay_client_toolkit::shm::Shm;
use wprs_protocol::host_color::Rgba8;
use wprs_protocol::prelude::*;
use wprs_protocol::serialization::geometry::Point;
use wprs_protocol::serialization::geometry::Rectangle;
use wprs_protocol::serialization::geometry::Size;
use wprs_protocol::serialization::wayland::ViewportState;
use wprs_protocol::serialization::wayland::WlSurfaceId;

use crate::client::RemoteSurface;
use crate::client::RemoteXdgToplevel;
use crate::client::Role;
use crate::client::SinglePixelBufferData;
use crate::client::WprsClientState;
use crate::client::shm_pool::PortableRawPool;
use crate::client::smithay_handlers::SubSurfaceData;

/// Upper bound on a single pure-SHM border strip allocation (16 MiB) when the
/// host compositor lacks `wp_viewporter`.
const MAX_SHM_STRIP_BYTES: usize = 16 * 1024 * 1024;

/// Plans 4 strictly inset, pairwise non-overlapping border strip rectangles
/// `[top, bottom, left, right]` inside `rect` with logical pixel thickness
/// `width`.
///
/// - Top and bottom strips span the full width `rect.size.w`.
/// - Left and right strips span only the inner height between top and bottom so
///   translucent colors never double-blend at the four corners.
/// - Degenerate dimensions (`w <= 0`, `h <= 0`, `width == 0`, or coordinate
///   overflow) produce `[None; 4]`, and small windows clamp cleanly without
///   overlapping or negative sizes.
pub(crate) fn plan_border_strips(rect: Rectangle<i32>, width: u32) -> [Option<Rectangle<i32>>; 4] {
    let gw = rect.size.w;
    let gh = rect.size.h;
    if gw <= 0 || gh <= 0 || width == 0 {
        return [None; 4];
    }
    let gx = rect.loc.x;
    let gy = rect.loc.y;
    let (Some(x_end), Some(y_end)) = (gx.checked_add(gw), gy.checked_add(gh)) else {
        return [None; 4];
    };
    let w = width.min(i32::MAX as u32) as i32;

    let top_h = w.min(gh);
    let top = Some(Rectangle::new(gx, gy, gw, top_h));

    let bot_h = w.min(gh - top_h);
    let bottom = (bot_h > 0).then(|| Rectangle::new(gx, y_end - bot_h, gw, bot_h));

    let inner_h = gh - top_h - bot_h;
    let (left, right) = if inner_h > 0 {
        let inner_y = gy + top_h;
        let left_w = w.min(gw);
        let right_w = w.min(gw - left_w);
        (
            Some(Rectangle::new(gx, inner_y, left_w, inner_h)),
            (right_w > 0).then(|| Rectangle::new(x_end - right_w, inner_y, right_w, inner_h)),
        )
    } else {
        (None, None)
    };

    [top, bottom, left, right]
}

/// Computes a mapped surface's logical size from `wp_viewport` (when active) or
/// its committed buffer dimensions, `buffer_scale`, and `buffer_transform`.
pub(crate) fn compute_surface_logical_size(
    committed_buffer_size: Option<Size<i32>>,
    viewport_state: ViewportState,
    buffer_scale: i32,
    buffer_transform: Transform,
) -> Option<Size<i32>> {
    if let Some(dst) = viewport_state.dst
        && dst.w > 0
        && dst.h > 0
    {
        return Some(dst);
    }
    if let Some(src) = viewport_state.src
        && src.size.w.is_finite()
        && src.size.h.is_finite()
        && src.size.w > 0.0
        && src.size.h > 0.0
        && src.size.w <= i32::MAX as f64
        && src.size.h <= i32::MAX as f64
    {
        let w = src.size.w.round() as i32;
        let h = src.size.h.round() as i32;
        if w > 0 && h > 0 {
            return Some(Size { w, h });
        }
    }
    let buf_size = committed_buffer_size?;
    if buf_size.w <= 0 || buf_size.h <= 0 {
        return None;
    }
    let (oriented_w, oriented_h) = match buffer_transform {
        Transform::_90 | Transform::_270 | Transform::Flipped90 | Transform::Flipped270 => {
            (buf_size.h, buf_size.w)
        },
        _ => (buf_size.w, buf_size.h),
    };
    let scale = buffer_scale.max(1);
    let w = oriented_w / scale;
    let h = oriented_h / scale;
    (w > 0 && h > 0).then_some(Size { w, h })
}

/// Resolves the logical rectangle a toplevel's border should hug: explicit
/// `window_geometry` when set (hugging the visible frame inside CSD shadows),
/// falling back to `(0, 0, logical_w, logical_h)` from committed buffer /
/// viewport state.
pub(crate) fn effective_toplevel_border_rect(
    has_committed_buffer: bool,
    window_geometry: Option<Rectangle<i32>>,
    committed_buffer_size: Option<Size<i32>>,
    viewport_state: ViewportState,
    buffer_scale: i32,
    buffer_transform: Transform,
) -> Option<Rectangle<i32>> {
    if !has_committed_buffer {
        return None;
    }
    if let Some(geom) = window_geometry {
        return (geom.size.w > 0 && geom.size.h > 0).then_some(geom);
    }
    let size = compute_surface_logical_size(
        committed_buffer_size,
        viewport_state,
        buffer_scale,
        buffer_transform,
    )?;
    Some(Rectangle {
        loc: Point { x: 0, y: 0 },
        size,
    })
}

/// Borrowed host Wayland globals and resolved border settings passed when
/// syncing a toplevel's border overlay.
pub(crate) struct BorderSyncContext<'a> {
    pub(crate) color: Option<Rgba8>,
    pub(crate) width: u32,
    pub(crate) compositor: &'a CompositorState,
    pub(crate) subcompositor: &'a WlSubcompositor,
    pub(crate) shm: &'a Shm,
    pub(crate) viewporter: Option<&'a WpViewporter>,
    pub(crate) single_pixel_manager: Option<&'a WpSinglePixelBufferManagerV1>,
    pub(crate) qh: &'a QueueHandle<WprsClientState>,
}

fn fill_bgra8_pixels(dst: &mut [u8], bgra: [u8; 4]) {
    dst.as_chunks_mut::<4>().0.fill(bgra);
}

#[derive(Debug)]
struct OwnedWpViewport(WpViewport);

impl Drop for OwnedWpViewport {
    fn drop(&mut self) {
        self.0.destroy();
    }
}

#[derive(Debug)]
struct OwnedBorderSubsurface(WlSubsurface);

impl Drop for OwnedBorderSubsurface {
    fn drop(&mut self) {
        self.0.destroy();
    }
}

/// Host `wl_buffer` created for border strips (either via
/// `wp_single_pixel_buffer_v1` or `wl_shm`), reusing [`SinglePixelBufferData`]
/// to defer `wl_buffer.destroy()` until compositor `release` on swaps while
/// allowing immediate `destroy_now()` after strip `wl_surface.destroy()`.
#[derive(Debug)]
struct OwnedBorderWlBuffer(WlBuffer);

impl OwnedBorderWlBuffer {
    fn from_single_pixel(
        color: Rgba8,
        manager: &WpSinglePixelBufferManagerV1,
        qh: &QueueHandle<WprsClientState>,
    ) -> Self {
        let [r, g, b, a] = color.to_single_pixel_rgba32();
        let buffer = manager.create_u32_rgba_buffer(r, g, b, a, qh, SinglePixelBufferData::new());
        Self(buffer)
    }

    fn from_shm_pool(
        pool: &mut PortableRawPool,
        width: i32,
        height: i32,
        stride: i32,
        qh: &QueueHandle<WprsClientState>,
    ) -> Self {
        let buffer = pool.create_buffer(
            0,
            width,
            height,
            stride,
            wl_shm::Format::Argb8888,
            SinglePixelBufferData::new(),
            qh,
        );
        Self(buffer)
    }

    fn data(&self) -> &SinglePixelBufferData {
        self.0
            .data::<SinglePixelBufferData>()
            .expect("border WlBuffer must carry SinglePixelBufferData")
    }

    fn is_inactive(&self) -> bool {
        self.data().is_inactive()
    }

    fn attach_to(&self, surface: &WlSurface) {
        self.data().mark_active();
        surface.attach(Some(&self.0), 0, 0);
    }

    fn destroy_now(&self) {
        self.data().destroy_now(|| self.0.destroy());
    }
}

impl Drop for OwnedBorderWlBuffer {
    fn drop(&mut self) {
        self.data().on_drop(|| self.0.destroy());
    }
}

/// Per-strip SHM backing used only when the host compositor lacks
/// `wp_viewporter`.
#[derive(Debug)]
struct PureShmStripBuffer {
    buffer: OwnedBorderWlBuffer,
    pool: PortableRawPool,
    size: Size<i32>,
    color: Rgba8,
}

/// Retired SHM buffer held until after the replacement buffer has been attached
/// and committed to its strip surface.
#[derive(Debug)]
struct RetiredPureShm {
    _buffer: OwnedBorderWlBuffer,
    _pool: Option<PortableRawPool>,
}

impl PureShmStripBuffer {
    fn checked_byte_len(size: Size<i32>) -> Result<(i32, usize)> {
        if size.w <= 0 || size.h <= 0 {
            bail!("Invalid border strip dimensions {}x{}.", size.w, size.h);
        }
        let stride = size
            .w
            .checked_mul(4)
            .context(loc!(), "Border strip stride overflow.")?;
        let byte_len = (size.h as usize)
            .checked_mul(stride as usize)
            .filter(|&len| len <= MAX_SHM_STRIP_BYTES)
            .with_context(loc!(), || {
                format!(
                    "Border strip SHM size {}x{} exceeds {MAX_SHM_STRIP_BYTES} byte cap.",
                    size.w, size.h
                )
            })?;
        Ok((stride, byte_len))
    }

    fn new(
        size: Size<i32>,
        color: Rgba8,
        shm: &Shm,
        qh: &QueueHandle<WprsClientState>,
    ) -> Result<Self> {
        let (stride, byte_len) = Self::checked_byte_len(size)?;
        let mut pool = PortableRawPool::new(byte_len, shm).context(
            loc!(),
            "Failed to create wl_shm pool for window border strip.",
        )?;
        fill_bgra8_pixels(&mut pool.mmap()[..byte_len], color.to_premultiplied_bgra8());
        let buffer = OwnedBorderWlBuffer::from_shm_pool(&mut pool, size.w, size.h, stride, qh);
        Ok(Self {
            buffer,
            pool,
            size,
            color,
        })
    }

    fn prepare(
        &mut self,
        size: Size<i32>,
        color: Rgba8,
        shm: &Shm,
        qh: &QueueHandle<WprsClientState>,
    ) -> Result<Option<RetiredPureShm>> {
        if self.size == size && self.color == color {
            return Ok(None);
        }
        let (stride, byte_len) = Self::checked_byte_len(size)?;
        if self.buffer.is_inactive() {
            if byte_len > self.pool.len() {
                self.pool.resize(byte_len).context(
                    loc!(),
                    "Failed to resize wl_shm pool for window border strip.",
                )?;
            }
            fill_bgra8_pixels(
                &mut self.pool.mmap()[..byte_len],
                color.to_premultiplied_bgra8(),
            );
            let new_buf =
                OwnedBorderWlBuffer::from_shm_pool(&mut self.pool, size.w, size.h, stride, qh);
            let old_buf = mem::replace(&mut self.buffer, new_buf);
            self.size = size;
            self.color = color;
            return Ok(Some(RetiredPureShm {
                _buffer: old_buf,
                _pool: None,
            }));
        }
        let replacement = Self::new(size, color, shm, qh)?;
        let old = mem::replace(self, replacement);
        Ok(Some(RetiredPureShm {
            _buffer: old.buffer,
            _pool: Some(old.pool),
        }))
    }

    fn destroy_now(&mut self) {
        self.buffer.destroy_now();
    }
}

#[derive(Debug)]
enum BorderBacking {
    /// Shared 1x1 buffer scaled by per-strip `wp_viewport`: uses
    /// `wp_single_pixel_buffer_manager_v1` (`pool: None`, zero SHM) when
    /// available, or falls back to a 1x1 `wl_shm` `Argb8888` buffer
    /// (`pool: Some(_)`).
    Shared1x1 {
        color: Rgba8,
        buffer: OwnedBorderWlBuffer,
        pool: Option<PortableRawPool>,
    },
    /// Fallback when host lacks `wp_viewporter`: per-strip `wl_shm` pools.
    PureShm,
}

/// Retired shared backing kept alive until all 4 strips have attached and
/// committed their replacement buffer.
#[derive(Debug)]
struct RetiredSharedBacking {
    _buffer: OwnedBorderWlBuffer,
    _pool: Option<PortableRawPool>,
}

impl BorderBacking {
    fn create_1x1(
        color: Rgba8,
        ctx: &BorderSyncContext<'_>,
    ) -> Result<(OwnedBorderWlBuffer, Option<PortableRawPool>)> {
        if let Some(spb_mgr) = ctx.single_pixel_manager {
            return Ok((
                OwnedBorderWlBuffer::from_single_pixel(color, spb_mgr, ctx.qh),
                None,
            ));
        }
        let mut pool = PortableRawPool::new(4, ctx.shm).context(
            loc!(),
            "Failed to create 1x1 wl_shm pool for window border.",
        )?;
        pool.mmap()[..4].copy_from_slice(&color.to_premultiplied_bgra8());
        let buffer = OwnedBorderWlBuffer::from_shm_pool(&mut pool, 1, 1, 4, ctx.qh);
        Ok((buffer, Some(pool)))
    }

    fn new(color: Rgba8, ctx: &BorderSyncContext<'_>) -> Result<Self> {
        if ctx.viewporter.is_some() {
            let (buffer, pool) = Self::create_1x1(color, ctx)?;
            return Ok(Self::Shared1x1 {
                color,
                buffer,
                pool,
            });
        }
        Ok(Self::PureShm)
    }

    fn ensure_color(
        &mut self,
        color: Rgba8,
        ctx: &BorderSyncContext<'_>,
    ) -> Result<Option<RetiredSharedBacking>> {
        if let Self::Shared1x1 {
            color: cur,
            buffer,
            pool,
        } = self
            && *cur != color
        {
            let (new_buf, new_pool) = Self::create_1x1(color, ctx)?;
            let old_buf = mem::replace(buffer, new_buf);
            let old_pool = mem::replace(pool, new_pool);
            *cur = color;
            return Ok(Some(RetiredSharedBacking {
                _buffer: old_buf,
                _pool: old_pool,
            }));
        }
        Ok(None)
    }

    fn shared_buffer(&self) -> Option<&OwnedBorderWlBuffer> {
        match self {
            Self::Shared1x1 { buffer, .. } => Some(buffer),
            Self::PureShm => None,
        }
    }

    fn shared_color(&self) -> Option<Rgba8> {
        match self {
            Self::Shared1x1 { color, .. } => Some(*color),
            Self::PureShm => None,
        }
    }

    fn destroy_now(&mut self) {
        if let Self::Shared1x1 { buffer, .. } = self {
            buffer.destroy_now();
        }
    }
}

#[derive(Debug)]
struct BorderStrip {
    // Dropped in strict Wayland teardown order inside `WindowBorder::drop`:
    // `wp_viewport` -> `wl_subsurface` -> `wl_surface` -> `pure_shm`.
    viewport: Option<OwnedWpViewport>,
    subsurface: Option<OwnedBorderSubsurface>,
    surface: Option<Surface>,
    pure_shm: Option<PureShmStripBuffer>,
    committed_rect: Option<Rectangle<i32>>,
    committed_color: Option<Rgba8>,
}

impl BorderStrip {
    fn new(
        parent_surface: &WlSurface,
        empty_region: &SctkRegion,
        ctx: &BorderSyncContext<'_>,
    ) -> Result<Self> {
        let surface = Surface::new(ctx.compositor, ctx.qh).context(
            loc!(),
            "Failed to create wl_surface for window border strip.",
        )?;
        let wl_surface = surface.wl_surface();
        wl_surface.set_input_region(Some(empty_region.wl_region()));
        let subsurface =
            ctx.subcompositor
                .get_subsurface(wl_surface, parent_surface, ctx.qh, SubSurfaceData);
        subsurface.set_sync();
        let viewport = ctx
            .viewporter
            .map(|vp| OwnedWpViewport(vp.get_viewport(wl_surface, ctx.qh, ())));
        Ok(Self {
            viewport,
            subsurface: Some(OwnedBorderSubsurface(subsurface)),
            surface: Some(surface),
            pure_shm: None,
            committed_rect: None,
            committed_color: None,
        })
    }

    fn wl_surface(&self) -> &WlSurface {
        self.surface
            .as_ref()
            .expect("live BorderStrip must own its wl_surface")
            .wl_surface()
    }

    fn wl_subsurface(&self) -> &WlSubsurface {
        &self
            .subsurface
            .as_ref()
            .expect("live BorderStrip must own its wl_subsurface")
            .0
    }

    fn unmap(&mut self) -> bool {
        if self.committed_rect.is_none() {
            return false;
        }
        let wl_surface = self.wl_surface();
        wl_surface.attach(None, 0, 0);
        wl_surface.commit();
        self.committed_rect = None;
        self.committed_color = None;
        true
    }

    fn destroy_surface_objects(&mut self) {
        self.viewport = None;
        self.subsurface = None;
        self.surface = None;
    }

    fn destroy_pure_shm_now(&mut self) {
        if let Some(shm) = self.pure_shm.as_mut() {
            shm.destroy_now();
        }
        self.pure_shm = None;
    }
}

/// 4 click-through synchronized `wl_subsurface` border strips attached to a
/// single `RemoteXdgToplevel`.
///
/// Must be declared ahead of `local_window` in `RemoteXdgToplevel` so every
/// border `wp_viewport`, `wl_subsurface`, and `wl_surface` is destroyed
/// strictly before the parent `xdg_toplevel` / `wl_surface`.
#[derive(Debug)]
pub(crate) struct WindowBorder {
    strips: [BorderStrip; 4],
    backing: BorderBacking,
    last_z_anchor: Option<SctkObjectId>,
    z_order_dirty: bool,
    visible: bool,
}

impl WindowBorder {
    pub(crate) fn new(
        parent_surface: &WlSurface,
        color: Rgba8,
        ctx: &BorderSyncContext<'_>,
    ) -> Result<Self> {
        let backing = BorderBacking::new(color, ctx)?;
        let empty_region = SctkRegion::new(ctx.compositor).context(
            loc!(),
            "Failed to create empty wl_region for window border.",
        )?;
        let strips = [
            BorderStrip::new(parent_surface, &empty_region, ctx)?,
            BorderStrip::new(parent_surface, &empty_region, ctx)?,
            BorderStrip::new(parent_surface, &empty_region, ctx)?,
            BorderStrip::new(parent_surface, &empty_region, ctx)?,
        ];
        drop(empty_region);
        Ok(Self {
            strips,
            backing,
            last_z_anchor: None,
            z_order_dirty: true,
            visible: false,
        })
    }

    pub(crate) fn mark_z_order_dirty(&mut self) {
        self.z_order_dirty = true;
    }

    fn place_all_above(&mut self, anchor: &WlSurface) {
        self.strips[0].wl_subsurface().place_above(anchor);
        for i in 1..4 {
            let prev_surface = self.strips[i - 1].wl_surface().clone();
            self.strips[i].wl_subsurface().place_above(&prev_surface);
        }
        self.last_z_anchor = Some(anchor.id());
        self.z_order_dirty = false;
    }

    /// Re-places visible border strips above `anchor` immediately after a
    /// remote child subsurface attaches to this toplevel.
    pub(crate) fn ensure_above_anchor(&mut self, anchor: &WlSurface) {
        if !self.visible {
            self.z_order_dirty = true;
            return;
        }
        if self.z_order_dirty || self.last_z_anchor.as_ref() != Some(&anchor.id()) {
            self.place_all_above(anchor);
        }
    }

    /// Synchronizes all 4 strips to `color`, `desired_strips`, and
    /// `top_anchor`. Returns `true` iff any Wayland request was issued.
    pub(crate) fn sync(
        &mut self,
        color: Rgba8,
        desired_strips: [Option<Rectangle<i32>>; 4],
        top_anchor: Option<&WlSurface>,
        ctx: &BorderSyncContext<'_>,
    ) -> bool {
        let any_visible = desired_strips.iter().any(Option::is_some);
        let mut changed = false;

        let _retired_shared = if any_visible {
            match self.backing.ensure_color(color, ctx) {
                Ok(retired) => retired,
                Err(err) => {
                    warn!("Failed to update window border color buffer: {err:#}");
                    None
                },
            }
        } else {
            None
        };

        let target_color = self.backing.shared_color().unwrap_or(color);
        let shared_buf = self.backing.shared_buffer();
        for (strip, desired) in self.strips.iter_mut().zip(desired_strips) {
            let Some(rect) = desired else {
                if strip.unmap() {
                    changed = true;
                }
                continue;
            };
            let was_hidden = strip.committed_rect.is_none();
            let pos_changed = strip.committed_rect.is_none_or(|prev| prev.loc != rect.loc);
            let size_changed = strip
                .committed_rect
                .is_none_or(|prev| prev.size != rect.size);
            let color_changed = strip.committed_color != Some(target_color);
            if !was_hidden && !pos_changed && !size_changed && !color_changed {
                continue;
            }

            if pos_changed {
                strip.wl_subsurface().set_position(rect.loc.x, rect.loc.y);
            }

            if let Some(shared) = shared_buf {
                let wl_surface = strip.wl_surface();
                let mut needs_commit = false;
                if was_hidden || color_changed {
                    shared.attach_to(wl_surface);
                    wl_surface.damage_buffer(0, 0, 1, 1);
                    needs_commit = true;
                }
                if was_hidden || size_changed {
                    strip
                        .viewport
                        .as_ref()
                        .expect("shared border backing requires wp_viewport")
                        .0
                        .set_destination(rect.size.w, rect.size.h);
                    needs_commit = true;
                }
                if needs_commit {
                    wl_surface.commit();
                }
                strip.committed_rect = Some(rect);
                strip.committed_color = Some(target_color);
                changed = true;
            } else {
                // Pure-SHM fallback (no `wp_viewporter`).
                if was_hidden || size_changed || color_changed {
                    let retired = match strip.pure_shm.as_mut() {
                        Some(existing) => {
                            existing.prepare(rect.size, target_color, ctx.shm, ctx.qh)
                        },
                        None => PureShmStripBuffer::new(rect.size, target_color, ctx.shm, ctx.qh)
                            .map(|created| {
                                strip.pure_shm = Some(created);
                                None
                            }),
                    };
                    match retired {
                        Ok(_retired_shm) => {
                            let wl_surface = strip.wl_surface();
                            strip
                                .pure_shm
                                .as_ref()
                                .expect("pure_shm must exist after prepare")
                                .buffer
                                .attach_to(wl_surface);
                            wl_surface.damage_buffer(0, 0, rect.size.w, rect.size.h);
                            wl_surface.commit();
                            strip.committed_rect = Some(rect);
                            strip.committed_color = Some(target_color);
                            changed = true;
                        },
                        Err(err) => {
                            warn!("Failed to allocate pure-SHM window border strip: {err:#}");
                            if strip.unmap() {
                                changed = true;
                            }
                        },
                    }
                } else {
                    strip.committed_rect = Some(rect);
                    changed = true;
                }
            }
        }

        self.visible = any_visible;
        if any_visible
            && let Some(anchor) = top_anchor
            && (self.z_order_dirty || self.last_z_anchor.as_ref() != Some(&anchor.id()))
        {
            self.place_all_above(anchor);
            changed = true;
        }

        changed
    }
}

impl Drop for WindowBorder {
    fn drop(&mut self) {
        // Destroy every strip's `wp_viewport`, `wl_subsurface`, and
        // `wl_surface` strictly BEFORE sending `wl_buffer.destroy` on any
        // shared or per-strip border buffer.
        for strip in &mut self.strips {
            strip.destroy_surface_objects();
        }
        for strip in &mut self.strips {
            strip.destroy_pure_shm_now();
        }
        self.backing.destroy_now();
    }
}

/// Finds the topmost remote `wl_surface` in `surface_id`'s stacking order
/// (either the topmost direct remote child subsurface above the toplevel, or
/// the toplevel itself when no remote child sits above it).
pub(crate) fn find_toplevel_border_z_anchor(
    surface_id: WlSurfaceId,
    surfaces: &HashMap<WlSurfaceId, RemoteSurface>,
) -> Option<WlSurface> {
    let parent = surfaces.get(&surface_id)?;
    if !matches!(parent.role, Some(Role::XdgToplevel(_))) {
        return None;
    }
    for entry in parent.z_ordered_children.iter().rev() {
        if entry.id == surface_id {
            #[cfg(all(target_os = "linux", feature = "vulkan"))]
            if let Some(hw_sub) = parent.hw_video.subsurface_wl_surface() {
                return Some(hw_sub.clone());
            }
            return Some(parent.wl_surface().clone());
        }
        if let Some(child) = surfaces.get(&entry.id)
            && matches!(&child.role, Some(Role::SubSurface(sub)) if sub.parent == surface_id)
        {
            return Some(child.wl_surface().clone());
        }
    }
    #[cfg(all(target_os = "linux", feature = "vulkan"))]
    if let Some(hw_sub) = parent.hw_video.subsurface_wl_surface() {
        return Some(hw_sub.clone());
    }
    Some(parent.wl_surface().clone())
}

/// Ensures an already-visible border on toplevel `parent_id` stays stacked
/// above newly attached remote child subsurfaces.
pub(crate) fn ensure_parent_border_above_children(
    parent_id: WlSurfaceId,
    surfaces: &mut HashMap<WlSurfaceId, RemoteSurface>,
) {
    let has_border = surfaces
        .get(&parent_id)
        .and_then(|s| s.role.as_ref())
        .and_then(Role::as_xdg_toplevel)
        .is_some_and(RemoteXdgToplevel::has_window_border);
    if !has_border {
        return;
    }
    let Some(anchor) = find_toplevel_border_z_anchor(parent_id, surfaces) else {
        return;
    };
    if let Some(Role::XdgToplevel(toplevel)) =
        surfaces.get_mut(&parent_id).and_then(|s| s.role.as_mut())
    {
        toplevel.ensure_border_above_anchor(&anchor);
    }
}

#[cfg(kani)]
#[path = "window_border_kani.rs"]
mod kani_proofs;

#[cfg(test)]
#[path = "window_border_tests.rs"]
mod tests;

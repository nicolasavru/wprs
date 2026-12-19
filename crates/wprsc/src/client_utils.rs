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

use anyhow::Result;
use smithay_client_toolkit::data_device_manager::data_device::DataDevice;
use smithay_client_toolkit::primary_selection::device::PrimarySelectionDevice;
use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::globals::GlobalList;
use smithay_client_toolkit::reexports::client::protocol::wl_keyboard::WlKeyboard;
use smithay_client_toolkit::reexports::client::protocol::wl_seat::WlSeat;
use smithay_client_toolkit::reexports::client::protocol::wl_surface;
use smithay_client_toolkit::reexports::client::protocol::wl_surface::WlSurface;
#[cfg(test)]
use speshka::filtering;
use wprs_protocol::constants;
use wprs_protocol::serialization::framing::CopyRect;
#[cfg(test)]
use wprs_protocol::serialization::framing::RowBand;
use wprs_protocol::serialization::framing::TileRect;
use wprs_protocol::serialization::geometry::Rectangle;

// TODO: Drop `HostRegistryTeardown` once `smithay-client-toolkit` (currently
// 0.21.1) owns `GlobalList` inside `RegistryState` (or `wayland-client` 0.31.15
// implements `Drop` on `GlobalList`) and calls `GlobalList::destroy()` on
// teardown. `wayland-client` 0.31.15's `registry_queue_init` already auto-binds
// `wl_fixes` (v1) into `GlobalList` on initial enumeration and runtime
// `wl_registry.global` events (retaining it across `global_remove` in a
// `OnceLock`, though re-advertising `wl_fixes` after removal binds an extra
// unused proxy upstream).

/// RAII teardown guard owning the [`GlobalList`] returned by
/// `registry_queue_init` so `wl_fixes.destroy_registry` and `wl_fixes.destroy`
/// run strictly after all other Wayland proxies have been destroyed.
///
/// Declare this as the **last** field on client state structs so Rust drops
/// every child proxy, manager global, surface, and buffer before destroying
/// `wl_registry` and flushing the [`Connection`].
#[derive(Debug)]
pub(crate) struct HostRegistryTeardown {
    globals: Option<GlobalList>,
    conn: Connection,
}

impl HostRegistryTeardown {
    pub(crate) fn new(globals: GlobalList, conn: Connection) -> Self {
        Self {
            globals: Some(globals),
            conn,
        }
    }

    pub(crate) fn globals(&self) -> &GlobalList {
        self.globals
            .as_ref()
            .expect("HostRegistryTeardown globals are only taken in Drop")
    }
}

impl Drop for HostRegistryTeardown {
    fn drop(&mut self) {
        if let Some(globals) = self.globals.take()
            && globals.registry().is_alive()
        {
            globals.destroy();
        }
        // Best-effort non-blocking flush so queued teardown requests (including
        // `wl_fixes.destroy_registry` and `wl_fixes.destroy`) reach the
        // compositor before the Wayland socket closes; ignore I/O errors if the
        // compositor has already disconnected.
        let _ = self.conn.flush();
    }
}

#[derive(Debug)]
pub(crate) struct SeatObject<P, D = (), T = (), H = ()> {
    // Child proxies declared ahead of `seat` so RAII drops destroy
    // seat-derived objects (`zwp_text_input_v3`, `wl_pointer`, `wl_touch`,
    // data devices) before `seat` drops.
    pub(crate) keyboard: Option<WlKeyboard>,
    pub(crate) pointer: Option<P>,
    pub(crate) touch: Option<H>,
    pub(crate) data_device: DataDevice,
    pub(crate) primary_selection_device: Option<PrimarySelectionDevice>,
    pub(crate) data_control_device: Option<D>,
    pub(crate) text_input: Option<T>,
    pub(crate) seat: WlSeat,
}

/// Accumulated buffer-space surface damage. `Full` stays sticky until
/// `Self::apply_and_clear`, and `Rects` promotes to `Full` once its length
/// reaches [`constants::SENT_DAMAGE_LIMIT`].
#[derive(Debug, Default, Clone, Eq, PartialEq)]
pub enum FrameDamage {
    #[default]
    Empty,
    Rects(Vec<Rectangle<i32>>),
    Full,
}

impl FrameDamage {
    fn add_rects(&mut self, mut rects: Vec<Rectangle<i32>>) {
        let merged = match std::mem::replace(self, Self::Full) {
            Self::Full => return,
            Self::Empty => rects,
            Self::Rects(mut existing) => {
                existing.append(&mut rects);
                existing
            },
        };
        if merged.len() < constants::SENT_DAMAGE_LIMIT {
            *self = Self::Rects(merged);
        }
    }

    /// Merges a commit's buffer-space damage. Missing (`None`) or empty damage
    /// with `had_new_buffer == true` marks [`Self::Full`] (used for full-buffer
    /// syncs and undamaged new buffers).
    pub(crate) fn merge_commit(
        &mut self,
        damage: Option<Vec<Rectangle<i32>>>,
        had_new_buffer: bool,
    ) {
        match damage {
            Some(rects) if !rects.is_empty() => self.add_rects(rects),
            _ if had_new_buffer => *self = Self::Full,
            _ => {},
        }
    }

    /// Ensures every pixel in `rect` is covered by `self`, appending `rect`
    /// only when not already contained by an existing rect (or [`Self::Full`]).
    pub(crate) fn ensure_covered(&mut self, rect: Rectangle<i32>) {
        if rect.size.w <= 0 || rect.size.h <= 0 {
            return;
        }
        match self {
            Self::Full => {},
            Self::Empty => *self = Self::Rects(vec![rect]),
            Self::Rects(existing) => {
                let rx1 = i64::from(rect.loc.x) + i64::from(rect.size.w);
                let ry1 = i64::from(rect.loc.y) + i64::from(rect.size.h);
                let covered = existing.iter().any(|r| {
                    rect.loc.x >= r.loc.x
                        && rect.loc.y >= r.loc.y
                        && rx1 <= i64::from(r.loc.x) + i64::from(r.size.w)
                        && ry1 <= i64::from(r.loc.y) + i64::from(r.size.h)
                });
                if !covered {
                    if existing.len() + 1 >= constants::SENT_DAMAGE_LIMIT {
                        *self = Self::Full;
                    } else {
                        existing.push(rect);
                    }
                }
            },
        }
    }

    pub(crate) fn apply_and_clear(&mut self, wl_surface: &WlSurface) {
        match std::mem::replace(self, Self::Empty) {
            Self::Empty => {},
            Self::Rects(damage_rects) => {
                if wl_surface.version() < wl_surface::REQ_DAMAGE_BUFFER_SINCE {
                    if !damage_rects.is_empty() {
                        wl_surface.damage(0, 0, i32::MAX, i32::MAX);
                    }
                    return;
                }
                for damage_rect in damage_rects {
                    wl_surface.damage_buffer(
                        damage_rect.loc.x,
                        damage_rect.loc.y,
                        damage_rect.size.w,
                        damage_rect.size.h,
                    );
                }
            },
            Self::Full => {
                damage_surface_buffer(wl_surface, 0, 0, i32::MAX, i32::MAX);
            },
        }
    }
}

/// Submits buffer-space damage on `wl_surface` v4+, or falls back to a full
/// surface-space `wl_surface.damage` on older compositor versions so scaled or
/// transformed buffers are never under-damaged.
pub(crate) fn damage_surface_buffer(
    wl_surface: &WlSurface,
    x: i32,
    y: i32,
    width: i32,
    height: i32,
) {
    if wl_surface.version() >= wl_surface::REQ_DAMAGE_BUFFER_SINCE {
        wl_surface.damage_buffer(x, y, width, height);
    } else {
        wl_surface.damage(0, 0, i32::MAX, i32::MAX);
    }
}

/// Merges `cur` into a back slot's stale row-band history `prev`, returning
/// `None` if either is a full-frame update or the union covers `>= 75%` of
/// `height`.
#[cfg(test)]
pub(crate) fn combine_band_history(
    prev: Option<Vec<RowBand>>,
    cur: Option<&[RowBand]>,
    height: i32,
) -> Option<Vec<RowBand>> {
    let (mut prev, cur) = (prev?, cur?);
    prev.extend_from_slice(cur);
    filtering::merge_row_bands(prev, height)
}

/// Maximum number of 2D dirty tile rects retained in a back slot's history
/// before promoting to full-slot stale (`None`). Covers a full 4K `256x256`
/// tile grid (`15 x 9 = 135`) as well as split/cropped partial updates.
pub(crate) const MAX_TRACKED_DIRTY_RECTS: usize = 256;

/// Maximum intermediate or final rectangle count produced by
/// [`subtract_rects_bounded`] / [`rects_complement_bounded`] before bailing out
/// to a safe over-approximation (such as a full-slot copy).
pub(crate) const MAX_COMPLEMENT_RECTS: usize = 128;

/// Returns `true` if `outer` completely covers `inner`.
#[inline]
pub(crate) fn rect_contains(outer: TileRect, inner: TileRect) -> bool {
    inner.x >= outer.x
        && inner.y >= outer.y
        && u64::from(inner.x) + u64::from(inner.w) <= u64::from(outer.x) + u64::from(outer.w)
        && u64::from(inner.y) + u64::from(inner.h) <= u64::from(outer.y) + u64::from(outer.h)
}

/// Returns `true` if `rect` is completely covered by some single rect in `cover`.
#[inline]
pub(crate) fn rect_covered_by(rect: TileRect, cover: &[TileRect]) -> bool {
    cover.iter().any(|&c| rect_contains(c, rect))
}

/// Verifies that every non-empty rectangle in `rects` lies strictly inside
/// `[0, width) x [0, height)` and that all non-empty rectangles are pairwise
/// disjoint.
#[cfg(test)]
pub(crate) fn tile_rects_in_bounds_and_disjoint(
    rects: &[TileRect],
    width: u32,
    height: u32,
) -> bool {
    let w = u64::from(width);
    let h = u64::from(height);
    for (i, &a) in rects.iter().enumerate() {
        if a.w == 0 || a.h == 0 {
            continue;
        }
        if u64::from(a.x) + u64::from(a.w) > w || u64::from(a.y) + u64::from(a.h) > h {
            return false;
        }
        for &b in &rects[..i] {
            if b.w > 0 && b.h > 0 && a.overlaps(b) {
                return false;
            }
        }
    }
    true
}

/// Subtracts every rectangle in `holes` from the rectangles in `initial`,
/// returning `None` immediately if the intermediate or final rectangle count
/// exceeds `max_rects`. When `initial` is pairwise disjoint, the returned
/// rectangles are pairwise disjoint and partition `union(initial) \ union(holes)`.
#[inline(never)]
pub(crate) fn subtract_rects_bounded(
    initial: &[TileRect],
    holes: &[TileRect],
    max_rects: usize,
) -> Option<Vec<TileRect>> {
    let mut rem: Vec<TileRect> = initial
        .iter()
        .copied()
        .filter(|r| r.w > 0 && r.h > 0)
        .collect();
    if rem.len() > max_rects {
        return None;
    }
    let mut next = Vec::with_capacity(rem.len());
    for &hole in holes {
        if rem.is_empty() {
            break;
        }
        if hole.w == 0 || hole.h == 0 {
            continue;
        }
        let hx0 = hole.x;
        let hy0 = hole.y;
        let hx1 = hole.x.saturating_add(hole.w);
        let hy1 = hole.y.saturating_add(hole.h);
        next.clear();
        for &r in &rem {
            let rx0 = r.x;
            let ry0 = r.y;
            let rx1 = r.x.saturating_add(r.w);
            let ry1 = r.y.saturating_add(r.h);
            let ix0 = rx0.max(hx0);
            let iy0 = ry0.max(hy0);
            let ix1 = rx1.min(hx1);
            let iy1 = ry1.min(hy1);
            if ix0 >= ix1 || iy0 >= iy1 {
                next.push(r);
            } else {
                if iy0 > ry0 {
                    next.push(TileRect {
                        x: rx0,
                        y: ry0,
                        w: r.w,
                        h: iy0 - ry0,
                    });
                }
                if iy1 < ry1 {
                    next.push(TileRect {
                        x: rx0,
                        y: iy1,
                        w: r.w,
                        h: ry1 - iy1,
                    });
                }
                let mid_h = iy1 - iy0;
                if ix0 > rx0 {
                    next.push(TileRect {
                        x: rx0,
                        y: iy0,
                        w: ix0 - rx0,
                        h: mid_h,
                    });
                }
                if ix1 < rx1 {
                    next.push(TileRect {
                        x: ix1,
                        y: iy0,
                        w: rx1 - ix1,
                        h: mid_h,
                    });
                }
            }
            if next.len() > max_rects {
                return None;
            }
        }
        std::mem::swap(&mut rem, &mut next);
    }
    Some(rem)
}

/// Partitions `[0, width) x [0, height) \ union(holes)` into pairwise-disjoint
/// rectangles, returning `None` if intermediate or final fragmentation exceeds
/// `max_rects`.
pub(crate) fn rects_complement_bounded(
    width: u32,
    height: u32,
    holes: &[TileRect],
    max_rects: usize,
) -> Option<Vec<TileRect>> {
    if width == 0 || height == 0 {
        return Some(Vec::new());
    }
    subtract_rects_bounded(
        &[TileRect {
            x: 0,
            y: 0,
            w: width,
            h: height,
        }],
        holes,
        max_rects,
    )
}

/// Partitions `[0, width) x [0, height) \ union(holes)` into pairwise-disjoint
/// rectangles. Callers must ensure every rectangle in `holes` lies within
/// `[0, width) x [0, height)`.
pub(crate) fn rects_complement(width: u32, height: u32, holes: &[TileRect]) -> Vec<TileRect> {
    rects_complement_bounded(width, height, holes, usize::MAX)
        .expect("unbounded complement cannot exceed usize::MAX")
}

/// Captures a frame's 2D dirty tile rects as initial back-slot history,
/// promoting to `None` (full-slot stale) on full frames or when exceeding
/// [`MAX_TRACKED_DIRTY_RECTS`].
pub(crate) fn snapshot_rect_history(cur: Option<&[TileRect]>) -> Option<Vec<TileRect>> {
    cur.filter(|rects| rects.len() <= MAX_TRACKED_DIRTY_RECTS)
        .map(ToOwned::to_owned)
}

/// Merges `cur` into a back slot's stale 2D tile-rect history `prev`, returning
/// `None` if either is a full-frame update or the deduplicated list exceeds
/// [`MAX_TRACKED_DIRTY_RECTS`].
pub(crate) fn combine_rect_history(
    prev: Option<Vec<TileRect>>,
    cur: Option<&[TileRect]>,
) -> Option<Vec<TileRect>> {
    let (mut prev, cur) = (prev?, cur?);
    for &rect in cur {
        if rect_covered_by(rect, &prev) {
            continue;
        }
        prev.retain(|&existing| !rect_contains(rect, existing));
        if prev.len() >= MAX_TRACKED_DIRTY_RECTS {
            return None;
        }
        prev.push(rect);
    }
    Some(prev)
}

/// Outcome of advancing a lazy 2-slot swapchain for a frame update.
#[derive(Debug, Eq, PartialEq)]
pub(crate) enum SwapchainStep<H> {
    /// `active_buffer` was released and reused in place.
    ReusedActive,
    /// `active_buffer` was held; swapped to the released back slot whose stale
    /// region history relative to the previous active slot was `prev_history`.
    /// The previous active slot is now stored in `back_buffer`.
    Swapped { prev_history: H },
    /// Allocated a fresh slot because no released back slot was available. The
    /// previous active slot is now stored in `back_buffer`.
    Allocated,
}

/// Advances a lazy 2-slot swapchain, maintaining `back_buffer`'s stale region
/// history `H` relative to `active_buffer`.
///
/// `alloc_buffer` receives `back_buffer_held`: `false` on first-time lazy
/// double-buffer allocation and `true` when both slots are held by the
/// compositor (triple-buffer fallback). On allocation error, `active_buffer`
/// and `back_buffer` are left unchanged.
#[allow(clippy::too_many_arguments)]
pub(crate) fn advance_two_slot_swapchain<P, B, H: Default, C: Copy>(
    pool: &mut P,
    active_buffer: &mut B,
    back_buffer: &mut Option<(B, H)>,
    cur: C,
    mut is_released: impl FnMut(&mut P, &B) -> bool,
    combine: impl FnOnce(H, C) -> H,
    snapshot: impl FnOnce(C) -> H,
    alloc_buffer: impl FnOnce(&mut P, bool) -> Result<B>,
) -> Result<SwapchainStep<H>> {
    if is_released(pool, active_buffer) {
        if let Some((_, back_history)) = back_buffer {
            *back_history = combine(std::mem::take(back_history), cur);
        }
        return Ok(SwapchainStep::ReusedActive);
    }

    if let Some((back_buf, prev_history)) = back_buffer.take() {
        if is_released(pool, &back_buf) {
            let old_active = std::mem::replace(active_buffer, back_buf);
            *back_buffer = Some((old_active, snapshot(cur)));
            return Ok(SwapchainStep::Swapped { prev_history });
        }
        *back_buffer = Some((back_buf, prev_history));
    }

    let back_buffer_held = back_buffer.is_some();
    let new_buffer = alloc_buffer(pool, back_buffer_held)?;
    let old_active = std::mem::replace(active_buffer, new_buffer);
    *back_buffer = Some((old_active, snapshot(cur)));
    Ok(SwapchainStep::Allocated)
}

fn rect_list_area(rects: &[Rectangle<i32>]) -> u64 {
    rects.iter().fold(0u64, |acc, r| {
        if r.size.w > 0 && r.size.h > 0 {
            acc.saturating_add((r.size.w as u64) * (r.size.h as u64))
        } else {
            acc
        }
    })
}

/// Pixel-exact buffer-space damage computed from a decoded frame stream.
#[derive(Debug, Clone, Eq, PartialEq)]
pub(crate) struct DecodedDamage {
    damage: FrameDamage,
    /// Number of leading [`CopyRect`] destination rects inside `FrameDamage::Rects`.
    copy_rect_count: usize,
}

impl DecodedDamage {
    pub(crate) const fn full() -> Self {
        Self {
            damage: FrameDamage::Full,
            copy_rect_count: 0,
        }
    }

    pub(crate) const fn empty() -> Self {
        Self {
            damage: FrameDamage::Empty,
            copy_rect_count: 0,
        }
    }

    /// Builds decoded buffer-space damage from an incremental frame's validated
    /// `copy_rects` and `tile_rects`, omitting any tile already contained inside
    /// a `copy_rects` destination and promoting directly to [`FrameDamage::Full`]
    /// at [`constants::SENT_DAMAGE_LIMIT`] without over-allocating.
    pub(crate) fn from_incremental(copy_rects: &[CopyRect], tile_rects: &[TileRect]) -> Self {
        let max_rects = constants::SENT_DAMAGE_LIMIT - 1;
        if copy_rects.is_empty() {
            if tile_rects.is_empty() {
                return Self::empty();
            }
            if tile_rects.len() > max_rects {
                return Self::full();
            }
        } else if copy_rects.len() > max_rects {
            return Self::full();
        }

        let mut rects = Vec::with_capacity(
            copy_rects
                .len()
                .saturating_add(tile_rects.len())
                .min(max_rects),
        );
        for &cr in copy_rects {
            if cr.w == 0 || cr.h == 0 {
                continue;
            }
            rects.push(Rectangle::from(cr.dst_damage_rect()));
        }
        let copy_rect_count = rects.len();

        for &tile in tile_rects {
            if tile.w == 0 || tile.h == 0 {
                continue;
            }
            if copy_rects
                .iter()
                .any(|cr| cr.w > 0 && cr.h > 0 && rect_contains(cr.dst_rect(), tile))
            {
                continue;
            }
            if rects.len() >= max_rects {
                return Self::full();
            }
            rects.push(Rectangle::new(
                tile.x as i32,
                tile.y as i32,
                tile.w as i32,
                tile.h as i32,
            ));
        }

        if rects.is_empty() {
            Self::empty()
        } else {
            Self {
                damage: FrameDamage::Rects(rects),
                copy_rect_count,
            }
        }
    }
}

impl FrameDamage {
    /// Merges a buffer commit whose pixel-exact decoded damage is known.
    ///
    /// Prefers `decoded` whenever `app_damage` is absent, empty, or at least as
    /// large in pixel area, while keeping strictly tighter non-empty
    /// `app_damage` (still ensuring every [`CopyRect`] destination is covered).
    pub(crate) fn merge_decoded_commit(
        &mut self,
        decoded: DecodedDamage,
        app_damage: Option<Vec<Rectangle<i32>>>,
    ) {
        if matches!(self, Self::Full) {
            return;
        }
        match decoded.damage {
            Self::Full => *self = Self::Full,
            Self::Empty => {},
            Self::Rects(dec_rects) => {
                let existing_len = match self {
                    Self::Empty => 0,
                    Self::Rects(existing) => existing.len(),
                    Self::Full => unreachable!("Full returned early above."),
                };
                if let Some(app_rects) = app_damage
                    && existing_len.saturating_add(app_rects.len()) < constants::SENT_DAMAGE_LIMIT
                {
                    let app_area = rect_list_area(&app_rects);
                    if app_area > 0 && app_area < rect_list_area(&dec_rects) {
                        self.add_rects(app_rects);
                        for &copy_rect in &dec_rects[..decoded.copy_rect_count] {
                            self.ensure_covered(copy_rect);
                        }
                        return;
                    }
                }
                self.add_rects(dec_rects);
            },
        }
    }
}

#[cfg(test)]
#[path = "client_utils_tests.rs"]
mod tests;

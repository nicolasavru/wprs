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

//! Client-side Wayland helpers for `xwayland-xdg-shell`.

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

use crate::row_bands;
use crate::row_bands::RowBand;
use crate::types::Rectangle;

pub(crate) const SENT_DAMAGE_LIMIT: usize = 64;

/// RAII teardown guard owning the [`GlobalList`] returned by
/// `registry_queue_init` so `wl_fixes.destroy_registry` and `wl_fixes.destroy`
/// run strictly after all other Wayland proxies have been destroyed.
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
        let _ = self.conn.flush();
    }
}

#[derive(Debug)]
pub(crate) struct SeatObject<P, H = ()> {
    pub(crate) keyboard: Option<WlKeyboard>,
    pub(crate) pointer: Option<P>,
    pub(crate) touch: Option<H>,
    pub(crate) data_device: DataDevice,
    pub(crate) primary_selection_device: Option<PrimarySelectionDevice>,
    pub(crate) seat: WlSeat,
}

/// Accumulated buffer-space surface damage.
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
        if merged.len() < SENT_DAMAGE_LIMIT {
            *self = Self::Rects(merged);
        }
    }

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
pub(crate) fn combine_band_history(
    prev: Option<Vec<RowBand>>,
    cur: Option<&[RowBand]>,
    height: i32,
) -> Option<Vec<RowBand>> {
    let (mut prev, cur) = (prev?, cur?);
    prev.extend_from_slice(cur);
    row_bands::merge_row_bands(prev, height)
}

/// Outcome of advancing a lazy 2-slot swapchain for a frame update.
#[derive(Debug, Eq, PartialEq)]
pub(crate) enum SwapchainStep<H> {
    ReusedActive,
    Swapped { prev_history: H },
    Allocated,
}

/// Advances a lazy 2-slot swapchain, maintaining `back_buffer`'s stale region
/// history `H` relative to `active_buffer`.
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

    if let Some((back, _)) = back_buffer.as_ref()
        && is_released(pool, back)
    {
        let (released_back, prev_history) = back_buffer
            .take()
            .expect("checked back_buffer is Some above");
        let prev_active = std::mem::replace(active_buffer, released_back);
        *back_buffer = Some((prev_active, snapshot(cur)));
        return Ok(SwapchainStep::Swapped { prev_history });
    }

    let back_buffer_held = back_buffer.is_some();
    let new_buf = alloc_buffer(pool, back_buffer_held)?;
    let prev_active = std::mem::replace(active_buffer, new_buf);
    *back_buffer = Some((prev_active, snapshot(cur)));
    Ok(SwapchainStep::Allocated)
}

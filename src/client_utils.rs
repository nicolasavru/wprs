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

use smithay_client_toolkit::data_device_manager::data_device::DataDevice;
use smithay_client_toolkit::primary_selection::device::PrimarySelectionDevice;
use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::globals::GlobalList;
use smithay_client_toolkit::reexports::client::protocol::wl_keyboard::WlKeyboard;
use smithay_client_toolkit::reexports::client::protocol::wl_seat::WlSeat;
use smithay_client_toolkit::reexports::client::protocol::wl_surface::WlSurface;

use crate::constants;
use crate::serialization::geometry::Rectangle;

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
/// [`Self::apply_and_clear`], and `Rects` promotes to `Full` once its length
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

    pub(crate) fn apply_and_clear(&mut self, wl_surface: &WlSurface) {
        match std::mem::replace(self, Self::Empty) {
            Self::Empty => {},
            Self::Rects(damage_rects) => {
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
                wl_surface.damage_buffer(0, 0, i32::MAX, i32::MAX);
            },
        }
    }
}

#[cfg(test)]
#[path = "client_utils_tests.rs"]
mod tests;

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

#[cfg(not(kani))]
use std::collections::BTreeMap;

use smithay::utils::SERIAL_COUNTER;
use smithay::utils::Serial;
#[cfg(not(kani))]
use tracing::instrument;
use wprs_protocol::serialization::ClientId;

#[cfg(kani)]
use crate::kani_collections::KaniBTreeMap as BTreeMap;

/// Wayland event category associated with a tracked server-to-host serial.
#[derive(Debug, Copy, Clone, Hash, Eq, PartialEq)]
pub enum SerialKind {
    PointerEnter,
    PointerLeave,
    PointerButtonPress,
    PointerButtonRelease,
    PointerGesture,
    KeyboardEnter,
    KeyboardLeave,
    KeyboardKey,
    TouchDown,
    TouchUp,
    DataDeviceEnter,
    TabletToolProximity,
    TabletToolDown,
    TabletToolButton,
    TabletPadEnter,
    TabletPadLeave,
    TabletPadModeSwitch,
    Configure,
}

impl SerialKind {
    /// Returns whether this serial kind may authorize an `xdg_activation_v1`
    /// token (input events and enters, excluding leave and DnD enter serials).
    pub const fn is_activation_input(self) -> bool {
        matches!(
            self,
            Self::PointerEnter
                | Self::PointerButtonPress
                | Self::PointerButtonRelease
                | Self::PointerGesture
                | Self::KeyboardEnter
                | Self::KeyboardKey
                | Self::TouchDown
                | Self::TouchUp
                | Self::TabletToolProximity
                | Self::TabletToolDown
                | Self::TabletToolButton
                | Self::TabletPadEnter
                | Self::TabletPadModeSwitch
        )
    }

    /// Returns whether this serial kind represents an implicit press/down grab
    /// suitable for interactive `xdg_toplevel.move`/`resize` or `start_drag`.
    pub const fn is_interactive_grab(self) -> bool {
        matches!(
            self,
            Self::PointerButtonPress
                | Self::TouchDown
                | Self::TabletToolDown
                | Self::TabletToolButton
        )
    }

    /// Returns whether this serial kind may authorize `xdg_popup.grab` or
    /// `xdg_toplevel.show_window_menu`.
    pub const fn is_popup_or_menu_grab(self) -> bool {
        matches!(
            self,
            Self::PointerButtonPress
                | Self::KeyboardKey
                | Self::TouchDown
                | Self::TabletToolDown
                | Self::TabletToolButton
        )
    }
}

/// Server-to-host serial mapping tagged with its owning client and event kind.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub struct SerialEntry {
    pub host_serial: u32,
    pub client: ClientId,
    pub kind: SerialKind,
}

#[derive(Debug, Clone, Eq, PartialEq, Hash)]
pub struct SerialMap {
    map: BTreeMap<u32, SerialEntry>,
    last_serial: u32,
}

impl SerialMap {
    #[cfg(not(miri))]
    const PRUNE_THRESHOLD: usize = 2000;
    #[cfg(miri)]
    const PRUNE_THRESHOLD: usize = 64;
    #[cfg(not(miri))]
    const PRUNE_AGE: u32 = 1000;
    #[cfg(miri)]
    const PRUNE_AGE: u32 = 32;

    pub fn new() -> Self {
        Self {
            map: BTreeMap::new(),
            last_serial: 0,
        }
    }

    #[cfg_attr(not(kani), instrument(skip(self), level = "debug"))]
    fn prune(&mut self) {
        if self.map.len() > Self::PRUNE_THRESHOLD {
            self.map
                .retain(|&k, _| self.last_serial.wrapping_sub(k) < Self::PRUNE_AGE);
        }
    }

    fn insert_with_server_serial(
        &mut self,
        server_serial: u32,
        client: ClientId,
        kind: SerialKind,
        host_serial: u32,
    ) -> Serial {
        self.last_serial = server_serial;
        self.map.insert(
            self.last_serial,
            SerialEntry {
                host_serial,
                client,
                kind,
            },
        );
        self.prune();
        self.last_serial.into()
    }

    pub fn insert(&mut self, client: ClientId, kind: SerialKind, host_serial: u32) -> Serial {
        self.insert_with_server_serial(
            SERIAL_COUNTER.next_serial().into(),
            client,
            kind,
            host_serial,
        )
    }

    /// Records a mapping for a server serial already allocated by Smithay
    /// (such as `ToplevelSurface::send_configure` or
    /// `PopupSurface::send_configure`).
    pub fn insert_mapped(
        &mut self,
        server_serial: Serial,
        client: ClientId,
        kind: SerialKind,
        host_serial: u32,
    ) {
        let _ = self.insert_with_server_serial(server_serial.into(), client, kind, host_serial);
    }

    /// Returns the raw tracked entry for `server_serial` regardless of owner.
    pub fn get_entry(&self, server_serial: Serial) -> Option<SerialEntry> {
        self.map.get(&server_serial.into()).copied()
    }

    /// Returns the tracked entry for `server_serial` only when it was issued to
    /// `client`.
    pub fn get_for_client(&self, server_serial: Serial, client: ClientId) -> Option<SerialEntry> {
        self.get_entry(server_serial)
            .filter(|entry| entry.client == client)
    }

    pub fn clear(&mut self) {
        self.map.clear();
    }
}

impl Default for SerialMap {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(kani)]
#[path = "serial_map_kani.rs"]
mod kani_proofs;

#[cfg(test)]
#[path = "serial_map_tests.rs"]
mod tests;

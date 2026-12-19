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

//! Host `xdg_system_bell_v1` client wrapper and dynamic registry handler for
//! `wprsc`.

use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::QueueHandle;
use smithay_client_toolkit::reexports::client::globals::GlobalList;
use smithay_client_toolkit::reexports::client::protocol::wl_surface::WlSurface;
use smithay_client_toolkit::reexports::protocols::xdg::system_bell::v1::client::xdg_system_bell_v1::XdgSystemBellV1;
use smithay_client_toolkit::registry::RegistryHandler;
use smithay_client_toolkit::registry::RegistryState;

use crate::client::WprsClientState;
use wprs_protocol::prelude::*;

/// Bound host `xdg_system_bell_v1` (v1) global with RAII `destroy()` on drop
/// and dynamic registry attach/remove support.
#[derive(Debug)]
pub(crate) struct HostSystemBell {
    global_name: u32,
    bell: XdgSystemBellV1,
}

impl HostSystemBell {
    pub(crate) fn bind(globals: &GlobalList, qh: &QueueHandle<WprsClientState>) -> Option<Self> {
        let global_name = globals.contents().with_list(|list| {
            list.iter()
                .find(|g| g.interface == XdgSystemBellV1::interface().name)
                .map(|g| g.name)
        });
        let Some(global_name) = global_name else {
            warn!("xdg_system_bell_v1 is not available.");
            return None;
        };
        match globals.bind::<XdgSystemBellV1, _, _>(qh, 1..=1, ()) {
            Ok(bell) => Some(Self { global_name, bell }),
            Err(err) => {
                warn!("xdg_system_bell_v1 is not available: {err}");
                None
            },
        }
    }

    pub(crate) fn bind_runtime(
        registry: &RegistryState,
        qh: &QueueHandle<WprsClientState>,
        name: u32,
    ) -> Option<Self> {
        match registry.bind_specific::<XdgSystemBellV1, _, _>(qh, name, 1..=1, ()) {
            Ok(bell) => Some(Self {
                global_name: name,
                bell,
            }),
            Err(err) => {
                warn!(name, "Failed to bind runtime xdg_system_bell_v1: {err}");
                None
            },
        }
    }

    pub(crate) fn global_name(&self) -> u32 {
        self.global_name
    }

    pub(crate) fn ring(&self, surface: Option<&WlSurface>) {
        self.bell.ring(surface);
    }
}

impl Drop for HostSystemBell {
    fn drop(&mut self) {
        self.bell.destroy();
    }
}

impl RegistryHandler<WprsClientState> for HostSystemBell {
    fn new_global(
        data: &mut WprsClientState,
        _conn: &Connection,
        qh: &QueueHandle<WprsClientState>,
        name: u32,
        interface: &str,
        _version: u32,
    ) {
        if interface == XdgSystemBellV1::interface().name {
            data.on_system_bell_global_added(qh, name);
        }
    }

    fn remove_global(
        data: &mut WprsClientState,
        _conn: &Connection,
        _qh: &QueueHandle<WprsClientState>,
        name: u32,
        interface: &str,
    ) {
        if interface == XdgSystemBellV1::interface().name {
            data.on_system_bell_global_removed(name);
        }
    }
}

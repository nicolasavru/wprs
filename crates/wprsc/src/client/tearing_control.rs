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

//! Host `wp_tearing_control_v1` client wrapper, pure transition planning, and
//! dynamic registry handler for `wprsc`.

use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::QueueHandle;
use smithay_client_toolkit::reexports::client::globals::GlobalList;
use smithay_client_toolkit::reexports::client::protocol::wl_surface::WlSurface;
use smithay_client_toolkit::reexports::protocols::wp::tearing_control::v1::client::wp_tearing_control_manager_v1::WpTearingControlManagerV1;
use smithay_client_toolkit::reexports::protocols::wp::tearing_control::v1::client::wp_tearing_control_v1;
use smithay_client_toolkit::reexports::protocols::wp::tearing_control::v1::client::wp_tearing_control_v1::WpTearingControlV1;
use smithay_client_toolkit::registry::RegistryHandler;
use smithay_client_toolkit::registry::RegistryState;

use crate::client::WprsClientState;
use wprs_protocol::prelude::*;
use wprs_protocol::serialization::wayland::PresentationHint;

#[cfg(test)]
#[path = "tearing_control_tests.rs"]
mod tests;

/// Host `wp_tearing_control_v1` action required to transition a surface from
/// its currently applied presentation hint to a newly committed hint.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) enum TearingControlAction {
    /// No Wayland requests needed (already in the desired state).
    Noop,
    /// Create `wp_tearing_control_v1` if absent and call
    /// `set_presentation_hint(async)`.
    SetAsync,
    /// Destroy the existing `wp_tearing_control_v1` before
    /// `wl_surface.commit()` so the surface reverts to the protocol default
    /// (`vsync`).
    DestroySurface,
}

/// Computes the host `wp_tearing_control_v1` transition for a surface.
pub(crate) fn plan_tearing_control_update(
    applied: PresentationHint,
    desired: PresentationHint,
) -> TearingControlAction {
    match (applied, desired) {
        (a, d) if a == d => TearingControlAction::Noop,
        (PresentationHint::Vsync, PresentationHint::Async) => TearingControlAction::SetAsync,
        (PresentationHint::Async, PresentationHint::Vsync) => TearingControlAction::DestroySurface,
        _ => unreachable!(),
    }
}

/// RAII wrapper around a host `wp_tearing_control_v1` proxy that sends
/// `destroy` on drop.
///
/// Must always be dropped strictly before the associated `wl_surface` is
/// destroyed and strictly before [`HostTearingControlManager`] is dropped.
#[derive(Debug)]
pub(crate) struct HostTearingControlSurface(WpTearingControlV1);

impl HostTearingControlSurface {
    pub(crate) fn set_async(&self) {
        self.0
            .set_presentation_hint(wp_tearing_control_v1::PresentationHint::Async);
    }
}

impl Drop for HostTearingControlSurface {
    fn drop(&mut self) {
        self.0.destroy();
    }
}

/// Bound host `wp_tearing_control_manager_v1` (v1) global with RAII
/// `destroy()` on drop and dynamic registry attach/remove support.
#[derive(Debug)]
pub(crate) struct HostTearingControlManager {
    global_name: u32,
    manager: WpTearingControlManagerV1,
}

impl HostTearingControlManager {
    pub(crate) fn bind(globals: &GlobalList, qh: &QueueHandle<WprsClientState>) -> Option<Self> {
        let global_name = globals.contents().with_list(|list| {
            list.iter()
                .find(|g| g.interface == WpTearingControlManagerV1::interface().name)
                .map(|g| g.name)
        });
        let Some(global_name) = global_name else {
            debug!("wp_tearing_control_manager_v1 is not available.");
            return None;
        };
        match globals.bind::<WpTearingControlManagerV1, _, _>(qh, 1..=1, ()) {
            Ok(manager) => Some(Self {
                global_name,
                manager,
            }),
            Err(err) => {
                warn!("wp_tearing_control_manager_v1 is not available: {err}");
                None
            },
        }
    }

    pub(crate) fn bind_runtime(
        registry: &RegistryState,
        qh: &QueueHandle<WprsClientState>,
        name: u32,
    ) -> Option<Self> {
        match registry.bind_specific::<WpTearingControlManagerV1, _, _>(qh, name, 1..=1, ()) {
            Ok(manager) => Some(Self {
                global_name: name,
                manager,
            }),
            Err(err) => {
                warn!(
                    name,
                    "Failed to bind runtime wp_tearing_control_manager_v1: {err}"
                );
                None
            },
        }
    }

    pub(crate) fn global_name(&self) -> u32 {
        self.global_name
    }

    pub(crate) fn get_tearing_control(
        &self,
        surface: &WlSurface,
        qh: &QueueHandle<WprsClientState>,
    ) -> HostTearingControlSurface {
        HostTearingControlSurface(self.manager.get_tearing_control(surface, qh, ()))
    }
}

impl Drop for HostTearingControlManager {
    fn drop(&mut self) {
        self.manager.destroy();
    }
}

impl RegistryHandler<WprsClientState> for HostTearingControlManager {
    fn new_global(
        data: &mut WprsClientState,
        _conn: &Connection,
        qh: &QueueHandle<WprsClientState>,
        name: u32,
        interface: &str,
        _version: u32,
    ) {
        if interface == WpTearingControlManagerV1::interface().name {
            data.on_tearing_control_global_added(qh, name);
        }
    }

    fn remove_global(
        data: &mut WprsClientState,
        _conn: &Connection,
        _qh: &QueueHandle<WprsClientState>,
        name: u32,
        interface: &str,
    ) {
        if interface == WpTearingControlManagerV1::interface().name {
            data.on_tearing_control_global_removed(name);
        }
    }
}

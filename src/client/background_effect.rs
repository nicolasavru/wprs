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

//! Host `ext_background_effect_v1` client wrappers, pure transition planning,
//! and dynamic registry handler for `wprsc`.

use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::QueueHandle;
use smithay_client_toolkit::reexports::client::globals::GlobalList;
use smithay_client_toolkit::reexports::client::protocol::wl_region::WlRegion;
use smithay_client_toolkit::reexports::client::protocol::wl_surface::WlSurface;
use smithay_client_toolkit::reexports::protocols::ext::background_effect::v1::client::ext_background_effect_manager_v1::Capability;
use smithay_client_toolkit::reexports::protocols::ext::background_effect::v1::client::ext_background_effect_manager_v1::ExtBackgroundEffectManagerV1;
use smithay_client_toolkit::reexports::protocols::ext::background_effect::v1::client::ext_background_effect_surface_v1::ExtBackgroundEffectSurfaceV1;
use smithay_client_toolkit::registry::RegistryHandler;
use smithay_client_toolkit::registry::RegistryState;

use crate::client::WprsClientState;
use crate::prelude::*;
use crate::serialization::wayland::Region;
use crate::serialization::wayland::is_non_empty_blur_region;

#[cfg(test)]
#[path = "background_effect_tests.rs"]
mod tests;

/// Host `ext_background_effect_surface_v1` action required to transition a
/// surface from its currently applied blur region to a newly committed blur
/// region.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) enum BackgroundEffectAction {
    /// No Wayland requests needed (already in the desired state).
    Noop,
    /// Create `ext_background_effect_surface_v1` if absent and call
    /// `set_blur_region(Some(&wl_region))` with the desired region.
    SetBlurRegion,
    /// Destroy the existing `ext_background_effect_surface_v1` before
    /// `wl_surface.commit()` so the surface resets to an empty blur region.
    DestroySurface,
}

/// Computes the host `ext_background_effect_surface_v1` transition for a
/// surface.
///
/// `applied` is `Some(region)` when a live `ext_background_effect_surface_v1`
/// proxy currently holds `region`, or `None` when no proxy is attached. Empty
/// regions (with no positive-area `Add` rectangle) are treated identically to
/// `None`.
pub(crate) fn plan_background_effect_update(
    applied: Option<&Region>,
    desired: Option<&Region>,
) -> BackgroundEffectAction {
    let applied = applied.filter(|r| is_non_empty_blur_region(r));
    let desired = desired.filter(|r| is_non_empty_blur_region(r));
    match (applied, desired) {
        (a, d) if a == d => BackgroundEffectAction::Noop,
        (_, Some(_)) => BackgroundEffectAction::SetBlurRegion,
        (Some(_), None) => BackgroundEffectAction::DestroySurface,
        (None, None) => unreachable!(),
    }
}

/// Host action required when `ext_background_effect_manager_v1.capabilities`
/// updates whether `Capability::Blur` is advertised.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) enum BlurCapabilityTransition {
    /// Blur availability did not change (`false -> false` or `true -> true`).
    Unchanged,
    /// Host gained `Capability::Blur`: materialize remembered blur regions.
    Enabled,
    /// Host lost `Capability::Blur`: destroy active host surface proxies while
    /// preserving each surface's desired blur region.
    Disabled,
}

/// Computes whether a host `capabilities` update transitions blur availability.
pub(crate) fn plan_blur_capability_transition(
    was_blur_supported: bool,
    is_blur_supported: bool,
) -> BlurCapabilityTransition {
    match (was_blur_supported, is_blur_supported) {
        (false, true) => BlurCapabilityTransition::Enabled,
        (true, false) => BlurCapabilityTransition::Disabled,
        (false, false) | (true, true) => BlurCapabilityTransition::Unchanged,
    }
}

/// Returns `true` when raw `ext_background_effect_manager_v1.capabilities`
/// bitflags include `Capability::Blur` (preserving unknown future bits).
#[inline]
pub(crate) fn capability_bits_support_blur(raw_bits: u32) -> bool {
    Capability::from_bits_retain(raw_bits).contains(Capability::Blur)
}

/// RAII wrapper around a host `ext_background_effect_surface_v1` proxy that
/// sends `destroy` on drop.
///
/// Must always be dropped strictly before the associated `wl_surface` is
/// destroyed and strictly before [`HostBackgroundEffectManager`] is dropped.
#[derive(Debug)]
pub(crate) struct HostBackgroundEffectSurface(ExtBackgroundEffectSurfaceV1);

impl HostBackgroundEffectSurface {
    pub(crate) fn set_blur_region(&self, region: Option<&WlRegion>) {
        self.0.set_blur_region(region);
    }
}

impl Drop for HostBackgroundEffectSurface {
    fn drop(&mut self) {
        self.0.destroy();
    }
}

// TODO: Replace this wrapper with an upstream `smithay-client-toolkit` helper
// once SCTK's `background_effect::BackgroundEffectState` supports RAII
// `destroy()` on drop, dynamic `RegistryHandler` global add/remove, stale
// manager proxy filtering across dynamic global swaps, and RAII
// `ext_background_effect_surface_v1` handles (SCTK 0.21.1 lacks all four).
/// Bound host `ext_background_effect_manager_v1` (v1) global with RAII
/// `destroy()` on drop, `capabilities` tracking, and dynamic registry
/// attach/remove support.
#[derive(Debug)]
pub(crate) struct HostBackgroundEffectManager {
    global_name: u32,
    manager: ExtBackgroundEffectManagerV1,
    blur_supported: bool,
}

impl HostBackgroundEffectManager {
    pub(crate) fn bind(globals: &GlobalList, qh: &QueueHandle<WprsClientState>) -> Option<Self> {
        let global_name = globals.contents().with_list(|list| {
            list.iter()
                .find(|g| g.interface == ExtBackgroundEffectManagerV1::interface().name)
                .map(|g| g.name)
        });
        let Some(global_name) = global_name else {
            warn!("ext_background_effect_manager_v1 is not available.");
            return None;
        };
        match globals.bind::<ExtBackgroundEffectManagerV1, _, _>(qh, 1..=1, ()) {
            Ok(manager) => Some(Self {
                global_name,
                manager,
                blur_supported: false,
            }),
            Err(err) => {
                warn!("ext_background_effect_manager_v1 is not available: {err}");
                None
            },
        }
    }

    pub(crate) fn bind_runtime(
        registry: &RegistryState,
        qh: &QueueHandle<WprsClientState>,
        name: u32,
    ) -> Option<Self> {
        match registry.bind_specific::<ExtBackgroundEffectManagerV1, _, _>(qh, name, 1..=1, ()) {
            Ok(manager) => Some(Self {
                global_name: name,
                manager,
                blur_supported: false,
            }),
            Err(err) => {
                warn!(
                    name,
                    "Failed to bind runtime ext_background_effect_manager_v1: {err}"
                );
                None
            },
        }
    }

    pub(crate) fn global_name(&self) -> u32 {
        self.global_name
    }

    pub(crate) fn manager(&self) -> &ExtBackgroundEffectManagerV1 {
        &self.manager
    }

    pub(crate) fn supports_blur(&self) -> bool {
        self.blur_supported
    }

    pub(crate) fn update_capabilities(&mut self, raw_bits: u32) -> BlurCapabilityTransition {
        let was_blur_supported = self.blur_supported;
        let is_blur_supported = capability_bits_support_blur(raw_bits);
        self.blur_supported = is_blur_supported;
        plan_blur_capability_transition(was_blur_supported, is_blur_supported)
    }

    pub(crate) fn get_background_effect(
        &self,
        surface: &WlSurface,
        qh: &QueueHandle<WprsClientState>,
    ) -> HostBackgroundEffectSurface {
        HostBackgroundEffectSurface(self.manager.get_background_effect(surface, qh, ()))
    }
}

impl Drop for HostBackgroundEffectManager {
    fn drop(&mut self) {
        self.manager.destroy();
    }
}

impl RegistryHandler<WprsClientState> for HostBackgroundEffectManager {
    fn new_global(
        data: &mut WprsClientState,
        _conn: &Connection,
        qh: &QueueHandle<WprsClientState>,
        name: u32,
        interface: &str,
        _version: u32,
    ) {
        if interface == ExtBackgroundEffectManagerV1::interface().name {
            data.on_background_effect_global_added(qh, name);
        }
    }

    fn remove_global(
        data: &mut WprsClientState,
        _conn: &Connection,
        _qh: &QueueHandle<WprsClientState>,
        name: u32,
        interface: &str,
    ) {
        if interface == ExtBackgroundEffectManagerV1::interface().name {
            data.on_background_effect_global_removed(name);
        }
    }
}

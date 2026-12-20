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

//! Host `wp_color_representation_v1` client wrappers, capability tracking, and
//! dynamic registry handler for `wprsc` (`35.10.A`, `CM3`).

use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::QueueHandle;
use smithay_client_toolkit::reexports::client::WEnum;
use smithay_client_toolkit::reexports::client::globals::GlobalList;
#[cfg(all(target_os = "linux", feature = "vulkan"))]
use smithay_client_toolkit::reexports::client::protocol::wl_surface::WlSurface;
use smithay_client_toolkit::reexports::protocols::wp::color_representation::v1::client::wp_color_representation_manager_v1::WpColorRepresentationManagerV1;
#[cfg(all(target_os = "linux", feature = "vulkan"))]
use smithay_client_toolkit::reexports::protocols::wp::color_representation::v1::client::wp_color_representation_surface_v1::ChromaLocation;
use smithay_client_toolkit::reexports::protocols::wp::color_representation::v1::client::wp_color_representation_surface_v1::Coefficients;
use smithay_client_toolkit::reexports::protocols::wp::color_representation::v1::client::wp_color_representation_surface_v1::Range;
#[cfg(all(target_os = "linux", feature = "vulkan"))]
use smithay_client_toolkit::reexports::protocols::wp::color_representation::v1::client::wp_color_representation_surface_v1::WpColorRepresentationSurfaceV1;
use smithay_client_toolkit::registry::RegistryHandler;
use smithay_client_toolkit::registry::RegistryState;
use wprs_protocol::prelude::*;
#[cfg(any(all(target_os = "linux", feature = "vulkan"), test))]
use wprs_protocol::serialization::VideoColorSpace;

use crate::client::WprsClientState;

#[cfg(test)]
#[path = "color_representation_tests.rs"]
mod tests;

/// Chooses a host-advertised `(Coefficients, Range)` pair for an `NV12`
/// video frame without ever sending an unadvertised combination (which would
/// trigger a fatal `wp_color_representation_surface_v1::Error::Coefficients`
/// protocol kill on the host compositor).
#[cfg(any(all(target_os = "linux", feature = "vulkan"), test))]
pub(crate) fn choose_host_nv12_color_representation(
    frame_cs: VideoColorSpace,
    supports_bt709_full: bool,
    supports_bt709_limited: bool,
) -> Option<(Coefficients, Range)> {
    match frame_cs {
        VideoColorSpace::Bt709Full => {
            if supports_bt709_full {
                Some((Coefficients::Bt709, Range::Full))
            } else if supports_bt709_limited {
                Some((Coefficients::Bt709, Range::Limited))
            } else {
                None
            }
        },
        VideoColorSpace::Bt709Limited => {
            supports_bt709_limited.then_some((Coefficients::Bt709, Range::Limited))
        },
    }
}

/// RAII wrapper around a host `wp_color_representation_surface_v1` proxy that
/// sends `destroy` on drop.
///
/// Per `color-representation-v1.xml`, `wp_color_representation_surface_v1` has
/// no `unset_*` request: switching a `wl_surface` from `NV12` back to an RGB
/// buffer requires dropping this wrapper strictly before committing the RGB
/// buffer so the host compositor does not kill the client with
/// `Error::PixelFormat` (`CM3`).
#[cfg(all(target_os = "linux", feature = "vulkan"))]
#[derive(Debug)]
pub(crate) struct HostColorRepresentationSurface {
    proxy: WpColorRepresentationSurfaceV1,
    applied: Option<(Coefficients, Range, ChromaLocation)>,
}

#[cfg(all(target_os = "linux", feature = "vulkan"))]
impl HostColorRepresentationSurface {
    fn new(proxy: WpColorRepresentationSurfaceV1) -> Self {
        Self {
            proxy,
            applied: None,
        }
    }

    /// Sets BT.709 coefficients, range, and center-sited 4:2:0 chroma location
    /// (`Type1`, matching `wprsd`'s `bgra_to_nv12.comp` and VUI) if changed.
    pub(crate) fn set_nv12(&mut self, coefficients: Coefficients, range: Range) {
        let desired = (coefficients, range, ChromaLocation::Type1);
        if self.applied == Some(desired) {
            return;
        }
        self.proxy.set_coefficients_and_range(coefficients, range);
        self.proxy.set_chroma_location(ChromaLocation::Type1);
        self.applied = Some(desired);
    }
}

#[cfg(all(target_os = "linux", feature = "vulkan"))]
impl Drop for HostColorRepresentationSurface {
    fn drop(&mut self) {
        self.proxy.destroy();
    }
}

/// Bound host `wp_color_representation_manager_v1` (v1) global tracking
/// advertised `(Coefficients, Range)` pairs with RAII `destroy()` on drop and
/// dynamic registry attach/remove support.
#[derive(Debug)]
pub(crate) struct HostColorRepresentationManager {
    global_name: u32,
    manager: WpColorRepresentationManagerV1,
    pending_bt709_full: bool,
    pending_bt709_limited: bool,
    supports_bt709_full: bool,
    supports_bt709_limited: bool,
    done: bool,
}

impl HostColorRepresentationManager {
    pub(crate) fn bind(globals: &GlobalList, qh: &QueueHandle<WprsClientState>) -> Option<Self> {
        let global_name = globals.contents().with_list(|list| {
            list.iter()
                .find(|g| g.interface == WpColorRepresentationManagerV1::interface().name)
                .map(|g| g.name)
        });
        let Some(global_name) = global_name else {
            debug!("wp_color_representation_manager_v1 is not available on host compositor.");
            return None;
        };
        match globals.bind::<WpColorRepresentationManagerV1, _, _>(qh, 1..=1, ()) {
            Ok(manager) => Some(Self {
                global_name,
                manager,
                pending_bt709_full: false,
                pending_bt709_limited: false,
                supports_bt709_full: false,
                supports_bt709_limited: false,
                done: false,
            }),
            Err(err) => {
                debug!("wp_color_representation_manager_v1 bind failed: {err}");
                None
            },
        }
    }

    pub(crate) fn bind_runtime(
        registry: &RegistryState,
        qh: &QueueHandle<WprsClientState>,
        name: u32,
    ) -> Option<Self> {
        match registry.bind_specific::<WpColorRepresentationManagerV1, _, _>(qh, name, 1..=1, ()) {
            Ok(manager) => Some(Self {
                global_name: name,
                manager,
                pending_bt709_full: false,
                pending_bt709_limited: false,
                supports_bt709_full: false,
                supports_bt709_limited: false,
                done: false,
            }),
            Err(err) => {
                warn!(
                    name,
                    "Failed to bind runtime wp_color_representation_manager_v1: {err}"
                );
                None
            },
        }
    }

    pub(crate) fn global_name(&self) -> u32 {
        self.global_name
    }

    pub(crate) fn manager(&self) -> &WpColorRepresentationManagerV1 {
        &self.manager
    }

    pub(crate) fn supports_bt709_full(&self) -> bool {
        self.done && self.supports_bt709_full
    }

    pub(crate) fn supports_bt709_limited(&self) -> bool {
        self.done && self.supports_bt709_limited
    }

    pub(crate) fn record_supported_coefficients_and_ranges(
        &mut self,
        coefficients: WEnum<Coefficients>,
        range: WEnum<Range>,
    ) {
        if let (WEnum::Value(Coefficients::Bt709), WEnum::Value(r)) = (coefficients, range) {
            match r {
                Range::Full => self.pending_bt709_full = true,
                Range::Limited => self.pending_bt709_limited = true,
                _ => {},
            }
        }
    }

    /// Latches advertised `(Coefficients, Range)` capabilities on `done`.
    /// Returns `true` if effective BT.709 full/limited support changed.
    pub(crate) fn on_done(&mut self) -> bool {
        let prev = (self.supports_bt709_full(), self.supports_bt709_limited());
        self.supports_bt709_full = self.pending_bt709_full;
        self.supports_bt709_limited = self.pending_bt709_limited;
        self.done = true;
        let next = (self.supports_bt709_full(), self.supports_bt709_limited());
        prev != next
    }

    #[cfg(all(target_os = "linux", feature = "vulkan"))]
    pub(crate) fn choose_nv12(&self, frame_cs: VideoColorSpace) -> Option<(Coefficients, Range)> {
        choose_host_nv12_color_representation(
            frame_cs,
            self.supports_bt709_full(),
            self.supports_bt709_limited(),
        )
    }

    #[cfg(all(target_os = "linux", feature = "vulkan"))]
    pub(crate) fn get_surface(
        &self,
        surface: &WlSurface,
        qh: &QueueHandle<WprsClientState>,
    ) -> HostColorRepresentationSurface {
        HostColorRepresentationSurface::new(self.manager.get_surface(surface, qh, ()))
    }
}

impl Drop for HostColorRepresentationManager {
    fn drop(&mut self) {
        self.manager.destroy();
    }
}

impl RegistryHandler<WprsClientState> for HostColorRepresentationManager {
    fn new_global(
        data: &mut WprsClientState,
        _conn: &Connection,
        qh: &QueueHandle<WprsClientState>,
        name: u32,
        interface: &str,
        _version: u32,
    ) {
        if interface == WpColorRepresentationManagerV1::interface().name {
            data.on_color_representation_global_added(qh, name);
        }
    }

    fn remove_global(
        data: &mut WprsClientState,
        _conn: &Connection,
        _qh: &QueueHandle<WprsClientState>,
        name: u32,
        interface: &str,
    ) {
        if interface == WpColorRepresentationManagerV1::interface().name {
            data.on_color_representation_global_removed(name);
        }
    }
}

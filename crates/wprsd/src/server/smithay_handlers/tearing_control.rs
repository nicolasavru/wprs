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

//! Server-side `wp_tearing_control_v1` global and double-buffered per-surface
//! presentation hint handling for `wprsd`.

use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;

use smithay::reexports::wayland_protocols::wp::tearing_control::v1::server::wp_tearing_control_manager_v1;
use smithay::reexports::wayland_protocols::wp::tearing_control::v1::server::wp_tearing_control_manager_v1::WpTearingControlManagerV1;
use smithay::reexports::wayland_protocols::wp::tearing_control::v1::server::wp_tearing_control_v1;
use smithay::reexports::wayland_protocols::wp::tearing_control::v1::server::wp_tearing_control_v1::WpTearingControlV1;
use smithay::reexports::wayland_server::Client;
use smithay::reexports::wayland_server::DataInit;
use smithay::reexports::wayland_server::Dispatch;
use smithay::reexports::wayland_server::DisplayHandle;
use smithay::reexports::wayland_server::GlobalDispatch;
use smithay::reexports::wayland_server::New;
use smithay::reexports::wayland_server::Resource;
use smithay::reexports::wayland_server::WEnum;
use smithay::reexports::wayland_server::Weak;
use smithay::reexports::wayland_server::backend::ClientId as BackendClientId;
use smithay::reexports::wayland_server::backend::GlobalId;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
use smithay::wayland::compositor;
use smithay::wayland::compositor::Cacheable;

use super::ClientState;
use wprs_protocol::prelude::*;
use wprs_protocol::serialization::wayland::PresentationHint;
use crate::server::WprsServerState;

#[cfg(test)]
#[path = "tearing_control_tests.rs"]
mod tests;

/// Double-buffered `wp_tearing_control_v1` state stored on a `wl_surface`.
#[derive(Debug, Default, Copy, Clone, Eq, PartialEq)]
pub(crate) struct TearingControlSurfaceCachedState {
    pub(crate) hint: PresentationHint,
}

impl Cacheable for TearingControlSurfaceCachedState {
    fn commit(&mut self, _dh: &DisplayHandle) -> Self {
        *self
    }

    fn merge_into(self, into: &mut Self, _dh: &DisplayHandle) {
        *into = self;
    }
}

#[derive(Debug, Default)]
struct TearingControlSurfaceData {
    is_resource_attached: AtomicBool,
}

/// User data stored on each live `wp_tearing_control_v1` resource.
#[derive(Debug)]
pub(crate) struct TearingControlUserData {
    surface: Weak<WlSurface>,
    detached: AtomicBool,
}

impl TearingControlUserData {
    fn new(surface: &WlSurface) -> Self {
        Self {
            surface: surface.downgrade(),
            detached: AtomicBool::new(false),
        }
    }

    fn detach_and_reset(&self) {
        if self.detached.swap(true, Ordering::AcqRel) {
            return;
        }
        // Per `tearing-control-v1.xml`, once the `wl_surface` is destroyed the
        // tearing-control object becomes inert (do not post a protocol error).
        let Ok(surface) = self.surface.upgrade() else {
            return;
        };
        compositor::with_states(&surface, |states| {
            if let Some(data) = states.data_map.get::<TearingControlSurfaceData>() {
                data.is_resource_attached.store(false, Ordering::Release);
            }
            states
                .cached_state
                .get::<TearingControlSurfaceCachedState>()
                .pending()
                .hint = PresentationHint::Vsync;
        });
    }
}

/// Advertises `wp_tearing_control_manager_v1` (v1) to remote Wayland clients.
#[derive(Debug)]
pub struct TearingControlManagerState {
    _global: GlobalId,
}

impl TearingControlManagerState {
    pub fn new(dh: &DisplayHandle) -> Self {
        let global = dh.create_global::<WprsServerState, WpTearingControlManagerV1, _>(1, ());
        Self { _global: global }
    }
}

fn map_protocol_hint(
    hint: WEnum<wp_tearing_control_v1::PresentationHint>,
) -> Option<PresentationHint> {
    match hint {
        WEnum::Value(wp_tearing_control_v1::PresentationHint::Vsync) => {
            Some(PresentationHint::Vsync)
        },
        WEnum::Value(wp_tearing_control_v1::PresentationHint::Async) => {
            Some(PresentationHint::Async)
        },
        WEnum::Unknown(raw) => {
            warn!(
                raw,
                "Ignoring unknown wp_tearing_control_v1 presentation_hint."
            );
            None
        },
        _ => None,
    }
}

impl GlobalDispatch<WpTearingControlManagerV1, ()> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &Client,
        resource: New<WpTearingControlManagerV1>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }

    fn can_view(client: Client, _global_data: &()) -> bool {
        client.get_data::<ClientState>().is_some()
    }
}

impl Dispatch<WpTearingControlManagerV1, ()> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn request(
        _state: &mut Self,
        _client: &Client,
        manager: &WpTearingControlManagerV1,
        request: wp_tearing_control_manager_v1::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            wp_tearing_control_manager_v1::Request::GetTearingControl { id, surface } => {
                let already_taken = compositor::with_states(&surface, |states| {
                    states
                        .data_map
                        .insert_if_missing_threadsafe(TearingControlSurfaceData::default);
                    let data = states
                        .data_map
                        .get::<TearingControlSurfaceData>()
                        .expect("inserted above");
                    data.is_resource_attached.swap(true, Ordering::AcqRel)
                });
                if already_taken {
                    manager.post_error(
                        wp_tearing_control_manager_v1::Error::TearingControlExists,
                        "wl_surface already has a wp_tearing_control_v1 object attached",
                    );
                } else {
                    data_init.init(id, TearingControlUserData::new(&surface));
                }
            },
            wp_tearing_control_manager_v1::Request::Destroy => {},
            _ => {},
        }
    }
}

impl Dispatch<WpTearingControlV1, TearingControlUserData> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn request(
        _state: &mut Self,
        _client: &Client,
        _obj: &WpTearingControlV1,
        request: wp_tearing_control_v1::Request,
        data: &TearingControlUserData,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            wp_tearing_control_v1::Request::SetPresentationHint { hint } => {
                let Some(mapped) = map_protocol_hint(hint) else {
                    return;
                };
                // Per protocol, the object is inert after `wl_surface` destruction.
                let Ok(surface) = data.surface.upgrade() else {
                    return;
                };
                compositor::with_states(&surface, |states| {
                    states
                        .cached_state
                        .get::<TearingControlSurfaceCachedState>()
                        .pending()
                        .hint = mapped;
                });
            },
            wp_tearing_control_v1::Request::Destroy => {
                data.detach_and_reset();
            },
            _ => {},
        }
    }

    fn destroyed(
        _state: &mut Self,
        _client: BackendClientId,
        _resource: &WpTearingControlV1,
        data: &TearingControlUserData,
    ) {
        data.detach_and_reset();
    }
}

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

//! Host `wp_alpha_modifier_v1` client wrapper, pure transition planning, and
//! dynamic registry handler for `wprsc`.

use std::cmp::Reverse;
use std::collections::HashSet;

use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::QueueHandle;
use smithay_client_toolkit::reexports::client::globals::GlobalList;
use smithay_client_toolkit::reexports::client::protocol::wl_surface::WlSurface;
use smithay_client_toolkit::reexports::protocols::wp::alpha_modifier::v1::client::wp_alpha_modifier_surface_v1::WpAlphaModifierSurfaceV1;
use smithay_client_toolkit::reexports::protocols::wp::alpha_modifier::v1::client::wp_alpha_modifier_v1::WpAlphaModifierV1;
use smithay_client_toolkit::registry::RegistryHandler;
use smithay_client_toolkit::registry::RegistryState;

use crate::client::WprsClientState;
use crate::prelude::*;
use crate::serialization::wayland::WlSurfaceId;
use crate::serialization::wayland::normalize_alpha_multiplier;

#[cfg(test)]
#[path = "alpha_modifier_tests.rs"]
mod tests;

/// Host `wp_alpha_modifier_surface_v1` action required to transition a surface
/// from its currently applied multiplier to a newly committed multiplier.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) enum AlphaModifierAction {
    /// No Wayland requests needed (already in the desired state).
    Noop,
    /// Create `wp_alpha_modifier_surface_v1` if absent and call
    /// `set_multiplier(factor)`.
    SetMultiplier(u32),
    /// Destroy the existing `wp_alpha_modifier_surface_v1` before
    /// `wl_surface.commit()` so the surface resets to the protocol default
    /// (`1.0`).
    DestroySurface,
}

/// Computes the host `wp_alpha_modifier_surface_v1` transition for a surface.
///
/// `applied` is `Some(factor)` when a live `wp_alpha_modifier_surface_v1` proxy
/// currently holds `factor`, or `None` when no proxy is attached. Both inputs
/// are normalized via [`normalize_alpha_multiplier`].
pub(crate) fn plan_alpha_modifier_update(
    applied: Option<u32>,
    desired: Option<u32>,
) -> AlphaModifierAction {
    let applied = normalize_alpha_multiplier(applied);
    let desired = normalize_alpha_multiplier(desired);
    match (applied, desired) {
        (a, d) if a == d => AlphaModifierAction::Noop,
        (_, Some(factor)) => AlphaModifierAction::SetMultiplier(factor),
        (Some(_), None) => AlphaModifierAction::DestroySurface,
        (None, None) => unreachable!(),
    }
}

/// Computes a deterministic bottom-up `wl_surface.commit()` order for surfaces
/// whose host alpha multiplier was freshly materialized (e.g., on dynamic
/// `wp_alpha_modifier_v1` global re-advertisement).
///
/// `sync_parent_of(id)` returns `Some(parent)` only when `id` is a synchronized
/// subsurface whose pending state requires `parent` to commit before taking
/// effect. Every synchronized child precedes its ancestors so one pass flushes
/// arbitrary synchronized subsurface chains without duplicate commits.
pub(crate) fn collect_alpha_modifier_commit_order<F>(
    updated: &[WlSurfaceId],
    max_depth: usize,
    sync_parent_of: F,
) -> Vec<WlSurfaceId>
where
    F: Fn(WlSurfaceId) -> Option<WlSurfaceId>,
{
    let mut to_commit = HashSet::new();
    for &id in updated {
        let mut cur = id;
        for _ in 0..=max_depth {
            if !to_commit.insert(cur) {
                break;
            }
            let Some(parent) = sync_parent_of(cur) else {
                break;
            };
            cur = parent;
        }
    }

    let mut ordered: Vec<(usize, WlSurfaceId)> = to_commit
        .into_iter()
        .map(|id| {
            let mut depth = 0usize;
            let mut cur = id;
            while depth < max_depth {
                let Some(parent) = sync_parent_of(cur) else {
                    break;
                };
                depth += 1;
                cur = parent;
            }
            (depth, id)
        })
        .collect();
    ordered.sort_by_key(|&(depth, id)| (Reverse(depth), id.0));
    ordered.into_iter().map(|(_, id)| id).collect()
}

/// RAII wrapper around a host `wp_alpha_modifier_surface_v1` proxy that sends
/// `destroy` on drop.
///
/// Must always be dropped strictly before the associated `wl_surface` is
/// destroyed and strictly before [`HostAlphaModifierManager`] is dropped.
#[derive(Debug)]
pub(crate) struct HostAlphaModifierSurface(WpAlphaModifierSurfaceV1);

impl HostAlphaModifierSurface {
    pub(crate) fn set_multiplier(&self, factor: u32) {
        self.0.set_multiplier(factor);
    }
}

impl Drop for HostAlphaModifierSurface {
    fn drop(&mut self) {
        self.0.destroy();
    }
}

// TODO: Replace this thin wrapper with an upstream `smithay-client-toolkit`
// `wp_alpha_modifier_v1` helper if SCTK adds one (0.21.1 does not provide a
// client-side wrapper for `alpha-modifier-v1`).
/// Bound host `wp_alpha_modifier_v1` (v1) global with RAII `destroy()` on drop
/// and dynamic registry attach/remove support.
#[derive(Debug)]
pub(crate) struct HostAlphaModifierManager {
    global_name: u32,
    manager: WpAlphaModifierV1,
}

impl HostAlphaModifierManager {
    pub(crate) fn bind(globals: &GlobalList, qh: &QueueHandle<WprsClientState>) -> Option<Self> {
        let global_name = globals.contents().with_list(|list| {
            list.iter()
                .find(|g| g.interface == WpAlphaModifierV1::interface().name)
                .map(|g| g.name)
        });
        let Some(global_name) = global_name else {
            warn!("wp_alpha_modifier_v1 is not available.");
            return None;
        };
        match globals.bind::<WpAlphaModifierV1, _, _>(qh, 1..=1, ()) {
            Ok(manager) => Some(Self {
                global_name,
                manager,
            }),
            Err(err) => {
                warn!("wp_alpha_modifier_v1 is not available: {err}");
                None
            },
        }
    }

    pub(crate) fn bind_runtime(
        registry: &RegistryState,
        qh: &QueueHandle<WprsClientState>,
        name: u32,
    ) -> Option<Self> {
        match registry.bind_specific::<WpAlphaModifierV1, _, _>(qh, name, 1..=1, ()) {
            Ok(manager) => Some(Self {
                global_name: name,
                manager,
            }),
            Err(err) => {
                warn!(name, "Failed to bind runtime wp_alpha_modifier_v1: {err}");
                None
            },
        }
    }

    pub(crate) fn global_name(&self) -> u32 {
        self.global_name
    }

    pub(crate) fn get_surface(
        &self,
        surface: &WlSurface,
        qh: &QueueHandle<WprsClientState>,
    ) -> HostAlphaModifierSurface {
        HostAlphaModifierSurface(self.manager.get_surface(surface, qh, ()))
    }
}

impl Drop for HostAlphaModifierManager {
    fn drop(&mut self) {
        self.manager.destroy();
    }
}

impl RegistryHandler<WprsClientState> for HostAlphaModifierManager {
    fn new_global(
        data: &mut WprsClientState,
        _conn: &Connection,
        qh: &QueueHandle<WprsClientState>,
        name: u32,
        interface: &str,
        _version: u32,
    ) {
        if interface == WpAlphaModifierV1::interface().name {
            data.on_alpha_modifier_global_added(qh, name);
        }
    }

    fn remove_global(
        data: &mut WprsClientState,
        _conn: &Connection,
        _qh: &QueueHandle<WprsClientState>,
        name: u32,
        interface: &str,
    ) {
        if interface == WpAlphaModifierV1::interface().name {
            data.on_alpha_modifier_global_removed(name);
        }
    }
}

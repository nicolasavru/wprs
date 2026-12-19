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

//! Host `xdg_toplevel_tag_v1` client wrapper, pure transition planning, and
//! dynamic registry handler for `wprsc`.

use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::QueueHandle;
use smithay_client_toolkit::reexports::client::globals::GlobalList;
use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_toplevel::XdgToplevel;
use smithay_client_toolkit::reexports::protocols::xdg::toplevel_tag::v1::client::xdg_toplevel_tag_manager_v1::XdgToplevelTagManagerV1;
use smithay_client_toolkit::registry::RegistryHandler;
use smithay_client_toolkit::registry::RegistryState;

use crate::client::WprsClientState;
use wprs_protocol::prelude::*;

#[cfg(test)]
#[path = "toplevel_tag_tests.rs"]
mod tests;

/// Host `xdg_toplevel_tag_manager_v1` action required to synchronize a single
/// toplevel tag or description property with the host compositor.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) enum ToplevelTagAction<'a> {
    /// Host compositor already matches the desired value (or neither has ever
    /// been set).
    Noop,
    /// Send `set_toplevel_tag` or `set_toplevel_description` with the given
    /// string (`""` clears a previously applied value).
    Send(&'a str),
}

/// Computes the host `xdg_toplevel_tag_manager_v1` request needed to transition
/// a toplevel property from `applied` to `desired`.
///
/// Empty strings (and strings containing interior NUL bytes) represent an unset
/// value. Clearing (`Some(_) -> None`) emits `Send("")` only when a non-empty
/// value was previously applied on the host `xdg_toplevel`.
pub(crate) fn plan_toplevel_tag_update<'a>(
    applied: Option<&str>,
    desired: Option<&'a str>,
) -> ToplevelTagAction<'a> {
    let applied = applied.filter(|s| !s.is_empty() && !s.contains('\0'));
    let desired = desired.filter(|s| !s.is_empty() && !s.contains('\0'));
    if applied == desired {
        ToplevelTagAction::Noop
    } else {
        ToplevelTagAction::Send(desired.unwrap_or(""))
    }
}

// TODO: Replace this thin wrapper with an upstream `smithay-client-toolkit`
// `xdg_toplevel_tag_v1` helper if SCTK adds one (0.21.1 does not provide a
// client-side wrapper for `xdg-toplevel-tag-v1`).
/// Bound host `xdg_toplevel_tag_manager_v1` (v1) global with RAII `destroy()`
/// on drop and dynamic registry attach/remove support.
#[derive(Debug)]
pub(crate) struct HostToplevelTagManager {
    global_name: u32,
    manager: XdgToplevelTagManagerV1,
}

impl HostToplevelTagManager {
    pub(crate) fn bind(globals: &GlobalList, qh: &QueueHandle<WprsClientState>) -> Option<Self> {
        let global_name = globals.contents().with_list(|list| {
            list.iter()
                .find(|g| g.interface == XdgToplevelTagManagerV1::interface().name)
                .map(|g| g.name)
        });
        let Some(global_name) = global_name else {
            warn!("xdg_toplevel_tag_manager_v1 is not available.");
            return None;
        };
        match globals.bind::<XdgToplevelTagManagerV1, _, _>(qh, 1..=1, ()) {
            Ok(manager) => Some(Self {
                global_name,
                manager,
            }),
            Err(err) => {
                warn!("xdg_toplevel_tag_manager_v1 is not available: {err}");
                None
            },
        }
    }

    pub(crate) fn bind_runtime(
        registry: &RegistryState,
        qh: &QueueHandle<WprsClientState>,
        name: u32,
    ) -> Option<Self> {
        match registry.bind_specific::<XdgToplevelTagManagerV1, _, _>(qh, name, 1..=1, ()) {
            Ok(manager) => Some(Self {
                global_name: name,
                manager,
            }),
            Err(err) => {
                warn!(
                    name,
                    "Failed to bind runtime xdg_toplevel_tag_manager_v1: {err}"
                );
                None
            },
        }
    }

    pub(crate) fn global_name(&self) -> u32 {
        self.global_name
    }

    pub(crate) fn set_toplevel_tag(&self, toplevel: &XdgToplevel, tag: &str) {
        self.manager.set_toplevel_tag(toplevel, tag.to_owned());
    }

    pub(crate) fn set_toplevel_description(&self, toplevel: &XdgToplevel, description: &str) {
        self.manager
            .set_toplevel_description(toplevel, description.to_owned());
    }
}

impl Drop for HostToplevelTagManager {
    fn drop(&mut self) {
        self.manager.destroy();
    }
}

impl RegistryHandler<WprsClientState> for HostToplevelTagManager {
    fn new_global(
        data: &mut WprsClientState,
        _conn: &Connection,
        qh: &QueueHandle<WprsClientState>,
        name: u32,
        interface: &str,
        _version: u32,
    ) {
        if interface == XdgToplevelTagManagerV1::interface().name {
            data.on_toplevel_tag_global_added(qh, name);
        }
    }

    fn remove_global(
        data: &mut WprsClientState,
        _conn: &Connection,
        _qh: &QueueHandle<WprsClientState>,
        name: u32,
        interface: &str,
    ) {
        if interface == XdgToplevelTagManagerV1::interface().name {
            data.on_toplevel_tag_global_removed(name);
        }
    }
}

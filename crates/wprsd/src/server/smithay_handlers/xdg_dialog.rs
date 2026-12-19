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

//! `xdg_dialog_v1` global, per-toplevel dialog registry, and request handlers
//! for `wprsd`.

use std::collections::HashMap;
use std::hash::Hash;

use smithay::reexports::wayland_protocols::xdg::dialog::v1::server::xdg_dialog_v1;
use smithay::reexports::wayland_protocols::xdg::dialog::v1::server::xdg_dialog_v1::XdgDialogV1;
use smithay::reexports::wayland_protocols::xdg::dialog::v1::server::xdg_wm_dialog_v1;
use smithay::reexports::wayland_protocols::xdg::dialog::v1::server::xdg_wm_dialog_v1::XdgWmDialogV1;
use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_toplevel::XdgToplevel;
use smithay::reexports::wayland_server::Client;
use smithay::reexports::wayland_server::DataInit;
use smithay::reexports::wayland_server::Dispatch;
use smithay::reexports::wayland_server::DisplayHandle;
use smithay::reexports::wayland_server::GlobalDispatch;
use smithay::reexports::wayland_server::New;
use smithay::reexports::wayland_server::Resource;
use smithay::reexports::wayland_server::backend::ClientId as BackendClientId;
use smithay::reexports::wayland_server::backend::GlobalId;
use smithay::reexports::wayland_server::backend::ObjectId;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
use smithay::wayland::compositor;
use wprs_protocol::prelude::*;
use wprs_protocol::serialization::ClientId;
use wprs_protocol::serialization::Request;
use wprs_protocol::serialization::SendType;
use wprs_protocol::serialization::wayland::ClientSurface;
use wprs_protocol::serialization::wayland::Role;
use wprs_protocol::serialization::wayland::WlSurfaceId;
use wprs_protocol::serialization::xdg_shell::DialogHint;
use wprs_protocol::serialization::xdg_shell::ToplevelRequest;
use wprs_protocol::serialization::xdg_shell::ToplevelRequestPayload;

use crate::proto_conv::ClientIdExt;
use crate::proto_conv::WlSurfaceIdExt;
use crate::server::LockedSurfaceState;
use crate::server::WprsServerState;

/// Monotonic internal identifier for a live `xdg_dialog_v1` resource.
#[derive(Debug, Copy, Clone, Hash, Eq, PartialEq, Ord, PartialOrd)]
pub(crate) struct XdgDialogHandle(u64);

#[derive(Debug, Clone, Eq, PartialEq)]
struct DialogEntry<K, T> {
    toplevel_key: K,
    target: T,
}

/// Pure-Rust one-to-one registry binding each live `xdg_toplevel` to at most
/// one `xdg_dialog_v1` handle.
///
/// Guarantees:
/// - `already_used` detection while a dialog is attached to a toplevel.
/// - Re-creation on the same toplevel immediately after `xdg_dialog_v1.destroy`.
/// - Idempotent teardown across explicit `Request::Destroy` and implicit
///   `Dispatch::destroyed`.
/// - Strict inertness of surviving `xdg_dialog_v1` handles after their
///   `xdg_toplevel` is destroyed, even if the client later reuses the same
///   toplevel key or `wl_surface`.
#[derive(Debug)]
pub(crate) struct XdgDialogRegistry<K, T> {
    next_id: u64,
    by_handle: HashMap<XdgDialogHandle, DialogEntry<K, T>>,
    by_toplevel: HashMap<K, XdgDialogHandle>,
}

impl<K, T> XdgDialogRegistry<K, T>
where
    K: Eq + Hash + Clone,
{
    pub(crate) fn new() -> Self {
        Self {
            next_id: 1,
            by_handle: HashMap::new(),
            by_toplevel: HashMap::new(),
        }
    }

    pub(crate) fn live_dialog_count(&self) -> usize {
        self.by_handle.len()
    }

    pub(crate) fn has_dialog_for_toplevel(&self, toplevel_key: &K) -> bool {
        self.by_toplevel.contains_key(toplevel_key)
    }

    fn allocate_handle(&mut self) -> XdgDialogHandle {
        let id = self.next_id;
        self.next_id = self
            .next_id
            .checked_add(1)
            .expect("XdgDialogHandle counter overflowed u64");
        XdgDialogHandle(id)
    }

    fn insert_allocated(&mut self, handle: XdgDialogHandle, toplevel_key: K, target: T) {
        let prev_handle = self.by_handle.insert(
            handle,
            DialogEntry {
                toplevel_key: toplevel_key.clone(),
                target,
            },
        );
        assert!(
            prev_handle.is_none(),
            "Duplicate XdgDialogHandle {handle:?}"
        );
        let prev_toplevel = self.by_toplevel.insert(toplevel_key, handle);
        assert!(
            prev_toplevel.is_none(),
            "Toplevel already had an active xdg_dialog_v1"
        );
    }

    #[cfg(test)]
    pub(crate) fn create(&mut self, toplevel_key: K, target: T) -> Option<XdgDialogHandle> {
        if self.has_dialog_for_toplevel(&toplevel_key) {
            return None;
        }
        let handle = self.allocate_handle();
        self.insert_allocated(handle, toplevel_key, target);
        Some(handle)
    }

    pub(crate) fn target(&self, handle: XdgDialogHandle) -> Option<&T> {
        self.by_handle.get(&handle).map(|entry| &entry.target)
    }

    /// Removes a dialog by handle (idempotent), freeing its toplevel slot for a
    /// future `get_xdg_dialog` call.
    pub(crate) fn destroy_dialog(&mut self, handle: XdgDialogHandle) -> Option<T> {
        let entry = self.by_handle.remove(&handle)?;
        let removed_handle = self.by_toplevel.remove(&entry.toplevel_key);
        assert_eq!(removed_handle, Some(handle));
        Some(entry.target)
    }

    /// Detaches any active dialog tied to a destroyed `xdg_toplevel`, rendering
    /// the surviving `xdg_dialog_v1` handle strictly inert.
    pub(crate) fn on_toplevel_destroyed(&mut self, toplevel_key: &K) -> Option<T> {
        let handle = self.by_toplevel.remove(toplevel_key)?;
        self.by_handle.remove(&handle).map(|entry| entry.target)
    }
}

impl<K, T> Default for XdgDialogRegistry<K, T>
where
    K: Eq + Hash + Clone,
{
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug, Clone)]
struct XdgDialogTarget {
    toplevel: XdgToplevel,
    surface: WlSurface,
}

/// Distinct global user data type so `GlobalDispatch<XdgWmDialogV1, ...>` does
/// not conflict with Smithay's `delegate_dispatch2!` blanket impls.
pub struct XdgDialogGlobalData;

/// Per-resource user data for `xdg_dialog_v1`.
///
/// Rejected or dead-toplevel requests initialize with `handle: None` so their
/// requests and destruction are guaranteed inert no-ops.
pub struct XdgDialogResourceData {
    handle: Option<XdgDialogHandle>,
}

impl XdgDialogResourceData {
    const fn live(handle: XdgDialogHandle) -> Self {
        Self {
            handle: Some(handle),
        }
    }

    const fn inert() -> Self {
        Self { handle: None }
    }
}

// TODO: Switch to `smithay::wayland::shell::xdg::dialog::XdgDialogState` once
// Smithay guards inert `xdg_dialog_v1` requests after `xdg_toplevel`
// destruction (currently Smithay mutates `XdgToplevelSurfaceRoleAttributes`
// without checking `self.alive()`, allowing a stale dialog to corrupt a
// recreated toplevel on the same `wl_surface` and suppress live callbacks),
// avoids `.unwrap()` on `get_toplevel()` in `get_xdg_dialog`, and implements
// `Dispatch2::destroyed()` for `XdgDialogV1`.
/// Server-side `xdg_wm_dialog_v1` (v1) global and per-toplevel dialog registry.
pub struct XdgDialogManagerState {
    _global: GlobalId,
    registry: XdgDialogRegistry<ObjectId, XdgDialogTarget>,
}

impl XdgDialogManagerState {
    pub fn new(dh: &DisplayHandle) -> Self {
        let global = dh.create_global::<WprsServerState, XdgWmDialogV1, _>(1, XdgDialogGlobalData);
        Self {
            _global: global,
            registry: XdgDialogRegistry::new(),
        }
    }

    pub fn live_dialog_count(&self) -> usize {
        self.registry.live_dialog_count()
    }
}

impl WprsServerState {
    fn update_toplevel_dialog_hint(
        &mut self,
        toplevel: &XdgToplevel,
        surface: &WlSurface,
        hint: DialogHint,
    ) {
        if !toplevel.is_alive() {
            debug!("Ignoring xdg_dialog_v1 update for dead xdg_toplevel.");
            return;
        }
        if !surface.is_alive() {
            debug!("Ignoring xdg_dialog_v1 update for dead wl_surface.");
            return;
        }
        let Some(client) = surface.client() else {
            debug!("Ignoring xdg_dialog_v1 update for surface without client.");
            return;
        };

        let surface_id = WlSurfaceId::from_surface(surface);
        let is_committed = self
            .active_session()
            .is_some_and(|session| session.is_surface_committed(surface_id));

        let changed = compositor::with_states(surface, |surface_data| {
            let Some(locked_state) = surface_data.data_map.get::<LockedSurfaceState>() else {
                return false;
            };
            let mut tracked = locked_state.0.lock().unwrap();
            let Some(Role::XdgToplevel(toplevel_state)) = &mut tracked.state.role else {
                return false;
            };
            if toplevel_state.dialog_hint == hint {
                return false;
            }
            toplevel_state.dialog_hint = hint;
            if !is_committed {
                tracked.dirty = true;
            }
            true
        });

        if changed && is_committed {
            self.serializer
                .writer()
                .send(SendType::Object(Request::Toplevel(ToplevelRequest {
                    surface: ClientSurface {
                        client: ClientId::from_client(&client),
                        surface: surface_id,
                    },
                    payload: ToplevelRequestPayload::SetDialogHint(hint),
                })));
        }
    }

    fn apply_dialog_hint_for_handle(&mut self, handle: XdgDialogHandle, hint: DialogHint) {
        let Some(target) = self
            .xdg_dialog_manager_state
            .registry
            .target(handle)
            .cloned()
        else {
            return;
        };
        if !target.toplevel.is_alive() || !target.surface.is_alive() {
            let _ = self
                .xdg_dialog_manager_state
                .registry
                .destroy_dialog(handle);
            return;
        }
        self.update_toplevel_dialog_hint(&target.toplevel, &target.surface, hint);
    }

    fn destroy_xdg_dialog(&mut self, handle: XdgDialogHandle) {
        if let Some(target) = self
            .xdg_dialog_manager_state
            .registry
            .destroy_dialog(handle)
        {
            self.update_toplevel_dialog_hint(&target.toplevel, &target.surface, DialogHint::None);
        }
    }

    /// Marks any `xdg_dialog_v1` tied to `toplevel` strictly inert when
    /// `xdg_toplevel` is destroyed.
    pub(crate) fn on_xdg_dialog_toplevel_destroyed(&mut self, toplevel: &XdgToplevel) {
        let _ = self
            .xdg_dialog_manager_state
            .registry
            .on_toplevel_destroyed(&toplevel.id());
    }
}

impl GlobalDispatch<XdgWmDialogV1, XdgDialogGlobalData> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &Client,
        resource: New<XdgWmDialogV1>,
        _global_data: &XdgDialogGlobalData,
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl Dispatch<XdgWmDialogV1, ()> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn request(
        state: &mut Self,
        _client: &Client,
        manager: &XdgWmDialogV1,
        request: xdg_wm_dialog_v1::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            xdg_wm_dialog_v1::Request::GetXdgDialog { id, toplevel } => {
                if !toplevel.is_alive() {
                    debug!("Ignoring xdg_wm_dialog_v1.get_xdg_dialog for dead xdg_toplevel.");
                    data_init.init(id, XdgDialogResourceData::inert());
                    return;
                }
                let Some(toplevel_surface) = state.xdg_shell_state.get_toplevel(&toplevel) else {
                    debug!("Ignoring xdg_wm_dialog_v1.get_xdg_dialog for unknown xdg_toplevel.");
                    data_init.init(id, XdgDialogResourceData::inert());
                    return;
                };
                let surface = toplevel_surface.wl_surface().clone();
                if !surface.is_alive() || surface.client().is_none() {
                    debug!("Ignoring xdg_wm_dialog_v1.get_xdg_dialog for dead wl_surface.");
                    data_init.init(id, XdgDialogResourceData::inert());
                    return;
                }
                let toplevel_id = toplevel.id();
                if state
                    .xdg_dialog_manager_state
                    .registry
                    .has_dialog_for_toplevel(&toplevel_id)
                {
                    manager.post_error(
                        xdg_wm_dialog_v1::Error::AlreadyUsed,
                        "The xdg_toplevel object already has an xdg_dialog_v1.",
                    );
                    data_init.init(id, XdgDialogResourceData::inert());
                    return;
                }
                let handle = state.xdg_dialog_manager_state.registry.allocate_handle();
                data_init.init(id, XdgDialogResourceData::live(handle));
                state.xdg_dialog_manager_state.registry.insert_allocated(
                    handle,
                    toplevel_id,
                    XdgDialogTarget {
                        toplevel: toplevel.clone(),
                        surface: surface.clone(),
                    },
                );
                state.update_toplevel_dialog_hint(&toplevel, &surface, DialogHint::Dialog);
            },
            xdg_wm_dialog_v1::Request::Destroy => {},
            _ => {},
        }
    }
}

impl Dispatch<XdgDialogV1, XdgDialogResourceData> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &XdgDialogV1,
        request: xdg_dialog_v1::Request,
        data: &XdgDialogResourceData,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        let Some(handle) = data.handle else {
            return;
        };
        match request {
            xdg_dialog_v1::Request::SetModal => {
                state.apply_dialog_hint_for_handle(handle, DialogHint::Modal);
            },
            xdg_dialog_v1::Request::UnsetModal => {
                state.apply_dialog_hint_for_handle(handle, DialogHint::Dialog);
            },
            xdg_dialog_v1::Request::Destroy => {
                state.destroy_xdg_dialog(handle);
            },
            _ => {},
        }
    }

    #[instrument(skip_all, level = "debug")]
    fn destroyed(
        state: &mut Self,
        _client: BackendClientId,
        _resource: &XdgDialogV1,
        data: &XdgDialogResourceData,
    ) {
        if let Some(handle) = data.handle {
            state.destroy_xdg_dialog(handle);
        }
    }
}

#[cfg(test)]
#[path = "xdg_dialog_tests.rs"]
mod tests;

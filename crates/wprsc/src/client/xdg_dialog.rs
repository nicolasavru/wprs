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

//! Host `xdg_dialog_v1` client wrappers, pure transition planning, and dynamic
//! registry handler for `wprsc`.

use smithay_client_toolkit::globals::GlobalData;
use smithay_client_toolkit::globals::ProvidesBoundGlobal;
use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::Dispatch;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::QueueHandle;
use smithay_client_toolkit::reexports::client::globals::GlobalList;
use smithay_client_toolkit::reexports::protocols::xdg::dialog::v1::client::xdg_dialog_v1::XdgDialogV1;
use smithay_client_toolkit::reexports::protocols::xdg::dialog::v1::client::xdg_wm_dialog_v1::XdgWmDialogV1;
use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_toplevel::XdgToplevel;
use smithay_client_toolkit::registry::RegistryHandler;
use smithay_client_toolkit::registry::RegistryState;
use smithay_client_toolkit::shell::xdg::XdgShell;
use wprs_protocol::prelude::*;
use wprs_protocol::serialization::xdg_shell::DialogHint;

use crate::client::WprsClientState;

#[cfg(test)]
#[path = "xdg_dialog_tests.rs"]
mod tests;

/// Host `xdg_dialog_v1` action required to transition a toplevel from its
/// currently applied [`DialogHint`] to its desired [`DialogHint`].
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) enum XdgDialogAction {
    /// Host compositor already matches the desired dialog hint.
    Noop,
    /// Create `xdg_dialog_v1` via `xdg_wm_dialog_v1.get_xdg_dialog` without
    /// calling `set_modal` (modeless dialog).
    CreateDialog,
    /// Create `xdg_dialog_v1` via `xdg_wm_dialog_v1.get_xdg_dialog` and
    /// immediately call `set_modal`.
    CreateModalDialog,
    /// Call `set_modal` on the existing `xdg_dialog_v1`.
    SetModal,
    /// Call `unset_modal` on the existing `xdg_dialog_v1`, preserving the
    /// dialog object as a modeless dialog.
    UnsetModal,
    /// Destroy the existing `xdg_dialog_v1` proxy (`xdg_dialog_v1.destroy`).
    DestroyDialog,
}

/// Computes the host `xdg_dialog_v1` operation needed to synchronize a
/// toplevel from `applied` to `desired`.
pub(crate) fn plan_xdg_dialog_update(applied: DialogHint, desired: DialogHint) -> XdgDialogAction {
    match (applied, desired) {
        (a, d) if a == d => XdgDialogAction::Noop,
        (DialogHint::None, DialogHint::Dialog) => XdgDialogAction::CreateDialog,
        (DialogHint::None, DialogHint::Modal) => XdgDialogAction::CreateModalDialog,
        (DialogHint::Dialog, DialogHint::Modal) => XdgDialogAction::SetModal,
        (DialogHint::Modal, DialogHint::Dialog) => XdgDialogAction::UnsetModal,
        (DialogHint::Dialog | DialogHint::Modal, DialogHint::None) => {
            XdgDialogAction::DestroyDialog
        },
        (DialogHint::None, DialogHint::None)
        | (DialogHint::Dialog, DialogHint::Dialog)
        | (DialogHint::Modal, DialogHint::Modal) => unreachable!(),
    }
}

/// RAII wrapper around a host `xdg_dialog_v1` proxy that sends `destroy` on
/// drop.
///
/// Must always be dropped strictly before the associated `xdg_toplevel` /
/// `wl_surface` is destroyed and strictly before [`HostXdgWmDialog`] is
/// dropped.
#[derive(Debug)]
pub(crate) struct HostXdgDialog(XdgDialogV1);

impl HostXdgDialog {
    pub(crate) fn set_modal(&self) {
        self.0.set_modal();
    }

    pub(crate) fn unset_modal(&self) {
        self.0.unset_modal();
    }
}

impl Drop for HostXdgDialog {
    fn drop(&mut self) {
        self.0.destroy();
    }
}

// TODO: Replace this wrapper once `smithay-client-toolkit` lets `Window`
// attach/detach `xdg_dialog_v1` dynamically and manages `xdg_wm_dialog_v1`
// RAII teardown and dynamic `RegistryHandler` add/remove (SCTK 0.21.1 binds
// `xdg_wm_dialog_v1` once inside `XdgShell::bind` without `Drop` or dynamic
// registry updates, and its `shell::xdg::dialog::Dialog` requires a separate
// window type with a mandatory parent at creation time).
/// Bound host `xdg_wm_dialog_v1` (v1) global with RAII `destroy()` on drop and
/// dynamic registry attach/remove support.
#[derive(Debug)]
pub(crate) struct HostXdgWmDialog {
    global_name: u32,
    manager: XdgWmDialogV1,
}

impl HostXdgWmDialog {
    pub(crate) fn bind<D>(
        globals: &GlobalList,
        xdg_shell_state: &XdgShell,
        qh: &QueueHandle<D>,
    ) -> Option<Self>
    where
        D: Dispatch<XdgWmDialogV1, GlobalData> + 'static,
    {
        let global_name = globals.contents().with_list(|list| {
            list.iter()
                .find(|g| g.interface == XdgWmDialogV1::interface().name)
                .map(|g| g.name)
        });
        let Some(global_name) = global_name else {
            warn!("xdg_wm_dialog_v1 is not available.");
            return None;
        };
        // Reuse the `XdgWmDialogV1` proxy that `XdgShell::bind` already bound
        // during startup so we send exactly one `wl_registry.bind` on the wire
        // and cleanly send `xdg_wm_dialog_v1.destroy` on `Drop` or global
        // removal (`XdgShell` has no `Drop` impl and never touches the proxy
        // unless `create_dialog` is called).
        if let Ok(manager) =
            <XdgShell as ProvidesBoundGlobal<XdgWmDialogV1, 1>>::bound_global(xdg_shell_state)
        {
            return Some(Self {
                global_name,
                manager,
            });
        }
        match globals.bind::<XdgWmDialogV1, _, _>(qh, 1..=1, GlobalData) {
            Ok(manager) => Some(Self {
                global_name,
                manager,
            }),
            Err(err) => {
                warn!("xdg_wm_dialog_v1 is not available: {err}");
                None
            },
        }
    }

    pub(crate) fn bind_runtime<D>(
        registry: &RegistryState,
        qh: &QueueHandle<D>,
        name: u32,
    ) -> Option<Self>
    where
        D: Dispatch<XdgWmDialogV1, GlobalData> + 'static,
    {
        match registry.bind_specific::<XdgWmDialogV1, _, _>(qh, name, 1..=1, GlobalData) {
            Ok(manager) => Some(Self {
                global_name: name,
                manager,
            }),
            Err(err) => {
                warn!(name, "Failed to bind runtime xdg_wm_dialog_v1: {err}");
                None
            },
        }
    }

    pub(crate) fn global_name(&self) -> u32 {
        self.global_name
    }

    pub(crate) fn get_xdg_dialog<D>(
        &self,
        toplevel: &XdgToplevel,
        qh: &QueueHandle<D>,
    ) -> HostXdgDialog
    where
        D: Dispatch<XdgDialogV1, ()> + 'static,
    {
        HostXdgDialog(self.manager.get_xdg_dialog(toplevel, qh, ()))
    }
}

impl Drop for HostXdgWmDialog {
    fn drop(&mut self) {
        self.manager.destroy();
    }
}

impl RegistryHandler<WprsClientState> for HostXdgWmDialog {
    fn new_global(
        data: &mut WprsClientState,
        _conn: &Connection,
        qh: &QueueHandle<WprsClientState>,
        name: u32,
        interface: &str,
        _version: u32,
    ) {
        if interface == XdgWmDialogV1::interface().name {
            data.on_xdg_dialog_global_added(qh, name);
        }
    }

    fn remove_global(
        data: &mut WprsClientState,
        _conn: &Connection,
        _qh: &QueueHandle<WprsClientState>,
        name: u32,
        interface: &str,
    ) {
        if interface == XdgWmDialogV1::interface().name {
            data.on_xdg_dialog_global_removed(name);
        }
    }
}

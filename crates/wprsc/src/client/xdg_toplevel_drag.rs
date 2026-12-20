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

//! Host `xdg_toplevel_drag_v1` client wrappers, protocol-safe drag teardown
//! state machine, and dynamic registry handler for `wprsc`.

use std::hash::Hash;
use std::hash::Hasher;

use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::QueueHandle;
use smithay_client_toolkit::reexports::client::globals::GlobalList;
use smithay_client_toolkit::reexports::client::protocol::wl_data_source::WlDataSource;
use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_toplevel::XdgToplevel;
use smithay_client_toolkit::reexports::protocols::xdg::toplevel_drag::v1::client::xdg_toplevel_drag_manager_v1::XdgToplevelDragManagerV1;
use smithay_client_toolkit::reexports::protocols::xdg::toplevel_drag::v1::client::xdg_toplevel_drag_v1::XdgToplevelDragV1;
use smithay_client_toolkit::registry::RegistryHandler;
use smithay_client_toolkit::registry::RegistryState;

use crate::client::WprsClientState;
use wprs_protocol::prelude::*;
use wprs_protocol::serialization::ClientId;
use wprs_protocol::serialization::geometry::Point;
use wprs_protocol::serialization::wayland::ClientSurface;
use wprs_protocol::serialization::wayland::ToplevelDragAttach;

#[cfg(test)]
#[path = "xdg_toplevel_drag_tests.rs"]
mod tests;

#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub struct ActiveHostDragMeta {
    pub source_id: u64,
    pub dropped: bool,
    pub has_file_uri_mime: bool,
}

#[derive(Debug, Clone, Eq, PartialEq)]
struct ActiveHostDrag<S, T> {
    source_id: u64,
    // Declared strictly BEFORE `toplevel_drag` so forced teardown
    // (`cancel_by_id`, `take_undropped`, `clear`, or replacement) drops
    // `source` (`wl_data_source.destroy`) first — ending the drag on the host
    // compositor — before dropping `toplevel_drag`
    // (`xdg_toplevel_drag_v1.destroy`), preventing `ongoing_drag`.
    source: S,
    toplevel_drag: Option<T>,
    pending_attach: Option<ToplevelDragAttach>,
    dropped: bool,
    has_file_uri_mime: bool,
}

/// Active host drag-and-drop source and optional `xdg_toplevel_drag_v1` handle
/// with protocol-safe teardown ordering and pre-commit pending attachment
/// buffering.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct HostDndDragSlot<S, T> {
    active: Option<ActiveHostDrag<S, T>>,
}

impl<S: Hash, T: Hash> Hash for HostDndDragSlot<S, T> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.active.is_some().hash(state);
        if let Some(active) = &self.active {
            active.source_id.hash(state);
            active.source.hash(state);
            active.toplevel_drag.hash(state);
            active
                .pending_attach
                .map(|a| (a.toplevel, a.offset.x, a.offset.y))
                .hash(state);
            active.dropped.hash(state);
            active.has_file_uri_mime.hash(state);
        }
    }
}

impl<S, T> HostDndDragSlot<S, T> {
    pub const fn new() -> Self {
        Self { active: None }
    }

    pub fn is_active(&self) -> bool {
        self.active.is_some()
    }

    pub fn active_source_id(&self) -> Option<u64> {
        self.active.as_ref().map(|drag| drag.source_id)
    }

    pub fn active_meta(&self) -> Option<ActiveHostDragMeta> {
        self.active.as_ref().map(|active| ActiveHostDragMeta {
            source_id: active.source_id,
            dropped: active.dropped,
            has_file_uri_mime: active.has_file_uri_mime,
        })
    }

    pub fn set(
        &mut self,
        source_id: u64,
        source: S,
        toplevel_drag: Option<T>,
        pending_attach: Option<ToplevelDragAttach>,
        has_file_uri_mime: bool,
    ) {
        // Explicit `None` before assignment ensures any replaced active drag
        // tears down strictly before the replacement becomes live.
        self.active = None;
        self.active = Some(ActiveHostDrag {
            source_id,
            source,
            toplevel_drag,
            pending_attach,
            dropped: false,
            has_file_uri_mime,
        });
    }

    pub fn source_id_if(&self, pred: impl FnOnce(&S) -> bool) -> Option<u64> {
        self.active
            .as_ref()
            .and_then(|active| pred(&active.source).then_some(active.source_id))
    }

    pub fn meta_if(&self, pred: impl FnOnce(&S) -> bool) -> Option<ActiveHostDragMeta> {
        self.active.as_ref().and_then(|active| {
            pred(&active.source).then_some(ActiveHostDragMeta {
                source_id: active.source_id,
                dropped: active.dropped,
                has_file_uri_mime: active.has_file_uri_mime,
            })
        })
    }

    /// Marks the active drag as dropped on host `wl_data_source.dnd_drop_performed`.
    ///
    /// Drops `toplevel_drag` immediately (now that the drag has ended per
    /// `xdg-toplevel-drag-v1.xml`) while retaining `source` for post-drop data
    /// transfer until `dnd_finished` or `cancelled`.
    pub fn mark_dropped(&mut self, pred: impl FnOnce(&S) -> bool) -> Option<u64> {
        let active = self.active.as_mut()?;
        if !pred(&active.source) {
            return None;
        }
        active.dropped = true;
        active.pending_attach = None;
        active.toplevel_drag = None;
        Some(active.source_id)
    }

    /// Tears down the active drag on host `wl_data_source.cancelled` or
    /// `wl_data_source.dnd_finished`.
    ///
    /// Drops `toplevel_drag` strictly BEFORE `source` because the host
    /// compositor has already ended the drag, avoiding both `ongoing_drag` and
    /// destroying `wl_data_source` while a toplevel is attached.
    pub fn finish_matching(&mut self, pred: impl FnOnce(&S) -> bool) -> Option<u64> {
        let active = self.active.take_if(|active| pred(&active.source))?;
        let ActiveHostDrag {
            source_id,
            source,
            toplevel_drag,
            pending_attach: _,
            dropped: _,
            has_file_uri_mime: _,
        } = active;
        drop(toplevel_drag);
        drop(source);
        Some(source_id)
    }

    /// Tears down the active drag matching `source_id` on `CancelDrag`.
    pub fn cancel_by_id(&mut self, source_id: u64) -> bool {
        self.active
            .take_if(|active| active.source_id == source_id)
            .is_some()
    }

    /// Tears down an undropped active drag (denied host grab or session lock).
    pub fn take_undropped(&mut self) -> Option<u64> {
        self.active
            .take_if(|active| !active.dropped)
            .map(|active| active.source_id)
    }

    /// Unconditionally tears down any active drag (used in `WprsClientState::drop`).
    pub fn clear(&mut self) {
        self.active = None;
    }

    /// Applies `attach` immediately if `apply_now` returns `true` (toplevel
    /// already materialized), or buffers it in `pending_attach` until the
    /// toplevel's initial commit creates its host `xdg_toplevel`.
    pub fn attach_or_defer(
        &mut self,
        source_id: u64,
        attach: ToplevelDragAttach,
        apply_now: impl FnOnce(&T, ToplevelDragAttach) -> bool,
    ) {
        let Some(active) = self.active.as_mut() else {
            return;
        };
        if active.source_id != source_id || active.dropped {
            return;
        }
        let Some(toplevel_drag) = active.toplevel_drag.as_ref() else {
            return;
        };
        if apply_now(toplevel_drag, attach) {
            active.pending_attach = None;
        } else {
            active.pending_attach = Some(attach);
        }
    }

    /// Consumes and applies a buffered pre-commit attachment targeting `target`
    /// right after host `xdg_toplevel` creation and strictly before initial
    /// `wl_surface.commit()`.
    pub fn apply_pending_for_surface(
        &mut self,
        target: ClientSurface,
        apply: impl FnOnce(&T, Point<i32>),
    ) -> bool {
        let Some(active) = self.active.as_mut() else {
            return false;
        };
        if active.dropped {
            return false;
        }
        let Some(toplevel_drag) = active.toplevel_drag.as_ref() else {
            return false;
        };
        let Some(attach) = active
            .pending_attach
            .take_if(|pending| pending.toplevel == target)
        else {
            return false;
        };
        apply(toplevel_drag, attach.offset);
        true
    }

    pub fn clear_pending_for_surface(&mut self, target: ClientSurface) {
        if let Some(active) = self.active.as_mut() {
            active
                .pending_attach
                .take_if(|pending| pending.toplevel == target);
        }
    }

    pub fn clear_pending_for_client(&mut self, client: ClientId) {
        if let Some(active) = self.active.as_mut() {
            active
                .pending_attach
                .take_if(|pending| pending.toplevel.client == client);
        }
    }
}

impl<S, T> Default for HostDndDragSlot<S, T> {
    fn default() -> Self {
        Self::new()
    }
}

/// RAII wrapper around a host `xdg_toplevel_drag_v1` proxy that sends `destroy`
/// on drop.
#[derive(Debug)]
pub(crate) struct HostXdgToplevelDrag(XdgToplevelDragV1);

impl HostXdgToplevelDrag {
    pub(crate) fn attach(&self, toplevel: &XdgToplevel, x_offset: i32, y_offset: i32) {
        self.0.attach(toplevel, x_offset, y_offset);
    }
}

impl Drop for HostXdgToplevelDrag {
    fn drop(&mut self) {
        self.0.destroy();
    }
}

// TODO: Replace this thin wrapper once `smithay-client-toolkit` adds built-in
// `xdg_toplevel_drag_v1` support with RAII teardown and dynamic
// `RegistryHandler` add/remove (`smithay-client-toolkit 0.21.1` has no
// `xdg_toplevel_drag_v1` module).
/// Bound host `xdg_toplevel_drag_manager_v1` (v1) global with RAII `destroy()`
/// on drop and dynamic registry attach/remove support.
#[derive(Debug)]
pub(crate) struct HostXdgToplevelDragManager {
    global_name: u32,
    manager: XdgToplevelDragManagerV1,
}

impl HostXdgToplevelDragManager {
    pub(crate) fn bind(globals: &GlobalList, qh: &QueueHandle<WprsClientState>) -> Option<Self> {
        let global_name = globals.contents().with_list(|list| {
            list.iter()
                .find(|g| g.interface == XdgToplevelDragManagerV1::interface().name)
                .map(|g| g.name)
        });
        let Some(global_name) = global_name else {
            warn!("xdg_toplevel_drag_manager_v1 is not available.");
            return None;
        };
        match globals.bind::<XdgToplevelDragManagerV1, _, _>(qh, 1..=1, ()) {
            Ok(manager) => Some(Self {
                global_name,
                manager,
            }),
            Err(err) => {
                warn!("xdg_toplevel_drag_manager_v1 is not available: {err}");
                None
            },
        }
    }

    pub(crate) fn bind_runtime(
        registry: &RegistryState,
        qh: &QueueHandle<WprsClientState>,
        name: u32,
    ) -> Option<Self> {
        match registry.bind_specific::<XdgToplevelDragManagerV1, _, _>(qh, name, 1..=1, ()) {
            Ok(manager) => Some(Self {
                global_name: name,
                manager,
            }),
            Err(err) => {
                warn!(
                    name,
                    "Failed to bind runtime xdg_toplevel_drag_manager_v1: {err}"
                );
                None
            },
        }
    }

    pub(crate) fn global_name(&self) -> u32 {
        self.global_name
    }

    pub(crate) fn get_xdg_toplevel_drag(
        &self,
        source: &WlDataSource,
        qh: &QueueHandle<WprsClientState>,
    ) -> HostXdgToplevelDrag {
        HostXdgToplevelDrag(self.manager.get_xdg_toplevel_drag(source, qh, ()))
    }
}

impl Drop for HostXdgToplevelDragManager {
    fn drop(&mut self) {
        self.manager.destroy();
    }
}

impl RegistryHandler<WprsClientState> for HostXdgToplevelDragManager {
    fn new_global(
        data: &mut WprsClientState,
        _conn: &Connection,
        qh: &QueueHandle<WprsClientState>,
        name: u32,
        interface: &str,
        _version: u32,
    ) {
        if interface == XdgToplevelDragManagerV1::interface().name {
            data.on_xdg_toplevel_drag_global_added(qh, name);
        }
    }

    fn remove_global(
        data: &mut WprsClientState,
        _conn: &Connection,
        _qh: &QueueHandle<WprsClientState>,
        name: u32,
        interface: &str,
    ) {
        if interface == XdgToplevelDragManagerV1::interface().name {
            data.on_xdg_toplevel_drag_global_removed(name);
        }
    }
}

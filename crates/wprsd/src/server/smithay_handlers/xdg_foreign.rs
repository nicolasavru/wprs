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

//! `xdg_foreign` (`zxdg_exporter_v2` / `zxdg_importer_v2`, v1) globals,
//! export/import registry, and request handlers for `wprsd`.

use std::collections::BTreeSet;
use std::collections::HashMap;
use std::collections::hash_map::RandomState;
use std::hash::BuildHasher;
use std::hash::Hash;

use smithay::reexports::wayland_protocols::xdg::foreign::zv2::server::zxdg_exported_v2;
use smithay::reexports::wayland_protocols::xdg::foreign::zv2::server::zxdg_exported_v2::ZxdgExportedV2;
use smithay::reexports::wayland_protocols::xdg::foreign::zv2::server::zxdg_exporter_v2;
use smithay::reexports::wayland_protocols::xdg::foreign::zv2::server::zxdg_exporter_v2::ZxdgExporterV2;
use smithay::reexports::wayland_protocols::xdg::foreign::zv2::server::zxdg_imported_v2;
use smithay::reexports::wayland_protocols::xdg::foreign::zv2::server::zxdg_imported_v2::ZxdgImportedV2;
use smithay::reexports::wayland_protocols::xdg::foreign::zv2::server::zxdg_importer_v2;
use smithay::reexports::wayland_protocols::xdg::foreign::zv2::server::zxdg_importer_v2::ZxdgImporterV2;
use smithay::reexports::wayland_server::Client;
use smithay::reexports::wayland_server::DataInit;
use smithay::reexports::wayland_server::Dispatch;
use smithay::reexports::wayland_server::DisplayHandle;
use smithay::reexports::wayland_server::GlobalDispatch;
use smithay::reexports::wayland_server::New;
use smithay::reexports::wayland_server::Resource;
use smithay::reexports::wayland_server::backend::ClientId as BackendClientId;
use smithay::reexports::wayland_server::backend::GlobalId;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
use smithay::wayland::compositor;
use smithay::wayland::shell::is_valid_parent;
use smithay::wayland::shell::xdg::ToplevelSurface;
use smithay::wayland::shell::xdg::XdgToplevelSurfaceData;
use wprs_proto::prelude::*;
use wprs_proto::serialization::wayland::WlSurfaceId;

use crate::proto_conv::WlSurfaceIdExt;
use crate::server::WprsServerState;

/// Monotonic internal identifier for a live `zxdg_exported_v2` resource.
#[derive(Debug, Copy, Clone, Hash, Eq, PartialEq, Ord, PartialOrd)]
pub(crate) struct XdgExportedId(u64);

/// Monotonic internal identifier for a live `zxdg_imported_v2` resource.
#[derive(Debug, Copy, Clone, Hash, Eq, PartialEq, Ord, PartialOrd)]
pub(crate) struct XdgImportedId(u64);

/// Imports and child-parent relationships invalidated when one or more
/// `zxdg_exported_v2` exports are revoked.
#[derive(Debug, Eq, PartialEq)]
pub(crate) struct RevokedExport<S, E, I> {
    pub(crate) imports: Vec<I>,
    pub(crate) invalidated_children: Vec<(S, E)>,
}

/// Child-parent relationships invalidated when a `zxdg_imported_v2` object is
/// destroyed.
#[derive(Debug, Eq, PartialEq)]
pub(crate) struct DestroyedImport<S, E> {
    pub(crate) exported_surface: E,
    pub(crate) invalidated_children: Vec<S>,
}

#[derive(Debug)]
struct ExportEntry<S, E> {
    handle: String,
    surface_key: S,
    exported_surface: E,
    imports: BTreeSet<XdgImportedId>,
}

#[derive(Debug)]
struct ImportEntry<S, I> {
    export_id: XdgExportedId,
    resource: I,
    children: BTreeSet<S>,
}

fn generate_foreign_handle(nonce: u64) -> String {
    let hi = RandomState::new().hash_one((nonce, 0u8));
    let lo = RandomState::new().hash_one((nonce, 1u8));
    format!("{hi:016x}{lo:016x}")
}

/// Pure-Rust registry tracking `zxdg_exported_v2` handles, `zxdg_imported_v2`
/// references, and active foreign parent-child toplevel relationships.
///
/// Guarantees:
/// - Multiple independent exports per surface and multiple imports per handle.
/// - Multiple child toplevels per `zxdg_imported_v2`, with at most one active
///   foreign import attribution per child surface.
/// - Re-attributing a child via another import or detaching via native
///   `xdg_toplevel.set_parent` prevents stale revocations from clearing the
///   child's newer parent.
/// - Idempotent teardown across explicit `Request::Destroy`, implicit
///   `Dispatch::destroyed`, and exported surface/toplevel destruction.
#[derive(Debug)]
pub(crate) struct XdgForeignRegistry<S, E, I> {
    next_export_id: u64,
    next_import_id: u64,
    exports: HashMap<XdgExportedId, ExportEntry<S, E>>,
    by_handle: HashMap<String, XdgExportedId>,
    exports_by_surface: HashMap<S, BTreeSet<XdgExportedId>>,
    imports: HashMap<XdgImportedId, ImportEntry<S, I>>,
    child_to_import: HashMap<S, XdgImportedId>,
}

impl<S, E, I> XdgForeignRegistry<S, E, I>
where
    S: Eq + Hash + Ord + Clone,
    E: Clone,
{
    pub(crate) fn new() -> Self {
        Self {
            next_export_id: 1,
            next_import_id: 1,
            exports: HashMap::new(),
            by_handle: HashMap::new(),
            exports_by_surface: HashMap::new(),
            imports: HashMap::new(),
            child_to_import: HashMap::new(),
        }
    }

    pub(crate) fn live_export_count(&self) -> usize {
        self.exports.len()
    }

    pub(crate) fn live_import_count(&self) -> usize {
        self.imports.len()
    }

    pub(crate) fn active_child_relationship_count(&self) -> usize {
        self.child_to_import.len()
    }

    fn allocate_export_id(&mut self) -> XdgExportedId {
        let id = self.next_export_id;
        self.next_export_id = self
            .next_export_id
            .checked_add(1)
            .expect("XdgExportedId counter overflowed u64");
        XdgExportedId(id)
    }

    pub(crate) fn allocate_import_id(&mut self) -> XdgImportedId {
        let id = self.next_import_id;
        self.next_import_id = self
            .next_import_id
            .checked_add(1)
            .expect("XdgImportedId counter overflowed u64");
        XdgImportedId(id)
    }

    pub(crate) fn export_surface(
        &mut self,
        surface_key: S,
        exported_surface: E,
    ) -> (XdgExportedId, String) {
        let export_id = self.allocate_export_id();
        let mut attempt = 0u64;
        let handle = loop {
            let candidate = generate_foreign_handle(export_id.0.wrapping_add(attempt));
            if !self.by_handle.contains_key(&candidate) {
                break candidate;
            }
            attempt = attempt.wrapping_add(1);
        };

        let prev_handle = self.by_handle.insert(handle.clone(), export_id);
        assert!(prev_handle.is_none(), "Duplicate xdg_foreign handle");
        let prev_export = self.exports.insert(
            export_id,
            ExportEntry {
                handle: handle.clone(),
                surface_key: surface_key.clone(),
                exported_surface,
                imports: BTreeSet::new(),
            },
        );
        assert!(
            prev_export.is_none(),
            "Duplicate XdgExportedId {export_id:?}"
        );
        let inserted = self
            .exports_by_surface
            .entry(surface_key)
            .or_default()
            .insert(export_id);
        assert!(inserted, "Duplicate export_id in exports_by_surface");
        (export_id, handle)
    }

    pub(crate) fn export_for_handle(&self, handle: &str) -> Option<(XdgExportedId, &E)> {
        let export_id = *self.by_handle.get(handle)?;
        let entry = self
            .exports
            .get(&export_id)
            .expect("by_handle must reference a live ExportEntry");
        Some((export_id, &entry.exported_surface))
    }

    pub(crate) fn insert_allocated_import(
        &mut self,
        import_id: XdgImportedId,
        export_id: XdgExportedId,
        resource: I,
    ) {
        let export = self
            .exports
            .get_mut(&export_id)
            .expect("export_id must reference a live ExportEntry");
        let inserted_in_export = export.imports.insert(import_id);
        assert!(
            inserted_in_export,
            "Duplicate XdgImportedId {import_id:?} in ExportEntry"
        );
        let prev_import = self.imports.insert(
            import_id,
            ImportEntry {
                export_id,
                resource,
                children: BTreeSet::new(),
            },
        );
        assert!(
            prev_import.is_none(),
            "Duplicate XdgImportedId {import_id:?}"
        );
    }

    #[cfg(test)]
    pub(crate) fn import_handle(&mut self, handle: &str, resource: I) -> Option<XdgImportedId> {
        let (export_id, _) = self.export_for_handle(handle)?;
        let import_id = self.allocate_import_id();
        self.insert_allocated_import(import_id, export_id, resource);
        Some(import_id)
    }

    pub(crate) fn parent_for_import(&self, import_id: XdgImportedId) -> Option<(&S, &E)> {
        let import = self.imports.get(&import_id)?;
        let export = self
            .exports
            .get(&import.export_id)
            .expect("Live ImportEntry must reference a live ExportEntry");
        Some((&export.surface_key, &export.exported_surface))
    }

    pub(crate) fn record_child(&mut self, import_id: XdgImportedId, child_key: S) -> bool {
        if !self.imports.contains_key(&import_id) {
            return false;
        }
        if let Some(prev_import_id) = self.child_to_import.insert(child_key.clone(), import_id)
            && prev_import_id != import_id
        {
            let prev_import = self
                .imports
                .get_mut(&prev_import_id)
                .expect("child_to_import must reference a live ImportEntry");
            let removed = prev_import.children.remove(&child_key);
            assert!(
                removed,
                "Previous ImportEntry missing child tracked in child_to_import"
            );
        }
        self.imports
            .get_mut(&import_id)
            .expect("import_id presence verified above")
            .children
            .insert(child_key);
        true
    }

    pub(crate) fn detach_child(&mut self, child_key: &S) -> bool {
        let Some(import_id) = self.child_to_import.remove(child_key) else {
            return false;
        };
        let import = self
            .imports
            .get_mut(&import_id)
            .expect("child_to_import must reference a live ImportEntry");
        let removed = import.children.remove(child_key);
        assert!(
            removed,
            "ImportEntry missing child tracked in child_to_import"
        );
        true
    }

    pub(crate) fn destroy_import(
        &mut self,
        import_id: XdgImportedId,
    ) -> Option<DestroyedImport<S, E>> {
        let import = self.imports.remove(&import_id)?;
        let export = self
            .exports
            .get_mut(&import.export_id)
            .expect("Live ImportEntry must reference a live ExportEntry");
        let removed = export.imports.remove(&import_id);
        assert!(removed, "ExportEntry missing live ImportEntry");
        let exported_surface = export.exported_surface.clone();

        let mut invalidated_children = Vec::with_capacity(import.children.len());
        for child_key in import.children {
            let removed_import = self.child_to_import.remove(&child_key);
            assert_eq!(removed_import, Some(import_id));
            invalidated_children.push(child_key);
        }

        Some(DestroyedImport {
            exported_surface,
            invalidated_children,
        })
    }

    pub(crate) fn revoke_export(
        &mut self,
        export_id: XdgExportedId,
    ) -> Option<RevokedExport<S, E, I>> {
        let export = self.exports.remove(&export_id)?;
        let removed_export = self.by_handle.remove(&export.handle);
        assert_eq!(removed_export, Some(export_id));
        if let Some(surface_exports) = self.exports_by_surface.get_mut(&export.surface_key) {
            let removed_from_surface = surface_exports.remove(&export_id);
            assert!(
                removed_from_surface,
                "exports_by_surface missing live ExportEntry"
            );
            if surface_exports.is_empty() {
                self.exports_by_surface.remove(&export.surface_key);
            }
        } else {
            panic!("exports_by_surface missing entry for live ExportEntry");
        }

        let mut imports = Vec::with_capacity(export.imports.len());
        let mut invalidated_children = Vec::new();
        for import_id in export.imports {
            let import = self
                .imports
                .remove(&import_id)
                .expect("ExportEntry import_id must exist in imports");
            imports.push(import.resource);
            for child_key in import.children {
                let removed_import = self.child_to_import.remove(&child_key);
                assert_eq!(removed_import, Some(import_id));
                invalidated_children.push((child_key, export.exported_surface.clone()));
            }
        }

        Some(RevokedExport {
            imports,
            invalidated_children,
        })
    }

    pub(crate) fn on_surface_destroyed(&mut self, surface_key: &S) -> RevokedExport<S, E, I> {
        self.detach_child(surface_key);
        let export_ids: Vec<XdgExportedId> = self
            .exports_by_surface
            .get(surface_key)
            .map(|ids| ids.iter().copied().collect())
            .unwrap_or_default();

        let mut imports = Vec::new();
        let mut invalidated_children = Vec::new();
        for export_id in export_ids {
            if let Some(revoked) = self.revoke_export(export_id) {
                imports.extend(revoked.imports);
                invalidated_children.extend(revoked.invalidated_children);
            }
        }

        RevokedExport {
            imports,
            invalidated_children,
        }
    }
}

impl<S, E, I> Default for XdgForeignRegistry<S, E, I>
where
    S: Eq + Hash + Ord + Clone,
    E: Clone,
{
    fn default() -> Self {
        Self::new()
    }
}

/// Distinct global user data type so `GlobalDispatch<ZxdgExporterV2, ...>`
/// does not conflict with Smithay's `delegate_dispatch2!` blanket impls.
pub struct XdgForeignExporterGlobalData;

/// Distinct global user data type so `GlobalDispatch<ZxdgImporterV2, ...>`
/// does not conflict with Smithay's `delegate_dispatch2!` blanket impls.
pub struct XdgForeignImporterGlobalData;

/// Per-resource user data for `zxdg_exported_v2`.
pub struct XdgExportedResourceData {
    export_id: Option<XdgExportedId>,
}

impl XdgExportedResourceData {
    const fn live(export_id: XdgExportedId) -> Self {
        Self {
            export_id: Some(export_id),
        }
    }

    const fn inert() -> Self {
        Self { export_id: None }
    }
}

/// Per-resource user data for `zxdg_imported_v2`.
pub struct XdgImportedResourceData {
    import_id: Option<XdgImportedId>,
}

impl XdgImportedResourceData {
    const fn live(import_id: XdgImportedId) -> Self {
        Self {
            import_id: Some(import_id),
        }
    }

    const fn inert() -> Self {
        Self { import_id: None }
    }
}

// TODO: Switch to `smithay::wayland::xdg_foreign::XdgForeignState` once
// Smithay (1) emits `zxdg_imported_v2.destroyed` to all live importers on
// export revocation/unexport, (2) revokes client-exported handles when the
// exported `wl_surface` or `xdg_toplevel` is destroyed, (3) tracks all
// imported parent-child relationships per handle instead of a single
// `Option<(WlSurface, ZxdgImportedV2)>` slot, and (4) posts
// `zxdg_imported_v2::Error::InvalidSurface` when `set_parent_of` receives a
// surface without a live `xdg_toplevel` role.
/// Server-side `zxdg_exporter_v2` / `zxdg_importer_v2` (v1) globals and
/// cross-client toplevel export/import registry.
pub struct XdgForeignManagerState {
    _exporter_global: GlobalId,
    _importer_global: GlobalId,
    registry: XdgForeignRegistry<WlSurfaceId, WlSurface, ZxdgImportedV2>,
}

impl XdgForeignManagerState {
    pub fn new(dh: &DisplayHandle) -> Self {
        let exporter_global =
            dh.create_global::<WprsServerState, ZxdgExporterV2, _>(1, XdgForeignExporterGlobalData);
        let importer_global =
            dh.create_global::<WprsServerState, ZxdgImporterV2, _>(1, XdgForeignImporterGlobalData);
        Self {
            _exporter_global: exporter_global,
            _importer_global: importer_global,
            registry: XdgForeignRegistry::new(),
        }
    }

    pub fn live_export_count(&self) -> usize {
        self.registry.live_export_count()
    }

    pub fn live_import_count(&self) -> usize {
        self.registry.live_import_count()
    }

    pub fn active_child_relationship_count(&self) -> usize {
        self.registry.active_child_relationship_count()
    }

    pub(crate) fn detach_child(&mut self, surface_id: WlSurfaceId) {
        self.registry.detach_child(&surface_id);
    }
}

impl WprsServerState {
    fn find_live_toplevel(&self, surface: &WlSurface) -> Option<ToplevelSurface> {
        if !surface.is_alive() || surface.client().is_none() {
            return None;
        }
        self.xdg_shell_state
            .toplevel_surfaces()
            .iter()
            .find(|toplevel| toplevel.wl_surface() == surface && toplevel.xdg_toplevel().is_alive())
            .cloned()
    }

    fn clear_foreign_parent_for_child(
        &mut self,
        child_surface_id: WlSurfaceId,
        expected_parent: &WlSurface,
    ) {
        let Some(object_id) = self.object_map.get(&child_surface_id).cloned() else {
            return;
        };
        let Some(child_toplevel) = self
            .xdg_shell_state
            .toplevel_surfaces()
            .iter()
            .find(|toplevel| {
                toplevel.wl_surface().id() == object_id
                    && toplevel.wl_surface().is_alive()
                    && toplevel.xdg_toplevel().is_alive()
            })
            .cloned()
        else {
            return;
        };

        let cleared = compositor::with_states(child_toplevel.wl_surface(), |states| {
            let Some(data) = states.data_map.get::<XdgToplevelSurfaceData>() else {
                return false;
            };
            let mut role = data.lock().unwrap();
            if role.parent.as_ref() == Some(expected_parent) {
                role.parent = None;
                true
            } else {
                false
            }
        });
        if cleared {
            self.sync_toplevel_parent(&child_toplevel);
        }
    }

    fn apply_revoked_xdg_foreign_export(
        &mut self,
        revoked: RevokedExport<WlSurfaceId, WlSurface, ZxdgImportedV2>,
    ) {
        for imported in revoked.imports {
            if imported.is_alive() {
                imported.destroyed();
            }
        }
        for (child_surface_id, exported_surface) in revoked.invalidated_children {
            self.clear_foreign_parent_for_child(child_surface_id, &exported_surface);
        }
    }

    fn revoke_xdg_foreign_export(&mut self, export_id: XdgExportedId) {
        if let Some(revoked) = self.xdg_foreign_state.registry.revoke_export(export_id) {
            self.apply_revoked_xdg_foreign_export(revoked);
        }
    }

    fn destroy_xdg_foreign_import(&mut self, import_id: XdgImportedId) {
        if let Some(destroyed) = self.xdg_foreign_state.registry.destroy_import(import_id) {
            for child_surface_id in destroyed.invalidated_children {
                self.clear_foreign_parent_for_child(child_surface_id, &destroyed.exported_surface);
            }
        }
    }

    /// Revokes any `zxdg_exported_v2` handles exporting `surface_id`, notifying
    /// all importers and clearing invalidated foreign child relationships, and
    /// detaches `surface_id` if it was a foreign child.
    pub(crate) fn on_xdg_foreign_surface_destroyed(&mut self, surface_id: WlSurfaceId) {
        let revoked = self
            .xdg_foreign_state
            .registry
            .on_surface_destroyed(&surface_id);
        self.apply_revoked_xdg_foreign_export(revoked);
    }

    /// Detaches `surface_id` from any active foreign parent relationship when
    /// an `xdg_toplevel` is unmapped (Smithay resets `role.parent = None` in
    /// its pre-commit hook).
    pub(crate) fn on_xdg_foreign_child_unmapped(&mut self, surface_id: WlSurfaceId) {
        self.xdg_foreign_state.detach_child(surface_id);
    }
}

impl GlobalDispatch<ZxdgExporterV2, XdgForeignExporterGlobalData> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &Client,
        resource: New<ZxdgExporterV2>,
        _global_data: &XdgForeignExporterGlobalData,
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl Dispatch<ZxdgExporterV2, ()> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn request(
        state: &mut Self,
        _client: &Client,
        exporter: &ZxdgExporterV2,
        request: zxdg_exporter_v2::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            zxdg_exporter_v2::Request::ExportToplevel { id, surface } => {
                if state.find_live_toplevel(&surface).is_none() {
                    exporter.post_error(
                        zxdg_exporter_v2::Error::InvalidSurface,
                        "Exported surface is not an xdg_toplevel.",
                    );
                    data_init.init(id, XdgExportedResourceData::inert());
                    return;
                }

                let surface_id = WlSurfaceId::from_surface(&surface);
                let (export_id, handle) = state
                    .xdg_foreign_state
                    .registry
                    .export_surface(surface_id, surface);
                let exported = data_init.init(id, XdgExportedResourceData::live(export_id));
                exported.handle(handle);
            },
            zxdg_exporter_v2::Request::Destroy => {},
            _ => {},
        }
    }
}

impl Dispatch<ZxdgExportedV2, XdgExportedResourceData> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &ZxdgExportedV2,
        request: zxdg_exported_v2::Request,
        data: &XdgExportedResourceData,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        if let zxdg_exported_v2::Request::Destroy = request
            && let Some(export_id) = data.export_id
        {
            state.revoke_xdg_foreign_export(export_id);
        }
    }

    #[instrument(skip_all, level = "debug")]
    fn destroyed(
        state: &mut Self,
        _client: BackendClientId,
        _resource: &ZxdgExportedV2,
        data: &XdgExportedResourceData,
    ) {
        if let Some(export_id) = data.export_id {
            state.revoke_xdg_foreign_export(export_id);
        }
    }
}

impl GlobalDispatch<ZxdgImporterV2, XdgForeignImporterGlobalData> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &Client,
        resource: New<ZxdgImporterV2>,
        _global_data: &XdgForeignImporterGlobalData,
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl Dispatch<ZxdgImporterV2, ()> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn request(
        state: &mut Self,
        _client: &Client,
        _importer: &ZxdgImporterV2,
        request: zxdg_importer_v2::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            zxdg_importer_v2::Request::ImportToplevel { id, handle } => {
                let live_export_id = state
                    .xdg_foreign_state
                    .registry
                    .export_for_handle(&handle)
                    .and_then(|(export_id, surface)| {
                        state.find_live_toplevel(surface).map(|_| export_id)
                    });

                let Some(export_id) = live_export_id else {
                    let imported = data_init.init(id, XdgImportedResourceData::inert());
                    imported.destroyed();
                    return;
                };

                let import_id = state.xdg_foreign_state.registry.allocate_import_id();
                let imported = data_init.init(id, XdgImportedResourceData::live(import_id));
                state
                    .xdg_foreign_state
                    .registry
                    .insert_allocated_import(import_id, export_id, imported);
            },
            zxdg_importer_v2::Request::Destroy => {},
            _ => {},
        }
    }
}

impl Dispatch<ZxdgImportedV2, XdgImportedResourceData> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn request(
        state: &mut Self,
        _client: &Client,
        resource: &ZxdgImportedV2,
        request: zxdg_imported_v2::Request,
        data: &XdgImportedResourceData,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        let Some(import_id) = data.import_id else {
            return;
        };
        match request {
            zxdg_imported_v2::Request::SetParentOf { surface: child } => {
                let Some(parent_surface) = state
                    .xdg_foreign_state
                    .registry
                    .parent_for_import(import_id)
                    .map(|(_, surface)| surface.clone())
                else {
                    // Export was already revoked and `destroyed` was sent;
                    // ignore any pipelined `set_parent_of` request.
                    return;
                };
                if state.find_live_toplevel(&parent_surface).is_none() {
                    return;
                }

                let Some(child_toplevel) = state.find_live_toplevel(&child) else {
                    resource.post_error(
                        zxdg_imported_v2::Error::InvalidSurface,
                        "Child surface is not an xdg_toplevel.",
                    );
                    return;
                };

                if !is_valid_parent(&child, &parent_surface) {
                    resource.post_error(
                        zxdg_imported_v2::Error::InvalidSurface,
                        "Invalid parent relationship.",
                    );
                    return;
                }

                let child_surface_id = WlSurfaceId::from_surface(&child);
                let recorded = state
                    .xdg_foreign_state
                    .registry
                    .record_child(import_id, child_surface_id);
                assert!(
                    recorded,
                    "Live import_id must remain present during set_parent_of"
                );

                compositor::with_states(&child, |states| {
                    let mut role = states
                        .data_map
                        .get::<XdgToplevelSurfaceData>()
                        .expect("Live xdg_toplevel must have XdgToplevelSurfaceData")
                        .lock()
                        .unwrap();
                    role.parent = Some(parent_surface);
                });
                state.sync_toplevel_parent(&child_toplevel);
            },
            zxdg_imported_v2::Request::Destroy => {
                state.destroy_xdg_foreign_import(import_id);
            },
            _ => {},
        }
    }

    #[instrument(skip_all, level = "debug")]
    fn destroyed(
        state: &mut Self,
        _client: BackendClientId,
        _resource: &ZxdgImportedV2,
        data: &XdgImportedResourceData,
    ) {
        if let Some(import_id) = data.import_id {
            state.destroy_xdg_foreign_import(import_id);
        }
    }
}

#[cfg(test)]
#[path = "xdg_foreign_tests.rs"]
mod tests;

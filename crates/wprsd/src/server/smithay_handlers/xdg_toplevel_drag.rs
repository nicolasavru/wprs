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

//! `xdg_toplevel_drag_v1` global, drag-attachment registry, and request
//! handlers for `wprsd`.

use std::collections::HashMap;
use std::hash::Hash;

use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_toplevel::XdgToplevel;
use smithay::reexports::wayland_protocols::xdg::toplevel_drag::v1::server::xdg_toplevel_drag_manager_v1;
use smithay::reexports::wayland_protocols::xdg::toplevel_drag::v1::server::xdg_toplevel_drag_manager_v1::XdgToplevelDragManagerV1;
use smithay::reexports::wayland_protocols::xdg::toplevel_drag::v1::server::xdg_toplevel_drag_v1;
use smithay::reexports::wayland_protocols::xdg::toplevel_drag::v1::server::xdg_toplevel_drag_v1::XdgToplevelDragV1;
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
use smithay::reexports::wayland_server::protocol::wl_data_source::WlDataSource;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;

use wprs_protocol::prelude::*;
use wprs_protocol::serialization::Request;
use wprs_protocol::serialization::SendType;
use wprs_protocol::serialization::geometry::Point;
use wprs_protocol::serialization::wayland::ClientSurface;
use wprs_protocol::serialization::wayland::DataRequest;
use wprs_protocol::serialization::wayland::DataSourceRequest;
use wprs_protocol::serialization::wayland::ToplevelDragAttach;
use wprs_protocol::serialization::wayland::ToplevelDragStart;
use wprs_protocol::serialization::wayland::WlSurfaceId;
use wprs_protocol::serialization::HostProtocolCaps;
use crate::server::WprsServerState;
use crate::server::data_device::claim_data_source_for_toplevel_drag;
use crate::server::data_device::data_source_is_alive;
use crate::proto_conv::ClientSurfaceExt;

/// Monotonic internal identifier for a live `xdg_toplevel_drag_v1` resource.
#[derive(Debug, Copy, Clone, Hash, Eq, PartialEq, Ord, PartialOrd)]
pub(crate) struct XdgToplevelDragHandle(u64);

/// Lifecycle state of the underlying `wl_data_source` drag associated with an
/// `xdg_toplevel_drag_v1`.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) enum DragLifecycle {
    /// `get_xdg_toplevel_drag` was called; `wl_data_device.start_drag` has not
    /// yet started a drag for this source.
    NotStarted,
    /// `wl_data_device.start_drag` started an active drag (not yet dropped,
    /// cancelled, or finished).
    Active { source_id: u64 },
    /// The underlying drag ended (`dnd_drop_performed`, `cancelled`,
    /// `dnd_finished`, denied `start_drag`, `wl_data_source.destroy`,
    /// `SessionLocked`, or peer disconnect).
    Ended,
}

/// Disposition for an existing pre-start toplevel attachment when
/// `wl_data_device.start_drag` starts the drag.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) enum StartAttachDisposition {
    /// The attached toplevel or surface died before `start_drag`; clear it.
    DropDead,
    /// The attached toplevel is alive but not yet committed to `wprsc`; keep
    /// it attached and flush `ToplevelDragAttach` right before its initial
    /// `SurfaceRequestPayload::Commit`.
    KeepDeferred,
    /// The attached toplevel is alive and already committed to `wprsc`; carry
    /// it inline in `StartDrag.toplevel_drag.initial_attach`.
    ForwardNow,
}

/// Result of attempting `xdg_toplevel_drag_v1.attach`.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) enum AttachOutcome {
    /// Unknown handle or drag already ended; ignore silently.
    Inert,
    /// A valid toplevel is already attached; caller must raise
    /// `xdg_toplevel_drag_v1::Error::ToplevelAttached`.
    AlreadyAttached,
    /// Recorded prior to `wl_data_device.start_drag`; delivered on start or on
    /// the toplevel's initial commit.
    StoredPreStart,
    /// Recorded during an active drag for an uncommitted toplevel; flushed
    /// immediately before that surface's initial `SurfaceRequestPayload::Commit`.
    DeferredUntilCommit,
    /// Attached during an active drag for an already-committed toplevel; caller
    /// must forward `DataSourceRequest::ToplevelDragAttach` immediately.
    Forward { source_id: u64 },
}

/// Result of an explicit `xdg_toplevel_drag_v1.destroy` request.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) enum DestroyOutcome {
    /// Handle was already removed or inert.
    NotFound,
    /// Destroyed cleanly (`NotStarted` or `Ended`).
    Destroyed,
    /// Drag is currently `Active`; caller must raise
    /// `xdg_toplevel_drag_v1::Error::OngoingDrag` (the registry entry has
    /// already been removed because `destroy` is a Wayland destructor).
    OngoingDrag,
}

#[derive(Debug, Clone, Eq, PartialEq)]
struct AttachedEntry<T, U, A> {
    toplevel_key: T,
    surface_key: U,
    offset: Point<i32>,
    forwarded: bool,
    payload: A,
}

#[derive(Debug, Clone, Eq, PartialEq)]
struct DragEntry<S, T, U, A> {
    source_key: S,
    lifecycle: DragLifecycle,
    attached: Option<AttachedEntry<T, U, A>>,
}

/// Pure-Rust registry tracking live `xdg_toplevel_drag_v1` objects, their
/// underlying `wl_data_source` lifecycle, and any currently attached toplevel.
///
/// Guarantees:
/// - At most one `xdg_toplevel_drag_v1` per `wl_data_source`.
/// - `toplevel_attached` enforcement while a valid toplevel remains attached,
///   with automatic detachment on toplevel destruction, surface destruction,
///   or surface unmap so subsequent `attach` calls succeed.
/// - `ongoing_drag` enforcement on `xdg_toplevel_drag_v1.destroy` while the
///   underlying drag is `Active`, while permitting clean destruction once the
///   drag has ended (or before `start_drag` was called).
/// - Clean deferred flushing for pre-commit `attach` (tab-tearing) without
///   leaking stale pending attachments if the uncommitted toplevel is
///   destroyed before its initial commit.
/// - Idempotent teardown across explicit `Request::Destroy` and implicit
///   `Dispatch::destroyed`.
#[derive(Debug)]
pub(crate) struct XdgToplevelDragRegistry<S, T, U, A> {
    next_id: u64,
    by_handle: HashMap<XdgToplevelDragHandle, DragEntry<S, T, U, A>>,
    by_source: HashMap<S, XdgToplevelDragHandle>,
    by_source_id: HashMap<u64, XdgToplevelDragHandle>,
}

impl<S, T, U, A> XdgToplevelDragRegistry<S, T, U, A>
where
    S: Eq + Hash + Clone,
    T: Eq + Hash,
    U: Eq + Hash,
    A: Clone,
{
    pub(crate) fn new() -> Self {
        Self {
            next_id: 1,
            by_handle: HashMap::new(),
            by_source: HashMap::new(),
            by_source_id: HashMap::new(),
        }
    }

    pub(crate) fn live_drag_count(&self) -> usize {
        self.by_handle.len()
    }

    pub(crate) fn has_drag_for_source(&self, source_key: &S) -> bool {
        self.by_source.contains_key(source_key)
    }

    fn allocate_handle(&mut self) -> XdgToplevelDragHandle {
        let id = self.next_id;
        self.next_id = self
            .next_id
            .checked_add(1)
            .expect("XdgToplevelDragHandle counter overflowed u64");
        XdgToplevelDragHandle(id)
    }

    fn insert_allocated(&mut self, handle: XdgToplevelDragHandle, source_key: S) {
        let prev_handle = self.by_handle.insert(
            handle,
            DragEntry {
                source_key: source_key.clone(),
                lifecycle: DragLifecycle::NotStarted,
                attached: None,
            },
        );
        assert!(
            prev_handle.is_none(),
            "Duplicate XdgToplevelDragHandle {handle:?}"
        );
        let prev_source = self.by_source.insert(source_key, handle);
        assert!(
            prev_source.is_none(),
            "wl_data_source already had an active xdg_toplevel_drag_v1"
        );
    }

    #[cfg(test)]
    pub(crate) fn create(&mut self, source_key: S) -> Option<XdgToplevelDragHandle> {
        if self.has_drag_for_source(&source_key) {
            return None;
        }
        let handle = self.allocate_handle();
        self.insert_allocated(handle, source_key);
        Some(handle)
    }

    /// Transitions a `NotStarted` drag for `source_key` into `Active { source_id }`.
    ///
    /// Returns:
    /// - `None` if `source_key` has no `NotStarted` `xdg_toplevel_drag_v1`.
    /// - `Some(None)` if a host `xdg_toplevel_drag_v1` must be created with no
    ///   inline `initial_attach` (either nothing attached or attached toplevel
    ///   is deferred until its initial commit).
    /// - `Some(Some((offset, payload)))` if an already-committed toplevel was
    ///   attached before `start_drag` and should be carried inline in
    ///   `StartDrag`.
    pub(crate) fn on_drag_started(
        &mut self,
        source_key: &S,
        source_id: u64,
        classify_attach: impl FnOnce(&A) -> StartAttachDisposition,
    ) -> Option<Option<(Point<i32>, A)>> {
        let handle = *self.by_source.get(source_key)?;
        let entry = self
            .by_handle
            .get_mut(&handle)
            .expect("by_source handle must exist in by_handle");
        if entry.lifecycle != DragLifecycle::NotStarted {
            return None;
        }
        entry.lifecycle = DragLifecycle::Active { source_id };
        let prev = self.by_source_id.insert(source_id, handle);
        assert!(
            prev.is_none(),
            "Duplicate active drag source_id {source_id}"
        );

        let initial_attach = match entry.attached.as_mut() {
            None => None,
            Some(attached) => match classify_attach(&attached.payload) {
                StartAttachDisposition::DropDead => {
                    entry.attached = None;
                    None
                },
                StartAttachDisposition::KeepDeferred => {
                    attached.forwarded = false;
                    None
                },
                StartAttachDisposition::ForwardNow => {
                    attached.forwarded = true;
                    Some((attached.offset, attached.payload.clone()))
                },
            },
        };
        Some(initial_attach)
    }

    pub(crate) fn is_inert(&self, handle: XdgToplevelDragHandle) -> bool {
        self.by_handle
            .get(&handle)
            .is_none_or(|entry| entry.lifecycle == DragLifecycle::Ended)
    }

    /// Attaches a toplevel to `handle` according to `xdg-toplevel-drag-v1.xml`.
    pub(crate) fn attach(
        &mut self,
        handle: XdgToplevelDragHandle,
        toplevel_key: T,
        surface_key: U,
        offset: Point<i32>,
        payload: A,
        is_committed: bool,
        is_existing_alive: impl FnOnce(&A) -> bool,
    ) -> AttachOutcome {
        let Some(entry) = self.by_handle.get_mut(&handle) else {
            return AttachOutcome::Inert;
        };
        if entry.lifecycle == DragLifecycle::Ended {
            return AttachOutcome::Inert;
        }
        if let Some(existing) = &entry.attached {
            if is_existing_alive(&existing.payload) {
                return AttachOutcome::AlreadyAttached;
            }
            entry.attached = None;
        }

        match entry.lifecycle {
            DragLifecycle::NotStarted => {
                entry.attached = Some(AttachedEntry {
                    toplevel_key,
                    surface_key,
                    offset,
                    forwarded: false,
                    payload,
                });
                AttachOutcome::StoredPreStart
            },
            DragLifecycle::Active { source_id } => {
                let forwarded = is_committed;
                entry.attached = Some(AttachedEntry {
                    toplevel_key,
                    surface_key,
                    offset,
                    forwarded,
                    payload,
                });
                if forwarded {
                    AttachOutcome::Forward { source_id }
                } else {
                    AttachOutcome::DeferredUntilCommit
                }
            },
            DragLifecycle::Ended => unreachable!(),
        }
    }

    /// Consumes a deferred (unforwarded) attachment targeting `surface_key` on
    /// an `Active` drag right before that surface's initial commit hits the
    /// wire.
    pub(crate) fn take_unforwarded_attach_for_surface(
        &mut self,
        surface_key: &U,
        is_alive: impl Fn(&A) -> bool,
    ) -> Option<(u64, Point<i32>, A)> {
        for entry in self.by_handle.values_mut() {
            let DragLifecycle::Active { source_id } = entry.lifecycle else {
                continue;
            };
            let matches = entry.attached.as_ref().is_some_and(|attached| {
                !attached.forwarded && attached.surface_key == *surface_key
            });
            if !matches {
                continue;
            }
            let attached = entry.attached.as_mut().unwrap();
            if !is_alive(&attached.payload) {
                entry.attached = None;
                continue;
            }
            attached.forwarded = true;
            return Some((source_id, attached.offset, attached.payload.clone()));
        }
        None
    }

    /// Detaches any drag currently referencing `toplevel_key`.
    pub(crate) fn detach_toplevel(&mut self, toplevel_key: &T) -> usize {
        let mut detached = 0;
        for entry in self.by_handle.values_mut() {
            if entry
                .attached
                .as_ref()
                .is_some_and(|attached| attached.toplevel_key == *toplevel_key)
            {
                entry.attached = None;
                detached += 1;
            }
        }
        detached
    }

    /// Detaches any drag currently referencing `surface_key` (surface unmap or
    /// destruction).
    pub(crate) fn detach_surface(&mut self, surface_key: &U) -> usize {
        let mut detached = 0;
        for entry in self.by_handle.values_mut() {
            if entry
                .attached
                .as_ref()
                .is_some_and(|attached| attached.surface_key == *surface_key)
            {
                entry.attached = None;
                detached += 1;
            }
        }
        detached
    }

    fn end_entry(&mut self, handle: XdgToplevelDragHandle) {
        let Some(entry) = self.by_handle.get_mut(&handle) else {
            return;
        };
        if let DragLifecycle::Active { source_id } = entry.lifecycle {
            let removed = self.by_source_id.remove(&source_id);
            assert_eq!(removed, Some(handle));
        }
        entry.lifecycle = DragLifecycle::Ended;
        entry.attached = None;
    }

    /// Marks the drag associated with `source_key` as ended (idempotent).
    pub(crate) fn on_drag_ended_by_source(&mut self, source_key: &S) {
        if let Some(&handle) = self.by_source.get(source_key) {
            self.end_entry(handle);
        }
    }

    /// Marks the drag associated with `source_id` as ended (idempotent).
    pub(crate) fn on_drag_ended_by_source_id(&mut self, source_id: u64) {
        if let Some(&handle) = self.by_source_id.get(&source_id) {
            self.end_entry(handle);
        }
    }

    fn remove_entry(&mut self, handle: XdgToplevelDragHandle) -> Option<DragLifecycle> {
        let entry = self.by_handle.remove(&handle)?;
        let removed_source = self.by_source.remove(&entry.source_key);
        assert_eq!(removed_source, Some(handle));
        if let DragLifecycle::Active { source_id } = entry.lifecycle {
            let removed_id = self.by_source_id.remove(&source_id);
            assert_eq!(removed_id, Some(handle));
        }
        Some(entry.lifecycle)
    }

    /// Handles an explicit `xdg_toplevel_drag_v1.destroy` request.
    pub(crate) fn request_destroy(&mut self, handle: XdgToplevelDragHandle) -> DestroyOutcome {
        match self.remove_entry(handle) {
            None => DestroyOutcome::NotFound,
            Some(DragLifecycle::NotStarted | DragLifecycle::Ended) => DestroyOutcome::Destroyed,
            Some(DragLifecycle::Active { .. }) => DestroyOutcome::OngoingDrag,
        }
    }

    /// Handles implicit `Dispatch::destroyed` teardown on client disconnect
    /// without raising protocol errors.
    pub(crate) fn force_destroy(&mut self, handle: XdgToplevelDragHandle) {
        let _ = self.remove_entry(handle);
    }
}

impl<S, T, U, A> Default for XdgToplevelDragRegistry<S, T, U, A>
where
    S: Eq + Hash + Clone,
    T: Eq + Hash,
    U: Eq + Hash,
    A: Clone,
{
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug, Clone)]
struct XdgToplevelDragTarget {
    toplevel: XdgToplevel,
    surface: WlSurface,
    client_surface: ClientSurface,
}

impl XdgToplevelDragTarget {
    fn is_alive(&self) -> bool {
        self.toplevel.is_alive() && self.surface.is_alive()
    }
}

/// Distinct global user data type so
/// `GlobalDispatch<XdgToplevelDragManagerV1, ...>` does not conflict with
/// Smithay's `delegate_dispatch2!` blanket impls.
pub struct XdgToplevelDragGlobalData;

/// Per-resource user data for `xdg_toplevel_drag_v1`.
///
/// Rejected `get_xdg_toplevel_drag` requests initialize with `handle: None` so
/// subsequent requests and destruction are guaranteed inert no-ops.
pub struct XdgToplevelDragResourceData {
    handle: Option<XdgToplevelDragHandle>,
}

impl XdgToplevelDragResourceData {
    const fn live(handle: XdgToplevelDragHandle) -> Self {
        Self {
            handle: Some(handle),
        }
    }

    const fn inert() -> Self {
        Self { handle: None }
    }
}

// TODO: Switch to upstream Smithay's `xdg_toplevel_drag_v1` module once
// Smithay adds `xdg_toplevel_drag_manager_v1` / `xdg_toplevel_drag_v1`
// support (Smithay `57e6972` has no `xdg_toplevel_drag_v1` implementation).
/// Server-side `xdg_toplevel_drag_manager_v1` (v1) global and drag registry.
pub struct XdgToplevelDragManagerState {
    global: Option<GlobalId>,
    registry: XdgToplevelDragRegistry<ObjectId, ObjectId, WlSurfaceId, XdgToplevelDragTarget>,
}

impl XdgToplevelDragManagerState {
    pub fn new(dh: &DisplayHandle) -> Self {
        let global = dh.create_global::<WprsServerState, XdgToplevelDragManagerV1, _>(
            1,
            XdgToplevelDragGlobalData,
        );
        Self {
            global: Some(global),
            registry: XdgToplevelDragRegistry::new(),
        }
    }

    pub(crate) fn ensure_global(&mut self, dh: &DisplayHandle) -> bool {
        if self.global.is_some() {
            return false;
        }
        self.global = Some(
            dh.create_global::<WprsServerState, XdgToplevelDragManagerV1, _>(
                1,
                XdgToplevelDragGlobalData,
            ),
        );
        true
    }

    pub(crate) fn take_global(&mut self) -> Option<GlobalId> {
        self.global.take()
    }

    pub fn live_drag_count(&self) -> usize {
        self.registry.live_drag_count()
    }
}

impl WprsServerState {
    fn send_toplevel_drag_attach(
        &self,
        source_id: u64,
        toplevel: ClientSurface,
        offset: Point<i32>,
    ) {
        self.serializer
            .writer()
            .send(SendType::Object(Request::Data(DataRequest::SourceRequest(
                DataSourceRequest::ToplevelDragAttach {
                    source_id,
                    attach: ToplevelDragAttach { toplevel, offset },
                },
            ))));
    }

    pub(crate) fn on_xdg_toplevel_drag_started(
        &mut self,
        source: &WlDataSource,
        source_id: u64,
    ) -> Option<ToplevelDragStart> {
        if !self
            .host_protocol_caps
            .contains(HostProtocolCaps::XDG_TOPLEVEL_DRAG)
        {
            self.xdg_toplevel_drag_state
                .registry
                .on_drag_ended_by_source(&source.id());
            return None;
        }
        let session = self
            .session
            .as_ref()
            .filter(|_| self.serializer.other_end_connected());
        let initial_attach = self.xdg_toplevel_drag_state.registry.on_drag_started(
            &source.id(),
            source_id,
            |target| {
                if !target.is_alive() {
                    StartAttachDisposition::DropDead
                } else if session
                    .is_some_and(|s| s.is_surface_committed(target.client_surface.surface))
                {
                    StartAttachDisposition::ForwardNow
                } else {
                    StartAttachDisposition::KeepDeferred
                }
            },
        )?;
        Some(ToplevelDragStart {
            initial_attach: initial_attach.map(|(offset, target)| ToplevelDragAttach {
                toplevel: target.client_surface,
                offset,
            }),
        })
    }

    pub(crate) fn flush_pending_xdg_toplevel_drag_attach(&mut self, surface_id: WlSurfaceId) {
        if self.is_session_locked()
            || !self
                .host_protocol_caps
                .contains(HostProtocolCaps::XDG_TOPLEVEL_DRAG)
        {
            return;
        }
        if let Some((source_id, offset, target)) = self
            .xdg_toplevel_drag_state
            .registry
            .take_unforwarded_attach_for_surface(&surface_id, XdgToplevelDragTarget::is_alive)
        {
            self.send_toplevel_drag_attach(source_id, target.client_surface, offset);
        }
    }

    pub(crate) fn on_xdg_toplevel_drag_ended(&mut self, source: &WlDataSource) {
        self.xdg_toplevel_drag_state
            .registry
            .on_drag_ended_by_source(&source.id());
    }

    pub(crate) fn on_xdg_toplevel_drag_ended_by_source_id(&mut self, source_id: u64) {
        self.xdg_toplevel_drag_state
            .registry
            .on_drag_ended_by_source_id(source_id);
    }

    pub(crate) fn on_xdg_toplevel_drag_toplevel_destroyed(&mut self, toplevel: &XdgToplevel) {
        let _ = self
            .xdg_toplevel_drag_state
            .registry
            .detach_toplevel(&toplevel.id());
    }

    pub(crate) fn on_xdg_toplevel_drag_surface_destroyed(&mut self, surface_id: WlSurfaceId) {
        let _ = self
            .xdg_toplevel_drag_state
            .registry
            .detach_surface(&surface_id);
    }

    pub(crate) fn on_xdg_toplevel_drag_surface_unmapped(&mut self, surface_id: WlSurfaceId) {
        let _ = self
            .xdg_toplevel_drag_state
            .registry
            .detach_surface(&surface_id);
    }
}

impl GlobalDispatch<XdgToplevelDragManagerV1, XdgToplevelDragGlobalData> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &Client,
        resource: New<XdgToplevelDragManagerV1>,
        _global_data: &XdgToplevelDragGlobalData,
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl Dispatch<XdgToplevelDragManagerV1, ()> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn request(
        state: &mut Self,
        _client: &Client,
        manager: &XdgToplevelDragManagerV1,
        request: xdg_toplevel_drag_manager_v1::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            xdg_toplevel_drag_manager_v1::Request::GetXdgToplevelDrag { id, data_source } => {
                let source_id = data_source.id();
                let valid = data_source.is_alive()
                    && data_source_is_alive(&data_source)
                    && !state
                        .xdg_toplevel_drag_state
                        .registry
                        .has_drag_for_source(&source_id)
                    && claim_data_source_for_toplevel_drag(&data_source, manager);
                if !valid {
                    manager.post_error(
                        xdg_toplevel_drag_manager_v1::Error::InvalidSource,
                        "The wl_data_source is invalid, already used, or already started.",
                    );
                    data_init.init(id, XdgToplevelDragResourceData::inert());
                    return;
                }
                let handle = state.xdg_toplevel_drag_state.registry.allocate_handle();
                data_init.init(id, XdgToplevelDragResourceData::live(handle));
                state
                    .xdg_toplevel_drag_state
                    .registry
                    .insert_allocated(handle, source_id);
            },
            xdg_toplevel_drag_manager_v1::Request::Destroy => {},
            _ => {},
        }
    }
}

impl Dispatch<XdgToplevelDragV1, XdgToplevelDragResourceData> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn request(
        state: &mut Self,
        _client: &Client,
        resource: &XdgToplevelDragV1,
        request: xdg_toplevel_drag_v1::Request,
        data: &XdgToplevelDragResourceData,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        let Some(handle) = data.handle else {
            return;
        };
        match request {
            xdg_toplevel_drag_v1::Request::Attach {
                toplevel,
                x_offset,
                y_offset,
            } => {
                if state.xdg_toplevel_drag_state.registry.is_inert(handle) {
                    return;
                }
                if !toplevel.is_alive() {
                    debug!("Ignoring xdg_toplevel_drag_v1.attach for dead xdg_toplevel.");
                    return;
                }
                let Some(toplevel_surface) = state.xdg_shell_state.get_toplevel(&toplevel) else {
                    debug!("Ignoring xdg_toplevel_drag_v1.attach for unknown xdg_toplevel.");
                    return;
                };
                let surface = toplevel_surface.wl_surface().clone();
                if !surface.is_alive() {
                    debug!("Ignoring xdg_toplevel_drag_v1.attach for dead wl_surface.");
                    return;
                }
                let Ok(client_surface) = ClientSurface::from_surface(&surface).log(loc!()) else {
                    return;
                };
                let surface_id = client_surface.surface;
                let is_committed = state
                    .active_session()
                    .is_some_and(|session| session.is_surface_committed(surface_id));
                let offset = Point {
                    x: x_offset,
                    y: y_offset,
                };
                let outcome = state.xdg_toplevel_drag_state.registry.attach(
                    handle,
                    toplevel.id(),
                    surface_id,
                    offset,
                    XdgToplevelDragTarget {
                        toplevel,
                        surface,
                        client_surface,
                    },
                    is_committed,
                    XdgToplevelDragTarget::is_alive,
                );
                match outcome {
                    AttachOutcome::Inert
                    | AttachOutcome::StoredPreStart
                    | AttachOutcome::DeferredUntilCommit => {},
                    AttachOutcome::AlreadyAttached => {
                        resource.post_error(
                            xdg_toplevel_drag_v1::Error::ToplevelAttached,
                            "A valid xdg_toplevel is already attached to this xdg_toplevel_drag_v1.",
                        );
                    },
                    AttachOutcome::Forward { source_id } => {
                        if !state.is_session_locked() {
                            state.send_toplevel_drag_attach(source_id, client_surface, offset);
                        }
                    },
                }
            },
            xdg_toplevel_drag_v1::Request::Destroy
                if state
                    .xdg_toplevel_drag_state
                    .registry
                    .request_destroy(handle)
                    == DestroyOutcome::OngoingDrag =>
            {
                resource.post_error(
                    xdg_toplevel_drag_v1::Error::OngoingDrag,
                    "Cannot destroy xdg_toplevel_drag_v1 while the underlying drag is ongoing.",
                );
            },
            _ => {},
        }
    }

    #[instrument(skip_all, level = "debug")]
    fn destroyed(
        state: &mut Self,
        _client: BackendClientId,
        _resource: &XdgToplevelDragV1,
        data: &XdgToplevelDragResourceData,
    ) {
        if let Some(handle) = data.handle {
            state.xdg_toplevel_drag_state.registry.force_destroy(handle);
        }
    }
}

#[cfg(test)]
#[path = "xdg_toplevel_drag_tests.rs"]
mod tests;

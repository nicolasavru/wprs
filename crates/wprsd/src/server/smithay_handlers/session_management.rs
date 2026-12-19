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

//! `xdg_session_manager_v1` (staging) and `xx_session_manager_v1`
//! (experimental) server globals and Wayland dispatch handlers for `wprsd`.

use std::collections::HashMap;
use std::path::PathBuf;

use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_toplevel::XdgToplevel;
use smithay::reexports::wayland_server::Client;
use smithay::reexports::wayland_server::DataInit;
use smithay::reexports::wayland_server::Dispatch;
use smithay::reexports::wayland_server::DisplayHandle;
use smithay::reexports::wayland_server::GlobalDispatch;
use smithay::reexports::wayland_server::New;
use smithay::reexports::wayland_server::Resource;
use smithay::reexports::wayland_server::WEnum;
use smithay::reexports::wayland_server::backend::ClientId as BackendClientId;
use smithay::reexports::wayland_server::backend::GlobalId;
use smithay::wayland::compositor;
use wayland_protocols_experimental::session_management::v1::server::xx_session_manager_v1;
use wayland_protocols_experimental::session_management::v1::server::xx_session_manager_v1::XxSessionManagerV1;
use wayland_protocols_experimental::session_management::v1::server::xx_session_v1;
use wayland_protocols_experimental::session_management::v1::server::xx_session_v1::XxSessionV1;
use wayland_protocols_experimental::session_management::v1::server::xx_toplevel_session_v1;
use wayland_protocols_experimental::session_management::v1::server::xx_toplevel_session_v1::XxToplevelSessionV1;
use wprs_protocol::prelude::*;
use wprs_protocol::serialization::ClientId;
use wprs_protocol::serialization::Request;
use wprs_protocol::serialization::SendType;
use wprs_protocol::serialization::wayland::ClientSurface;
use wprs_protocol::serialization::wayland::Role;
use wprs_protocol::serialization::wayland::WlSurfaceId;
use wprs_protocol::serialization::xdg_shell::ToplevelRequest;
use wprs_protocol::serialization::xdg_shell::ToplevelRequestPayload;
use wprs_protocol::serialization::xdg_shell::ToplevelSessionBinding;
use wprs_protocol::state_dir;
use wprs_protocol::state_dir::DebouncedStateWriter;

use crate::proto_conv::ClientIdExt;
use crate::proto_conv::WlSurfaceIdExt;
use crate::server::LockedSurfaceState;
use crate::server::WprsServerState;
use crate::server::session_management::APP_SESSIONS_FILE_NAME;
use crate::server::session_management::AppSessionError;
use crate::server::session_management::AppSessionRegistry;
use crate::server::session_management::BindToplevelOutcome;
use crate::server::session_management::GetSessionOutcome;
use crate::server::session_management::RemoveSessionOutcome;
use crate::server::session_management::RemoveToplevelOutcome;
use crate::server::session_management::RenameToplevelOutcome;
use crate::server::session_management::SessionHandleId;
use crate::server::session_management::SessionProtocol;
use crate::server::session_management::SessionReason;
use crate::server::session_management::ToplevelSessionHandleId;
use crate::xdg_session_protocol::server::xdg_session_manager_v1;
use crate::xdg_session_protocol::server::xdg_session_manager_v1::XdgSessionManagerV1;
use crate::xdg_session_protocol::server::xdg_session_v1;
use crate::xdg_session_protocol::server::xdg_session_v1::XdgSessionV1;
use crate::xdg_session_protocol::server::xdg_toplevel_session_v1;
use crate::xdg_session_protocol::server::xdg_toplevel_session_v1::XdgToplevelSessionV1;

/// Distinct global user data marker for `xdg_session_manager_v1`.
pub struct XdgSessionManagerGlobalData;

/// Distinct global user data marker for `xx_session_manager_v1`.
pub struct XxSessionManagerGlobalData;

/// Per-resource user data for `xdg_session_manager_v1`.
pub struct XdgSessionManagerResourceData;

/// Per-resource user data for `xx_session_manager_v1`.
pub struct XxSessionManagerResourceData;

/// Per-resource user data for `xdg_session_v1`.
pub struct XdgSessionResourceData {
    handle: Option<SessionHandleId>,
}

impl XdgSessionResourceData {
    const fn live(handle: SessionHandleId) -> Self {
        Self {
            handle: Some(handle),
        }
    }

    const fn inert() -> Self {
        Self { handle: None }
    }
}

/// Per-resource user data for `xx_session_v1`.
pub struct XxSessionResourceData {
    handle: Option<SessionHandleId>,
}

impl XxSessionResourceData {
    const fn live(handle: SessionHandleId) -> Self {
        Self {
            handle: Some(handle),
        }
    }

    const fn inert() -> Self {
        Self { handle: None }
    }
}

/// Per-resource user data for `xdg_toplevel_session_v1`.
pub struct XdgToplevelSessionResourceData {
    handle: Option<ToplevelSessionHandleId>,
}

impl XdgToplevelSessionResourceData {
    const fn live(handle: ToplevelSessionHandleId) -> Self {
        Self {
            handle: Some(handle),
        }
    }

    const fn inert() -> Self {
        Self { handle: None }
    }
}

/// Per-resource user data for `xx_toplevel_session_v1`.
pub struct XxToplevelSessionResourceData {
    handle: Option<ToplevelSessionHandleId>,
}

impl XxToplevelSessionResourceData {
    const fn live(handle: ToplevelSessionHandleId) -> Self {
        Self {
            handle: Some(handle),
        }
    }

    const fn inert() -> Self {
        Self { handle: None }
    }
}

enum SessionResource {
    Xdg(XdgSessionV1),
    Xx(XxSessionV1),
}

impl SessionResource {
    fn emit_replaced(&self) {
        match self {
            Self::Xdg(res) => {
                if res.is_alive() {
                    res.replaced();
                }
            },
            Self::Xx(res) => {
                if res.is_alive() {
                    res.replaced();
                }
            },
        }
    }
}

enum ToplevelSessionResource {
    Xdg(XdgToplevelSessionV1),
    Xx {
        resource: XxToplevelSessionV1,
        toplevel: XdgToplevel,
    },
}

impl ToplevelSessionResource {
    fn emit_restored(&self) {
        match self {
            Self::Xdg(res) => {
                if res.is_alive() {
                    res.restored();
                }
            },
            Self::Xx { resource, toplevel } => {
                if resource.is_alive() && toplevel.is_alive() {
                    resource.restored(toplevel);
                }
            },
        }
    }
}

// TODO: Replace this custom xdg_session_manager_v1 implementation once Smithay
// adds built-in xdg-session-management-v1 support.
/// Server-side `xdg_session_manager_v1` (v1) and `xx_session_manager_v1` (v1)
/// globals and shared persisted app-session registry.
pub struct SessionManagementState {
    _xdg_global: GlobalId,
    _xx_global: GlobalId,
    registry: AppSessionRegistry,
    writer: Option<DebouncedStateWriter<Vec<u8>>>,
    session_resources: HashMap<SessionHandleId, SessionResource>,
    toplevel_resources: HashMap<ToplevelSessionHandleId, ToplevelSessionResource>,
}

impl SessionManagementState {
    pub fn new(dh: &DisplayHandle, state_dir: Option<PathBuf>) -> Self {
        let xdg_global = dh.create_global::<WprsServerState, XdgSessionManagerV1, _>(
            1,
            XdgSessionManagerGlobalData,
        );
        let xx_global = dh
            .create_global::<WprsServerState, XxSessionManagerV1, _>(1, XxSessionManagerGlobalData);
        let writer = state_dir.as_ref().map(|dir| {
            let target_path = dir.join(APP_SESSIONS_FILE_NAME);
            DebouncedStateWriter::new_snapshot("wprsd-app-session-io", move |bytes: Vec<u8>| {
                state_dir::write_private_file_atomic(&target_path, &bytes)
            })
        });
        Self {
            _xdg_global: xdg_global,
            _xx_global: xx_global,
            registry: AppSessionRegistry::load_from_dir(state_dir.as_deref()),
            writer,
            session_resources: HashMap::new(),
            toplevel_resources: HashMap::new(),
        }
    }

    pub(crate) fn on_save_timer(&mut self, timer_gen: u64) {
        if let Some(writer) = self.writer.as_mut() {
            writer.on_debounce_timer(timer_gen);
        }
    }

    pub(crate) fn flush_now(&mut self) {
        let dirty = self.registry.take_dirty_json_bytes();
        if let Some(writer) = self.writer.as_mut() {
            match dirty {
                Some(bytes) => writer.flush_payload_now(bytes),
                None => writer.flush_now(),
            }
        }
    }

    pub(crate) fn binding_for_wire(
        &mut self,
        surface_id: WlSurfaceId,
        mark_synced: bool,
    ) -> Option<ToplevelSessionBinding> {
        self.registry.binding_for_wire(surface_id, mark_synced)
    }

    pub(crate) fn all_persisted_app_keys(&self) -> Vec<String> {
        self.registry.all_persisted_app_keys()
    }

    pub(crate) fn prune_stale_inactive_sessions(&mut self) -> Vec<String> {
        self.registry
            .prune_stale_inactive_sessions(state_dir::unix_epoch_secs_now())
    }
}

impl Drop for SessionManagementState {
    fn drop(&mut self) {
        self.flush_now();
    }
}

fn map_xdg_reason(reason: WEnum<xdg_session_manager_v1::Reason>) -> Option<SessionReason> {
    match reason {
        WEnum::Value(xdg_session_manager_v1::Reason::Launch) => Some(SessionReason::Launch),
        WEnum::Value(xdg_session_manager_v1::Reason::Recover) => Some(SessionReason::Recover),
        WEnum::Value(xdg_session_manager_v1::Reason::SessionRestore) => {
            Some(SessionReason::SessionRestore)
        },
        WEnum::Unknown(_) => None,
    }
}

fn map_xx_reason(reason: WEnum<xx_session_manager_v1::Reason>) -> SessionReason {
    match reason {
        WEnum::Value(xx_session_manager_v1::Reason::Launch) => SessionReason::Launch,
        WEnum::Value(xx_session_manager_v1::Reason::Recover) => SessionReason::Recover,
        WEnum::Value(xx_session_manager_v1::Reason::SessionRestore) => {
            SessionReason::SessionRestore
        },
        WEnum::Value(other) => {
            warn!(
                ?other,
                "Treating unrecognized xx_session_manager_v1 reason as Launch."
            );
            SessionReason::Launch
        },
        WEnum::Unknown(raw) => {
            warn!(
                raw,
                "Treating unknown xx_session_manager_v1 reason as Launch."
            );
            SessionReason::Launch
        },
    }
}

impl WprsServerState {
    fn on_app_sessions_save_timer(&mut self, timer_gen: u64) {
        self.session_management_state.on_save_timer(timer_gen);
    }

    pub(crate) fn schedule_app_sessions_persist(&mut self) {
        if self.session_management_state.writer.is_none() {
            let _ = self
                .session_management_state
                .registry
                .take_dirty_json_bytes();
            return;
        }
        let Some(bytes) = self
            .session_management_state
            .registry
            .take_dirty_json_bytes()
        else {
            return;
        };
        if let Some(writer) = self.session_management_state.writer.as_mut() {
            writer.schedule(&self.lh, bytes, Self::on_app_sessions_save_timer);
        }
    }

    pub fn flush_app_sessions_store(&mut self) {
        self.session_management_state.flush_now();
    }

    fn send_remove_app_session_keys(&self, keys: Vec<String>) {
        if !keys.is_empty() && self.is_connected() {
            self.serializer
                .writer()
                .send(SendType::Object(Request::RemoveAppSessionKeys(keys)));
        }
    }

    fn apply_surface_session_binding(
        &mut self,
        surface_id: WlSurfaceId,
        binding: Option<ToplevelSessionBinding>,
    ) {
        let Ok((_, client, surface)) = self.object_client_surface_from_id(&surface_id) else {
            return;
        };
        if !surface.is_alive() {
            return;
        }
        let is_committed = self
            .active_session()
            .is_some_and(|session| session.is_surface_committed(surface_id));
        let is_toplevel = compositor::with_states(&surface, |surface_data| {
            let Some(locked_state) = surface_data.data_map.get::<LockedSurfaceState>() else {
                return false;
            };
            let mut tracked = locked_state.0.lock().unwrap();
            if !matches!(tracked.state.role, Some(Role::XdgToplevel(_))) {
                return false;
            }
            if !is_committed {
                tracked.dirty = true;
            }
            true
        });

        if is_toplevel && is_committed {
            if binding.is_some() {
                self.session_management_state
                    .registry
                    .mark_binding_synced(surface_id);
            }
            self.serializer
                .writer()
                .send(SendType::Object(Request::Toplevel(ToplevelRequest {
                    surface: ClientSurface {
                        client: ClientId::from_client(&client),
                        surface: surface_id,
                    },
                    payload: ToplevelRequestPayload::SetSessionBinding(binding),
                })));
        }
    }

    fn resolve_session_toplevel_surface(
        &self,
        toplevel: &XdgToplevel,
    ) -> Option<(WlSurfaceId, bool)> {
        if !toplevel.is_alive() {
            return None;
        }
        let toplevel_surface = self.xdg_shell_state.get_toplevel(toplevel)?;
        let surface = toplevel_surface.wl_surface();
        if !surface.is_alive() || surface.client().is_none() {
            return None;
        }
        let surface_id = WlSurfaceId::from_surface(surface);
        let has_committed = compositor::with_states(surface, |surface_data| {
            surface_data
                .data_map
                .get::<LockedSurfaceState>()
                .is_some_and(|locked| locked.0.lock().unwrap().has_committed)
        });
        Some((surface_id, has_committed))
    }

    fn emit_session_replaced(&self, replaced_handle: Option<SessionHandleId>) {
        if let Some(old_handle) = replaced_handle
            && let Some(old_res) = self
                .session_management_state
                .session_resources
                .get(&old_handle)
        {
            old_res.emit_replaced();
        }
    }

    fn handle_session_destroy(&mut self, handle_id: SessionHandleId) {
        self.session_management_state
            .session_resources
            .remove(&handle_id);
        let outcome = self
            .session_management_state
            .registry
            .destroy_session(handle_id, state_dir::unix_epoch_secs_now());
        self.schedule_app_sessions_persist();
        for surface_id in outcome.detached_surfaces {
            self.apply_surface_session_binding(surface_id, None);
        }
        self.send_remove_app_session_keys(outcome.pruned_keys);
    }

    fn handle_session_remove(&mut self, handle_id: SessionHandleId) {
        self.session_management_state
            .session_resources
            .remove(&handle_id);
        let RemoveSessionOutcome::Removed {
            removed_keys,
            detached_surfaces,
        } = self
            .session_management_state
            .registry
            .remove_session(handle_id)
        else {
            return;
        };
        self.schedule_app_sessions_persist();
        for surface_id in detached_surfaces {
            self.apply_surface_session_binding(surface_id, None);
        }
        self.send_remove_app_session_keys(removed_keys);
    }

    fn handle_toplevel_session_destroy(&mut self, handle_id: ToplevelSessionHandleId) {
        self.session_management_state
            .toplevel_resources
            .remove(&handle_id);
        self.session_management_state
            .registry
            .destroy_toplevel_handle(handle_id);
    }

    /// Emits `xdg_toplevel_session_v1.restored` or
    /// `xx_toplevel_session_v1.restored(xdg_toplevel)` strictly prior to the
    /// initial `xdg_toplevel.configure` when `host_restored` is `true` and a
    /// `restore_toplevel` ack is pending; otherwise clears any pending ack
    /// without fabricating a fake `restored` event.
    pub(crate) fn emit_toplevel_restored_if_pending(
        &mut self,
        surface_id: WlSurfaceId,
        host_restored: bool,
    ) {
        if let Some(handle_id) = self
            .session_management_state
            .registry
            .take_restore_ack_handle(surface_id, host_restored)
            && let Some(resource) = self
                .session_management_state
                .toplevel_resources
                .get(&handle_id)
        {
            resource.emit_restored();
        }
    }

    /// Clears any pending `restore_toplevel` ack without emitting a fake
    /// `restored` event (used for headless fallback configures while detached).
    pub(crate) fn clear_toplevel_pending_restore_ack(&mut self, surface_id: WlSurfaceId) {
        self.session_management_state
            .registry
            .clear_pending_restore_ack(surface_id);
    }

    /// Handles `xdg_toplevel` destruction for app-session state.
    pub(crate) fn on_session_toplevel_destroyed(
        &mut self,
        surface_id: WlSurfaceId,
        client_still_alive: bool,
    ) {
        if let Some(removed_key) = self
            .session_management_state
            .registry
            .on_toplevel_destroyed(
                surface_id,
                client_still_alive,
                state_dir::unix_epoch_secs_now(),
            )
        {
            self.schedule_app_sessions_persist();
            self.send_remove_app_session_keys(vec![removed_key]);
        }
    }

    /// Defensive cleanup when a `wl_surface` is destroyed directly without a
    /// preceding `toplevel_destroyed` callback (always preserves persisted
    /// session entries).
    pub(crate) fn on_session_surface_destroyed(&mut self, surface_id: WlSurfaceId) {
        let _ = self
            .session_management_state
            .registry
            .on_toplevel_destroyed(surface_id, false, state_dir::unix_epoch_secs_now());
    }
}

// TODO: Replace this custom xdg_session_manager_v1 implementation once Smithay
// adds built-in xdg-session-management-v1 support.
impl GlobalDispatch<XdgSessionManagerV1, XdgSessionManagerGlobalData> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &Client,
        resource: New<XdgSessionManagerV1>,
        _global_data: &XdgSessionManagerGlobalData,
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, XdgSessionManagerResourceData);
    }
}

// TODO: Replace this custom xdg_session_manager_v1 implementation once Smithay
// adds built-in xdg-session-management-v1 support.
impl Dispatch<XdgSessionManagerV1, XdgSessionManagerResourceData> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn request(
        state: &mut Self,
        client: &Client,
        manager: &XdgSessionManagerV1,
        request: xdg_session_manager_v1::Request,
        _data: &XdgSessionManagerResourceData,
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            xdg_session_manager_v1::Request::Destroy => {},
            xdg_session_manager_v1::Request::GetSession {
                id,
                reason,
                session_id,
            } => {
                let Some(reason) = map_xdg_reason(reason) else {
                    manager.post_error(
                        xdg_session_manager_v1::Error::InvalidReason,
                        "Invalid xdg_session_manager_v1 reason.",
                    );
                    data_init.init(id, XdgSessionResourceData::inert());
                    return;
                };
                let client_id = ClientId::from_client(client);
                match state.session_management_state.registry.get_session(
                    client_id,
                    SessionProtocol::Xdg,
                    reason,
                    session_id.as_deref(),
                    state_dir::unix_epoch_secs_now(),
                ) {
                    Ok(GetSessionOutcome::Created {
                        handle_id,
                        session_id,
                        pruned_keys,
                    }) => {
                        let res = data_init.init(id, XdgSessionResourceData::live(handle_id));
                        res.created(session_id);
                        state
                            .session_management_state
                            .session_resources
                            .insert(handle_id, SessionResource::Xdg(res));
                        state.schedule_app_sessions_persist();
                        state.send_remove_app_session_keys(pruned_keys);
                    },
                    Ok(GetSessionOutcome::Restored {
                        handle_id,
                        session_id: _,
                        replaced_handle,
                        detached_surfaces,
                        pruned_keys,
                    }) => {
                        state.emit_session_replaced(replaced_handle);
                        for surface_id in detached_surfaces {
                            state.apply_surface_session_binding(surface_id, None);
                        }
                        let res = data_init.init(id, XdgSessionResourceData::live(handle_id));
                        res.restored();
                        state
                            .session_management_state
                            .session_resources
                            .insert(handle_id, SessionResource::Xdg(res));
                        state.schedule_app_sessions_persist();
                        state.send_remove_app_session_keys(pruned_keys);
                    },
                    Err(AppSessionError::InUse) => {
                        manager.post_error(
                            xdg_session_manager_v1::Error::InUse,
                            "Requested session is already in use by this client.",
                        );
                        data_init.init(id, XdgSessionResourceData::inert());
                    },
                    Err(AppSessionError::InvalidSessionId) => {
                        manager.post_error(
                            xdg_session_manager_v1::Error::InvalidSessionId,
                            "Invalid xdg_session_manager_v1 session_id.",
                        );
                        data_init.init(id, XdgSessionResourceData::inert());
                    },
                    Err(AppSessionError::LimitExceeded) => {
                        warn!(
                            ?client_id,
                            "Rejecting xdg_session_manager_v1.get_session: app session quota exceeded.",
                        );
                        let res = data_init.init(id, XdgSessionResourceData::inert());
                        res.replaced();
                    },
                    Err(other) => {
                        unreachable!("Unexpected get_session error for xdg: {other:?}");
                    },
                }
            },
        }
    }
}

impl Dispatch<XdgSessionV1, XdgSessionResourceData> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn request(
        state: &mut Self,
        _client: &Client,
        resource: &XdgSessionV1,
        request: xdg_session_v1::Request,
        data: &XdgSessionResourceData,
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        let Some(handle_id) = data.handle else {
            match request {
                xdg_session_v1::Request::AddToplevel { id, .. }
                | xdg_session_v1::Request::RestoreToplevel { id, .. } => {
                    data_init.init(id, XdgToplevelSessionResourceData::inert());
                },
                xdg_session_v1::Request::Destroy
                | xdg_session_v1::Request::Remove
                | xdg_session_v1::Request::RemoveToplevel { .. } => {},
            }
            return;
        };

        match request {
            xdg_session_v1::Request::Destroy => {
                state.handle_session_destroy(handle_id);
            },
            xdg_session_v1::Request::Remove => {
                state.handle_session_remove(handle_id);
            },
            xdg_session_v1::Request::AddToplevel { id, toplevel, name } => {
                let Some((surface_id, _)) = state.resolve_session_toplevel_surface(&toplevel)
                else {
                    data_init.init(id, XdgToplevelSessionResourceData::inert());
                    return;
                };
                match state.session_management_state.registry.add_toplevel(
                    handle_id,
                    surface_id,
                    name,
                    state_dir::unix_epoch_secs_now(),
                ) {
                    Ok(BindToplevelOutcome::Inert) => {
                        data_init.init(id, XdgToplevelSessionResourceData::inert());
                    },
                    Ok(BindToplevelOutcome::Bound {
                        toplevel_handle_id,
                        binding,
                    }) => {
                        let res = data_init
                            .init(id, XdgToplevelSessionResourceData::live(toplevel_handle_id));
                        state
                            .session_management_state
                            .toplevel_resources
                            .insert(toplevel_handle_id, ToplevelSessionResource::Xdg(res));
                        state.schedule_app_sessions_persist();
                        state.apply_surface_session_binding(surface_id, Some(binding));
                    },
                    Err(AppSessionError::LimitExceeded) => {
                        warn!(
                            ?surface_id,
                            "Rejecting xdg_session_v1.add_toplevel: app session key quota exceeded.",
                        );
                        data_init.init(id, XdgToplevelSessionResourceData::inert());
                    },
                    Err(err) => {
                        let (code, msg) = match err {
                            AppSessionError::InvalidName => (
                                xdg_session_v1::Error::InvalidName,
                                "Invalid xdg_session_v1 toplevel name.",
                            ),
                            AppSessionError::AlreadyAdded => (
                                xdg_session_v1::Error::AlreadyAdded,
                                "The xdg_toplevel is already added to a session.",
                            ),
                            AppSessionError::NameInUse => (
                                xdg_session_v1::Error::NameInUse,
                                "The toplevel name is already in use in this session.",
                            ),
                            other => {
                                unreachable!("Unexpected add_toplevel error for xdg: {other:?}")
                            },
                        };
                        resource.post_error(code, msg);
                        data_init.init(id, XdgToplevelSessionResourceData::inert());
                    },
                }
            },
            xdg_session_v1::Request::RestoreToplevel { id, toplevel, name } => {
                let Some((surface_id, has_committed)) =
                    state.resolve_session_toplevel_surface(&toplevel)
                else {
                    data_init.init(id, XdgToplevelSessionResourceData::inert());
                    return;
                };
                match state.session_management_state.registry.restore_toplevel(
                    handle_id,
                    surface_id,
                    name,
                    has_committed,
                    state_dir::unix_epoch_secs_now(),
                ) {
                    Ok(BindToplevelOutcome::Inert) => {
                        data_init.init(id, XdgToplevelSessionResourceData::inert());
                    },
                    Ok(BindToplevelOutcome::Bound {
                        toplevel_handle_id,
                        binding,
                    }) => {
                        let res = data_init
                            .init(id, XdgToplevelSessionResourceData::live(toplevel_handle_id));
                        state
                            .session_management_state
                            .toplevel_resources
                            .insert(toplevel_handle_id, ToplevelSessionResource::Xdg(res));
                        state.schedule_app_sessions_persist();
                        state.apply_surface_session_binding(surface_id, Some(binding));
                    },
                    Err(AppSessionError::LimitExceeded) => {
                        warn!(
                            ?surface_id,
                            "Rejecting xdg_session_v1.restore_toplevel: app session key quota exceeded.",
                        );
                        data_init.init(id, XdgToplevelSessionResourceData::inert());
                    },
                    Err(err) => {
                        let (code, msg) = match err {
                            AppSessionError::InvalidName => (
                                xdg_session_v1::Error::InvalidName,
                                "Invalid xdg_session_v1 toplevel name.",
                            ),
                            AppSessionError::AlreadyMapped => (
                                xdg_session_v1::Error::AlreadyMapped,
                                "restore_toplevel must be called prior to the initial wl_surface commit.",
                            ),
                            AppSessionError::AlreadyAdded => (
                                xdg_session_v1::Error::AlreadyAdded,
                                "The xdg_toplevel is already added to a session.",
                            ),
                            AppSessionError::NameInUse => (
                                xdg_session_v1::Error::NameInUse,
                                "The toplevel name is already granted to another xdg_toplevel.",
                            ),
                            other => {
                                unreachable!("Unexpected restore_toplevel error for xdg: {other:?}")
                            },
                        };
                        resource.post_error(code, msg);
                        data_init.init(id, XdgToplevelSessionResourceData::inert());
                    },
                }
            },
            xdg_session_v1::Request::RemoveToplevel { name } => {
                match state
                    .session_management_state
                    .registry
                    .remove_toplevel_by_name(handle_id, &name, state_dir::unix_epoch_secs_now())
                {
                    Ok(RemoveToplevelOutcome::Noop) => {},
                    Ok(RemoveToplevelOutcome::Removed {
                        removed_key,
                        detached_surface,
                    }) => {
                        state.schedule_app_sessions_persist();
                        if let Some(surface_id) = detached_surface {
                            state.apply_surface_session_binding(surface_id, None);
                        }
                        state.send_remove_app_session_keys(vec![removed_key]);
                    },
                    Err(AppSessionError::InvalidName) => {
                        resource.post_error(
                            xdg_session_v1::Error::InvalidName,
                            "Invalid xdg_session_v1 toplevel name.",
                        );
                    },
                    Err(other) => {
                        unreachable!("Unexpected remove_toplevel error for xdg: {other:?}");
                    },
                }
            },
        }
    }

    #[instrument(skip_all, level = "debug")]
    fn destroyed(
        state: &mut Self,
        _client: BackendClientId,
        _resource: &XdgSessionV1,
        data: &XdgSessionResourceData,
    ) {
        if let Some(handle_id) = data.handle {
            state.handle_session_destroy(handle_id);
        }
    }
}

impl Dispatch<XdgToplevelSessionV1, XdgToplevelSessionResourceData> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &XdgToplevelSessionV1,
        request: xdg_toplevel_session_v1::Request,
        data: &XdgToplevelSessionResourceData,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        let Some(handle_id) = data.handle else {
            return;
        };
        match request {
            xdg_toplevel_session_v1::Request::Destroy => {
                state.handle_toplevel_session_destroy(handle_id);
            },
            xdg_toplevel_session_v1::Request::Rename { name } => {
                let owner_session = state
                    .session_management_state
                    .registry
                    .session_handle_for_toplevel_handle(handle_id);
                match state.session_management_state.registry.rename_toplevel(
                    handle_id,
                    name,
                    state_dir::unix_epoch_secs_now(),
                ) {
                    Ok(RenameToplevelOutcome::Noop) => {},
                    Ok(RenameToplevelOutcome::Renamed {
                        surface_id,
                        new_binding,
                    }) => {
                        state.schedule_app_sessions_persist();
                        state.apply_surface_session_binding(surface_id, Some(new_binding));
                    },
                    Err(AppSessionError::LimitExceeded) => {
                        warn!(
                            "Ignoring xdg_toplevel_session_v1.rename: app session key wire byte quota exceeded.",
                        );
                    },
                    Err(err) => {
                        let (code, msg) = match err {
                            AppSessionError::InvalidName => (
                                xdg_session_v1::Error::InvalidName,
                                "Invalid xdg_toplevel_session_v1 name.",
                            ),
                            AppSessionError::NameInUse => (
                                xdg_session_v1::Error::NameInUse,
                                "The target toplevel name is already in use in this session.",
                            ),
                            other => {
                                unreachable!("Unexpected rename_toplevel error for xdg: {other:?}")
                            },
                        };
                        if let Some(SessionResource::Xdg(session_res)) =
                            owner_session.and_then(|sh| {
                                state.session_management_state.session_resources.get(&sh)
                            })
                        {
                            session_res.post_error(code, msg);
                        }
                    },
                }
            },
        }
    }

    #[instrument(skip_all, level = "debug")]
    fn destroyed(
        state: &mut Self,
        _client: BackendClientId,
        _resource: &XdgToplevelSessionV1,
        data: &XdgToplevelSessionResourceData,
    ) {
        if let Some(handle_id) = data.handle {
            state.handle_toplevel_session_destroy(handle_id);
        }
    }
}

// TODO: Remove xx_session_manager_v1 compatibility once Chrome and other major
// apps implement staging xdg_session_manager_v1.
impl GlobalDispatch<XxSessionManagerV1, XxSessionManagerGlobalData> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &Client,
        resource: New<XxSessionManagerV1>,
        _global_data: &XxSessionManagerGlobalData,
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, XxSessionManagerResourceData);
    }
}

// TODO: Remove xx_session_manager_v1 compatibility once Chrome and other major
// apps implement staging xdg_session_manager_v1.
impl Dispatch<XxSessionManagerV1, XxSessionManagerResourceData> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn request(
        state: &mut Self,
        client: &Client,
        manager: &XxSessionManagerV1,
        request: xx_session_manager_v1::Request,
        _data: &XxSessionManagerResourceData,
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            xx_session_manager_v1::Request::Destroy => {},
            xx_session_manager_v1::Request::GetSession {
                id,
                reason,
                session,
            } => {
                let reason = map_xx_reason(reason);
                let client_id = ClientId::from_client(client);
                match state.session_management_state.registry.get_session(
                    client_id,
                    SessionProtocol::Xx,
                    reason,
                    session.as_deref(),
                    state_dir::unix_epoch_secs_now(),
                ) {
                    Ok(GetSessionOutcome::Created {
                        handle_id,
                        session_id,
                        pruned_keys,
                    }) => {
                        let res = data_init.init(id, XxSessionResourceData::live(handle_id));
                        res.created(session_id);
                        state
                            .session_management_state
                            .session_resources
                            .insert(handle_id, SessionResource::Xx(res));
                        state.schedule_app_sessions_persist();
                        state.send_remove_app_session_keys(pruned_keys);
                    },
                    Ok(GetSessionOutcome::Restored {
                        handle_id,
                        session_id: _,
                        replaced_handle,
                        detached_surfaces,
                        pruned_keys,
                    }) => {
                        state.emit_session_replaced(replaced_handle);
                        for surface_id in detached_surfaces {
                            state.apply_surface_session_binding(surface_id, None);
                        }
                        let res = data_init.init(id, XxSessionResourceData::live(handle_id));
                        res.restored();
                        state
                            .session_management_state
                            .session_resources
                            .insert(handle_id, SessionResource::Xx(res));
                        state.schedule_app_sessions_persist();
                        state.send_remove_app_session_keys(pruned_keys);
                    },
                    Err(AppSessionError::InUse) => {
                        manager.post_error(
                            xx_session_manager_v1::Error::InUse,
                            "Requested session is already in use by this client.",
                        );
                        data_init.init(id, XxSessionResourceData::inert());
                    },
                    Err(AppSessionError::LimitExceeded) => {
                        warn!(
                            ?client_id,
                            "Rejecting xx_session_manager_v1.get_session: app session quota exceeded.",
                        );
                        let res = data_init.init(id, XxSessionResourceData::inert());
                        res.replaced();
                    },
                    Err(other) => {
                        unreachable!("Unexpected get_session error for xx: {other:?}");
                    },
                }
            },
            _ => {},
        }
    }
}

impl Dispatch<XxSessionV1, XxSessionResourceData> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn request(
        state: &mut Self,
        _client: &Client,
        resource: &XxSessionV1,
        request: xx_session_v1::Request,
        data: &XxSessionResourceData,
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        let Some(handle_id) = data.handle else {
            match request {
                xx_session_v1::Request::AddToplevel { id, .. }
                | xx_session_v1::Request::RestoreToplevel { id, .. } => {
                    data_init.init(id, XxToplevelSessionResourceData::inert());
                },
                _ => {},
            }
            return;
        };

        match request {
            xx_session_v1::Request::Destroy => {
                state.handle_session_destroy(handle_id);
            },
            xx_session_v1::Request::Remove => {
                state.handle_session_remove(handle_id);
            },
            xx_session_v1::Request::AddToplevel { id, toplevel, name } => {
                let Some((surface_id, _)) = state.resolve_session_toplevel_surface(&toplevel)
                else {
                    data_init.init(id, XxToplevelSessionResourceData::inert());
                    return;
                };
                match state.session_management_state.registry.add_toplevel(
                    handle_id,
                    surface_id,
                    name,
                    state_dir::unix_epoch_secs_now(),
                ) {
                    Ok(BindToplevelOutcome::Inert) => {
                        data_init.init(id, XxToplevelSessionResourceData::inert());
                    },
                    Ok(BindToplevelOutcome::Bound {
                        toplevel_handle_id,
                        binding,
                    }) => {
                        let res = data_init
                            .init(id, XxToplevelSessionResourceData::live(toplevel_handle_id));
                        state.session_management_state.toplevel_resources.insert(
                            toplevel_handle_id,
                            ToplevelSessionResource::Xx {
                                resource: res,
                                toplevel,
                            },
                        );
                        state.schedule_app_sessions_persist();
                        state.apply_surface_session_binding(surface_id, Some(binding));
                    },
                    Err(AppSessionError::LimitExceeded) => {
                        warn!(
                            ?surface_id,
                            "Rejecting xx_session_v1.add_toplevel: app session key quota exceeded.",
                        );
                        data_init.init(id, XxToplevelSessionResourceData::inert());
                    },
                    Err(AppSessionError::InvalidName) => {
                        warn!("Ignoring xx_session_v1.add_toplevel with invalid toplevel name.");
                        data_init.init(id, XxToplevelSessionResourceData::inert());
                    },
                    Err(AppSessionError::AlreadyAdded | AppSessionError::NameInUse) => {
                        resource.post_error(
                            xx_session_v1::Error::NameInUse,
                            "The toplevel or name is already managed by this session.",
                        );
                        data_init.init(id, XxToplevelSessionResourceData::inert());
                    },
                    Err(other) => {
                        unreachable!("Unexpected add_toplevel error for xx: {other:?}");
                    },
                }
            },
            xx_session_v1::Request::RestoreToplevel { id, toplevel, name } => {
                let Some((surface_id, has_committed)) =
                    state.resolve_session_toplevel_surface(&toplevel)
                else {
                    data_init.init(id, XxToplevelSessionResourceData::inert());
                    return;
                };
                match state.session_management_state.registry.restore_toplevel(
                    handle_id,
                    surface_id,
                    name,
                    has_committed,
                    state_dir::unix_epoch_secs_now(),
                ) {
                    Ok(BindToplevelOutcome::Inert) => {
                        data_init.init(id, XxToplevelSessionResourceData::inert());
                    },
                    Ok(BindToplevelOutcome::Bound {
                        toplevel_handle_id,
                        binding,
                    }) => {
                        let res = data_init
                            .init(id, XxToplevelSessionResourceData::live(toplevel_handle_id));
                        state.session_management_state.toplevel_resources.insert(
                            toplevel_handle_id,
                            ToplevelSessionResource::Xx {
                                resource: res,
                                toplevel,
                            },
                        );
                        state.schedule_app_sessions_persist();
                        state.apply_surface_session_binding(surface_id, Some(binding));
                    },
                    Err(AppSessionError::LimitExceeded) => {
                        warn!(
                            ?surface_id,
                            "Rejecting xx_session_v1.restore_toplevel: app session key quota exceeded.",
                        );
                        data_init.init(id, XxToplevelSessionResourceData::inert());
                    },
                    Err(AppSessionError::InvalidName) => {
                        warn!(
                            "Ignoring xx_session_v1.restore_toplevel with invalid toplevel name."
                        );
                        data_init.init(id, XxToplevelSessionResourceData::inert());
                    },
                    Err(AppSessionError::AlreadyMapped) => {
                        resource.post_error(
                            xx_session_v1::Error::AlreadyMapped,
                            "restore_toplevel must be called prior to the initial wl_surface commit.",
                        );
                        data_init.init(id, XxToplevelSessionResourceData::inert());
                    },
                    Err(AppSessionError::AlreadyAdded | AppSessionError::NameInUse) => {
                        resource.post_error(
                            xx_session_v1::Error::NameInUse,
                            "The toplevel or name is already managed by this session.",
                        );
                        data_init.init(id, XxToplevelSessionResourceData::inert());
                    },
                    Err(other) => {
                        unreachable!("Unexpected restore_toplevel error for xx: {other:?}");
                    },
                }
            },
            _ => {},
        }
    }

    #[instrument(skip_all, level = "debug")]
    fn destroyed(
        state: &mut Self,
        _client: BackendClientId,
        _resource: &XxSessionV1,
        data: &XxSessionResourceData,
    ) {
        if let Some(handle_id) = data.handle {
            state.handle_session_destroy(handle_id);
        }
    }
}

impl Dispatch<XxToplevelSessionV1, XxToplevelSessionResourceData> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &XxToplevelSessionV1,
        request: xx_toplevel_session_v1::Request,
        data: &XxToplevelSessionResourceData,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        let Some(handle_id) = data.handle else {
            return;
        };
        match request {
            xx_toplevel_session_v1::Request::Destroy => {
                state.handle_toplevel_session_destroy(handle_id);
            },
            xx_toplevel_session_v1::Request::Remove => {
                state
                    .session_management_state
                    .toplevel_resources
                    .remove(&handle_id);
                if let RemoveToplevelOutcome::Removed {
                    removed_key,
                    detached_surface,
                } = state
                    .session_management_state
                    .registry
                    .remove_toplevel_by_handle(handle_id, state_dir::unix_epoch_secs_now())
                {
                    state.schedule_app_sessions_persist();
                    if let Some(surface_id) = detached_surface {
                        state.apply_surface_session_binding(surface_id, None);
                    }
                    state.send_remove_app_session_keys(vec![removed_key]);
                }
            },
            _ => {},
        }
    }

    #[instrument(skip_all, level = "debug")]
    fn destroyed(
        state: &mut Self,
        _client: BackendClientId,
        _resource: &XxToplevelSessionV1,
        data: &XxToplevelSessionResourceData,
    ) {
        if let Some(handle_id) = data.handle {
            state.handle_toplevel_session_destroy(handle_id);
        }
    }
}

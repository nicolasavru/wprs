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

//! `xdg_activation_v1` global, token, and activation request handlers for `wprsd`.
//
// TODO(smithay): Evaluate delegating to `smithay::wayland::xdg_activation` if
// upstream ever supports asynchronous host-minted token completion. Smithay's
// `XdgActivationState` synthesizes local UUID tokens synchronously on
// `xdg_activation_token_v1.commit`, whereas `wprsd` must hold remote token
// resources pending until `wprsc` relays the host compositor's minted token
// (or complete them with a local fallback on disconnect or host omission).

use std::collections::HashMap;
use std::sync::Mutex;

use smithay::input::Seat;
use smithay::reexports::wayland_protocols::xdg::activation::v1::server::xdg_activation_token_v1;
use smithay::reexports::wayland_protocols::xdg::activation::v1::server::xdg_activation_token_v1::XdgActivationTokenV1;
use smithay::reexports::wayland_protocols::xdg::activation::v1::server::xdg_activation_v1;
use smithay::reexports::wayland_protocols::xdg::activation::v1::server::xdg_activation_v1::XdgActivationV1;
use smithay::reexports::wayland_server::Client;
use smithay::reexports::wayland_server::DataInit;
use smithay::reexports::wayland_server::Dispatch;
use smithay::reexports::wayland_server::DisplayHandle;
use smithay::reexports::wayland_server::GlobalDispatch;
use smithay::reexports::wayland_server::New;
use smithay::reexports::wayland_server::Resource;
use smithay::reexports::wayland_server::backend::ClientId as BackendClientId;
use smithay::reexports::wayland_server::backend::GlobalId;
use smithay::reexports::wayland_server::protocol::wl_seat::WlSeat;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
use smithay::utils::Serial;
use wprs_protocol::prelude::*;
use wprs_protocol::serialization::Request;
use wprs_protocol::serialization::SendType;
use wprs_protocol::serialization::wayland::ActivationRequest;
use wprs_protocol::serialization::wayland::ClientSurface;
use wprs_protocol::serialization::wayland::MAX_ACTIVATION_APP_ID_LEN;
use wprs_protocol::serialization::wayland::MAX_ACTIVATION_TOKEN_LEN;
use wprs_protocol::serialization::wayland::MAX_PENDING_ACTIVATION_TOKENS;
use wprs_protocol::serialization::wayland::sanitize_activation_app_id;
use wprs_protocol::serialization::wayland::sanitize_activation_token;

use crate::proto_conv::ClientSurfaceExt;
use crate::serial_map::SerialKind;
use crate::server::PendingActivationCreateToken;
use crate::server::WprsServerState;

/// Bounded registry of in-flight `xdg_activation_token_v1` requests awaiting a
/// host compositor `done` reply from `wprsc`.
pub(crate) struct PendingActivationTokens<T> {
    next_request_id: u64,
    pending: HashMap<u64, T>,
}

impl<T> PendingActivationTokens<T> {
    pub(crate) fn new() -> Self {
        Self {
            next_request_id: 1,
            pending: HashMap::new(),
        }
    }

    fn allocate_id(&mut self) -> u64 {
        let id = self.next_request_id;
        self.next_request_id = self
            .next_request_id
            .checked_add(1)
            .expect("activation request_id counter overflowed u64");
        id
    }

    pub(crate) fn fallback_token(request_id: u64) -> String {
        format!("wprs-activation-{request_id}")
    }

    /// Registers `entry` when pending count is below
    /// [`MAX_PENDING_ACTIVATION_TOKENS`], returning `Ok(request_id)`.
    /// Otherwise returns `Err(fallback_token)` with a unique local fallback
    /// token so callers never hang.
    pub(crate) fn try_insert(&mut self, entry: T) -> std::result::Result<u64, String> {
        let request_id = self.allocate_id();
        if self.pending.len() >= MAX_PENDING_ACTIVATION_TOKENS {
            return Err(Self::fallback_token(request_id));
        }
        self.pending.insert(request_id, entry);
        Ok(request_id)
    }

    /// Allocates a monotonic ID and returns a unique local fallback token
    /// without inserting into `pending` (used when detached).
    pub(crate) fn mint_immediate_fallback(&mut self) -> String {
        let request_id = self.allocate_id();
        Self::fallback_token(request_id)
    }

    /// Pops `request_id` and resolves it to either the validated `host_token`
    /// or a local fallback token when `host_token` is `None` or invalid.
    pub(crate) fn complete(
        &mut self,
        request_id: u64,
        host_token: Option<String>,
    ) -> Option<(T, String)> {
        let entry = self.pending.remove(&request_id)?;
        let resolved = host_token
            .and_then(|raw| {
                let sanitized = sanitize_activation_token(raw);
                if sanitized.is_none() {
                    warn!(
                        request_id,
                        limit = MAX_ACTIVATION_TOKEN_LEN,
                        "Ignoring invalid host activation token; using local fallback.",
                    );
                }
                sanitized
            })
            .unwrap_or_else(|| Self::fallback_token(request_id));
        Some((entry, resolved))
    }

    /// Removes a cancelled or destroyed pending entry, freeing its slot.
    pub(crate) fn remove(&mut self, request_id: u64) -> Option<T> {
        self.pending.remove(&request_id)
    }

    /// Drains every pending entry with its unique local fallback token.
    pub(crate) fn drain_all_with_fallback(&mut self) -> Vec<(T, String)> {
        self.pending
            .drain()
            .map(|(request_id, entry)| (entry, Self::fallback_token(request_id)))
            .collect()
    }

    pub(crate) fn len(&self) -> usize {
        self.pending.len()
    }
}

impl<T> Default for PendingActivationTokens<T> {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Default)]
struct XdgActivationTokenInner {
    committed: bool,
    serial: Option<(Serial, WlSeat)>,
    surface: Option<WlSurface>,
    app_id: Option<String>,
    pending_request_id: Option<u64>,
}

/// Per-resource user data for an `xdg_activation_token_v1` instance.
#[derive(Default)]
pub struct XdgActivationTokenData {
    inner: Mutex<XdgActivationTokenInner>,
}

/// Server-side `xdg_activation_v1` global and in-flight host token registry.
pub struct XdgActivationManagerState {
    _global: GlobalId,
    pending: PendingActivationTokens<XdgActivationTokenV1>,
}

impl XdgActivationManagerState {
    pub fn new(dh: &DisplayHandle) -> Self {
        let global = dh.create_global::<WprsServerState, XdgActivationV1, _>(1, ());
        Self {
            _global: global,
            pending: PendingActivationTokens::new(),
        }
    }

    pub fn pending_count(&self) -> usize {
        self.pending.len()
    }

    /// Completes a single pending `xdg_activation_token_v1` with the host's
    /// reply (or a local fallback token when `host_token` is `None`/invalid).
    pub(crate) fn complete_pending_token(&mut self, request_id: u64, host_token: Option<String>) {
        if let Some((token_res, resolved)) = self.pending.complete(request_id, host_token)
            && token_res.is_alive()
        {
            token_res.done(resolved);
        }
    }

    /// Completes all pending `xdg_activation_token_v1` resources immediately
    /// with local fallback tokens (called on `wprsc` disconnect).
    pub(crate) fn complete_all_pending_with_fallback(&mut self) {
        for (token_res, fallback) in self.pending.drain_all_with_fallback() {
            if token_res.is_alive() {
                token_res.done(fallback);
            }
        }
    }

    fn try_insert_pending(
        &mut self,
        resource: XdgActivationTokenV1,
    ) -> std::result::Result<u64, String> {
        self.pending.try_insert(resource)
    }

    fn mint_immediate_fallback(&mut self) -> String {
        self.pending.mint_immediate_fallback()
    }

    fn remove_pending(&mut self, request_id: u64) {
        let _ = self.pending.remove(request_id);
    }
}

fn post_already_used(resource: &XdgActivationTokenV1, request_name: &str) {
    resource.post_error(
        xdg_activation_token_v1::Error::AlreadyUsed,
        format!("Cannot call {request_name} after xdg_activation_token_v1.commit."),
    );
}

impl GlobalDispatch<XdgActivationV1, ()> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &Client,
        resource: New<XdgActivationV1>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl Dispatch<XdgActivationV1, ()> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &XdgActivationV1,
        request: xdg_activation_v1::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            xdg_activation_v1::Request::GetActivationToken { id } => {
                data_init.init(id, XdgActivationTokenData::default());
            },
            xdg_activation_v1::Request::Activate { token, surface } => {
                let Some(token) = sanitize_activation_token(token) else {
                    warn!(
                        limit = MAX_ACTIVATION_TOKEN_LEN,
                        "Ignoring empty, oversized, or invalid xdg_activation_v1 token.",
                    );
                    return;
                };
                if !surface.is_alive() {
                    return;
                }
                let Ok(client_surface) = ClientSurface::from_surface(&surface) else {
                    return;
                };
                let Some(session) = state.session.as_mut() else {
                    debug!(
                        surface = client_surface.surface.0,
                        "Suppressing xdg_activation_v1.activate while detached.",
                    );
                    return;
                };
                if session.session_locked {
                    debug!(
                        surface = client_surface.surface.0,
                        "Suppressing xdg_activation_v1.activate while session-locked.",
                    );
                    return;
                }
                if !session.is_surface_committed(client_surface.surface) {
                    if !session.stash_pending_activation(client_surface, token) {
                        warn!(
                            surface = client_surface.surface.0,
                            limit = MAX_PENDING_ACTIVATION_TOKENS,
                            "Pending pre-commit activation limit reached; dropping xdg_activation_v1.activate.",
                        );
                    }
                    return;
                }
                state
                    .serializer
                    .writer()
                    .send(SendType::Object(Request::Activation(
                        ActivationRequest::Activate {
                            token,
                            surface: client_surface,
                        },
                    )));
            },
            xdg_activation_v1::Request::Destroy => {},
            _ => {},
        }
    }
}

impl Dispatch<XdgActivationTokenV1, XdgActivationTokenData> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn request(
        state: &mut Self,
        client: &Client,
        resource: &XdgActivationTokenV1,
        request: xdg_activation_token_v1::Request,
        data: &XdgActivationTokenData,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            xdg_activation_token_v1::Request::SetSerial { serial, seat } => {
                let mut inner = data.inner.lock().unwrap();
                if inner.committed {
                    post_already_used(resource, "set_serial");
                    return;
                }
                inner.serial = Some((serial.into(), seat));
            },
            xdg_activation_token_v1::Request::SetAppId { app_id } => {
                let mut inner = data.inner.lock().unwrap();
                if inner.committed {
                    post_already_used(resource, "set_app_id");
                    return;
                }
                let was_non_empty = !app_id.is_empty();
                inner.app_id = sanitize_activation_app_id(app_id);
                if was_non_empty && inner.app_id.is_none() {
                    warn!(
                        limit = MAX_ACTIVATION_APP_ID_LEN,
                        "Ignoring oversized or invalid xdg_activation_token_v1 app_id.",
                    );
                }
            },
            xdg_activation_token_v1::Request::SetSurface { surface } => {
                let mut inner = data.inner.lock().unwrap();
                if inner.committed {
                    post_already_used(resource, "set_surface");
                    return;
                }
                inner.surface = Some(surface);
            },
            xdg_activation_token_v1::Request::Commit => {
                let (serial, surface, app_id) = {
                    let mut inner = data.inner.lock().unwrap();
                    if inner.committed {
                        post_already_used(resource, "commit");
                        return;
                    }
                    inner.committed = true;
                    (
                        inner.serial.take(),
                        inner.surface.take(),
                        inner.app_id.take(),
                    )
                };

                let send_to_host = state
                    .active_session()
                    .is_some_and(|session| !session.session_locked);
                if !send_to_host {
                    let fallback = state.activation_manager_state.mint_immediate_fallback();
                    if resource.is_alive() {
                        resource.done(fallback);
                    }
                    return;
                }

                let host_serial = serial.and_then(|(server_serial, wl_seat)| {
                    if !wl_seat.is_alive()
                        || Seat::<Self>::from_resource(&wl_seat).is_none_or(|s| s != state.seat)
                    {
                        warn!("Ignoring xdg_activation_token_v1.set_serial for unknown wl_seat.");
                        return None;
                    }
                    let mapped = state.resolve_client_input_serial(
                        client,
                        server_serial,
                        SerialKind::is_activation_input,
                        false,
                    );
                    if mapped.is_none() {
                        warn!(
                            serial = u32::from(server_serial),
                            "Ignoring xdg_activation_token_v1.set_serial for unknown, foreign, or unfocused serial.",
                        );
                    }
                    mapped
                });

                let client_surface = surface.and_then(|wl_surface| {
                    if !wl_surface.is_alive() {
                        return None;
                    }
                    ClientSurface::from_surface(&wl_surface).ok()
                });

                match state
                    .activation_manager_state
                    .try_insert_pending(resource.clone())
                {
                    Ok(request_id) => {
                        data.inner.lock().unwrap().pending_request_id = Some(request_id);
                        if let Some(cs) = client_surface
                            && let Some(session) = state.session.as_mut()
                            && !session.is_surface_committed(cs.surface)
                        {
                            session.stash_pending_create_token(PendingActivationCreateToken {
                                request_id,
                                serial: host_serial,
                                surface: cs,
                                app_id,
                            });
                            return;
                        }
                        state
                            .serializer
                            .writer()
                            .send(SendType::Object(Request::Activation(
                                ActivationRequest::CreateToken {
                                    request_id,
                                    serial: host_serial,
                                    surface: client_surface,
                                    app_id,
                                },
                            )));
                    },
                    Err(fallback) => {
                        warn!(
                            limit = MAX_PENDING_ACTIVATION_TOKENS,
                            "Pending activation token limit reached; issuing local fallback token.",
                        );
                        if resource.is_alive() {
                            resource.done(fallback);
                        }
                    },
                }
            },
            xdg_activation_token_v1::Request::Destroy => {},
            _ => {},
        }
    }

    #[instrument(skip_all, level = "debug")]
    fn destroyed(
        state: &mut Self,
        _client: BackendClientId,
        _resource: &XdgActivationTokenV1,
        data: &XdgActivationTokenData,
    ) {
        let pending_id = data.inner.lock().unwrap().pending_request_id.take();
        if let Some(request_id) = pending_id {
            state.activation_manager_state.remove_pending(request_id);
            if let Some(session) = state.session.as_mut() {
                session.remove_pending_create_token_by_request_id(request_id);
            }
        }
    }
}

#[cfg(test)]
#[path = "xdg_activation_tests.rs"]
mod tests;

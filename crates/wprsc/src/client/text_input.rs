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

//! Host `zwp_text_input_v3` client wrappers, per-client commit-serial
//! translation state, and Wayland dispatch handlers for `wprsc`.

use std::collections::VecDeque;
use std::mem;

use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::Dispatch;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::QueueHandle;
use smithay_client_toolkit::reexports::client::backend::ObjectId as SctkObjectId;
use smithay_client_toolkit::reexports::client::globals::GlobalList;
use smithay_client_toolkit::reexports::client::protocol::wl_seat::WlSeat;
use smithay_client_toolkit::reexports::protocols::wp::text_input::zv3::client::zwp_text_input_manager_v3::ZwpTextInputManagerV3;
use smithay_client_toolkit::reexports::protocols::wp::text_input::zv3::client::zwp_text_input_v3;
use smithay_client_toolkit::reexports::protocols::wp::text_input::zv3::client::zwp_text_input_v3::ZwpTextInputV3;
use smithay_client_toolkit::registry::RegistryHandler;
use smithay_client_toolkit::registry::RegistryState;

use crate::client::WprsClientState;
use crate::proto_conv::IntoSctk;
use crate::proto_conv::TextInputContentTypeExt;
use wprs_protocol::prelude::*;
use wprs_protocol::serialization::ClientId;
use wprs_protocol::serialization::wayland::ClientSurface;
use wprs_protocol::serialization::wayland::MAX_TEXT_INPUT_STRING_LEN;
use wprs_protocol::serialization::wayland::TextInputCommitAction;
use wprs_protocol::serialization::wayland::TextInputCommitString;
use wprs_protocol::serialization::wayland::TextInputDeleteSurrounding;
use wprs_protocol::serialization::wayland::TextInputDone;
use wprs_protocol::serialization::wayland::TextInputEvent;
use wprs_protocol::serialization::wayland::TextInputId;
use wprs_protocol::serialization::wayland::TextInputPreedit;
use wprs_protocol::serialization::wayland::TextInputStateUpdate;
use wprs_protocol::time::BootTime;

/// Bounded ring capacity for `host_commit_serial -> (TextInputId, remote_commit_serial)`
/// mappings on a single host `zwp_text_input_v3`.
pub(crate) const MAX_TEXT_INPUT_SERIAL_MAP: usize = 64;

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
struct ActiveRemoteTextInput {
    id: TextInputId,
    surface: ClientSurface,
    latest_remote_serial: u32,
}

#[derive(Debug, Default, Clone, Eq, PartialEq)]
struct PendingHostDone {
    preedit: Option<TextInputPreedit>,
    commit_string: Option<TextInputCommitString>,
    delete_surrounding: Option<TextInputDeleteSurrounding>,
}

/// Pure-Rust per-host-seat state tracker for `zwp_text_input_v3` on `wprsc`.
///
/// Translates per-remote-object `commit` serials to and from this host proxy's
/// `host_commit_serial`, bundles double-buffered host events (`preedit_string`,
/// `commit_string`, `delete_surrounding_text`) until `done(host_serial)`, and
/// ensures the host IME is disabled on focus loss, surface/client teardown,
/// remote `zwp_text_input_v3` destruction, and `SessionLocked(true)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostTextInputTracker<S> {
    host_entered_surface: Option<(ClientSurface, S)>,
    forwarded_enter: Option<ClientSurface>,
    host_enabled: bool,
    host_commit_serial: u32,
    active_remote: Option<ActiveRemoteTextInput>,
    serial_map: VecDeque<(u32, TextInputId, u32)>,
    pending_done: PendingHostDone,
}

impl<S> Default for HostTextInputTracker<S> {
    fn default() -> Self {
        Self::new()
    }
}

impl<S> HostTextInputTracker<S> {
    pub fn new() -> Self {
        Self {
            host_entered_surface: None,
            forwarded_enter: None,
            host_enabled: false,
            host_commit_serial: 0,
            active_remote: None,
            serial_map: VecDeque::new(),
            pending_done: PendingHostDone::default(),
        }
    }

    pub fn forwarded_surface(&self) -> Option<ClientSurface> {
        self.forwarded_enter
    }

    pub fn active_remote_id(&self) -> Option<TextInputId> {
        self.active_remote.map(|a| a.id)
    }

    pub fn host_commit_serial(&self) -> u32 {
        self.host_commit_serial
    }

    pub fn is_host_enabled(&self) -> bool {
        self.host_enabled
    }

    pub fn host_entered_surface(&self) -> Option<ClientSurface> {
        self.host_entered_surface.as_ref().map(|(s, _)| *s)
    }

    fn reset_active_state(&mut self) {
        self.host_enabled = false;
        self.active_remote = None;
        self.serial_map.clear();
        self.pending_done = PendingHostDone::default();
    }

    fn record_host_commit(&mut self) -> u32 {
        self.host_commit_serial = self.host_commit_serial.wrapping_add(1);
        self.host_commit_serial
    }

    fn push_serial_mapping(&mut self, host_serial: u32, id: TextInputId, remote_serial: u32) {
        if self.serial_map.len() >= MAX_TEXT_INPUT_SERIAL_MAP {
            self.serial_map.pop_front();
        }
        self.serial_map.push_back((host_serial, id, remote_serial));
    }

    fn disable_if_enabled(&mut self) -> bool {
        if self.host_enabled {
            let _ = self.record_host_commit();
            self.reset_active_state();
            true
        } else {
            self.reset_active_state();
            false
        }
    }

    /// Handles a host `zwp_text_input_v3.enter(wl_surface)` event.
    ///
    /// Passing `None` represents entering a non-remote host surface, clearing
    /// any tracked remote text-input focus.
    pub fn on_host_enter(
        &mut self,
        remote_surface: Option<(ClientSurface, S)>,
        session_locked: bool,
    ) -> Vec<TextInputEvent> {
        // Per spec, every `enter` invalidates prior host state.
        self.reset_active_state();
        let mut events = Vec::new();
        match remote_surface {
            Some((surface, host_id)) => {
                self.host_entered_surface = Some((surface, host_id));
                if let Some(prev) = self.forwarded_enter.take() {
                    events.push(TextInputEvent::Leave { surface: prev });
                }
                if !session_locked {
                    self.forwarded_enter = Some(surface);
                    events.push(TextInputEvent::Enter { surface });
                }
            },
            None => {
                self.host_entered_surface = None;
                if let Some(prev) = self.forwarded_enter.take() {
                    events.push(TextInputEvent::Leave { surface: prev });
                }
            },
        }
        events
    }

    /// Handles a host `zwp_text_input_v3.leave(wl_surface)` event.
    pub fn on_host_leave(&mut self, host_id: &S) -> Option<TextInputEvent>
    where
        S: PartialEq,
    {
        self.pending_done = PendingHostDone::default();
        if !self
            .host_entered_surface
            .as_ref()
            .is_some_and(|(_, current_id)| current_id == host_id)
        {
            return None;
        }
        self.host_entered_surface = None;
        self.reset_active_state();
        self.forwarded_enter
            .take()
            .map(|surface| TextInputEvent::Leave { surface })
    }

    pub(crate) fn on_host_preedit_string(
        &mut self,
        text: Option<String>,
        cursor_begin: i32,
        cursor_end: i32,
    ) {
        match TextInputPreedit::sanitize(text, cursor_begin, cursor_end) {
            Some(preedit) => {
                self.pending_done.preedit = Some(preedit);
            },
            None => {
                warn!(
                    limit = MAX_TEXT_INPUT_STRING_LEN,
                    cursor_begin,
                    cursor_end,
                    "Ignoring invalid host zwp_text_input_v3.preedit_string.",
                );
            },
        }
    }

    pub(crate) fn on_host_commit_string(&mut self, text: Option<String>) {
        match TextInputCommitString::sanitize(text) {
            Some(commit) => {
                self.pending_done.commit_string = Some(commit);
            },
            None => {
                warn!(
                    limit = MAX_TEXT_INPUT_STRING_LEN,
                    "Ignoring invalid host zwp_text_input_v3.commit_string.",
                );
            },
        }
    }

    pub(crate) fn on_host_delete_surrounding_text(
        &mut self,
        before_length: u32,
        after_length: u32,
    ) {
        self.pending_done.delete_surrounding = Some(TextInputDeleteSurrounding {
            before_length,
            after_length,
        });
    }

    /// Atomically flushes double-buffered host events on `done(host_serial)`,
    /// translating `host_serial` back to the active remote `zwp_text_input_v3`
    /// and its per-object `commit` serial.
    pub fn on_host_done(&mut self, host_serial: u32, suppressed: bool) -> Option<TextInputEvent> {
        // Per spec, pending preedit/commit/delete state always resets on `done`.
        let staged = mem::take(&mut self.pending_done);
        if suppressed || !self.host_enabled || self.forwarded_enter.is_none() {
            return None;
        }
        let active = self.active_remote?;
        let (target_id, remote_serial) = if let Some(&(_, id, serial)) = self
            .serial_map
            .iter()
            .rev()
            .find(|&&(hs, id, _)| hs == host_serial && id == active.id)
        {
            (id, serial)
        } else if host_serial == self.host_commit_serial {
            (active.id, active.latest_remote_serial)
        } else {
            debug!(
                host_serial,
                current_host_serial = self.host_commit_serial,
                "Dropping stale host zwp_text_input_v3.done with unmatched serial.",
            );
            return None;
        };

        Some(TextInputEvent::Done(TextInputDone {
            target_id,
            serial: remote_serial,
            preedit: staged.preedit,
            commit_string: staged.commit_string,
            delete_surrounding: staged.delete_surrounding,
        }))
    }

    /// Validates and records a remote `TextInputRequest::Commit`, returning the
    /// exact action to send on the host `zwp_text_input_v3` when eligible.
    pub fn on_remote_commit(
        &mut self,
        id: TextInputId,
        surface: ClientSurface,
        commit_serial: u32,
        action: TextInputCommitAction,
        session_locked: bool,
    ) -> Option<TextInputCommitAction> {
        if session_locked
            || self.forwarded_enter != Some(surface)
            || !self
                .host_entered_surface
                .as_ref()
                .is_some_and(|(entered, _)| *entered == surface)
        {
            return None;
        }
        match action {
            TextInputCommitAction::Enable(update) => {
                if !update.is_valid() {
                    warn!(
                        text_input = id.0,
                        "Ignoring invalid zwp_text_input_v3 Enable update from server.",
                    );
                    return None;
                }
                let host_serial = self.record_host_commit();
                if self.active_remote.is_some_and(|a| a.id != id) {
                    self.serial_map.clear();
                }
                self.push_serial_mapping(host_serial, id, commit_serial);
                self.host_enabled = true;
                self.active_remote = Some(ActiveRemoteTextInput {
                    id,
                    surface,
                    latest_remote_serial: commit_serial,
                });
                Some(TextInputCommitAction::Enable(update))
            },
            TextInputCommitAction::Update(update) => {
                if !update.is_valid() {
                    warn!(
                        text_input = id.0,
                        "Ignoring invalid zwp_text_input_v3 Update from server.",
                    );
                    return None;
                }
                if !self.host_enabled
                    || !self
                        .active_remote
                        .is_some_and(|a| a.id == id && a.surface == surface)
                {
                    return None;
                }
                let host_serial = self.record_host_commit();
                self.push_serial_mapping(host_serial, id, commit_serial);
                if let Some(active) = self.active_remote.as_mut() {
                    active.latest_remote_serial = commit_serial;
                }
                Some(TextInputCommitAction::Update(update))
            },
            TextInputCommitAction::Disable => {
                if !self.host_enabled || !self.active_remote.is_some_and(|a| a.id == id) {
                    return None;
                }
                let _ = self.record_host_commit();
                self.reset_active_state();
                Some(TextInputCommitAction::Disable)
            },
        }
    }

    /// Disables the host IME if `id` is currently active, returning `true` when
    /// `host.disable() + host.commit()` must be sent.
    pub fn on_remote_deactivate(&mut self, id: TextInputId) -> bool {
        if self.active_remote.is_some_and(|a| a.id == id) {
            self.disable_if_enabled()
        } else {
            false
        }
    }

    /// Clears focus and requests host disable if `surface` was focused or active.
    pub fn on_surface_destroyed(&mut self, surface: ClientSurface) -> bool {
        let matches_focus = self
            .host_entered_surface
            .as_ref()
            .is_some_and(|(s, _)| *s == surface)
            || self.forwarded_enter == Some(surface);
        if matches_focus {
            self.host_entered_surface = None;
            self.forwarded_enter = None;
            return self.disable_if_enabled();
        }
        if self.active_remote.is_some_and(|a| a.surface == surface) {
            return self.disable_if_enabled();
        }
        false
    }

    /// Clears focus and requests host disable if `client` owned the focused or
    /// active text-input surface.
    pub fn on_client_disconnected(&mut self, client: ClientId) -> bool {
        let matches_focus = self
            .host_entered_surface
            .as_ref()
            .is_some_and(|(s, _)| s.client == client)
            || self.forwarded_enter.is_some_and(|s| s.client == client);
        if matches_focus {
            self.host_entered_surface = None;
            self.forwarded_enter = None;
            return self.disable_if_enabled();
        }
        if self
            .active_remote
            .is_some_and(|a| a.surface.client == client)
        {
            return self.disable_if_enabled();
        }
        false
    }

    /// Suppresses forwarding and requests host disable on `SessionLocked(true)`.
    ///
    /// Retains `host_entered_surface` so unlock can re-emit `Enter` if the host
    /// compositor never sent `leave` during the lock transition.
    pub fn on_session_locked(&mut self) -> bool {
        self.forwarded_enter = None;
        self.disable_if_enabled()
    }

    /// Re-emits `Enter` on `SessionLocked(false)` if the host still considers a
    /// live remote surface entered.
    pub fn on_session_unlocked(
        &mut self,
        is_surface_alive: impl FnOnce(ClientSurface) -> bool,
    ) -> Option<TextInputEvent> {
        if let Some((surface, _)) = self.host_entered_surface
            && self.forwarded_enter.is_none()
        {
            if is_surface_alive(surface) {
                self.forwarded_enter = Some(surface);
                return Some(TextInputEvent::Enter { surface });
            }
            self.host_entered_surface = None;
        }
        None
    }

    pub fn reset_for_disconnect(&mut self) -> bool {
        self.reset_for_disconnect_retaining(|_| false)
    }

    /// Clears per-session remote text-input focus and active state on transport
    /// disconnect while keeping the host `zwp_text_input_v3` proxy, its
    /// monotonic `host_commit_serial`, and any `host_entered_surface` satisfied
    /// by `keep` (so preserved host windows can replay `Enter` after reconnect).
    pub fn reset_for_disconnect_retaining(
        &mut self,
        keep: impl FnOnce(ClientSurface) -> bool,
    ) -> bool {
        if let Some((surface, _)) = self.host_entered_surface
            && !keep(surface)
        {
            self.host_entered_surface = None;
        }
        self.forwarded_enter = None;
        self.disable_if_enabled()
    }

    /// Re-emits `Enter` when a preserved surface is re-bound after reconnect
    /// and the host compositor still considers `target` entered.
    pub fn replay_enter_for_target(
        &mut self,
        target: ClientSurface,
        session_locked: bool,
    ) -> Option<TextInputEvent> {
        if session_locked || self.forwarded_enter.is_some() {
            return None;
        }
        if self
            .host_entered_surface
            .as_ref()
            .is_some_and(|(surface, _)| *surface == target)
        {
            self.forwarded_enter = Some(target);
            return Some(TextInputEvent::Enter { surface: target });
        }
        None
    }

    /// Tears down tracker state when the host proxy or seat is removed,
    /// returning a synthetic `Leave` if a surface was previously forwarded.
    pub fn on_proxy_removed(&mut self) -> Option<TextInputEvent> {
        self.host_entered_surface = None;
        self.reset_active_state();
        self.forwarded_enter
            .take()
            .map(|surface| TextInputEvent::Leave { surface })
    }
}

fn apply_state_update_to_proxy(proxy: &ZwpTextInputV3, update: TextInputStateUpdate) {
    if let Some(surrounding) = update.surrounding_text {
        proxy.set_surrounding_text(
            surrounding.text,
            surrounding.cursor as i32,
            surrounding.anchor as i32,
        );
    }
    if let Some(cause) = update.text_change_cause {
        proxy.set_text_change_cause(cause.into_sctk());
    }
    if let Some(content_type) = update.content_type {
        proxy.set_content_type(content_type.sctk_hint(), content_type.purpose.into_sctk());
    }
    if let Some(rect) = update.cursor_rectangle {
        proxy.set_cursor_rectangle(rect.loc.x, rect.loc.y, rect.size.w, rect.size.h);
    }
}

/// User data attached to host `zwp_text_input_v3` proxies identifying the
/// owning host `wl_seat`.
#[derive(Debug, Clone, Eq, PartialEq)]
pub(crate) struct HostTextInputProxyData {
    pub(crate) seat_id: SctkObjectId,
}

/// Per-`wl_seat` RAII holder for a host `zwp_text_input_v3` object and its
/// commit-serial / double-buffered event tracker.
///
/// Stored ahead of `wl_seat` in [`crate::client_utils::SeatObject`] and cleared
/// in [`WprsClientState::drop`] so `zwp_text_input_v3.destroy` is always sent
/// strictly before `wl_seat.release` and `zwp_text_input_manager_v3.destroy`.
#[derive(Debug)]
pub(crate) struct HostTextInput {
    text_input: ZwpTextInputV3,
    tracker: HostTextInputTracker<SctkObjectId>,
}

impl HostTextInput {
    pub(crate) fn matches(&self, proxy: &ZwpTextInputV3) -> bool {
        &self.text_input == proxy
    }

    pub(crate) fn forwarded_surface(&self) -> Option<ClientSurface> {
        self.tracker.forwarded_surface()
    }

    pub(crate) fn active_remote_id(&self) -> Option<TextInputId> {
        self.tracker.active_remote_id()
    }

    fn send_disable_and_commit(&self) {
        self.text_input.disable();
        self.text_input.commit();
    }

    pub(crate) fn apply_remote_commit(
        &mut self,
        id: TextInputId,
        surface: ClientSurface,
        commit_serial: u32,
        action: TextInputCommitAction,
        session_locked: bool,
    ) {
        let Some(cmd) =
            self.tracker
                .on_remote_commit(id, surface, commit_serial, action, session_locked)
        else {
            return;
        };
        match cmd {
            TextInputCommitAction::Enable(update) => {
                self.text_input.enable();
                apply_state_update_to_proxy(&self.text_input, update);
                self.text_input.commit();
            },
            TextInputCommitAction::Update(update) => {
                apply_state_update_to_proxy(&self.text_input, update);
                self.text_input.commit();
            },
            TextInputCommitAction::Disable => {
                self.send_disable_and_commit();
            },
        }
    }

    pub(crate) fn on_remote_deactivate(&mut self, id: TextInputId) {
        if self.tracker.on_remote_deactivate(id) {
            self.send_disable_and_commit();
        }
    }

    pub(crate) fn on_surface_destroyed(&mut self, surface: ClientSurface) {
        if self.tracker.on_surface_destroyed(surface) {
            self.send_disable_and_commit();
        }
    }

    pub(crate) fn on_client_disconnected(&mut self, client: ClientId) {
        if self.tracker.on_client_disconnected(client) {
            self.send_disable_and_commit();
        }
    }

    pub(crate) fn on_session_locked(&mut self) {
        if self.tracker.on_session_locked() {
            self.send_disable_and_commit();
        }
    }

    pub fn on_session_unlocked(
        &mut self,
        is_surface_alive: impl FnOnce(ClientSurface) -> bool,
    ) -> Option<TextInputEvent> {
        self.tracker.on_session_unlocked(is_surface_alive)
    }

    pub(crate) fn reset_for_disconnect_retaining(
        &mut self,
        keep: impl FnOnce(ClientSurface) -> bool,
    ) {
        if self.tracker.reset_for_disconnect_retaining(keep) {
            self.send_disable_and_commit();
        }
    }

    pub fn replay_enter_for_target(
        &mut self,
        target: ClientSurface,
        session_locked: bool,
    ) -> Option<TextInputEvent> {
        self.tracker.replay_enter_for_target(target, session_locked)
    }

    pub fn on_proxy_removed(&mut self) -> Option<TextInputEvent> {
        self.tracker.on_proxy_removed()
    }
}

impl Drop for HostTextInput {
    fn drop(&mut self) {
        self.text_input.destroy();
    }
}

/// Bound host `zwp_text_input_manager_v3` (v1) global with RAII `destroy()` on
/// drop.
#[derive(Debug)]
pub(crate) struct HostTextInputManager {
    global_name: u32,
    manager: ZwpTextInputManagerV3,
}

impl HostTextInputManager {
    pub(crate) fn bind(globals: &GlobalList, qh: &QueueHandle<WprsClientState>) -> Option<Self> {
        let global_name = globals.contents().with_list(|list| {
            list.iter()
                .find(|g| g.interface == ZwpTextInputManagerV3::interface().name)
                .map(|g| g.name)
        });
        let Some(global_name) = global_name else {
            warn!("zwp_text_input_manager_v3 is not available.");
            return None;
        };
        match globals.bind::<ZwpTextInputManagerV3, _, _>(qh, 1..=1, ()) {
            Ok(manager) => Some(Self {
                global_name,
                manager,
            }),
            Err(err) => {
                warn!("zwp_text_input_manager_v3 is not available: {err}");
                None
            },
        }
    }

    pub(crate) fn bind_runtime(
        registry: &RegistryState,
        qh: &QueueHandle<WprsClientState>,
        name: u32,
    ) -> Option<Self> {
        match registry.bind_specific::<ZwpTextInputManagerV3, _, _>(qh, name, 1..=1, ()) {
            Ok(manager) => Some(Self {
                global_name: name,
                manager,
            }),
            Err(err) => {
                warn!(
                    name,
                    "Failed to bind runtime zwp_text_input_manager_v3: {err}"
                );
                None
            },
        }
    }

    pub(crate) fn global_name(&self) -> u32 {
        self.global_name
    }

    pub(crate) fn create_text_input(
        &self,
        seat: &WlSeat,
        qh: &QueueHandle<WprsClientState>,
    ) -> HostTextInput {
        let data = HostTextInputProxyData { seat_id: seat.id() };
        let text_input = self.manager.get_text_input(seat, qh, data);
        HostTextInput {
            text_input,
            tracker: HostTextInputTracker::new(),
        }
    }
}

impl Drop for HostTextInputManager {
    fn drop(&mut self) {
        self.manager.destroy();
    }
}

impl RegistryHandler<WprsClientState> for HostTextInputManager {
    fn new_global(
        data: &mut WprsClientState,
        _conn: &Connection,
        qh: &QueueHandle<WprsClientState>,
        name: u32,
        interface: &str,
        _version: u32,
    ) {
        if interface == ZwpTextInputManagerV3::interface().name {
            data.on_text_input_global_added(qh, name);
        }
    }

    fn remove_global(
        data: &mut WprsClientState,
        _conn: &Connection,
        _qh: &QueueHandle<WprsClientState>,
        name: u32,
        interface: &str,
    ) {
        if interface == ZwpTextInputManagerV3::interface().name {
            data.on_text_input_global_removed(name);
        }
    }
}

impl Dispatch<ZwpTextInputV3, HostTextInputProxyData> for WprsClientState {
    #[instrument(skip_all, level = "debug")]
    fn event(
        state: &mut Self,
        proxy: &ZwpTextInputV3,
        event: zwp_text_input_v3::Event,
        data: &HostTextInputProxyData,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            zwp_text_input_v3::Event::Enter { surface } => {
                let surface_oid = surface.id();
                let remote_surface = state
                    .object_bimap
                    .get_by_right(&surface_oid)
                    .copied()
                    .map(|surface| (surface, surface_oid));
                let suppressed = state.transport_closed
                    || state.is_session_locked()
                    || remote_surface
                        .as_ref()
                        .is_some_and(|(cs, _)| state.is_surface_detached(cs.client, cs.surface));
                let Some(host_ti) = state
                    .input
                    .host_text_input_for_mut(&data.seat_id)
                    .filter(|ti| ti.matches(proxy))
                else {
                    return;
                };
                let events = host_ti.tracker.on_host_enter(remote_surface, suppressed);
                if !state.transport_closed {
                    for ev in events {
                        state.send_text_input_event(ev);
                    }
                }
            },
            zwp_text_input_v3::Event::Leave { surface } => {
                let surface_oid = surface.id();
                let Some(host_ti) = state
                    .input
                    .host_text_input_for_mut(&data.seat_id)
                    .filter(|ti| ti.matches(proxy))
                else {
                    return;
                };
                if let Some(ev) = host_ti.tracker.on_host_leave(&surface_oid)
                    && !state.transport_closed
                {
                    state.send_text_input_event(ev);
                }
            },
            zwp_text_input_v3::Event::PreeditString {
                text,
                cursor_begin,
                cursor_end,
            } => {
                let Some(host_ti) = state
                    .input
                    .host_text_input_for_mut(&data.seat_id)
                    .filter(|ti| ti.matches(proxy))
                else {
                    return;
                };
                host_ti
                    .tracker
                    .on_host_preedit_string(text, cursor_begin, cursor_end);
            },
            zwp_text_input_v3::Event::CommitString { text } => {
                let Some(host_ti) = state
                    .input
                    .host_text_input_for_mut(&data.seat_id)
                    .filter(|ti| ti.matches(proxy))
                else {
                    return;
                };
                host_ti.tracker.on_host_commit_string(text);
            },
            zwp_text_input_v3::Event::DeleteSurroundingText {
                before_length,
                after_length,
            } => {
                let Some(host_ti) = state
                    .input
                    .host_text_input_for_mut(&data.seat_id)
                    .filter(|ti| ti.matches(proxy))
                else {
                    return;
                };
                host_ti
                    .tracker
                    .on_host_delete_surrounding_text(before_length, after_length);
            },
            zwp_text_input_v3::Event::Done { serial } => {
                let suppressed = state.is_input_suppressed(BootTime::now());
                let Some(host_ti) = state
                    .input
                    .host_text_input_for_mut(&data.seat_id)
                    .filter(|ti| ti.matches(proxy))
                else {
                    return;
                };
                if let Some(ev) = host_ti.tracker.on_host_done(serial, suppressed)
                    && !state.transport_closed
                {
                    state.send_text_input_event(ev);
                }
            },
            _ => {},
        }
    }
}

#[cfg(test)]
#[path = "text_input_tests.rs"]
mod tests;

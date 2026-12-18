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

//! `zwp_text_input_v3` global, double-buffered client state, and focus/event
//! forwarding handlers for `wprsd`.
//
// TODO(smithay): Consider delegating to upstream Smithay's `text_input` module
// once it decouples `zwp_text_input_v3` forwarding from a local
// `zwp_input_method_v2` backend, fixes the seat unwrap panic, resets pending
// fields on `enable()`, preserves per-object commit serials and incremental
// `Update` vs `Enable` distinctions, and avoids truncating negative cursor/
// anchor offsets.

use std::collections::HashMap;
use std::mem;

use smithay::input::Seat;
use smithay::reexports::wayland_protocols::wp::text_input::zv3::server::zwp_text_input_manager_v3;
use smithay::reexports::wayland_protocols::wp::text_input::zv3::server::zwp_text_input_manager_v3::ZwpTextInputManagerV3;
use smithay::reexports::wayland_protocols::wp::text_input::zv3::server::zwp_text_input_v3;
use smithay::reexports::wayland_protocols::wp::text_input::zv3::server::zwp_text_input_v3::ZwpTextInputV3;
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
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;

use crate::prelude::*;
use crate::serialization::ClientId;
use crate::serialization::Request;
use crate::serialization::SendType;
use crate::serialization::geometry::Rectangle;
use crate::serialization::wayland::ClientSurface;
use crate::serialization::wayland::MAX_TEXT_INPUT_STRING_LEN;
use crate::serialization::wayland::TEXT_INPUT_CONTENT_HINT_V1_MASK;
use crate::serialization::wayland::TextInputChangeCause;
use crate::serialization::wayland::TextInputCommitAction;
use crate::serialization::wayland::TextInputContentPurpose;
use crate::serialization::wayland::TextInputContentType;
use crate::serialization::wayland::TextInputDone;
use crate::serialization::wayland::TextInputEvent;
use crate::serialization::wayland::TextInputId;
use crate::serialization::wayland::TextInputRequest;
use crate::serialization::wayland::TextInputStateUpdate;
use crate::serialization::wayland::TextInputSurroundingText;
use crate::serialization::wayland::WlSurfaceId;
use crate::server::WprsServerState;
use crate::server::proto_conv::ClientIdExt;
use crate::server::proto_conv::FromSmithay;

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
enum PendingActivation {
    Enable,
    Disable,
}

#[derive(Debug, Default, Clone, Eq, PartialEq)]
struct PendingTextInputState {
    activation: Option<PendingActivation>,
    surrounding_text: Option<TextInputSurroundingText>,
    text_change_cause: Option<TextInputChangeCause>,
    content_type: Option<TextInputContentType>,
    cursor_rectangle: Option<Rectangle<i32>>,
}

impl PendingTextInputState {
    fn into_update(self) -> TextInputStateUpdate {
        TextInputStateUpdate {
            surrounding_text: self.surrounding_text,
            text_change_cause: self.text_change_cause,
            content_type: self.content_type,
            cursor_rectangle: self.cursor_rectangle,
        }
    }
}

#[derive(Debug)]
pub(crate) struct TextInputEntry<R> {
    pub(crate) id: TextInputId,
    pub(crate) client: ClientId,
    pub(crate) resource: R,
    pub(crate) commit_serial: u32,
    pub(crate) entered_surface: Option<ClientSurface>,
    pub(crate) enabled: bool,
    committed_cursor_rectangle: Option<Rectangle<i32>>,
    pending: PendingTextInputState,
}

/// Resources leaving an old surface and entering a new surface on a host
/// `zwp_text_input_v3.enter` transition.
#[derive(Debug, Eq, PartialEq)]
pub(crate) struct TextInputEnterTransition<R> {
    pub(crate) leaves: Vec<(R, ClientSurface)>,
    pub(crate) enters: Vec<R>,
}

/// Cleanup actions returned when a focused remote `wl_surface` is destroyed.
#[derive(Debug, Eq, PartialEq)]
pub(crate) struct SurfaceDestroyedTextInput<R> {
    pub(crate) leaves: Vec<R>,
    pub(crate) deactivated_id: Option<TextInputId>,
}

/// Pure-Rust registry enforcing `zwp_text_input_v3` v1 invariants on `wprsd`:
/// per-object `commit` serial counting, double-buffered `enable`/`disable`
/// state reset and incremental updates, single-active-text-input-per-seat
/// enforcement, multi-client/multi-object `enter`/`leave` routing, and
/// immediate teardown deactivation.
#[derive(Debug)]
pub(crate) struct TextInputRegistry<R> {
    next_id: u64,
    focused_surface: Option<ClientSurface>,
    active_text_input: Option<TextInputId>,
    by_id: HashMap<TextInputId, TextInputEntry<R>>,
}

impl<R> TextInputRegistry<R> {
    pub(crate) fn new() -> Self {
        Self {
            next_id: 1,
            focused_surface: None,
            active_text_input: None,
            by_id: HashMap::new(),
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.by_id.len()
    }

    pub(crate) fn focused_surface(&self) -> Option<ClientSurface> {
        self.focused_surface
    }

    pub(crate) fn active_cursor_rectangle_for(
        &self,
        surface_id: WlSurfaceId,
    ) -> Option<Rectangle<i32>> {
        let active_id = self.active_text_input?;
        let entry = self.by_id.get(&active_id)?;
        (entry.enabled
            && entry
                .entered_surface
                .is_some_and(|s| s.surface == surface_id))
        .then_some(entry.committed_cursor_rectangle)
        .flatten()
    }

    #[cfg(test)]
    pub(crate) fn active_text_input(&self) -> Option<TextInputId> {
        self.active_text_input
    }

    #[cfg(test)]
    pub(crate) fn commit_serial(&self, id: TextInputId) -> Option<u32> {
        self.by_id.get(&id).map(|entry| entry.commit_serial)
    }

    fn allocate_id(&mut self) -> TextInputId {
        let id = self.next_id;
        self.next_id = self
            .next_id
            .checked_add(1)
            .expect("TextInputId counter overflowed u64");
        TextInputId(id)
    }

    /// Registers a `zwp_text_input_v3` using a pre-allocated ID, returning
    /// `Some(surface)` if this client already owns the live focused surface
    /// and must receive an immediate `enter(surface)`.
    fn insert_allocated(
        &mut self,
        id: TextInputId,
        client: ClientId,
        resource: R,
        focused_surface_alive: bool,
    ) -> Option<ClientSurface> {
        let entered_surface = self
            .focused_surface
            .filter(|focused| focused_surface_alive && focused.client == client);
        let prev = self.by_id.insert(
            id,
            TextInputEntry {
                id,
                client,
                resource,
                commit_serial: 0,
                entered_surface,
                enabled: false,
                committed_cursor_rectangle: None,
                pending: PendingTextInputState::default(),
            },
        );
        assert!(prev.is_none(), "Duplicate TextInputId {id:?}");
        entered_surface
    }

    #[cfg(test)]
    pub(crate) fn create(
        &mut self,
        client: ClientId,
        resource: R,
        focused_surface_alive: bool,
    ) -> (TextInputId, Option<ClientSurface>) {
        let id = self.allocate_id();
        let entered = self.insert_allocated(id, client, resource, focused_surface_alive);
        (id, entered)
    }

    /// Per spec, `enable` resets all pending fields associated with previous
    /// `enable`, `disable`, `set_surrounding_text`, `set_text_change_cause`,
    /// `set_content_type`, and `set_cursor_rectangle` requests.
    pub(crate) fn enable(&mut self, id: TextInputId) {
        if let Some(entry) = self.by_id.get_mut(&id) {
            entry.pending = PendingTextInputState {
                activation: Some(PendingActivation::Enable),
                ..PendingTextInputState::default()
            };
        }
    }

    /// Stages a double-buffered `disable` request and clears pending state.
    pub(crate) fn disable(&mut self, id: TextInputId) {
        if let Some(entry) = self.by_id.get_mut(&id) {
            entry.pending = PendingTextInputState {
                activation: Some(PendingActivation::Disable),
                ..PendingTextInputState::default()
            };
        }
    }

    pub(crate) fn set_surrounding_text(
        &mut self,
        id: TextInputId,
        text: String,
        cursor: i32,
        anchor: i32,
    ) -> bool {
        let Some(surrounding) = TextInputSurroundingText::sanitize(text, cursor, anchor) else {
            warn!(
                text_input = id.0,
                limit = MAX_TEXT_INPUT_STRING_LEN,
                cursor,
                anchor,
                "Ignoring invalid zwp_text_input_v3.set_surrounding_text.",
            );
            return false;
        };
        let Some(entry) = self.by_id.get_mut(&id) else {
            return false;
        };
        entry.pending.surrounding_text = Some(surrounding);
        true
    }

    pub(crate) fn set_text_change_cause(&mut self, id: TextInputId, cause: TextInputChangeCause) {
        if let Some(entry) = self.by_id.get_mut(&id) {
            entry.pending.text_change_cause = Some(cause);
        }
    }

    pub(crate) fn set_content_type(&mut self, id: TextInputId, content_type: TextInputContentType) {
        if let Some(entry) = self.by_id.get_mut(&id) {
            entry.pending.content_type = Some(content_type.sanitized());
        }
    }

    pub(crate) fn set_cursor_rectangle(&mut self, id: TextInputId, rect: Rectangle<i32>) -> bool {
        if rect.size.w < 0 || rect.size.h < 0 {
            warn!(
                text_input = id.0,
                w = rect.size.w,
                h = rect.size.h,
                "Ignoring zwp_text_input_v3.set_cursor_rectangle with negative dimensions.",
            );
            return false;
        }
        let Some(entry) = self.by_id.get_mut(&id) else {
            return false;
        };
        entry.pending.cursor_rectangle = Some(rect);
        true
    }

    /// Applies pending double-buffered state on `zwp_text_input_v3.commit`,
    /// always incrementing the per-object commit counter and returning the wire
    /// request to forward to `wprsc` when focused and eligible.
    pub(crate) fn commit(
        &mut self,
        id: TextInputId,
        can_forward: bool,
    ) -> Option<TextInputRequest> {
        let entry = self.by_id.get_mut(&id)?;
        // Always increment per-object commit count per spec so subsequent
        // `done(serial)` events match the client's local counter even if this
        // commit arrived while unfocused or suppressed.
        entry.commit_serial = entry.commit_serial.wrapping_add(1);
        let commit_serial = entry.commit_serial;
        let pending = mem::take(&mut entry.pending);

        let Some(focused) = self.focused_surface else {
            entry.enabled = false;
            entry.committed_cursor_rectangle = None;
            return None;
        };
        if entry.entered_surface != Some(focused) || !can_forward {
            entry.enabled = false;
            entry.committed_cursor_rectangle = None;
            return None;
        }

        match pending.activation {
            Some(PendingActivation::Enable) => {
                if self.active_text_input.is_some_and(|active| active != id) {
                    debug!(
                        text_input = id.0,
                        active = self.active_text_input.map(|a| a.0),
                        "Ignoring zwp_text_input_v3.enable while another text input is enabled on seat.",
                    );
                    return None;
                }
                entry.enabled = true;
                entry.committed_cursor_rectangle = pending.cursor_rectangle;
                self.active_text_input = Some(id);
                Some(TextInputRequest::Commit {
                    id,
                    surface: focused,
                    commit_serial,
                    action: TextInputCommitAction::Enable(pending.into_update()),
                })
            },
            Some(PendingActivation::Disable) => {
                let was_active = self.active_text_input == Some(id) || entry.enabled;
                entry.enabled = false;
                entry.committed_cursor_rectangle = None;
                if self.active_text_input == Some(id) {
                    self.active_text_input = None;
                }
                was_active.then_some(TextInputRequest::Commit {
                    id,
                    surface: focused,
                    commit_serial,
                    action: TextInputCommitAction::Disable,
                })
            },
            None => {
                if self.active_text_input == Some(id) && entry.enabled {
                    if let Some(rect) = pending.cursor_rectangle {
                        entry.committed_cursor_rectangle = Some(rect);
                    }
                    Some(TextInputRequest::Commit {
                        id,
                        surface: focused,
                        commit_serial,
                        action: TextInputCommitAction::Update(pending.into_update()),
                    })
                } else {
                    None
                }
            },
        }
    }

    /// Removes `id` (idempotently), returning `true` when it was the active
    /// enabled text input and `wprsc` must disable the host IME.
    pub(crate) fn destroy(&mut self, id: TextInputId) -> bool {
        let removed = self.by_id.remove(&id);
        let was_active = self.active_text_input == Some(id);
        if was_active {
            self.active_text_input = None;
        }
        was_active || removed.is_some_and(|entry| entry.enabled)
    }

    fn clear_entered_entries(
        &mut self,
        only_surface: Option<ClientSurface>,
    ) -> Vec<(R, ClientSurface)>
    where
        R: Clone,
    {
        let mut ids: Vec<TextInputId> = self
            .by_id
            .values()
            .filter_map(|entry| {
                let surface = entry.entered_surface?;
                only_surface
                    .is_none_or(|expected| expected == surface)
                    .then_some(entry.id)
            })
            .collect();
        ids.sort_unstable();

        let mut leaves = Vec::with_capacity(ids.len());
        for id in ids {
            if let Some(entry) = self.by_id.get_mut(&id)
                && let Some(surface) = entry.entered_surface.take()
            {
                entry.enabled = false;
                entry.committed_cursor_rectangle = None;
                entry.pending = PendingTextInputState::default();
                leaves.push((entry.resource.clone(), surface));
            }
        }
        leaves
    }

    /// Moves text-input focus to `surface`, leaving any previously focused
    /// text inputs strictly before entering all text inputs owned by
    /// `surface.client`.
    pub(crate) fn on_host_enter(
        &mut self,
        surface: ClientSurface,
        session_locked: bool,
    ) -> TextInputEnterTransition<R>
    where
        R: Clone,
    {
        if session_locked || self.focused_surface == Some(surface) {
            return TextInputEnterTransition {
                leaves: Vec::new(),
                enters: Vec::new(),
            };
        }
        let leaves = self.clear_entered_entries(None);
        self.active_text_input = None;
        self.focused_surface = Some(surface);

        let mut enter_ids: Vec<TextInputId> = self
            .by_id
            .values()
            .filter_map(|entry| (entry.client == surface.client).then_some(entry.id))
            .collect();
        enter_ids.sort_unstable();

        let mut enters = Vec::with_capacity(enter_ids.len());
        for id in enter_ids {
            if let Some(entry) = self.by_id.get_mut(&id) {
                entry.entered_surface = Some(surface);
                entry.enabled = false;
                entry.committed_cursor_rectangle = None;
                entry.pending = PendingTextInputState::default();
                enters.push(entry.resource.clone());
            }
        }
        TextInputEnterTransition { leaves, enters }
    }

    /// Clears text-input focus if `surface` matches the currently focused
    /// surface, returning all resources that must receive `leave(surface)`.
    pub(crate) fn on_host_leave(&mut self, surface: ClientSurface) -> Vec<(R, ClientSurface)>
    where
        R: Clone,
    {
        if self.focused_surface != Some(surface) {
            return Vec::new();
        }
        self.focused_surface = None;
        self.active_text_input = None;
        self.clear_entered_entries(Some(surface))
    }

    /// Clears all text-input focus (called on `wprsc` disconnect and
    /// `SessionLocked(true)`).
    pub(crate) fn clear_focus(&mut self) -> Vec<(R, ClientSurface)>
    where
        R: Clone,
    {
        self.focused_surface = None;
        self.active_text_input = None;
        self.clear_entered_entries(None)
    }

    /// Clears focus and returns any affected resources and active text-input ID
    /// when a focused `wl_surface` is destroyed.
    pub(crate) fn on_surface_destroyed(
        &mut self,
        surface_id: WlSurfaceId,
    ) -> SurfaceDestroyedTextInput<R>
    where
        R: Clone,
    {
        let Some(focused) = self.focused_surface else {
            return SurfaceDestroyedTextInput {
                leaves: Vec::new(),
                deactivated_id: None,
            };
        };
        if focused.surface != surface_id {
            return SurfaceDestroyedTextInput {
                leaves: Vec::new(),
                deactivated_id: None,
            };
        }
        self.focused_surface = None;
        let deactivated_id = self.active_text_input.take();
        let leaves = self
            .clear_entered_entries(Some(focused))
            .into_iter()
            .map(|(res, _)| res)
            .collect();
        SurfaceDestroyedTextInput {
            leaves,
            deactivated_id,
        }
    }

    /// Resolves the live, focused, enabled resource for an incoming host
    /// `TextInputEvent::Done`, rejecting locked, stale, disabled, or invalid
    /// events.
    pub(crate) fn on_host_done(&self, done: &TextInputDone, session_locked: bool) -> Option<R>
    where
        R: Clone,
    {
        if session_locked || !done.is_valid() {
            return None;
        }
        let focused = self.focused_surface?;
        if self.active_text_input != Some(done.target_id) {
            return None;
        }
        let entry = self.by_id.get(&done.target_id)?;
        if !entry.enabled || entry.entered_surface != Some(focused) {
            return None;
        }
        Some(entry.resource.clone())
    }
}

impl<R> Default for TextInputRegistry<R> {
    fn default() -> Self {
        Self::new()
    }
}

/// Per-resource user data for `zwp_text_input_v3`.
///
/// Rejected (invalid-seat) resources store `None` so their requests and
/// destruction never disturb valid text inputs.
pub struct TextInputResourceData {
    id: Option<TextInputId>,
}

impl TextInputResourceData {
    const fn live(id: TextInputId) -> Self {
        Self { id: Some(id) }
    }

    const fn inert() -> Self {
        Self { id: None }
    }
}

/// Server-side `zwp_text_input_manager_v3` (v1) global and text-input registry.
pub struct TextInputManagerState {
    global: Option<GlobalId>,
    registry: TextInputRegistry<ZwpTextInputV3>,
}

impl TextInputManagerState {
    pub fn new(dh: &DisplayHandle) -> Self {
        let global = dh.create_global::<WprsServerState, ZwpTextInputManagerV3, _>(1, ());
        Self {
            global: Some(global),
            registry: TextInputRegistry::new(),
        }
    }

    pub(crate) fn ensure_global(&mut self, dh: &DisplayHandle) -> bool {
        if self.global.is_some() {
            return false;
        }
        self.global = Some(dh.create_global::<WprsServerState, ZwpTextInputManagerV3, _>(1, ()));
        true
    }

    pub(crate) fn take_global(&mut self) -> Option<GlobalId> {
        self.global.take()
    }

    pub fn live_count(&self) -> usize {
        self.registry.len()
    }

    pub(crate) fn active_cursor_rectangle_for(
        &self,
        surface_id: WlSurfaceId,
    ) -> Option<Rectangle<i32>> {
        self.registry.active_cursor_rectangle_for(surface_id)
    }
}

impl WprsServerState {
    fn resolve_live_client_surface(&self, target: ClientSurface) -> Option<WlSurface> {
        let object_id = self.object_map.get(&target.surface)?;
        let client = self.dh.get_client(object_id.clone()).ok()?;
        if ClientId::from_client(&client) != target.client {
            return None;
        }
        let surface: WlSurface = client
            .object_from_protocol_id(&self.dh, object_id.protocol_id())
            .ok()?;
        surface.is_alive().then_some(surface)
    }

    fn send_text_input_leaves(&self, leaves: Vec<(ZwpTextInputV3, ClientSurface)>) {
        for (resource, surface) in leaves {
            if !resource.is_alive() {
                continue;
            }
            if let Some(wl_surface) = self.resolve_live_client_surface(surface) {
                resource.leave(&wl_surface);
            }
        }
    }

    fn remove_text_input_and_notify(&mut self, id: TextInputId) {
        if self.text_input_manager_state.registry.destroy(id) {
            self.serializer
                .writer()
                .send(SendType::Object(Request::TextInput(
                    TextInputRequest::Deactivate { id },
                )));
        }
    }

    pub(crate) fn clear_text_input_focus(&mut self) {
        let leaves = self.text_input_manager_state.registry.clear_focus();
        self.send_text_input_leaves(leaves);
    }

    pub(crate) fn on_text_input_surface_destroyed(
        &mut self,
        surface: &WlSurface,
        surface_id: WlSurfaceId,
    ) {
        let outcome = self
            .text_input_manager_state
            .registry
            .on_surface_destroyed(surface_id);
        for resource in outcome.leaves {
            if resource.is_alive() {
                resource.leave(surface);
            }
        }
        if let Some(id) = outcome.deactivated_id {
            self.serializer
                .writer()
                .send(SendType::Object(Request::TextInput(
                    TextInputRequest::Deactivate { id },
                )));
        }
    }

    #[instrument(skip_all, level = "debug")]
    pub(crate) fn handle_text_input_event(&mut self, event: TextInputEvent) {
        let session_locked = self.session_ref().session_locked;
        match event {
            TextInputEvent::Enter { surface } => {
                if session_locked {
                    return;
                }
                let Some(wl_surface) = self.resolve_live_client_surface(surface) else {
                    warn!(
                        client = surface.client.0,
                        surface = surface.surface.0,
                        "Ignoring zwp_text_input_v3 Enter for unknown or dead surface.",
                    );
                    self.clear_text_input_focus();
                    return;
                };
                let transition = self
                    .text_input_manager_state
                    .registry
                    .on_host_enter(surface, false);
                self.send_text_input_leaves(transition.leaves);
                for resource in transition.enters {
                    if resource.is_alive() && wl_surface.is_alive() {
                        resource.enter(&wl_surface);
                    }
                }
            },
            TextInputEvent::Leave { surface } => {
                let leaves = self
                    .text_input_manager_state
                    .registry
                    .on_host_leave(surface);
                self.send_text_input_leaves(leaves);
            },
            TextInputEvent::Done(done) => {
                if !done.is_valid() {
                    warn!(
                        target_id = done.target_id.0,
                        serial = done.serial,
                        "Ignoring invalid zwp_text_input_v3 Done event from host.",
                    );
                    return;
                }
                let Some(resource) = self
                    .text_input_manager_state
                    .registry
                    .on_host_done(&done, session_locked)
                else {
                    return;
                };
                if !resource.is_alive() {
                    return;
                }
                if let Some(preedit) = done.preedit {
                    resource.preedit_string(preedit.text, preedit.cursor_begin, preedit.cursor_end);
                }
                if let Some(commit) = done.commit_string {
                    resource.commit_string(commit.0);
                }
                if let Some(delete) = done.delete_surrounding {
                    resource.delete_surrounding_text(delete.before_length, delete.after_length);
                }
                resource.done(done.serial);
            },
        }
    }
}

impl GlobalDispatch<ZwpTextInputManagerV3, ()> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &Client,
        resource: New<ZwpTextInputManagerV3>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl Dispatch<ZwpTextInputManagerV3, ()> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn request(
        state: &mut Self,
        client: &Client,
        _resource: &ZwpTextInputManagerV3,
        request: zwp_text_input_manager_v3::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            zwp_text_input_manager_v3::Request::GetTextInput { id, seat } => {
                if !seat.is_alive()
                    || Seat::<Self>::from_resource(&seat).is_none_or(|s| s != state.seat)
                {
                    warn!("Ignoring zwp_text_input_manager_v3.get_text_input for unknown wl_seat.");
                    data_init.init(id, TextInputResourceData::inert());
                    return;
                }
                let client_id = ClientId::from_client(client);
                let focused_wl_surface = state
                    .text_input_manager_state
                    .registry
                    .focused_surface()
                    .filter(|focused| focused.client == client_id)
                    .and_then(|focused| state.resolve_live_client_surface(focused));
                let ti_id = state.text_input_manager_state.registry.allocate_id();
                let resource = data_init.init(id, TextInputResourceData::live(ti_id));
                let entered = state.text_input_manager_state.registry.insert_allocated(
                    ti_id,
                    client_id,
                    resource.clone(),
                    focused_wl_surface.is_some(),
                );
                if entered.is_some()
                    && let Some(wl_surface) = focused_wl_surface
                    && resource.is_alive()
                {
                    resource.enter(&wl_surface);
                }
            },
            zwp_text_input_manager_v3::Request::Destroy => {},
            _ => {},
        }
    }
}

impl Dispatch<ZwpTextInputV3, TextInputResourceData> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &ZwpTextInputV3,
        request: zwp_text_input_v3::Request,
        data: &TextInputResourceData,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        let Some(id) = data.id else {
            return;
        };
        match request {
            zwp_text_input_v3::Request::Destroy => {
                state.remove_text_input_and_notify(id);
            },
            zwp_text_input_v3::Request::Enable => {
                state.text_input_manager_state.registry.enable(id);
            },
            zwp_text_input_v3::Request::Disable => {
                state.text_input_manager_state.registry.disable(id);
            },
            zwp_text_input_v3::Request::SetSurroundingText {
                text,
                cursor,
                anchor,
            } => {
                state
                    .text_input_manager_state
                    .registry
                    .set_surrounding_text(id, text, cursor, anchor);
            },
            zwp_text_input_v3::Request::SetTextChangeCause { cause } => {
                let cause = match cause {
                    WEnum::Value(value) => TextInputChangeCause::from_smithay(value),
                    WEnum::Unknown(raw) => {
                        warn!(
                            text_input = id.0,
                            raw,
                            "Unknown zwp_text_input_v3.set_text_change_cause; mapping to Other.",
                        );
                        TextInputChangeCause::Other
                    },
                };
                state
                    .text_input_manager_state
                    .registry
                    .set_text_change_cause(id, cause);
            },
            zwp_text_input_v3::Request::SetContentType { hint, purpose } => {
                let hint_bits = u32::from(hint) & TEXT_INPUT_CONTENT_HINT_V1_MASK;
                let purpose = match purpose {
                    WEnum::Value(value) => TextInputContentPurpose::from_smithay(value),
                    WEnum::Unknown(raw) => {
                        warn!(
                            text_input = id.0,
                            raw,
                            "Unknown zwp_text_input_v3.set_content_type purpose; mapping to Normal.",
                        );
                        TextInputContentPurpose::Normal
                    },
                };
                state.text_input_manager_state.registry.set_content_type(
                    id,
                    TextInputContentType {
                        hint: hint_bits,
                        purpose,
                    },
                );
            },
            zwp_text_input_v3::Request::SetCursorRectangle {
                x,
                y,
                width,
                height,
            } => {
                state
                    .text_input_manager_state
                    .registry
                    .set_cursor_rectangle(id, Rectangle::new(x, y, width, height));
            },
            zwp_text_input_v3::Request::Commit => {
                let can_forward = state
                    .active_session()
                    .is_some_and(|session| !session.session_locked);
                if let Some(req) = state
                    .text_input_manager_state
                    .registry
                    .commit(id, can_forward)
                {
                    state
                        .serializer
                        .writer()
                        .send(SendType::Object(Request::TextInput(req)));
                }
            },
            _ => {},
        }
    }

    #[instrument(skip_all, level = "debug")]
    fn destroyed(
        state: &mut Self,
        _client: BackendClientId,
        _resource: &ZwpTextInputV3,
        data: &TextInputResourceData,
    ) {
        if let Some(id) = data.id {
            state.remove_text_input_and_notify(id);
        }
    }
}

#[cfg(test)]
#[path = "text_input_tests.rs"]
mod tests;

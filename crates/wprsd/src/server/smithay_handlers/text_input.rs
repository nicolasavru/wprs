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

//! `zwp_text_input_v3` and `zwp_text_input_v1` globals, double-buffered client
//! state, and focus/event forwarding handlers for `wprsd`.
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
use smithay::reexports::wayland_protocols::wp::text_input::zv1::server::zwp_text_input_manager_v1;
use smithay::reexports::wayland_protocols::wp::text_input::zv1::server::zwp_text_input_manager_v1::ZwpTextInputManagerV1;
use smithay::reexports::wayland_protocols::wp::text_input::zv1::server::zwp_text_input_v1;
use smithay::reexports::wayland_protocols::wp::text_input::zv1::server::zwp_text_input_v1::ZwpTextInputV1;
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
use wprs_protocol::prelude::*;
use wprs_protocol::serialization::ClientId;
use wprs_protocol::serialization::Request;
use wprs_protocol::serialization::SendType;
use wprs_protocol::serialization::geometry::Rectangle;
use wprs_protocol::serialization::wayland::ClientSurface;
use wprs_protocol::serialization::wayland::MAX_TEXT_INPUT_STRING_LEN;
use wprs_protocol::serialization::wayland::TEXT_INPUT_CONTENT_HINT_V1_MASK;
use wprs_protocol::serialization::wayland::TextInputChangeCause;
use wprs_protocol::serialization::wayland::TextInputCommitAction;
use wprs_protocol::serialization::wayland::TextInputContentPurpose;
use wprs_protocol::serialization::wayland::TextInputContentType;
use wprs_protocol::serialization::wayland::TextInputDone;
use wprs_protocol::serialization::wayland::TextInputEvent;
use wprs_protocol::serialization::wayland::TextInputId;
use wprs_protocol::serialization::wayland::TextInputRequest;
use wprs_protocol::serialization::wayland::TextInputStateUpdate;
use wprs_protocol::serialization::wayland::TextInputSurroundingText;
use wprs_protocol::serialization::wayland::WlSurfaceId;

use crate::proto_conv::ClientIdExt;
use crate::proto_conv::FromSmithay;
use crate::proto_conv::WlSurfaceIdExt;
use crate::server::WprsServerState;

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
enum TextInputProtocolVersion {
    V3,
    V1,
}

#[derive(Debug, Clone)]
pub(crate) enum TextInputResource {
    V3(ZwpTextInputV3),
    V1(ZwpTextInputV1),
}

impl TextInputResource {
    fn is_alive(&self) -> bool {
        match self {
            Self::V3(res) => res.is_alive(),
            Self::V1(res) => res.is_alive(),
        }
    }

    fn enter(&self, surface: &WlSurface) {
        match self {
            Self::V3(res) => res.enter(surface),
            Self::V1(res) => res.enter(surface),
        }
    }

    fn leave(&self, surface: &WlSurface) {
        match self {
            Self::V3(res) => res.leave(surface),
            Self::V1(res) => res.leave(),
        }
    }
}

fn merge_state_update(dst: &mut TextInputStateUpdate, src: TextInputStateUpdate) {
    if let Some(st) = src.surrounding_text {
        dst.surrounding_text = Some(st);
    }
    if let Some(cause) = src.text_change_cause {
        dst.text_change_cause = Some(cause);
    }
    if let Some(ct) = src.content_type {
        dst.content_type = Some(ct);
    }
    if let Some(rect) = src.cursor_rectangle {
        dst.cursor_rectangle = Some(rect);
    }
}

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

#[derive(Debug, Clone, Eq, PartialEq)]
pub struct TextInputEntry<R> {
    pub id: TextInputId,
    pub client: ClientId,
    pub resource: R,
    protocol: TextInputProtocolVersion,
    pub commit_serial: u32,
    pub entered_surface: Option<ClientSurface>,
    pub enabled: bool,
    committed_cursor_rectangle: Option<Rectangle<i32>>,
    pending: PendingTextInputState,
    /// Stashed `Enable` commit (or v1 `activate`) that arrived while
    /// `wl_keyboard` already focused `surface` before `TextInputEvent::Enter`
    /// caught up from `wprsc`. Replayed once `on_host_enter(surface)` arrives.
    deferred_pre_enter_enable: Option<(ClientSurface, u32, TextInputStateUpdate)>,
    /// For `zwp_text_input_v1`: surface requested via `activate(seat, surface)`.
    v1_requested_surface: Option<ClientSurface>,
    /// For `zwp_text_input_v1`: whether the client currently holds a non-empty
    /// preedit string that must be explicitly cleared on a preedit-less `Done`.
    v1_had_preedit: bool,
}

/// Resources leaving an old surface and entering a new surface on a host
/// `zwp_text_input_v3.enter` transition, plus any pre-enter `Enable` commit
/// stashed after `wl_keyboard.enter` that is now eligible to forward.
#[derive(Debug, Eq, PartialEq)]
pub struct TextInputEnterTransition<R> {
    pub leaves: Vec<(R, ClientSurface)>,
    pub enters: Vec<R>,
    pub deferred_enable: Option<TextInputRequest>,
}

/// Outcome of a `zwp_text_input_v1.activate(seat, surface)` request.
#[derive(Debug, Eq, PartialEq)]
pub struct V1ActivateOutcome {
    pub send_enter: bool,
    pub request: Option<TextInputRequest>,
}

/// Outcome of a `zwp_text_input_v1.deactivate(seat)` request.
#[derive(Debug, Eq, PartialEq)]
pub struct V1DeactivateOutcome {
    pub send_leave: bool,
    pub request: Option<TextInputRequest>,
}

/// Cleanup actions returned when a focused remote `wl_surface` is destroyed.
#[derive(Debug, Eq, PartialEq)]
pub struct SurfaceDestroyedTextInput<R> {
    pub leaves: Vec<R>,
    pub deactivated_id: Option<TextInputId>,
}

/// Pure-Rust registry enforcing `zwp_text_input_v3` v1 invariants on `wprsd`:
/// per-object `commit` serial counting, double-buffered `enable`/`disable`
/// state reset and incremental updates, single-active-text-input-per-seat
/// enforcement, multi-client/multi-object `enter`/`leave` routing, and
/// immediate teardown deactivation.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct TextInputRegistry<R> {
    next_id: u64,
    focused_surface: Option<ClientSurface>,
    active_text_input: Option<TextInputId>,
    by_id: HashMap<TextInputId, TextInputEntry<R>>,
}

impl<R> TextInputRegistry<R> {
    pub fn new() -> Self {
        Self {
            next_id: 1,
            focused_surface: None,
            active_text_input: None,
            by_id: HashMap::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.by_id.len()
    }

    pub fn is_empty(&self) -> bool {
        self.by_id.is_empty()
    }

    pub fn focused_surface(&self) -> Option<ClientSurface> {
        self.focused_surface
    }

    pub fn active_cursor_rectangle_for(&self, surface_id: WlSurfaceId) -> Option<Rectangle<i32>> {
        let active_id = self.active_text_input?;
        let entry = self.by_id.get(&active_id)?;
        (entry.enabled
            && entry
                .entered_surface
                .is_some_and(|s| s.surface == surface_id))
        .then_some(entry.committed_cursor_rectangle)
        .flatten()
    }

    pub fn active_text_input(&self) -> Option<TextInputId> {
        self.active_text_input
    }

    pub fn commit_serial(&self, id: TextInputId) -> Option<u32> {
        self.by_id.get(&id).map(|entry| entry.commit_serial)
    }

    pub fn entry_states_sorted(&self) -> Vec<(TextInputId, Option<ClientSurface>, bool)> {
        let mut out: Vec<_> = self
            .by_id
            .values()
            .map(|e| (e.id, e.entered_surface, e.enabled))
            .collect();
        out.sort_unstable_by_key(|(id, _, _)| *id);
        out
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
                protocol: TextInputProtocolVersion::V3,
                commit_serial: 0,
                entered_surface,
                enabled: false,
                committed_cursor_rectangle: None,
                pending: PendingTextInputState::default(),
                deferred_pre_enter_enable: None,
                v1_requested_surface: None,
                v1_had_preedit: false,
            },
        );
        assert!(prev.is_none(), "Duplicate TextInputId {id:?}");
        entered_surface
    }

    /// Registers a `zwp_text_input_v1` using a pre-allocated ID. Unlike v3, v1
    /// objects stay unentered until the client explicitly calls `activate`.
    fn insert_allocated_v1(&mut self, id: TextInputId, client: ClientId, resource: R) {
        let prev = self.by_id.insert(
            id,
            TextInputEntry {
                id,
                client,
                resource,
                protocol: TextInputProtocolVersion::V1,
                commit_serial: 0,
                entered_surface: None,
                enabled: false,
                committed_cursor_rectangle: None,
                pending: PendingTextInputState::default(),
                deferred_pre_enter_enable: None,
                v1_requested_surface: None,
                v1_had_preedit: false,
            },
        );
        assert!(prev.is_none(), "Duplicate TextInputId {id:?}");
    }

    pub fn create(
        &mut self,
        client: ClientId,
        resource: R,
        focused_surface_alive: bool,
    ) -> (TextInputId, Option<ClientSurface>) {
        let id = self.allocate_id();
        let entered = self.insert_allocated(id, client, resource, focused_surface_alive);
        (id, entered)
    }

    pub fn create_v1(&mut self, client: ClientId, resource: R) -> TextInputId {
        let id = self.allocate_id();
        self.insert_allocated_v1(id, client, resource);
        id
    }

    /// Per spec, `enable` resets all pending fields associated with previous
    /// `enable`, `disable`, `set_surrounding_text`, `set_text_change_cause`,
    /// `set_content_type`, and `set_cursor_rectangle` requests.
    pub fn enable(&mut self, id: TextInputId) {
        if let Some(entry) = self.by_id.get_mut(&id) {
            entry.pending = PendingTextInputState {
                activation: Some(PendingActivation::Enable),
                ..PendingTextInputState::default()
            };
        }
    }

    /// Stages a double-buffered `disable` request and clears pending state.
    pub fn disable(&mut self, id: TextInputId) {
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
    ///
    /// When `TextInputEvent::Enter` has not yet caught up with
    /// `wl_keyboard.enter` on `kbd_focused_surface` (same client), stashes an
    /// `Enable` commit (and any subsequent pre-enter `Update` fields) so
    /// [`Self::on_host_enter`] replays it immediately without dropping IME
    /// activation for GTK4/Qt6 clients.
    pub fn commit_with_kbd_focus(
        &mut self,
        id: TextInputId,
        can_forward: bool,
        kbd_focused_surface: Option<ClientSurface>,
    ) -> Option<TextInputRequest> {
        let entry = self.by_id.get_mut(&id)?;
        // Always increment per-object commit count per spec so subsequent
        // `done(serial)` events match the client's local counter even if this
        // commit arrived while unfocused or suppressed.
        entry.commit_serial = entry.commit_serial.wrapping_add(1);
        let commit_serial = entry.commit_serial;
        let pending = mem::take(&mut entry.pending);

        let focused = self.focused_surface;
        let is_entered_and_ready =
            focused.is_some() && entry.entered_surface == focused && can_forward;
        if !is_entered_and_ready {
            entry.enabled = false;
            entry.committed_cursor_rectangle = None;
            if can_forward
                && let Some(kbd_surf) = kbd_focused_surface
                && kbd_surf.client == entry.client
                && focused != Some(kbd_surf)
            {
                match pending.activation {
                    Some(PendingActivation::Enable) => {
                        entry.deferred_pre_enter_enable =
                            Some((kbd_surf, commit_serial, pending.into_update()));
                    },
                    Some(PendingActivation::Disable) => {
                        entry.deferred_pre_enter_enable = None;
                    },
                    None => {
                        if let Some((stashed_surf, stashed_serial, stashed_update)) =
                            entry.deferred_pre_enter_enable.as_mut()
                            && *stashed_surf == kbd_surf
                        {
                            *stashed_serial = commit_serial;
                            merge_state_update(stashed_update, pending.into_update());
                        }
                    },
                }
            } else {
                entry.deferred_pre_enter_enable = None;
            }
            return None;
        }
        let focused = focused.expect("checked focused.is_some() above");
        entry.deferred_pre_enter_enable = None;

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

    pub fn commit(&mut self, id: TextInputId, can_forward: bool) -> Option<TextInputRequest> {
        self.commit_with_kbd_focus(id, can_forward, None)
    }

    /// Handles `zwp_text_input_v1.activate(seat, surface)`.
    pub(crate) fn v1_activate(
        &mut self,
        id: TextInputId,
        surface: ClientSurface,
        can_forward: bool,
    ) -> V1ActivateOutcome {
        let Some(entry) = self.by_id.get_mut(&id) else {
            return V1ActivateOutcome {
                send_enter: false,
                request: None,
            };
        };
        if entry.protocol != TextInputProtocolVersion::V1 || entry.client != surface.client {
            return V1ActivateOutcome {
                send_enter: false,
                request: None,
            };
        }
        entry.v1_requested_surface = Some(surface);
        let update = mem::take(&mut entry.pending).into_update();
        if can_forward && self.focused_surface == Some(surface) {
            if self.active_text_input.is_some_and(|active| active != id) {
                debug!(
                    text_input = id.0,
                    active = self.active_text_input.map(|a| a.0),
                    "Ignoring zwp_text_input_v1.activate while another text input is enabled on seat.",
                );
                return V1ActivateOutcome {
                    send_enter: false,
                    request: None,
                };
            }
            let send_enter = entry.entered_surface != Some(surface);
            entry.entered_surface = Some(surface);
            entry.enabled = true;
            entry.v1_had_preedit = false;
            entry.deferred_pre_enter_enable = None;
            entry.committed_cursor_rectangle = update.cursor_rectangle;
            let commit_serial = entry.commit_serial;
            self.active_text_input = Some(id);
            V1ActivateOutcome {
                send_enter,
                request: Some(TextInputRequest::Commit {
                    id,
                    surface,
                    commit_serial,
                    action: TextInputCommitAction::Enable(update),
                }),
            }
        } else {
            // Host `TextInputEvent::Enter` has not arrived for `surface` yet
            // (or session is locked): stash until `on_host_enter(surface)`.
            entry.deferred_pre_enter_enable = Some((surface, entry.commit_serial, update));
            V1ActivateOutcome {
                send_enter: false,
                request: None,
            }
        }
    }

    /// Handles `zwp_text_input_v1.deactivate(seat)`.
    pub(crate) fn v1_deactivate(&mut self, id: TextInputId) -> V1DeactivateOutcome {
        let Some(entry) = self.by_id.get_mut(&id) else {
            return V1DeactivateOutcome {
                send_leave: false,
                request: None,
            };
        };
        if entry.protocol != TextInputProtocolVersion::V1 {
            return V1DeactivateOutcome {
                send_leave: false,
                request: None,
            };
        }
        entry.v1_requested_surface = None;
        entry.deferred_pre_enter_enable = None;
        entry.v1_had_preedit = false;
        entry.pending = PendingTextInputState::default();
        entry.committed_cursor_rectangle = None;
        let left_surface = entry.entered_surface.take();
        let was_active = self.active_text_input == Some(id) || entry.enabled;
        entry.enabled = false;
        let commit_serial = entry.commit_serial;
        if self.active_text_input == Some(id) {
            self.active_text_input = None;
        }
        let request = if was_active {
            if let Some(surface) = left_surface
                && self.focused_surface == Some(surface)
            {
                Some(TextInputRequest::Commit {
                    id,
                    surface,
                    commit_serial,
                    action: TextInputCommitAction::Disable,
                })
            } else {
                Some(TextInputRequest::Deactivate { id })
            }
        } else {
            None
        };
        V1DeactivateOutcome {
            send_leave: left_surface.is_some(),
            request,
        }
    }

    /// Handles `zwp_text_input_v1.commit_state(serial)`.
    pub(crate) fn v1_commit_state(
        &mut self,
        id: TextInputId,
        serial: u32,
        can_forward: bool,
    ) -> Option<TextInputRequest> {
        let entry = self.by_id.get_mut(&id)?;
        if entry.protocol != TextInputProtocolVersion::V1 {
            return None;
        }
        entry.commit_serial = serial;
        let pending = mem::take(&mut entry.pending);
        let update = pending.into_update();
        if let Some(focused) = self.focused_surface
            && can_forward
            && self.active_text_input == Some(id)
            && entry.enabled
            && entry.entered_surface == Some(focused)
        {
            if let Some(rect) = update.cursor_rectangle {
                entry.committed_cursor_rectangle = Some(rect);
            }
            return Some(TextInputRequest::Commit {
                id,
                surface: focused,
                commit_serial: serial,
                action: TextInputCommitAction::Update(update),
            });
        }
        if let Some((_, stashed_serial, stashed_update)) = entry.deferred_pre_enter_enable.as_mut()
        {
            *stashed_serial = serial;
            merge_state_update(stashed_update, update);
        }
        None
    }

    /// Handles `zwp_text_input_v1.reset()`.
    pub(crate) fn v1_reset(
        &mut self,
        id: TextInputId,
        can_forward: bool,
    ) -> Option<TextInputRequest> {
        let entry = self.by_id.get_mut(&id)?;
        if entry.protocol != TextInputProtocolVersion::V1 {
            return None;
        }
        entry.v1_had_preedit = false;
        let update = mem::take(&mut entry.pending).into_update();
        if let Some(focused) = self.focused_surface
            && can_forward
            && self.active_text_input == Some(id)
            && entry.enabled
            && entry.entered_surface == Some(focused)
        {
            if let Some(rect) = update.cursor_rectangle {
                entry.committed_cursor_rectangle = Some(rect);
            }
            return Some(TextInputRequest::Commit {
                id,
                surface: focused,
                commit_serial: entry.commit_serial,
                action: TextInputCommitAction::Enable(update),
            });
        }
        None
    }

    /// Removes `id` (idempotently), returning `true` when it was the active
    /// enabled text input and `wprsc` must disable the host IME.
    pub fn destroy(&mut self, id: TextInputId) -> bool {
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
                entry.v1_had_preedit = false;
                entry.v1_requested_surface = None;
                entry.pending = PendingTextInputState::default();
                leaves.push((entry.resource.clone(), surface));
            }
        }
        leaves
    }

    /// Moves text-input focus to `surface`, leaving any previously focused
    /// text inputs strictly before entering eligible text inputs owned by
    /// `surface.client` (all v3 objects, plus any v1 object whose client
    /// previously requested `activate` on `surface`).
    pub fn on_host_enter(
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
                deferred_enable: None,
            };
        }
        let leaves = self.clear_entered_entries(None);
        self.active_text_input = None;
        self.focused_surface = Some(surface);

        let mut enter_ids: Vec<TextInputId> = self
            .by_id
            .values()
            .filter_map(|entry| {
                let eligible = match entry.protocol {
                    TextInputProtocolVersion::V3 => entry.client == surface.client,
                    TextInputProtocolVersion::V1 => {
                        entry.client == surface.client
                            && entry.v1_requested_surface == Some(surface)
                    },
                };
                eligible.then_some(entry.id)
            })
            .collect();
        enter_ids.sort_unstable();

        // Clear any stale pre-enter stashes targeting other surfaces.
        for entry in self.by_id.values_mut() {
            if entry
                .deferred_pre_enter_enable
                .as_ref()
                .is_some_and(|(stashed_surf, _, _)| *stashed_surf != surface)
            {
                entry.deferred_pre_enter_enable = None;
            }
        }

        let mut enters = Vec::with_capacity(enter_ids.len());
        let mut deferred_enable: Option<TextInputRequest> = None;
        for id in enter_ids {
            if let Some(entry) = self.by_id.get_mut(&id) {
                entry.entered_surface = Some(surface);
                entry.enabled = false;
                entry.v1_had_preedit = false;
                entry.committed_cursor_rectangle = None;
                entry.pending = PendingTextInputState::default();
                enters.push(entry.resource.clone());
                if deferred_enable.is_none()
                    && let Some((stashed_surf, commit_serial, update)) =
                        entry.deferred_pre_enter_enable.take()
                    && stashed_surf == surface
                {
                    entry.enabled = true;
                    entry.committed_cursor_rectangle = update.cursor_rectangle;
                    self.active_text_input = Some(id);
                    deferred_enable = Some(TextInputRequest::Commit {
                        id,
                        surface,
                        commit_serial,
                        action: TextInputCommitAction::Enable(update),
                    });
                } else {
                    entry.deferred_pre_enter_enable = None;
                }
            }
        }
        TextInputEnterTransition {
            leaves,
            enters,
            deferred_enable,
        }
    }

    /// Clears text-input focus if `surface` matches the currently focused
    /// surface, returning all resources that must receive `leave(surface)`.
    pub fn on_host_leave(&mut self, surface: ClientSurface) -> Vec<(R, ClientSurface)>
    where
        R: Clone,
    {
        for entry in self.by_id.values_mut() {
            if entry
                .deferred_pre_enter_enable
                .as_ref()
                .is_some_and(|(s, _, _)| *s == surface)
            {
                entry.deferred_pre_enter_enable = None;
            }
        }
        if self.focused_surface != Some(surface) {
            return Vec::new();
        }
        self.focused_surface = None;
        self.active_text_input = None;
        self.clear_entered_entries(Some(surface))
    }

    /// Clears all text-input focus (called on `wprsc` disconnect and
    /// `SessionLocked(true)`).
    pub fn clear_focus(&mut self) -> Vec<(R, ClientSurface)>
    where
        R: Clone,
    {
        self.focused_surface = None;
        self.active_text_input = None;
        for entry in self.by_id.values_mut() {
            entry.deferred_pre_enter_enable = None;
        }
        self.clear_entered_entries(None)
    }

    /// Clears focus and returns any affected resources and active text-input ID
    /// when a focused `wl_surface` is destroyed.
    pub fn on_surface_destroyed(&mut self, surface_id: WlSurfaceId) -> SurfaceDestroyedTextInput<R>
    where
        R: Clone,
    {
        for entry in self.by_id.values_mut() {
            if entry
                .v1_requested_surface
                .is_some_and(|s| s.surface == surface_id)
            {
                entry.v1_requested_surface = None;
            }
            if entry
                .deferred_pre_enter_enable
                .as_ref()
                .is_some_and(|(s, _, _)| s.surface == surface_id)
            {
                entry.deferred_pre_enter_enable = None;
            }
        }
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
    /// `TextInputEvent::Done`, updating v1 preedit tracking and returning
    /// `(resource, prev_v1_had_preedit)`.
    pub fn on_host_done_with_v1_state(
        &mut self,
        done: &TextInputDone,
        session_locked: bool,
    ) -> Option<(R, bool)>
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
        let entry = self.by_id.get_mut(&done.target_id)?;
        if !entry.enabled || entry.entered_surface != Some(focused) {
            return None;
        }
        let prev_v1_had_preedit = entry.v1_had_preedit;
        if entry.protocol == TextInputProtocolVersion::V1 {
            if let Some(preedit) = &done.preedit {
                entry.v1_had_preedit = preedit.text.as_deref().is_some_and(|t| !t.is_empty());
            } else {
                entry.v1_had_preedit = false;
            }
        }
        Some((entry.resource.clone(), prev_v1_had_preedit))
    }

    #[cfg(test)]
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

/// Server-side `zwp_text_input_manager_v3` (v1) and `zwp_text_input_manager_v1`
/// (v1) globals and unified text-input registry.
pub struct TextInputManagerState {
    global_v3: Option<GlobalId>,
    global_v1: Option<GlobalId>,
    registry: TextInputRegistry<TextInputResource>,
}

impl TextInputManagerState {
    pub fn new(dh: &DisplayHandle) -> Self {
        let global_v3 = dh.create_global::<WprsServerState, ZwpTextInputManagerV3, _>(1, ());
        let global_v1 = dh.create_global::<WprsServerState, ZwpTextInputManagerV1, _>(1, ());
        Self {
            global_v3: Some(global_v3),
            global_v1: Some(global_v1),
            registry: TextInputRegistry::new(),
        }
    }

    pub(crate) fn ensure_globals(&mut self, dh: &DisplayHandle) -> bool {
        let mut changed = false;
        if self.global_v3.is_none() {
            self.global_v3 =
                Some(dh.create_global::<WprsServerState, ZwpTextInputManagerV3, _>(1, ()));
            changed = true;
        }
        if self.global_v1.is_none() {
            self.global_v1 =
                Some(dh.create_global::<WprsServerState, ZwpTextInputManagerV1, _>(1, ()));
            changed = true;
        }
        changed
    }

    pub(crate) fn take_globals(&mut self) -> Vec<GlobalId> {
        let mut removed = Vec::with_capacity(2);
        if let Some(id) = self.global_v3.take() {
            removed.push(id);
        }
        if let Some(id) = self.global_v1.take() {
            removed.push(id);
        }
        removed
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

    fn current_keyboard_focused_client_surface(&self) -> Option<ClientSurface> {
        let surface = self.seat.get_keyboard()?.current_focus()?;
        if !surface.is_alive() {
            return None;
        }
        let client = surface.client()?;
        Some(ClientSurface {
            client: ClientId::from_client(&client),
            surface: WlSurfaceId::from_surface(&surface),
        })
    }

    fn send_text_input_leaves(&self, leaves: Vec<(TextInputResource, ClientSurface)>) {
        for (resource, surface) in leaves {
            if !resource.is_alive() {
                continue;
            }
            match resource {
                TextInputResource::V3(res) => {
                    if let Some(wl_surface) = self.resolve_live_client_surface(surface) {
                        res.leave(&wl_surface);
                    }
                },
                TextInputResource::V1(res) => {
                    res.leave();
                },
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
                if let Some(req) = transition.deferred_enable {
                    self.serializer
                        .writer()
                        .send(SendType::Object(Request::TextInput(req)));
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
                let Some((resource, prev_v1_had_preedit)) = self
                    .text_input_manager_state
                    .registry
                    .on_host_done_with_v1_state(&done, session_locked)
                else {
                    return;
                };
                if !resource.is_alive() {
                    return;
                }
                match resource {
                    TextInputResource::V3(res) => {
                        if let Some(preedit) = done.preedit {
                            res.preedit_string(
                                preedit.text,
                                preedit.cursor_begin,
                                preedit.cursor_end,
                            );
                        }
                        if let Some(commit) = done.commit_string {
                            res.commit_string(commit.0);
                        }
                        if let Some(delete) = done.delete_surrounding {
                            res.delete_surrounding_text(delete.before_length, delete.after_length);
                        }
                        res.done(done.serial);
                    },
                    TextInputResource::V1(res) => {
                        // In `zwp_text_input_v1`, `delete_surrounding_text` applies
                        // as part of the immediately following `commit_string`, and
                        // `preedit_cursor` applies to the following `preedit_string`.
                        let mut did_delete = false;
                        if let Some(delete) = done.delete_surrounding
                            && (delete.before_length > 0 || delete.after_length > 0)
                            && let Ok(before_i32) = i32::try_from(delete.before_length)
                        {
                            let index = before_i32.wrapping_neg();
                            let length = delete.before_length.saturating_add(delete.after_length);
                            res.delete_surrounding_text(index, length);
                            did_delete = true;
                        }
                        let did_commit = if let Some(commit) = done.commit_string {
                            res.commit_string(done.serial, commit.0.unwrap_or_default());
                            true
                        } else if did_delete {
                            res.commit_string(done.serial, String::new());
                            true
                        } else {
                            false
                        };
                        if let Some(preedit) = done.preedit {
                            let text = preedit.text.unwrap_or_default();
                            res.preedit_cursor(preedit.cursor_begin);
                            res.preedit_string(done.serial, text, String::new());
                        } else if !did_commit && prev_v1_had_preedit {
                            res.preedit_cursor(-1);
                            res.preedit_string(done.serial, String::new(), String::new());
                        }
                    },
                }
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
                    TextInputResource::V3(resource.clone()),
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
                let kbd_focused = state.current_keyboard_focused_client_surface();
                if let Some(req) = state
                    .text_input_manager_state
                    .registry
                    .commit_with_kbd_focus(id, can_forward, kbd_focused)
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

impl GlobalDispatch<ZwpTextInputManagerV1, ()> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &Client,
        resource: New<ZwpTextInputManagerV1>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl Dispatch<ZwpTextInputManagerV1, ()> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn request(
        state: &mut Self,
        client: &Client,
        _resource: &ZwpTextInputManagerV1,
        request: zwp_text_input_manager_v1::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        if let zwp_text_input_manager_v1::Request::CreateTextInput { id } = request {
            let client_id = ClientId::from_client(client);
            let ti_id = state.text_input_manager_state.registry.allocate_id();
            let resource = data_init.init(id, TextInputResourceData::live(ti_id));
            state.text_input_manager_state.registry.insert_allocated_v1(
                ti_id,
                client_id,
                TextInputResource::V1(resource),
            );
        }
    }
}

impl Dispatch<ZwpTextInputV1, TextInputResourceData> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn request(
        state: &mut Self,
        client: &Client,
        resource: &ZwpTextInputV1,
        request: zwp_text_input_v1::Request,
        data: &TextInputResourceData,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        let Some(id) = data.id else {
            return;
        };
        let can_forward = state
            .active_session()
            .is_some_and(|session| !session.session_locked);
        match request {
            zwp_text_input_v1::Request::Activate { seat, surface } => {
                if !seat.is_alive()
                    || Seat::<Self>::from_resource(&seat).is_none_or(|s| s != state.seat)
                {
                    warn!("Ignoring zwp_text_input_v1.activate for unknown wl_seat.");
                    return;
                }
                if !surface.is_alive() {
                    return;
                }
                let client_id = ClientId::from_client(client);
                if surface
                    .client()
                    .is_none_or(|surf_client| ClientId::from_client(&surf_client) != client_id)
                {
                    return;
                }
                let target = ClientSurface {
                    client: client_id,
                    surface: WlSurfaceId::from_surface(&surface),
                };
                let outcome =
                    state
                        .text_input_manager_state
                        .registry
                        .v1_activate(id, target, can_forward);
                if outcome.send_enter && resource.is_alive() && surface.is_alive() {
                    resource.enter(&surface);
                }
                if let Some(req) = outcome.request {
                    state
                        .serializer
                        .writer()
                        .send(SendType::Object(Request::TextInput(req)));
                }
            },
            zwp_text_input_v1::Request::Deactivate { seat } => {
                if !seat.is_alive()
                    || Seat::<Self>::from_resource(&seat).is_none_or(|s| s != state.seat)
                {
                    return;
                }
                let outcome = state.text_input_manager_state.registry.v1_deactivate(id);
                if outcome.send_leave && resource.is_alive() {
                    resource.leave();
                }
                if let Some(req) = outcome.request {
                    state
                        .serializer
                        .writer()
                        .send(SendType::Object(Request::TextInput(req)));
                }
            },
            zwp_text_input_v1::Request::Reset => {
                if let Some(req) = state
                    .text_input_manager_state
                    .registry
                    .v1_reset(id, can_forward)
                {
                    state
                        .serializer
                        .writer()
                        .send(SendType::Object(Request::TextInput(req)));
                }
            },
            zwp_text_input_v1::Request::SetSurroundingText {
                text,
                cursor,
                anchor,
            } => {
                let (Ok(cursor_i32), Ok(anchor_i32)) =
                    (i32::try_from(cursor), i32::try_from(anchor))
                else {
                    warn!(
                        text_input = id.0,
                        cursor,
                        anchor,
                        "Ignoring zwp_text_input_v1.set_surrounding_text with out-of-range offsets.",
                    );
                    return;
                };
                state
                    .text_input_manager_state
                    .registry
                    .set_surrounding_text(id, text, cursor_i32, anchor_i32);
            },
            zwp_text_input_v1::Request::SetContentType { hint, purpose } => {
                let hint_bits = u32::from(hint) & TEXT_INPUT_CONTENT_HINT_V1_MASK;
                let purpose = match purpose {
                    WEnum::Value(value) => TextInputContentPurpose::from_smithay(value),
                    WEnum::Unknown(raw) => {
                        warn!(
                            text_input = id.0,
                            raw,
                            "Unknown zwp_text_input_v1.set_content_type purpose; mapping to Normal.",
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
            zwp_text_input_v1::Request::SetCursorRectangle {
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
            zwp_text_input_v1::Request::CommitState { serial } => {
                if let Some(req) =
                    state
                        .text_input_manager_state
                        .registry
                        .v1_commit_state(id, serial, can_forward)
                {
                    state
                        .serializer
                        .writer()
                        .send(SendType::Object(Request::TextInput(req)));
                }
            },
            zwp_text_input_v1::Request::ShowInputPanel
            | zwp_text_input_v1::Request::HideInputPanel
            | zwp_text_input_v1::Request::SetPreferredLanguage { .. }
            | zwp_text_input_v1::Request::InvokeAction { .. } => {},
            _ => {},
        }
    }

    #[instrument(skip_all, level = "debug")]
    fn destroyed(
        state: &mut Self,
        _client: BackendClientId,
        _resource: &ZwpTextInputV1,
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

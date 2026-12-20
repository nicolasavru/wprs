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

//! Pure-Rust seat focus and pressed-input state machine for `wprsd`.
//!
//! Tracks keyboard focus, pointer focus, pressed keycodes, and pressed pointer
//! buttons for one active `wprsc` session so every `enter`/`leave`, key/button
//! transition, surface destruction, popup focus transfer, DnD grab teardown,
//! session lock, and client disconnect emits strictly balanced Wayland seat
//! events with zero stuck keys or buttons.

#[cfg(not(kani))]
use std::collections::BTreeSet;
use std::fmt;
use std::mem;

use wprs_protocol::serialization::wayland::KeyState;
use wprs_protocol::serialization::wayland::WlSurfaceId;

#[cfg(kani)]
use crate::kani_collections::KaniBTreeSet as BTreeSet;

#[cfg(kani)]
#[path = "seat_focus_kani.rs"]
mod kani_proofs;

#[cfg(test)]
#[path = "seat_focus_tests.rs"]
mod tests;

/// Returned when an evdev keycode overflows when offset by `+8` into the X11
/// keycode domain.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub struct KeycodeOverflowError(pub u32);

impl fmt::Display for KeycodeOverflowError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "keycode {} overflowed X11 keycode offset", self.0)
    }
}

impl std::error::Error for KeycodeOverflowError {}

/// Single-key state transition emitted by [`SeatFocusState::on_key`].
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub enum KeyTransition {
    Noop,
    Press,
    Release,
    /// Repeated key that is already tracked as depressed (caller emits native
    /// `wl_keyboard` v10 repeat when enabled or synthesizes `Released` +
    /// `Pressed`).
    SynthesizeRepeatReleaseThenPress,
}

/// Ordered actions required to enter a keyboard focus target.
#[derive(Debug, Default, Clone, Eq, PartialEq, Hash)]
pub struct KeyboardEnterPlan {
    /// Previously focused surface that must receive `leave` before releasing
    /// stale keys and entering the new target.
    pub leave_previous: Option<WlSurfaceId>,
    /// Previously depressed keycodes to release while unfocused.
    pub release_keys: Vec<u32>,
    /// Deduplicated newly held keycodes (modifiers first) to press while
    /// unfocused before setting focus on the target surface.
    pub press_keys: Vec<u32>,
}

/// Ordered actions required to clear keyboard focus.
#[derive(Debug, Default, Clone, Eq, PartialEq, Hash)]
pub struct KeyboardLeavePlan {
    pub left_surface: Option<WlSurfaceId>,
    pub release_keys: Vec<u32>,
}

/// Ordered actions required when pointer enters a target surface.
#[derive(Debug, Default, Copy, Clone, Eq, PartialEq, Hash)]
pub struct PointerEnterPlan {
    /// Previously focused surface (distinct from the new target) that
    /// transitions out of pointer focus.
    pub left_previous: Option<WlSurfaceId>,
}

/// Ordered actions required when pointer leaves a surface.
#[derive(Debug, Default, Clone, Eq, PartialEq, Hash)]
pub struct PointerLeavePlan {
    /// Surface that actually transitioned from focused to unfocused.
    pub left_surface: Option<WlSurfaceId>,
    /// Pressed buttons to release (empty while `ProxyDndGrab` or a same-frame
    /// `Leave`+`Enter` transition owns the buttons, or when a stale leave
    /// targeted an already-superseded surface).
    pub release_buttons: Vec<u32>,
}

/// Ordered actions required when a remote `wl_surface` is destroyed.
#[derive(Debug, Default, Clone, Eq, PartialEq, Hash)]
pub struct SurfaceDestroyedFocusPlan {
    pub left_pointer: bool,
    pub release_buttons: Vec<u32>,
    pub left_keyboard: bool,
    pub release_keys: Vec<u32>,
}

/// Ordered actions required to reset all seat focus and pressed inputs on
/// `wprsc` disconnect or session lock.
#[derive(Debug, Default, Clone, Eq, PartialEq, Hash)]
pub struct SeatDisconnectPlan {
    pub left_keyboard: Option<WlSurfaceId>,
    pub left_pointer: Option<WlSurfaceId>,
    pub release_keys: Vec<u32>,
    pub release_buttons: Vec<u32>,
}

/// Pure-Rust per-session seat focus and pressed-input tracker.
#[derive(Debug, Default, Clone, Eq, PartialEq, Hash)]
pub struct SeatFocusState {
    keyboard_focus: Option<WlSurfaceId>,
    pointer_focus: Option<WlSurfaceId>,
    pressed_keys: BTreeSet<u32>,
    pressed_buttons: BTreeSet<u32>,
}

impl SeatFocusState {
    pub const fn new() -> Self {
        Self {
            keyboard_focus: None,
            pointer_focus: None,
            pressed_keys: BTreeSet::new(),
            pressed_buttons: BTreeSet::new(),
        }
    }

    #[inline]
    pub fn keyboard_focus(&self) -> Option<WlSurfaceId> {
        self.keyboard_focus
    }

    #[inline]
    pub fn pointer_focus(&self) -> Option<WlSurfaceId> {
        self.pointer_focus
    }

    #[inline]
    pub fn pressed_keys(&self) -> &BTreeSet<u32> {
        &self.pressed_keys
    }

    #[inline]
    pub fn pressed_buttons(&self) -> &BTreeSet<u32> {
        &self.pressed_buttons
    }

    #[inline]
    pub fn is_clean(&self) -> bool {
        self.keyboard_focus.is_none()
            && self.pointer_focus.is_none()
            && self.pressed_keys.is_empty()
            && self.pressed_buttons.is_empty()
    }

    /// Transfers keyboard focus in place to a live same-client ancestor (e.g.,
    /// when destroying a focused popup or detaching a focused subsurface)
    /// without altering `pressed_keys`.
    #[inline]
    pub fn transfer_keyboard_focus(&mut self, to_surface: WlSurfaceId) {
        self.keyboard_focus = Some(to_surface);
    }

    /// Transitions keyboard focus to `surface_id` with `held_keycodes`,
    /// validating all keycodes before mutating state so malformed input never
    /// leaves half-applied focus or stuck keys.
    pub fn on_keyboard_enter(
        &mut self,
        surface_id: WlSurfaceId,
        held_keycodes: &[u32],
        is_modifier: impl Fn(u32) -> bool,
    ) -> Result<KeyboardEnterPlan, KeycodeOverflowError> {
        for &keycode in held_keycodes {
            keycode
                .checked_add(8)
                .ok_or(KeycodeOverflowError(keycode))?;
        }
        let leave_previous = self.keyboard_focus.take();
        let release_keys: Vec<u32> = mem::take(&mut self.pressed_keys).into_iter().collect();

        let mut press_keys = Vec::with_capacity(held_keycodes.len());
        let mut non_modifiers = Vec::new();
        for &keycode in held_keycodes {
            if is_modifier(keycode) {
                if self.pressed_keys.insert(keycode) {
                    press_keys.push(keycode);
                }
            } else {
                non_modifiers.push(keycode);
            }
        }
        for keycode in non_modifiers {
            if self.pressed_keys.insert(keycode) {
                press_keys.push(keycode);
            }
        }

        self.keyboard_focus = Some(surface_id);
        Ok(KeyboardEnterPlan {
            leave_previous,
            release_keys,
            press_keys,
        })
    }

    /// Clears keyboard focus and drains all depressed keys.
    pub fn on_keyboard_leave(&mut self) -> KeyboardLeavePlan {
        let left_surface = self.keyboard_focus.take();
        let release_keys = mem::take(&mut self.pressed_keys).into_iter().collect();
        KeyboardLeavePlan {
            left_surface,
            release_keys,
        }
    }

    /// Records a single key transition, validating the X11 `+8` offset before
    /// mutating `pressed_keys`.
    pub fn on_key(
        &mut self,
        keycode: u32,
        state: KeyState,
    ) -> Result<KeyTransition, KeycodeOverflowError> {
        keycode
            .checked_add(8)
            .ok_or(KeycodeOverflowError(keycode))?;
        let transition = match state {
            KeyState::Pressed => {
                if self.pressed_keys.insert(keycode) {
                    KeyTransition::Press
                } else {
                    KeyTransition::Noop
                }
            },
            KeyState::Released => {
                if self.pressed_keys.remove(&keycode) {
                    KeyTransition::Release
                } else {
                    KeyTransition::Noop
                }
            },
            KeyState::Repeated => {
                if self.pressed_keys.insert(keycode) {
                    KeyTransition::Press
                } else {
                    KeyTransition::SynthesizeRepeatReleaseThenPress
                }
            },
        };
        Ok(transition)
    }

    /// Transitions pointer focus to `surface_id`.
    pub fn on_pointer_enter(&mut self, surface_id: WlSurfaceId) -> PointerEnterPlan {
        let left_previous = self
            .pointer_focus
            .replace(surface_id)
            .filter(|&prev| prev != surface_id);
        PointerEnterPlan { left_previous }
    }

    /// Processes a pointer leave for `surface_id`.
    ///
    /// Ignores stale leaves targeting a surface that no longer holds pointer
    /// focus. Preserves `pressed_buttons` while `preserve_buttons` is `true`
    /// (for example, while `ProxyDndGrab` owns button release or during a
    /// same-frame `Leave`+`Enter` surface transition).
    pub fn on_pointer_leave(
        &mut self,
        surface_id: WlSurfaceId,
        preserve_buttons: bool,
    ) -> PointerLeavePlan {
        if let Some(focused) = self.pointer_focus
            && focused != surface_id
        {
            return PointerLeavePlan::default();
        }
        let left_surface = self.pointer_focus.take();
        let release_buttons = if preserve_buttons {
            Vec::new()
        } else {
            mem::take(&mut self.pressed_buttons).into_iter().collect()
        };
        PointerLeavePlan {
            left_surface,
            release_buttons,
        }
    }

    /// Records a pointer button press or release.
    pub fn on_pointer_button(&mut self, button: u32, pressed: bool) -> bool {
        if pressed {
            self.pressed_buttons.insert(button)
        } else {
            self.pressed_buttons.remove(&button)
        }
    }

    /// Drains all currently pressed pointer buttons (for example, when
    /// releasing `ProxyDndGrab`).
    pub fn take_pressed_buttons(&mut self) -> Vec<u32> {
        mem::take(&mut self.pressed_buttons).into_iter().collect()
    }

    /// Cleans up keyboard and pointer focus plus associated pressed inputs
    /// when `surface_id` is destroyed.
    pub fn on_surface_destroyed(
        &mut self,
        surface_id: WlSurfaceId,
        proxy_dnd_active: bool,
    ) -> SurfaceDestroyedFocusPlan {
        let mut plan = SurfaceDestroyedFocusPlan::default();
        if self.pointer_focus == Some(surface_id) {
            self.pointer_focus = None;
            plan.left_pointer = true;
            if !proxy_dnd_active {
                plan.release_buttons = mem::take(&mut self.pressed_buttons).into_iter().collect();
            }
        }
        if self.keyboard_focus == Some(surface_id) {
            self.keyboard_focus = None;
            plan.left_keyboard = true;
            plan.release_keys = mem::take(&mut self.pressed_keys).into_iter().collect();
        }
        plan
    }

    /// Resets all keyboard/pointer focus and pressed keys/buttons on session
    /// lock (`SessionLocked(true)`).
    pub fn on_session_locked(&mut self) -> SeatDisconnectPlan {
        self.on_disconnect()
    }

    /// Resets all keyboard/pointer focus and pressed keys/buttons on session
    /// disconnect.
    pub fn on_disconnect(&mut self) -> SeatDisconnectPlan {
        SeatDisconnectPlan {
            left_keyboard: self.keyboard_focus.take(),
            left_pointer: self.pointer_focus.take(),
            release_keys: mem::take(&mut self.pressed_keys).into_iter().collect(),
            release_buttons: mem::take(&mut self.pressed_buttons).into_iter().collect(),
        }
    }
}

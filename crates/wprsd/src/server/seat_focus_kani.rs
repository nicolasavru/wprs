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

//! Kani bounded model-checking proofs for `SeatFocusState` keycode `+8`
//! overflow protection, modifier ordering, `enter`/`leave` balance, DnD grab
//! button preservation, and clean disconnect teardown across full `u32`/`u64`
//! domains.

use wprs_protocol::serialization::wayland::KeyState;
use wprs_protocol::serialization::wayland::WlSurfaceId;

use super::KeyTransition;
use super::KeycodeOverflowError;
use super::SeatFocusState;

fn is_test_modifier(keycode: u32) -> bool {
    keycode == 29 || keycode == 42
}

fn any_key_state() -> KeyState {
    match kani::any::<u8>() % 3 {
        0 => KeyState::Pressed,
        1 => KeyState::Released,
        _ => KeyState::Repeated,
    }
}

#[kani::proof]
#[kani::unwind(4)]
fn verify_seat_focus_on_key_overflow_guard_and_transitions() {
    let mut state = SeatFocusState::new();
    let s1 = WlSurfaceId(kani::any());
    let initial_key: u32 = kani::any();
    kani::assume(initial_key <= u32::MAX - 8);
    assert!(
        state
            .on_keyboard_enter(s1, &[initial_key], is_test_modifier)
            .is_ok()
    );

    // Full `u32` domain check on `on_key`: any keycode > u32::MAX - 8 fails
    // without mutating `state`.
    let keycode: u32 = kani::any();
    let key_state = any_key_state();
    let prev_focus = state.keyboard_focus();
    let prev_len = state.pressed_keys().len();
    let had_key = state.pressed_keys().contains(&keycode);
    match state.on_key(keycode, key_state) {
        Err(KeycodeOverflowError(bad)) => {
            assert_eq!(bad, keycode);
            assert!(keycode > u32::MAX - 8);
            assert_eq!(state.keyboard_focus(), prev_focus);
            assert_eq!(state.pressed_keys().len(), prev_len);
            assert!(state.pressed_keys().contains(&initial_key));
        },
        Ok(transition) => {
            assert!(keycode <= u32::MAX - 8);
            match key_state {
                KeyState::Pressed => {
                    assert_eq!(
                        transition,
                        if had_key {
                            KeyTransition::Noop
                        } else {
                            KeyTransition::Press
                        }
                    );
                    assert!(state.pressed_keys().contains(&keycode));
                },
                KeyState::Released => {
                    assert_eq!(
                        transition,
                        if had_key {
                            KeyTransition::Release
                        } else {
                            KeyTransition::Noop
                        }
                    );
                    assert!(!state.pressed_keys().contains(&keycode));
                },
                KeyState::Repeated => {
                    assert_eq!(
                        transition,
                        if had_key {
                            KeyTransition::SynthesizeRepeatReleaseThenPress
                        } else {
                            KeyTransition::Press
                        }
                    );
                    assert!(state.pressed_keys().contains(&keycode));
                },
            }
        },
    }
}

#[kani::proof]
#[kani::unwind(4)]
fn verify_seat_focus_keycode_overflow_guard_and_enter_ordering() {
    let mut state = SeatFocusState::new();
    let s1 = WlSurfaceId(kani::any());
    let s2 = WlSurfaceId(kani::any());
    let initial_key: u32 = kani::any();
    kani::assume(initial_key <= u32::MAX - 8);
    assert!(
        state
            .on_keyboard_enter(s1, &[initial_key], is_test_modifier)
            .is_ok()
    );

    // Full `u32` domain atomicity check on `on_keyboard_enter` with 2 keys:
    // any overflow rejects the entire transition atomically; valid keys are
    // deduplicated with modifiers ordered before non-modifiers.
    let k0: u32 = kani::any();
    let k1: u32 = kani::any();
    let any_overflow = k0 > u32::MAX - 8 || k1 > u32::MAX - 8;
    match state.on_keyboard_enter(s2, &[k0, k1], is_test_modifier) {
        Err(KeycodeOverflowError(bad)) => {
            assert!(any_overflow);
            assert!(bad > u32::MAX - 8);
            assert_eq!(state.keyboard_focus(), Some(s1));
            assert_eq!(state.pressed_keys().len(), 1);
            assert!(state.pressed_keys().contains(&initial_key));
        },
        Ok(plan) => {
            assert!(!any_overflow);
            assert_eq!(plan.leave_previous, Some(s1));
            assert_eq!(plan.release_keys.len(), 1);
            assert_eq!(plan.release_keys[0], initial_key);
            assert_eq!(state.keyboard_focus(), Some(s2));
            assert!(state.pressed_keys().contains(&k0));
            assert!(state.pressed_keys().contains(&k1));
            assert_eq!(plan.press_keys.len(), if k0 == k1 { 1 } else { 2 });
            if plan.press_keys.len() == 2 && is_test_modifier(plan.press_keys[1]) {
                assert!(is_test_modifier(plan.press_keys[0]));
            }
        },
    }
}

#[kani::proof]
#[kani::unwind(6)]
fn verify_seat_focus_enter_leave_dnd_and_disconnect_balance() {
    let mut state = SeatFocusState::new();
    let s1 = WlSurfaceId(kani::any());
    let s2 = WlSurfaceId(kani::any());
    let key: u32 = kani::any();
    kani::assume(key <= u32::MAX - 8);
    let btn: u32 = kani::any();

    _ = state.on_keyboard_enter(s1, &[key], is_test_modifier);
    let pe1 = state.on_pointer_enter(s1);
    assert_eq!(pe1.left_previous, None);
    assert!(state.on_pointer_button(btn, true));
    assert!(!state.on_pointer_button(btn, true));

    // Stale pointer leave for a non-focused surface must be a complete no-op.
    let proxy_dnd: bool = kani::any();
    if s2 != s1 {
        let stale = state.on_pointer_leave(s2, proxy_dnd);
        assert_eq!(stale.left_surface, None);
        assert!(stale.release_buttons.is_empty());
        assert_eq!(state.pointer_focus(), Some(s1));
        assert!(state.pressed_buttons().contains(&btn));
    }

    // Active pointer leave clears focus and preserves buttons iff `proxy_dnd`.
    let leave = state.on_pointer_leave(s1, proxy_dnd);
    assert_eq!(leave.left_surface, Some(s1));
    assert_eq!(state.pointer_focus(), None);
    if proxy_dnd {
        assert!(leave.release_buttons.is_empty());
        assert!(state.pressed_buttons().contains(&btn));
    } else {
        assert_eq!(leave.release_buttons.len(), 1);
        assert_eq!(leave.release_buttons[0], btn);
        assert!(state.pressed_buttons().is_empty());
    }

    // Re-enter pointer and exercise surface destruction vs disconnect teardown.
    _ = state.on_pointer_enter(s2);
    _ = state.on_pointer_button(btn, true);
    if kani::any() {
        let destroy = state.on_surface_destroyed(s2, proxy_dnd);
        assert!(destroy.left_pointer);
        assert_eq!(state.pointer_focus(), None);
        if s2 == s1 {
            assert!(destroy.left_keyboard);
            assert_eq!(state.keyboard_focus(), None);
            assert!(state.pressed_keys().is_empty());
        }
        if !proxy_dnd {
            assert!(state.pressed_buttons().is_empty());
        }
    }

    let disc = state.on_disconnect();
    assert!(state.is_clean());
    assert!(disc.release_keys.len() <= 1);
    assert!(disc.release_buttons.len() <= 1);
    std::mem::forget(state);
}

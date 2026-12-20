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

use wprs_protocol::serialization::wayland::KeyState;
use wprs_protocol::serialization::wayland::WlSurfaceId;

use super::KeyTransition;
use super::KeycodeOverflowError;
use super::SeatFocusState;

fn sid(id: u64) -> WlSurfaceId {
    WlSurfaceId(id)
}

#[test]
fn test_keyboard_enter_leave_key_and_overflow_atomicity() {
    let mut seat = SeatFocusState::new();
    assert!(seat.is_clean());

    // Overflowing keycode leaves state untouched.
    assert_eq!(
        seat.on_keyboard_enter(sid(1), &[30, u32::MAX], |k| k == 29),
        Err(KeycodeOverflowError(u32::MAX)),
    );
    assert!(seat.is_clean());
    assert_eq!(
        seat.on_key(u32::MAX, KeyState::Pressed),
        Err(KeycodeOverflowError(u32::MAX)),
    );
    assert!(seat.is_clean());

    // Modifiers are ordered before non-modifiers and duplicates are collapsed.
    let enter1 = seat
        .on_keyboard_enter(sid(1), &[30, 29, 30, 42], |k| k == 29 || k == 42)
        .unwrap();
    assert_eq!(enter1.leave_previous, None);
    assert!(enter1.release_keys.is_empty());
    assert_eq!(enter1.press_keys, vec![29, 42, 30]);
    assert_eq!(seat.keyboard_focus(), Some(sid(1)));

    // Duplicate press is Noop; repeated on held key synthesizes release+press.
    assert_eq!(seat.on_key(30, KeyState::Pressed), Ok(KeyTransition::Noop));
    assert_eq!(
        seat.on_key(30, KeyState::Repeated),
        Ok(KeyTransition::SynthesizeRepeatReleaseThenPress),
    );
    assert_eq!(
        seat.on_key(31, KeyState::Repeated),
        Ok(KeyTransition::Press),
    );
    assert_eq!(seat.on_key(99, KeyState::Released), Ok(KeyTransition::Noop));

    // Entering surface 2 without an intervening Leave leaves surface 1 and releases prior keys.
    let enter2 = seat.on_keyboard_enter(sid(2), &[14], |_| false).unwrap();
    assert_eq!(enter2.leave_previous, Some(sid(1)));
    assert_eq!(enter2.release_keys, vec![29, 30, 31, 42]);
    assert_eq!(enter2.press_keys, vec![14]);
    assert_eq!(seat.keyboard_focus(), Some(sid(2)));

    let leave = seat.on_keyboard_leave();
    assert_eq!(leave.left_surface, Some(sid(2)));
    assert_eq!(leave.release_keys, vec![14]);
    assert!(seat.is_clean());
}

#[test]
fn test_pointer_focus_dnd_button_retention_surface_destroy_and_disconnect() {
    let mut seat = SeatFocusState::new();

    assert_eq!(seat.on_pointer_enter(sid(1)).left_previous, None);
    assert!(seat.on_pointer_button(0x110, true));

    // Entering surface 2 directly reports leaving surface 1.
    assert_eq!(seat.on_pointer_enter(sid(2)).left_previous, Some(sid(1)));

    // Stale leave for surface 1 must NOT clear surface 2 or drop its pressed buttons.
    let stale = seat.on_pointer_leave(sid(1), false);
    assert_eq!(stale.left_surface, None);
    assert!(stale.release_buttons.is_empty());
    assert_eq!(seat.pointer_focus(), Some(sid(2)));
    assert!(seat.pressed_buttons().contains(&0x110));

    // Leave while ProxyDndGrab is active retains pressed buttons for grab release.
    let dnd_leave = seat.on_pointer_leave(sid(2), true);
    assert_eq!(dnd_leave.left_surface, Some(sid(2)));
    assert!(dnd_leave.release_buttons.is_empty());
    assert_eq!(seat.take_pressed_buttons(), vec![0x110]);
    assert!(seat.is_clean());

    // Surface destruction clears both pointer and keyboard focus and releases stuck inputs.
    seat.on_pointer_enter(sid(3));
    seat.on_pointer_button(0x111, true);
    seat.on_keyboard_enter(sid(3), &[15], |_| false).unwrap();
    let destroyed = seat.on_surface_destroyed(sid(3), false);
    assert!(destroyed.left_pointer);
    assert_eq!(destroyed.release_buttons, vec![0x111]);
    assert!(destroyed.left_keyboard);
    assert_eq!(destroyed.release_keys, vec![15]);
    assert!(seat.is_clean());

    // Transferring popup focus to parent before destroying the popup preserves pressed_keys.
    seat.on_keyboard_enter(sid(6), &[29], |k| k == 29).unwrap();
    seat.transfer_keyboard_focus(sid(1));
    let popup_destroyed = seat.on_surface_destroyed(sid(6), false);
    assert!(!popup_destroyed.left_keyboard);
    assert!(popup_destroyed.release_keys.is_empty());
    assert_eq!(seat.keyboard_focus(), Some(sid(1)));
    assert!(seat.pressed_keys().contains(&29));

    // Session lock drains all focus and pressed inputs atomically.
    seat.on_pointer_enter(sid(4));
    seat.on_pointer_button(0x110, true);
    let locked = seat.on_session_locked();
    assert_eq!(locked.left_keyboard, Some(sid(1)));
    assert_eq!(locked.left_pointer, Some(sid(4)));
    assert_eq!(locked.release_keys, vec![29]);
    assert_eq!(locked.release_buttons, vec![0x110]);
    assert!(seat.is_clean());

    // Disconnect drains everything atomically.
    seat.on_pointer_enter(sid(4));
    seat.on_pointer_button(0x110, true);
    seat.on_keyboard_enter(sid(5), &[16], |_| false).unwrap();
    let disc = seat.on_disconnect();
    assert_eq!(disc.left_keyboard, Some(sid(5)));
    assert_eq!(disc.left_pointer, Some(sid(4)));
    assert_eq!(disc.release_keys, vec![16]);
    assert_eq!(disc.release_buttons, vec![0x110]);
    assert!(seat.is_clean());
}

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

use std::str::FromStr;

use smithay_client_toolkit::seat::keyboard::Keysym;
use smithay_client_toolkit::seat::keyboard::Modifiers;
use wprs_protocol::args::DoubleTapKey;
use wprs_protocol::args::UngrabChord;
use wprs_protocol::serialization::ClientId;
use wprs_protocol::serialization::wayland::ClientSurface;
use wprs_protocol::serialization::wayland::WlSurfaceId;

use super::DOUBLE_TAP_WINDOW_NS;
use super::KeyPressOutcome;
use super::LocalGrabOverride;
use super::LocalGrabOverrideTracker;
use super::UngrabChordDetector;

fn cs(client: u64, surface: u64) -> ClientSurface {
    ClientSurface {
        client: ClientId(client),
        surface: WlSurfaceId(surface),
    }
}

fn mods(ctrl: bool, alt: bool, shift: bool, logo: bool) -> Modifiers {
    Modifiers {
        ctrl,
        alt,
        shift,
        caps_lock: false,
        logo,
        num_lock: false,
    }
}

#[test]
fn test_combo_detector_exact_modifiers_locks_and_swallow_lifecycle() {
    let mut det = UngrabChordDetector::new(UngrabChord::DEFAULT);
    assert_eq!(det.chord(), UngrabChord::DEFAULT);

    // Partial modifiers do not match.
    assert_eq!(
        det.on_key_press(100, mods(true, true, false, false), Keysym::g, 34),
        KeyPressOutcome::Forward
    );
    // Extra non-requested Super modifier does NOT match Ctrl+Alt+Shift+G.
    assert_eq!(
        det.on_key_press(200, mods(true, true, true, true), Keysym::G, 34),
        KeyPressOutcome::Forward
    );
    // Wrong key does not match.
    assert_eq!(
        det.on_key_press(300, mods(true, true, true, false), Keysym::H, 35),
        KeyPressOutcome::Forward
    );

    // Exact match with CapsLock + NumLock enabled triggers and swallows press,
    // repeats, and matching release by raw_code (even if modifiers release first).
    let mut locked_mods = mods(true, true, true, false);
    locked_mods.caps_lock = true;
    locked_mods.num_lock = true;
    assert_eq!(
        det.on_key_press(400, locked_mods, Keysym::G, 34),
        KeyPressOutcome::SwallowAndToggle
    );
    assert!(det.on_key_repeat(34));
    assert!(!det.on_key_repeat(35));
    // Releasing an unrelated key is forwarded.
    assert!(!det.on_key_release(450, 29));
    // Matching release is swallowed once and clears tracking.
    assert!(det.on_key_release(500, 34));
    assert!(!det.on_key_repeat(34));
    assert!(!det.on_key_release(600, 34));

    // `reset()` clears swallowed state on focus leave / lock.
    assert_eq!(
        det.on_key_press(700, mods(true, true, true, false), Keysym::g, 34),
        KeyPressOutcome::SwallowAndToggle
    );
    det.reset();
    assert!(!det.on_key_repeat(34));
    assert!(!det.on_key_release(750, 34));
}

#[test]
fn test_disabled_chord_never_triggers_or_swallows() {
    let mut det = UngrabChordDetector::new(UngrabChord::None);
    assert_eq!(
        det.on_key_press(100, mods(true, true, true, false), Keysym::G, 34),
        KeyPressOutcome::Forward
    );
    assert!(!det.on_key_repeat(34));
    assert!(!det.on_key_release(200, 34));
}

#[test]
fn test_double_tap_timing_intervening_keys_and_reset() {
    let mut det = UngrabChordDetector::new(UngrabChord::DoubleTap(DoubleTapKey::RightCtrl));
    let rctrl_code = 97;

    // Clean double-tap within 400 ms triggers and swallows second tap only.
    assert_eq!(
        det.on_key_press(
            1_000_000_000,
            mods(false, false, false, false),
            Keysym::Control_R,
            rctrl_code
        ),
        KeyPressOutcome::Forward
    );
    assert!(!det.on_key_release(1_100_000_000, rctrl_code));
    assert_eq!(
        det.on_key_press(
            1_300_000_000,
            mods(false, false, false, false),
            Keysym::Control_R,
            rctrl_code
        ),
        KeyPressOutcome::SwallowAndToggle
    );
    assert!(det.on_key_repeat(rctrl_code));
    assert!(det.on_key_release(1_350_000_000, rctrl_code));
    assert!(!det.on_key_repeat(rctrl_code));

    // A third immediate tap after triggering must start a fresh tap-1 (no double trigger).
    assert_eq!(
        det.on_key_press(
            1_400_000_000,
            mods(false, false, false, false),
            Keysym::Control_R,
            rctrl_code
        ),
        KeyPressOutcome::Forward
    );
    assert!(!det.on_key_release(1_450_000_000, rctrl_code));

    // Intervening non-target key press cancels pending first tap.
    assert_eq!(
        det.on_key_press(
            1_500_000_000,
            mods(false, false, false, false),
            Keysym::a,
            30
        ),
        KeyPressOutcome::Forward
    );
    assert!(!det.on_key_release(1_520_000_000, 30));
    assert_eq!(
        det.on_key_press(
            1_550_000_000,
            mods(false, false, false, false),
            Keysym::Control_R,
            rctrl_code
        ),
        KeyPressOutcome::Forward
    );
    // Holding a key while target is pressed (`Right-Ctrl + c`) cancels tap 1 so
    // releasing Right-Ctrl does not arm tap 2.
    assert_eq!(
        det.on_key_press(
            1_580_000_000,
            mods(true, false, false, false),
            Keysym::c,
            46
        ),
        KeyPressOutcome::Forward
    );
    assert!(!det.on_key_release(1_600_000_000, 46));
    assert!(!det.on_key_release(1_620_000_000, rctrl_code));
    assert_eq!(
        det.on_key_press(
            1_650_000_000,
            mods(false, false, false, false),
            Keysym::Control_R,
            rctrl_code
        ),
        KeyPressOutcome::Forward
    );
    assert!(!det.on_key_release(1_700_000_000, rctrl_code));

    // Gap > 400 ms expires tap 1 and treats the late press as a fresh tap 1.
    let late = 1_700_000_000 + DOUBLE_TAP_WINDOW_NS + 1;
    assert_eq!(
        det.on_key_press(
            late,
            mods(false, false, false, false),
            Keysym::Control_R,
            rctrl_code
        ),
        KeyPressOutcome::Forward
    );
    assert!(!det.on_key_release(late + 50_000_000, rctrl_code));
    // Tapping again within 400 ms after the fresh tap 1 triggers.
    assert_eq!(
        det.on_key_press(
            late + 50_000_000 + DOUBLE_TAP_WINDOW_NS,
            mods(false, false, false, false),
            Keysym::Control_R,
            rctrl_code,
        ),
        KeyPressOutcome::SwallowAndToggle
    );
    assert!(det.on_key_release(late + 500_000_000, rctrl_code));

    // Holding tap 1 longer than 400 ms before releasing does not arm tap 2.
    assert_eq!(
        det.on_key_press(
            3_000_000_000,
            mods(false, false, false, false),
            Keysym::Control_R,
            rctrl_code
        ),
        KeyPressOutcome::Forward
    );
    assert!(!det.on_key_release(3_000_000_000 + DOUBLE_TAP_WINDOW_NS + 1, rctrl_code));
    assert_eq!(
        det.on_key_press(
            3_500_000_000,
            mods(false, false, false, false),
            Keysym::Control_R,
            rctrl_code
        ),
        KeyPressOutcome::Forward
    );

    // Other modifiers held (e.g. Shift+RightCtrl) do not arm double-tap, and
    // LeftCtrl does not match RightCtrl.
    det.reset();
    assert_eq!(
        det.on_key_press(
            4_000_000_000,
            mods(false, false, true, false),
            Keysym::Control_R,
            rctrl_code
        ),
        KeyPressOutcome::Forward
    );
    assert!(!det.on_key_release(4_050_000_000, rctrl_code));
    assert_eq!(
        det.on_key_press(
            4_100_000_000,
            mods(false, false, false, false),
            Keysym::Control_R,
            rctrl_code
        ),
        KeyPressOutcome::Forward
    );
    assert!(!det.on_key_release(4_150_000_000, rctrl_code));
    // LeftCtrl cancels pending RightCtrl tap.
    assert_eq!(
        det.on_key_press(
            4_200_000_000,
            mods(false, false, false, false),
            Keysym::Control_L,
            29
        ),
        KeyPressOutcome::Forward
    );
    assert_eq!(
        det.on_key_press(
            4_250_000_000,
            mods(false, false, false, false),
            Keysym::Control_R,
            rctrl_code
        ),
        KeyPressOutcome::Forward
    );

    // `reset()` cancels an armed tap.
    assert!(!det.on_key_release(4_300_000_000, rctrl_code));
    det.reset();
    assert_eq!(
        det.on_key_press(
            4_350_000_000,
            mods(false, false, false, false),
            Keysym::Control_R,
            rctrl_code
        ),
        KeyPressOutcome::Forward
    );
}

#[test]
fn test_combo_shifted_tab_and_function_key_vt_syms() {
    let mut tab_det = UngrabChordDetector::new(UngrabChord::from_str("ctrl+shift+tab").unwrap());
    assert_eq!(
        tab_det.on_key_press(10, mods(true, false, true, false), Keysym::ISO_Left_Tab, 15),
        KeyPressOutcome::SwallowAndToggle
    );
    assert!(tab_det.on_key_release(20, 15));

    let mut vt_det = UngrabChordDetector::new(UngrabChord::from_str("ctrl+alt+f12").unwrap());
    assert_eq!(
        vt_det.on_key_press(
            30,
            mods(true, true, false, false),
            Keysym::XF86_Switch_VT_12,
            88,
        ),
        KeyPressOutcome::SwallowAndToggle
    );
    assert!(vt_det.on_key_release(40, 88));
}

#[test]
fn test_local_grab_override_tracker_state_machine_and_cleanup() {
    let mut tracker = LocalGrabOverrideTracker::new();
    let t1 = cs(1, 10);
    let t2 = cs(1, 20);
    let t3 = cs(2, 30);

    assert_eq!(tracker.get(t1), LocalGrabOverride::None);
    assert!(!tracker.is_escaped(t1));
    assert!(!tracker.is_forced_grabbed(t1));
    assert_eq!(tracker.escaped_count(), 0);

    // Remote-inhibited toplevel: toggle ungrabs -> Escaped, toggle again -> None.
    assert_eq!(tracker.toggle(t1, true, true), LocalGrabOverride::Escaped);
    assert!(tracker.is_escaped(t1));
    assert_eq!(tracker.escaped_count(), 1);
    assert_eq!(tracker.toggle(t1, false, true), LocalGrabOverride::None);
    assert_eq!(tracker.get(t1), LocalGrabOverride::None);
    assert_eq!(tracker.escaped_count(), 0);

    // Non-remote-grabbed toplevel: toggle forces grab -> ForcedGrabbed,
    // toggle again -> clean None (never gets stuck in Escaped), toggle again
    // -> ForcedGrabbed. If a remote grab arrives while ForcedGrabbed, toggling
    // off transitions to Escaped instead of leaving the remote grab active.
    assert_eq!(
        tracker.toggle(t2, false, false),
        LocalGrabOverride::ForcedGrabbed
    );
    assert!(tracker.is_forced_grabbed(t2));
    assert_eq!(tracker.escaped_count(), 0);
    assert_eq!(tracker.toggle(t2, true, false), LocalGrabOverride::None);
    assert_eq!(tracker.get(t2), LocalGrabOverride::None);
    assert_eq!(tracker.escaped_count(), 0);
    assert_eq!(
        tracker.toggle(t2, false, false),
        LocalGrabOverride::ForcedGrabbed
    );
    assert_eq!(tracker.toggle(t2, true, true), LocalGrabOverride::Escaped);
    assert!(tracker.is_escaped(t2));
    assert_eq!(tracker.escaped_count(), 1);
    assert_eq!(tracker.toggle(t2, false, true), LocalGrabOverride::None);
    assert_eq!(tracker.escaped_count(), 0);
    assert_eq!(
        tracker.toggle(t2, false, false),
        LocalGrabOverride::ForcedGrabbed
    );

    // Cleanup by surface, by client, and full clear.
    assert_eq!(tracker.toggle(t1, true, true), LocalGrabOverride::Escaped);
    assert_eq!(tracker.toggle(t3, true, true), LocalGrabOverride::Escaped);
    assert_eq!(tracker.escaped_count(), 2);

    assert_eq!(tracker.remove_surface(t1), Some(LocalGrabOverride::Escaped));
    assert_eq!(tracker.remove_surface(t1), None);
    assert_eq!(tracker.remove_client(ClientId(1)), 1);
    assert_eq!(tracker.get(t2), LocalGrabOverride::None);
    assert_eq!(tracker.get(t3), LocalGrabOverride::Escaped);

    tracker.clear();
    assert_eq!(tracker.get(t3), LocalGrabOverride::None);
    assert_eq!(tracker.escaped_count(), 0);
}

#[test]
fn test_combo_two_pass_cyrillic_greek_azerty_dvorak_and_shifted_digits() {
    let ctrl_alt_shift = Modifiers {
        ctrl: true,
        alt: true,
        shift: true,
        ..Modifiers::default()
    };
    let ctrl_alt = Modifiers {
        ctrl: true,
        alt: true,
        ..Modifiers::default()
    };

    // 1. Default Ctrl+Alt+Shift+G on Russian Cyrillic (`XK_Cyrillic_PE` 0x06d0
    //    at KEY_G = 34) and Greek (`XK_Greek_GAMMA` 0x07c3 at KEY_G = 34):
    //    both escape cleanly and swallow matching repeat + release.
    let mut det = UngrabChordDetector::new(UngrabChord::DEFAULT);
    assert_eq!(
        det.on_key_press(100, ctrl_alt_shift, Keysym::new(0x06d0), 34),
        KeyPressOutcome::SwallowAndToggle
    );
    assert!(det.on_key_repeat(34));
    assert!(det.on_key_release(150, 34));

    assert_eq!(
        det.on_key_press(200, ctrl_alt_shift, Keysym::new(0x07c3), 34),
        KeyPressOutcome::SwallowAndToggle
    );
    assert!(det.on_key_release(250, 34));

    // 2. Dvorak Latin `U` (0x55) at physical KEY_G (34) must NOT falsely
    //    trigger Ctrl+Alt+Shift+G, whereas Dvorak `G` (0x47) at physical
    //    KEY_I (23) DOES trigger via Pass 1 keysym match.
    assert_eq!(
        det.on_key_press(300, ctrl_alt_shift, Keysym::new(u32::from(b'U')), 34),
        KeyPressOutcome::Forward
    );
    assert_eq!(
        det.on_key_press(400, ctrl_alt_shift, Keysym::new(u32::from(b'G')), 23),
        KeyPressOutcome::SwallowAndToggle
    );
    assert!(det.on_key_release(450, 23));

    // 3. French AZERTY letter chord `Ctrl+Alt+A`: physical KEY_A (30) produces
    //    Latin `q`, so it must NOT trigger `A`; physical KEY_Q (16) produces
    //    Latin `a` and triggers via Pass 1.
    let mut det_a = UngrabChordDetector::new("ctrl+alt+a".parse().unwrap());
    assert_eq!(
        det_a.on_key_press(500, ctrl_alt, Keysym::new(u32::from(b'q')), 30),
        KeyPressOutcome::Forward
    );
    assert_eq!(
        det_a.on_key_press(600, ctrl_alt, Keysym::new(u32::from(b'a')), 16),
        KeyPressOutcome::SwallowAndToggle
    );
    assert!(det_a.on_key_release(650, 16));

    // 4. French AZERTY unshifted digit `Ctrl+Alt+1` (`&` = 0x26 at KEY_1 = 2)
    //    and German shifted digit `Ctrl+Alt+Shift+2` (`"` = 0x22 at KEY_2 = 3):
    //    both trigger via Pass 2 physical scancode fallback.
    let mut det_1 = UngrabChordDetector::new("ctrl+alt+1".parse().unwrap());
    assert_eq!(
        det_1.on_key_press(700, ctrl_alt, Keysym::new(0x0026), 2),
        KeyPressOutcome::SwallowAndToggle
    );
    assert!(det_1.on_key_release(750, 2));

    let mut det_2 = UngrabChordDetector::new("ctrl+alt+shift+2".parse().unwrap());
    assert_eq!(
        det_2.on_key_press(800, ctrl_alt_shift, Keysym::new(0x0022), 3),
        KeyPressOutcome::SwallowAndToggle
    );
    assert!(det_2.on_key_release(850, 3));
}

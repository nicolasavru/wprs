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

//! Pure-Rust local escape / ungrab chord detector and per-toplevel grab
//! override state machine for `wprsc`.

use std::collections::HashMap;
use std::collections::HashSet;

use smithay_client_toolkit::seat::keyboard::Keysym;
use smithay_client_toolkit::seat::keyboard::Modifiers;
use wprs_protocol::args::DoubleTapKey;
use wprs_protocol::args::UngrabChord;
use wprs_protocol::serialization::ClientId;
use wprs_protocol::serialization::wayland::ClientSurface;

/// Maximum duration (400 ms) for each half of a double-tap escape gesture
/// (tap 1 press-to-release and tap 1 release-to-tap 2 press).
pub(crate) const DOUBLE_TAP_WINDOW_NS: u64 = 400_000_000;

/// Result of feeding a host key press into [`UngrabChordDetector`].
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) enum KeyPressOutcome {
    /// Forward the key press normally to `wprsd`.
    Forward,
    /// Swallow this key press (plus subsequent repeats and matching release)
    /// and toggle host grab state on the focused toplevel.
    SwallowAndToggle,
}

#[derive(Debug, Default, Copy, Clone, Eq, PartialEq)]
enum DoubleTapState {
    #[default]
    Idle,
    FirstPressed {
        raw_code: u32,
        pressed_at_ns: u64,
    },
    FirstReleased {
        released_at_ns: u64,
    },
}

fn has_other_modifiers_for_double_tap(target: DoubleTapKey, modifiers: Modifiers) -> bool {
    match target {
        DoubleTapKey::RightCtrl | DoubleTapKey::LeftCtrl => {
            modifiers.alt || modifiers.shift || modifiers.logo
        },
        DoubleTapKey::RightAlt | DoubleTapKey::LeftAlt => {
            modifiers.ctrl || modifiers.shift || modifiers.logo
        },
        DoubleTapKey::RightSuper | DoubleTapKey::LeftSuper => {
            modifiers.ctrl || modifiers.alt || modifiers.shift
        },
    }
}

/// Pure-Rust detector for the configured local [`UngrabChord`].
///
/// Tracks exact modifier+key matches or clean 400 ms modifier double-taps, and
/// remembers swallowed `raw_code`s so repeats and matching releases never leak
/// to `wprsd`.
#[derive(Debug, Clone, Eq, PartialEq)]
pub(crate) struct UngrabChordDetector {
    chord: UngrabChord,
    double_tap_state: DoubleTapState,
    swallowed_raw_codes: HashSet<u32>,
}

impl Default for UngrabChordDetector {
    fn default() -> Self {
        Self::new(UngrabChord::default())
    }
}

impl UngrabChordDetector {
    pub(crate) fn new(chord: UngrabChord) -> Self {
        Self {
            chord,
            double_tap_state: DoubleTapState::Idle,
            swallowed_raw_codes: HashSet::new(),
        }
    }

    #[inline]
    pub(crate) fn chord(&self) -> UngrabChord {
        self.chord
    }

    /// Processes a host key press at monotonic timestamp `now_ns`.
    pub(crate) fn on_key_press(
        &mut self,
        now_ns: u64,
        modifiers: Modifiers,
        keysym: Keysym,
        raw_code: u32,
    ) -> KeyPressOutcome {
        match self.chord {
            UngrabChord::None => KeyPressOutcome::Forward,
            UngrabChord::Combo {
                modifiers: req,
                key,
            } => {
                // Ignore `caps_lock` / `num_lock`; require exact match on the
                // four primary modifiers so e.g. `Ctrl+Alt+Shift+Super+G` does
                // not trigger `Ctrl+Alt+Shift+G`.
                let mods_match = modifiers.ctrl == req.ctrl
                    && modifiers.alt == req.alt
                    && modifiers.shift == req.shift
                    && modifiers.logo == req.logo;
                if mods_match
                    && key.matches_xkb_keysym_or_raw_code(keysym.raw(), modifiers.shift, raw_code)
                {
                    self.swallowed_raw_codes.insert(raw_code);
                    KeyPressOutcome::SwallowAndToggle
                } else {
                    KeyPressOutcome::Forward
                }
            },
            UngrabChord::DoubleTap(target) => {
                let is_target = target.matches_xkb_keysym(keysym.raw())
                    && !has_other_modifiers_for_double_tap(target, modifiers);
                if !is_target {
                    self.double_tap_state = DoubleTapState::Idle;
                    return KeyPressOutcome::Forward;
                }
                match self.double_tap_state {
                    DoubleTapState::Idle => {
                        self.double_tap_state = DoubleTapState::FirstPressed {
                            raw_code,
                            pressed_at_ns: now_ns,
                        };
                        KeyPressOutcome::Forward
                    },
                    DoubleTapState::FirstPressed { .. } => {
                        self.double_tap_state = DoubleTapState::Idle;
                        KeyPressOutcome::Forward
                    },
                    DoubleTapState::FirstReleased { released_at_ns } => {
                        let within_window = now_ns
                            .checked_sub(released_at_ns)
                            .is_some_and(|dt| dt <= DOUBLE_TAP_WINDOW_NS);
                        if within_window {
                            self.double_tap_state = DoubleTapState::Idle;
                            self.swallowed_raw_codes.insert(raw_code);
                            KeyPressOutcome::SwallowAndToggle
                        } else {
                            self.double_tap_state = DoubleTapState::FirstPressed {
                                raw_code,
                                pressed_at_ns: now_ns,
                            };
                            KeyPressOutcome::Forward
                        }
                    },
                }
            },
        }
    }

    /// Returns `true` when a key repeat belongs to a swallowed chord press and
    /// must not be forwarded to `wprsd`.
    pub(crate) fn on_key_repeat(&self, raw_code: u32) -> bool {
        self.swallowed_raw_codes.contains(&raw_code)
    }

    /// Processes a host key release at monotonic timestamp `now_ns`, returning
    /// `true` when the release belongs to a swallowed chord press and must not
    /// be forwarded to `wprsd`.
    pub(crate) fn on_key_release(&mut self, now_ns: u64, raw_code: u32) -> bool {
        if self.swallowed_raw_codes.remove(&raw_code) {
            return true;
        }
        if let DoubleTapState::FirstPressed {
            raw_code: first_raw,
            pressed_at_ns,
        } = self.double_tap_state
            && raw_code == first_raw
        {
            let within_window = now_ns
                .checked_sub(pressed_at_ns)
                .is_some_and(|dt| dt <= DOUBLE_TAP_WINDOW_NS);
            self.double_tap_state = if within_window {
                DoubleTapState::FirstReleased {
                    released_at_ns: now_ns,
                }
            } else {
                DoubleTapState::Idle
            };
        }
        false
    }

    /// Clears all pending tap state and swallowed key tracking (called on
    /// keyboard focus leave, keyboard capability removal, disconnect, or
    /// session lock).
    pub(crate) fn reset(&mut self) {
        self.double_tap_state = DoubleTapState::Idle;
        self.swallowed_raw_codes.clear();
    }
}

/// Per-toplevel local grab override controlled by the escape chord.
#[derive(Debug, Default, Copy, Clone, Eq, PartialEq, Hash)]
pub enum LocalGrabOverride {
    /// Normal remote-driven behavior (`wprsd` controls shortcuts inhibit and
    /// pointer constraints).
    #[default]
    None,
    /// User locally released host shortcuts inhibit and pointer constraints on
    /// this toplevel; re-materialization stays suppressed until toggled back.
    Escaped,
    /// User explicitly engaged host keyboard-shortcuts inhibition on this
    /// toplevel even though `wprsd` did not request it.
    ForcedGrabbed,
}

/// Pure-Rust per-toplevel tracker for [`LocalGrabOverride`] state.
#[derive(Debug, Default, Clone, Eq, PartialEq)]
pub struct LocalGrabOverrideTracker {
    overrides: HashMap<ClientSurface, LocalGrabOverride>,
}

impl LocalGrabOverrideTracker {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn get(&self, toplevel: ClientSurface) -> LocalGrabOverride {
        self.overrides
            .get(&toplevel)
            .copied()
            .unwrap_or(LocalGrabOverride::None)
    }

    pub fn is_escaped(&self, toplevel: ClientSurface) -> bool {
        self.get(toplevel) == LocalGrabOverride::Escaped
    }

    pub fn is_forced_grabbed(&self, toplevel: ClientSurface) -> bool {
        self.get(toplevel) == LocalGrabOverride::ForcedGrabbed
    }

    pub fn escaped_count(&self) -> usize {
        self.overrides
            .values()
            .filter(|&&state| state == LocalGrabOverride::Escaped)
            .count()
    }

    pub fn is_empty(&self) -> bool {
        self.overrides.is_empty()
    }

    pub fn entries_sorted(&self) -> Vec<(ClientSurface, LocalGrabOverride)> {
        let mut entries: Vec<_> = self.overrides.iter().map(|(&k, &v)| (k, v)).collect();
        entries.sort_unstable_by_key(|(s, _)| (s.client.0, s.surface.0));
        entries
    }

    /// Applies one escape-chord toggle on `toplevel` and returns the new
    /// [`LocalGrabOverride`] state.
    ///
    /// - From [`LocalGrabOverride::ForcedGrabbed`]: releases cleanly back to
    ///   [`LocalGrabOverride::None`] when `remote_desires_grab` is `false` (no
    ///   remote shortcuts inhibitor or pointer constraint to suppress), or
    ///   transitions to [`LocalGrabOverride::Escaped`] when
    ///   `remote_desires_grab` is `true`.
    /// - From [`LocalGrabOverride::None`]: transitions to
    ///   [`LocalGrabOverride::Escaped`] when `has_active_grab` is `true`
    ///   (remote shortcuts inhibitor or pointer constraint currently active),
    ///   otherwise engages [`LocalGrabOverride::ForcedGrabbed`].
    /// - From [`LocalGrabOverride::Escaped`]: restores normal remote-driven
    ///   behavior ([`LocalGrabOverride::None`]) when `remote_desires_grab` is
    ///   `true` (remote shortcuts inhibitor or pointer constraint pending),
    ///   otherwise engages [`LocalGrabOverride::ForcedGrabbed`].
    pub fn toggle(
        &mut self,
        toplevel: ClientSurface,
        has_active_grab: bool,
        remote_desires_grab: bool,
    ) -> LocalGrabOverride {
        let current = self.get(toplevel);
        let next = match current {
            LocalGrabOverride::ForcedGrabbed => {
                if remote_desires_grab {
                    LocalGrabOverride::Escaped
                } else {
                    LocalGrabOverride::None
                }
            },
            LocalGrabOverride::None => {
                if has_active_grab {
                    LocalGrabOverride::Escaped
                } else {
                    LocalGrabOverride::ForcedGrabbed
                }
            },
            LocalGrabOverride::Escaped => {
                if remote_desires_grab {
                    LocalGrabOverride::None
                } else {
                    LocalGrabOverride::ForcedGrabbed
                }
            },
        };
        if next == LocalGrabOverride::None {
            self.overrides.remove(&toplevel);
        } else {
            self.overrides.insert(toplevel, next);
        }
        next
    }

    pub fn remove_surface(&mut self, surface: ClientSurface) -> Option<LocalGrabOverride> {
        self.overrides.remove(&surface)
    }

    pub fn remove_client(&mut self, client: ClientId) -> usize {
        let before = self.overrides.len();
        self.overrides.retain(|surface, _| surface.client != client);
        before - self.overrides.len()
    }

    pub fn clear(&mut self) {
        self.overrides.clear();
    }
}

#[cfg(test)]
#[path = "ungrab_chord_tests.rs"]
mod tests;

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

/**
 * Browser `KeyboardEvent.code` -> Linux evdev (`input-event-codes.h`) scancode
 * mapping, XKB modifier mask synthesis (including `Mod5` / `AltGraph` with
 * Windows `Ctrl+Alt` disambiguation), and mouse-wheel vs touchpad scroll
 * classification (`B5`, `B11`).
 */

export const DOM_CODE_TO_EVDEV: Readonly<Record<string, number>> = {
  Escape: 1,
  Digit1: 2,
  Digit2: 3,
  Digit3: 4,
  Digit4: 5,
  Digit5: 6,
  Digit6: 7,
  Digit7: 8,
  Digit8: 9,
  Digit9: 10,
  Digit0: 11,
  Minus: 12,
  Equal: 13,
  Backspace: 14,
  Tab: 15,
  KeyQ: 16,
  KeyW: 17,
  KeyE: 18,
  KeyR: 19,
  KeyT: 20,
  KeyY: 21,
  KeyU: 22,
  KeyI: 23,
  KeyO: 24,
  KeyP: 25,
  BracketLeft: 26,
  BracketRight: 27,
  Enter: 28,
  ControlLeft: 29,
  KeyA: 30,
  KeyS: 31,
  KeyD: 32,
  KeyF: 33,
  KeyG: 34,
  KeyH: 35,
  KeyJ: 36,
  KeyK: 37,
  KeyL: 38,
  Semicolon: 39,
  Quote: 40,
  Backquote: 41,
  ShiftLeft: 42,
  Backslash: 43,
  IntlHash: 43,
  KeyZ: 44,
  KeyX: 45,
  KeyC: 46,
  KeyV: 47,
  KeyB: 48,
  KeyN: 49,
  KeyM: 50,
  Comma: 51,
  Period: 52,
  Slash: 53,
  ShiftRight: 54,
  NumpadMultiply: 55,
  AltLeft: 56,
  Space: 57,
  CapsLock: 58,
  F1: 59,
  F2: 60,
  F3: 61,
  F4: 62,
  F5: 63,
  F6: 64,
  F7: 65,
  F8: 66,
  F9: 67,
  F10: 68,
  NumLock: 69,
  ScrollLock: 70,
  Numpad7: 71,
  Numpad8: 72,
  Numpad9: 73,
  NumpadSubtract: 74,
  Numpad4: 75,
  Numpad5: 76,
  Numpad6: 77,
  NumpadAdd: 78,
  Numpad1: 79,
  Numpad2: 80,
  Numpad3: 81,
  Numpad0: 82,
  NumpadDecimal: 83,
  IntlBackslash: 86,
  F11: 87,
  F12: 88,
  IntlRo: 89,
  Lang3: 90,
  Lang4: 91,
  Convert: 92,
  KanaMode: 93,
  NonConvert: 94,
  Lang5: 85,
  NumpadEnter: 96,
  ControlRight: 97,
  NumpadDivide: 98,
  PrintScreen: 99,
  AltRight: 100,
  Home: 102,
  ArrowUp: 103,
  PageUp: 104,
  ArrowLeft: 105,
  ArrowRight: 106,
  End: 107,
  ArrowDown: 108,
  PageDown: 109,
  Insert: 110,
  Delete: 111,
  AudioVolumeMute: 113,
  VolumeMute: 113,
  AudioVolumeDown: 114,
  VolumeDown: 114,
  AudioVolumeUp: 115,
  VolumeUp: 115,
  Power: 116,
  NumpadEqual: 117,
  Pause: 119,
  NumpadComma: 121,
  Lang1: 122,
  Lang2: 123,
  IntlYen: 124,
  MetaLeft: 125,
  OSLeft: 125,
  MetaRight: 126,
  OSRight: 126,
  ContextMenu: 127,
  Undo: 131,
  Copy: 133,
  Open: 134,
  Paste: 135,
  Find: 136,
  Cut: 137,
  Help: 138,
  LaunchApp2: 140,
  LaunchMail: 155,
  BrowserFavorites: 156,
  BrowserBack: 158,
  BrowserForward: 159,
  Eject: 161,
  MediaTrackNext: 163,
  MediaPlayPause: 164,
  MediaTrackPrevious: 165,
  MediaStop: 166,
  MediaSelect: 226,
  BrowserHome: 172,
  BrowserRefresh: 173,
  F13: 183,
  F14: 184,
  F15: 185,
  F16: 186,
  F17: 187,
  F18: 188,
  F19: 189,
  F20: 190,
  F21: 191,
  F22: 192,
  F23: 193,
  F24: 194,
  BrowserSearch: 217,
};

export const EVDEV_BTN_LEFT = 0x110;
export const EVDEV_BTN_RIGHT = 0x111;
export const EVDEV_BTN_MIDDLE = 0x112;
export const EVDEV_BTN_SIDE = 0x113;
export const EVDEV_BTN_EXTRA = 0x114;

export function domMouseButtonToEvdev(button: number): number | null {
  switch (button) {
    case 0:
      return EVDEV_BTN_LEFT;
    case 1:
      return EVDEV_BTN_MIDDLE;
    case 2:
      return EVDEV_BTN_RIGHT;
    case 3:
      return EVDEV_BTN_SIDE;
    case 4:
      return EVDEV_BTN_EXTRA;
    default:
      return null;
  }
}

// Standard XKB modifier bit positions.
export const XKB_MOD_SHIFT = 1 << 0;
export const XKB_MOD_LOCK = 1 << 1;
export const XKB_MOD_CTRL = 1 << 2;
export const XKB_MOD_ALT = 1 << 3;
export const XKB_MOD_MOD2 = 1 << 4; // NumLock
export const XKB_MOD_MOD4 = 1 << 6; // Super / Meta
export const XKB_MOD_MOD5 = 1 << 7; // AltGraph / ISO_Level3_Shift (`B5`)

export interface ModifierEventLike {
  shiftKey: boolean;
  ctrlKey: boolean;
  altKey: boolean;
  metaKey: boolean;
  getModifierState(key: string): boolean;
}

export function extractXkbModifiers(ev: ModifierEventLike): {
  depressed: number;
  locked: number;
} {
  let depressed = 0;
  const altGraph = ev.getModifierState("AltGraph");
  if (ev.shiftKey) depressed |= XKB_MOD_SHIFT;
  if (altGraph) {
    // On Windows/Chrome, pressing AltGr sets `ctrlKey && altKey && AltGraph`
    // simultaneously; map cleanly to `Mod5` without leaking synthetic Ctrl+Alt (`B5`).
    depressed |= XKB_MOD_MOD5;
  } else {
    if (ev.ctrlKey) depressed |= XKB_MOD_CTRL;
    if (ev.altKey) depressed |= XKB_MOD_ALT;
  }
  if (ev.metaKey) depressed |= XKB_MOD_MOD4;

  let locked = 0;
  if (ev.getModifierState("CapsLock")) locked |= XKB_MOD_LOCK;
  if (ev.getModifierState("NumLock")) locked |= XKB_MOD_MOD2;
  return { depressed, locked };
}

export interface WheelEventLike {
  deltaX: number;
  deltaY: number;
  deltaMode: number;
}

export interface WheelSample {
  dx: number;
  dy: number;
  v120X: number;
  v120Y: number;
  discrete: boolean;
}

function isExactNotchMultiple(val: number): boolean {
  const abs = Math.abs(val);
  if (abs === 0) return false;
  return abs % 100 === 0 || abs % 120 === 0;
}

/**
 * Classifies DOM `WheelEvent`s into discrete mouse-wheel notches vs continuous
 * touchpad scroll gestures without the `absY >= 40` cliff (`B11`).
 */
export class WheelClassifier {
  private lastTouchpadEventMs = -1e9;

  classify(ev: WheelEventLike, nowMs: number): WheelSample {
    let dx = ev.deltaX;
    let dy = ev.deltaY;
    if (ev.deltaMode === 1) {
      dx *= 16;
      dy *= 16;
    } else if (ev.deltaMode === 2) {
      dx *= 240;
      dy *= 240;
    }

    const absX = Math.abs(ev.deltaX);
    const absY = Math.abs(ev.deltaY);
    const hasSubPixelOrSmallDelta =
      ev.deltaMode === 0 &&
      ((absX > 0 && absX < 20) ||
        (absY > 0 && absY < 20) ||
        !Number.isInteger(ev.deltaX) ||
        !Number.isInteger(ev.deltaY));

    if (hasSubPixelOrSmallDelta) {
      this.lastTouchpadEventMs = nowMs;
    }

    const recentTouchpad = nowMs - this.lastTouchpadEventMs <= 300;
    const looksLikeMouseNotch =
      ev.deltaMode !== 0 ||
      (!recentTouchpad && ev.deltaX === 0 && isExactNotchMultiple(ev.deltaY));

    if (looksLikeMouseNotch) {
      const notchPx = ev.deltaMode !== 0 ? 48 : ev.deltaY % 120 === 0 ? 120 : 100;
      const stepsX = dx === 0 ? 0 : Math.sign(dx) * Math.max(1, Math.round(Math.abs(dx) / notchPx));
      const stepsY = dy === 0 ? 0 : Math.sign(dy) * Math.max(1, Math.round(Math.abs(dy) / notchPx));
      return {
        dx: stepsX * 15,
        dy: stepsY * 15,
        v120X: stepsX * 120,
        v120Y: stepsY * 120,
        discrete: true,
      };
    }

    // Continuous touchpad gesture: convert pixel deltas smoothly into v120
    // (roughly 100 px per full detent) without triggering discrete wheel clicks.
    return {
      dx,
      dy,
      v120X: Math.round((dx / 100) * 120),
      v120Y: Math.round((dy / 100) * 120),
      discrete: false,
    };
  }

  reset(): void {
    this.lastTouchpadEventMs = -1e9;
  }
}

export const MODIFIER_EVDEV_CODES: ReadonlySet<number> = new Set([
  29, // ControlLeft
  42, // ShiftLeft
  54, // ShiftRight
  56, // AltLeft
  58, // CapsLock
  69, // NumLock
  97, // ControlRight
  100, // AltRight
  125, // MetaLeft
  126, // MetaRight
]);

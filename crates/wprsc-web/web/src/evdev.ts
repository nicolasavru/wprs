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
 * Mapping from DOM `KeyboardEvent.code` to Linux `evdev` `KEY_*` scancodes
 * (`<linux/input-event-codes.h>`). `wprsd` adds the XKB `+8` offset itself.
 */
const DOM_CODE_TO_EVDEV: Readonly<Record<string, number>> = {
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
  Convert: 92,
  KanaMode: 93,
  NonConvert: 94,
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
  AudioVolumeDown: 114,
  AudioVolumeUp: 115,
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
  BrowserStop: 128,
  Again: 129,
  Props: 130,
  Undo: 131,
  Select: 132,
  Copy: 133,
  Open: 134,
  Paste: 135,
  Find: 136,
  Cut: 137,
  Help: 138,
  LaunchApp2: 140,
  Sleep: 142,
  WakeUp: 143,
  LaunchApp1: 144,
  BrowserBack: 158,
  BrowserForward: 159,
  MediaTrackNext: 163,
  MediaPlayPause: 164,
  MediaTrackPrevious: 165,
  MediaStop: 166,
  BrowserHome: 172,
  BrowserRefresh: 173,
  NumpadParenLeft: 179,
  NumpadParenRight: 180,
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

/** Converts a DOM `KeyboardEvent.code` to its Linux `evdev` keycode. */
export function domCodeToEvdev(code: string): number | undefined {
  return DOM_CODE_TO_EVDEV[code];
}

/** Linux `BTN_*` mouse button codes matching `<linux/input-event-codes.h>`. */
export const BTN_LEFT = 0x110;
export const BTN_RIGHT = 0x111;
export const BTN_MIDDLE = 0x112;
export const BTN_SIDE = 0x113;
export const BTN_EXTRA = 0x114;

/** Maps a DOM `MouseEvent.button` index (0..4) to its Linux `BTN_*` code. */
export function domMouseButtonToLinux(button: number): number | undefined {
  switch (button) {
    case 0:
      return BTN_LEFT;
    case 1:
      return BTN_MIDDLE;
    case 2:
      return BTN_RIGHT;
    case 3:
      return BTN_SIDE;
    case 4:
      return BTN_EXTRA;
    default:
      return undefined;
  }
}

/** Standard XKB modifier bit positions (`Shift`, `Lock`, `Control`, `Mod1`, `Mod2`, `Mod4`). */
export const XKB_MOD_SHIFT = 1 << 0;
export const XKB_MOD_LOCK = 1 << 1;
export const XKB_MOD_CTRL = 1 << 2;
export const XKB_MOD_ALT = 1 << 3;
export const XKB_MOD_NUM_LOCK = 1 << 4;
export const XKB_MOD_LOGO = 1 << 6;

export interface ModifierMasks {
  depressed: number;
  locked: number;
}

/** Extracts XKB depressed & locked modifier masks from a DOM `KeyboardEvent`. */
export function modifiersFromKeyboardEvent(ev: KeyboardEvent): ModifierMasks {
  let depressed = 0;
  if (ev.shiftKey) depressed |= XKB_MOD_SHIFT;
  if (ev.ctrlKey) depressed |= XKB_MOD_CTRL;
  if (ev.altKey) depressed |= XKB_MOD_ALT;
  if (ev.metaKey) depressed |= XKB_MOD_LOGO;

  let locked = 0;
  if (ev.getModifierState("CapsLock")) locked |= XKB_MOD_LOCK;
  if (ev.getModifierState("NumLock")) locked |= XKB_MOD_NUM_LOCK;
  return { depressed, locked };
}

export interface WheelAxisResult {
  dx: number;
  dy: number;
  v120_x: number;
  v120_y: number;
  discrete: boolean;
}

/**
 * Converts a browser `WheelEvent` delta into Wayland pixel deltas plus
 * high-resolution `wl_pointer::axis_value120` steps (`120` = 1 wheel notch).
 */
export function convertWheelDelta(
  deltaX: number,
  deltaY: number,
  deltaMode: number,
): WheelAxisResult {
  // DOM_DELTA_PIXEL = 0, DOM_DELTA_LINE = 1, DOM_DELTA_PAGE = 2.
  if (deltaMode === 1) {
    // 3 lines == 1 standard mouse wheel detent (120 units).
    const v120_x = Math.round((deltaX / 3) * 120);
    const v120_y = Math.round((deltaY / 3) * 120);
    return {
      dx: deltaX * 15,
      dy: deltaY * 15,
      v120_x,
      v120_y,
      discrete: true,
    };
  }
  if (deltaMode === 2) {
    const v120_x = Math.round(deltaX * 360);
    const v120_y = Math.round(deltaY * 360);
    return {
      dx: deltaX * 120,
      dy: deltaY * 120,
      v120_x,
      v120_y,
      discrete: true,
    };
  }

  // Pixel mode: Chrome/Firefox report 100-120px per mouse wheel click, while
  // touchpads emit smaller continuous pixel deltas.
  const absX = Math.abs(deltaX);
  const absY = Math.abs(deltaY);
  const looksDiscrete =
    (absY >= 40 && Number.isInteger(deltaY)) ||
    (absX >= 40 && Number.isInteger(deltaX));
  if (looksDiscrete) {
    const v120_x = Math.round((deltaX / 100) * 120);
    const v120_y = Math.round((deltaY / 100) * 120);
    return {
      dx: (v120_x / 120) * 15,
      dy: (v120_y / 120) * 15,
      v120_x,
      v120_y,
      discrete: true,
    };
  }
  return {
    dx: deltaX,
    dy: deltaY,
    v120_x: 0,
    v120_y: 0,
    discrete: false,
  };
}

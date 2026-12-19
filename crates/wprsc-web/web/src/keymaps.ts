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
 * Standard XKB layout presets for browser keyboard layout selection (`B6`).
 * Each entry expands to a valid `xkb_keymap` definition compiled by
 * `libxkbcommon` on `wprsd` when sent via `KeyboardEvent::Keymap`.
 */
export interface XkbLayoutPreset {
  id: string;
  label: string;
  symbolsInclude: string;
  keycodesAlias: string;
}

export const XKB_LAYOUT_PRESETS: ReadonlyArray<XkbLayoutPreset> = [
  { id: "us", label: "US (QWERTY)", symbolsInclude: "pc+us+inet(evdev)", keycodesAlias: "qwerty" },
  { id: "gb", label: "UK (GB)", symbolsInclude: "pc+gb+inet(evdev)", keycodesAlias: "qwerty" },
  { id: "de", label: "German (QWERTZ)", symbolsInclude: "pc+de+inet(evdev)", keycodesAlias: "qwertz" },
  { id: "fr", label: "French (AZERTY)", symbolsInclude: "pc+fr+inet(evdev)", keycodesAlias: "azerty" },
  { id: "es", label: "Spanish (ES)", symbolsInclude: "pc+es+inet(evdev)", keycodesAlias: "qwerty" },
  { id: "jp", label: "Japanese (JP)", symbolsInclude: "pc+jp+inet(evdev)", keycodesAlias: "qwerty" },
  { id: "us-dvorak", label: "US (Dvorak)", symbolsInclude: "pc+us(dvorak)+inet(evdev)", keycodesAlias: "qwerty" },
  { id: "us-colemak", label: "US (Colemak)", symbolsInclude: "pc+us(colemak)+inet(evdev)", keycodesAlias: "qwerty" },
];

export function buildXkbKeymapString(layoutId: string): string | null {
  const preset = XKB_LAYOUT_PRESETS.find((p) => p.id === layoutId);
  if (!preset) {
    return null;
  }
  return [
    "xkb_keymap {",
    `  xkb_keycodes  { include "evdev+aliases(${preset.keycodesAlias})" };`,
    '  xkb_types     { include "complete" };',
    '  xkb_compat    { include "complete" };',
    `  xkb_symbols   { include "${preset.symbolsInclude}" };`,
    "};",
    "",
  ].join("\n");
}

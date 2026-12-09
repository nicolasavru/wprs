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

import type { CursorAction } from "./types.js";

/**
 * Complete `wp_cursor_shape_v1` (v1 & v2) shape name -> CSS `cursor` keyword
 * table.
 */
const SHAPE_TO_CSS: Readonly<Record<string, string>> = {
  default: "default",
  context_menu: "context-menu",
  help: "help",
  pointer: "pointer",
  progress: "progress",
  wait: "wait",
  cell: "cell",
  crosshair: "crosshair",
  text: "text",
  vertical_text: "vertical-text",
  alias: "alias",
  copy: "copy",
  move: "move",
  no_drop: "no-drop",
  not_allowed: "not-allowed",
  grab: "grab",
  grabbing: "grabbing",
  e_resize: "e-resize",
  n_resize: "n-resize",
  ne_resize: "ne-resize",
  nw_resize: "nw-resize",
  s_resize: "s-resize",
  se_resize: "se-resize",
  sw_resize: "sw-resize",
  w_resize: "w-resize",
  ew_resize: "ew-resize",
  ns_resize: "ns-resize",
  nesw_resize: "nesw-resize",
  nwse_resize: "nwse-resize",
  col_resize: "col-resize",
  row_resize: "row-resize",
  all_scroll: "all-scroll",
  zoom_in: "zoom-in",
  zoom_out: "zoom-out",
  dnd_ask: "copy",
  all_resize: "move",
};

/** Maps a `wp_cursor_shape_v1` shape name to its CSS `cursor` value. */
export function cursorShapeToCss(shape: string): string {
  return SHAPE_TO_CSS[shape] ?? "default";
}

/**
 * Encodes a tightly packed BGRA8 cursor surface into a CSS `cursor: url(...)`
 * string using an offscreen canvas PNG data URL.
 */
export function bgraCursorToCss(
  bgra: Uint8Array,
  width: number,
  height: number,
  hotspotX: number,
  hotspotY: number,
): string {
  if (width <= 0 || height <= 0 || bgra.byteLength < width * height * 4) {
    return "default";
  }
  // CSS custom cursors are capped at 128x128 across browsers.
  const clampedW = Math.min(width, 128);
  const clampedH = Math.min(height, 128);
  const canvas = document.createElement("canvas");
  canvas.width = clampedW;
  canvas.height = clampedH;
  const ctx = canvas.getContext("2d");
  if (!ctx) {
    return "default";
  }
  const img = ctx.createImageData(clampedW, clampedH);
  const dst = img.data;
  for (let y = 0; y < clampedH; y++) {
    const srcRow = y * width * 4;
    const dstRow = y * clampedW * 4;
    for (let x = 0; x < clampedW; x++) {
      const s = srcRow + x * 4;
      const d = dstRow + x * 4;
      dst[d] = bgra[s + 2] ?? 0; // R
      dst[d + 1] = bgra[s + 1] ?? 0; // G
      dst[d + 2] = bgra[s] ?? 0; // B
      dst[d + 3] = bgra[s + 3] ?? 255; // A
    }
  }
  ctx.putImageData(img, 0, 0);
  const dataUrl = canvas.toDataURL("image/png");
  const hx = Math.max(0, Math.min(hotspotX, clampedW - 1));
  const hy = Math.max(0, Math.min(hotspotY, clampedH - 1));
  return `url("${dataUrl}") ${hx} ${hy}, auto`;
}

/** Converts a [`CursorAction`] + optional BGRA bytes into a CSS `cursor` string. */
export function cursorActionToCss(
  action: CursorAction,
  pixels: Uint8Array | null,
): string {
  switch (action.kind) {
    case "hidden":
      return "none";
    case "named":
      return cursorShapeToCss(action.shape);
    case "surface":
      if (!pixels) {
        return "default";
      }
      return bgraCursorToCss(
        pixels,
        action.width,
        action.height,
        action.hotspot_x,
        action.hotspot_y,
      );
  }
}

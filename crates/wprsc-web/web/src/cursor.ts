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

/** Maximum CSS cursor dimension accepted by Chromium/Firefox (`128x128`). */
export const MAX_CSS_CURSOR_DIM = 128;

/**
 * Converts Wayland premultiplied `BGRA8888` cursor pixels into straight
 * `RGBA8888` suitable for HTML Canvas 2D `ImageData` (`B9`).
 */
export function unpremultiplyBgraToRgba(bgra: Uint8Array, outRgba?: Uint8ClampedArray): Uint8ClampedArray {
  const len = bgra.byteLength;
  const rgba = outRgba && outRgba.byteLength === len ? outRgba : new Uint8ClampedArray(len);
  for (let i = 0; i + 3 < len; i += 4) {
    const b = bgra[i]!;
    const g = bgra[i + 1]!;
    const r = bgra[i + 2]!;
    const a = bgra[i + 3]!;
    if (a === 0) {
      rgba[i] = 0;
      rgba[i + 1] = 0;
      rgba[i + 2] = 0;
      rgba[i + 3] = 0;
    } else if (a === 255) {
      rgba[i] = r;
      rgba[i + 1] = g;
      rgba[i + 2] = b;
      rgba[i + 3] = 255;
    } else {
      const inv = 255 / a;
      rgba[i] = Math.min(255, Math.round(r * inv));
      rgba[i + 1] = Math.min(255, Math.round(g * inv));
      rgba[i + 2] = Math.min(255, Math.round(b * inv));
      rgba[i + 3] = a;
    }
  }
  return rgba;
}

/**
 * Computes CSS cursor target dimensions and clamped hotspot, downscaling any
 * cursor exceeding [`MAX_CSS_CURSOR_DIM`] while preserving hotspot ratio (`B9`).
 */
export function computeCursorLayout(
  bufWidth: number,
  bufHeight: number,
  logicalWidth: number,
  logicalHeight: number,
  scale: number,
  hotspotX: number,
  hotspotY: number,
): {
  targetWidth: number;
  targetHeight: number;
  cssScale: number;
  hotspotX: number;
  hotspotY: number;
} {
  const safeScale = Math.max(1, scale);
  let targetW = Math.max(1, logicalWidth || Math.round(bufWidth / safeScale));
  let targetH = Math.max(1, logicalHeight || Math.round(bufHeight / safeScale));
  let hx = hotspotX;
  let hy = hotspotY;
  let cssScale = 1;

  // When buffer fits inside browser 128x128 limit at native HiDPI scale, keep
  // full HiDPI resolution via CSS `image-set(..., <scale>x)`.
  if (
    safeScale > 1 &&
    bufWidth <= MAX_CSS_CURSOR_DIM &&
    bufHeight <= MAX_CSS_CURSOR_DIM &&
    targetW <= MAX_CSS_CURSOR_DIM &&
    targetH <= MAX_CSS_CURSOR_DIM
  ) {
    cssScale = safeScale;
    targetW = bufWidth;
    targetH = bufHeight;
    // CSS cursor hotspot coordinates are in CSS (logical) pixels.
    return {
      targetWidth: targetW,
      targetHeight: targetH,
      cssScale,
      hotspotX: Math.max(0, Math.min(Math.max(0, logicalWidth - 1), Math.round(hx))),
      hotspotY: Math.max(0, Math.min(Math.max(0, logicalHeight - 1), Math.round(hy))),
    };
  }

  if (targetW > MAX_CSS_CURSOR_DIM || targetH > MAX_CSS_CURSOR_DIM) {
    const ratio = Math.min(MAX_CSS_CURSOR_DIM / targetW, MAX_CSS_CURSOR_DIM / targetH);
    targetW = Math.max(1, Math.round(targetW * ratio));
    targetH = Math.max(1, Math.round(targetH * ratio));
    hx *= ratio;
    hy *= ratio;
  }

  return {
    targetWidth: targetW,
    targetHeight: targetH,
    cssScale: 1,
    hotspotX: Math.max(0, Math.min(targetW - 1, Math.round(hx))),
    hotspotY: Math.max(0, Math.min(targetH - 1, Math.round(hy))),
  };
}

function fnv1a32(data: Uint8Array, seed = 0x811c9dc5): number {
  let hash = seed >>> 0;
  for (let i = 0; i < data.byteLength; i++) {
    hash ^= data[i]!;
    hash = Math.imul(hash, 0x01000193) >>> 0;
  }
  return hash >>> 0;
}

/**
 * Applies `wp_cursor_shape_v1` named cursors, hidden cursors, and custom
 * premultiplied BGRA cursor surfaces onto the display canvas using a single
 * reusable scratch canvas and content-hash deduplication (`B9`).
 */
export class CursorController {
  private readonly target: HTMLElement;
  private srcCanvas: HTMLCanvasElement | null = null;
  private dstCanvas: HTMLCanvasElement | null = null;
  private lastCacheKey = "";
  private lastCssValue = "default";

  constructor(target: HTMLElement) {
    this.target = target;
  }

  apply(action: CursorAction, getSurfacePixels: () => Uint8Array | null): void {
    if (action.kind === "hidden") {
      this.setCss("none", "hidden");
      return;
    }
    if (action.kind === "named") {
      this.setCss(action.shape, `named:${action.shape}`);
      return;
    }

    const bgra = getSurfacePixels();
    if (!bgra || action.width === 0 || action.height === 0) {
      this.setCss("default", "default");
      return;
    }

    const layout = computeCursorLayout(
      action.width,
      action.height,
      action.logical_width,
      action.logical_height,
      action.scale,
      action.hotspot_x,
      action.hotspot_y,
    );
    const hash = fnv1a32(bgra);
    const cacheKey = `surf:${action.width}x${action.height}:${layout.targetWidth}x${layout.targetHeight}@${layout.cssScale}:${layout.hotspotX},${layout.hotspotY}:${hash}`;
    if (cacheKey === this.lastCacheKey) {
      return;
    }

    const srcCanvas = this.srcCanvas ?? (this.srcCanvas = document.createElement("canvas"));
    if (srcCanvas.width !== action.width || srcCanvas.height !== action.height) {
      srcCanvas.width = action.width;
      srcCanvas.height = action.height;
    }
    const srcCtx = srcCanvas.getContext("2d");
    if (!srcCtx) {
      this.setCss("default", "default");
      return;
    }
    const imgData = srcCtx.createImageData(action.width, action.height);
    unpremultiplyBgraToRgba(bgra, imgData.data);
    srcCtx.putImageData(imgData, 0, 0);

    let renderCanvas = srcCanvas;
    if (layout.targetWidth !== action.width || layout.targetHeight !== action.height) {
      const dstCanvas = this.dstCanvas ?? (this.dstCanvas = document.createElement("canvas"));
      if (dstCanvas.width !== layout.targetWidth || dstCanvas.height !== layout.targetHeight) {
        dstCanvas.width = layout.targetWidth;
        dstCanvas.height = layout.targetHeight;
      }
      const dstCtx = dstCanvas.getContext("2d");
      if (dstCtx) {
        dstCtx.clearRect(0, 0, layout.targetWidth, layout.targetHeight);
        dstCtx.imageSmoothingEnabled = true;
        dstCtx.drawImage(srcCanvas, 0, 0, layout.targetWidth, layout.targetHeight);
        renderCanvas = dstCanvas;
      }
    }

    const dataUrl = renderCanvas.toDataURL("image/png");
    const cssVal =
      layout.cssScale > 1
        ? `image-set(url(${dataUrl}) ${layout.cssScale}x) ${layout.hotspotX} ${layout.hotspotY}, default`
        : `url(${dataUrl}) ${layout.hotspotX} ${layout.hotspotY}, default`;
    this.setCss(cssVal, cacheKey);
  }

  private setCss(cssVal: string, cacheKey: string): void {
    if (cacheKey === this.lastCacheKey && cssVal === this.lastCssValue) {
      return;
    }
    this.lastCacheKey = cacheKey;
    this.lastCssValue = cssVal;
    this.target.style.cursor = cssVal;
  }

  reset(): void {
    this.lastCacheKey = "";
    this.lastCssValue = "default";
    this.target.style.cursor = "default";
  }
}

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

import assert from "node:assert/strict";
import { test } from "node:test";

import {
  av1CodecStringForSize,
  av1CodecStringFromObu,
} from "../src/capabilities.js";
import { computeCursorLayout, unpremultiplyBgraToRgba } from "../src/cursor.js";
import {
  DOM_CODE_TO_EVDEV,
  WheelClassifier,
  XKB_MOD_ALT,
  XKB_MOD_CTRL,
  XKB_MOD_LOCK,
  XKB_MOD_MOD2,
  XKB_MOD_MOD5,
  XKB_MOD_SHIFT,
  extractXkbModifiers,
} from "../src/evdev.js";
import { InputCoalescer } from "../src/input_coalescer.js";
import { buildXkbKeymapString } from "../src/keymaps.js";
import {
  computeVideoSubRectUvs,
  packDirtyRectBgra256,
  shouldCollapseDirtyUpload,
} from "../src/renderer.js";
import {
  VideoPlayoutPacer,
  type DecodedVideoOutput,
  type VideoFrameMetadata,
} from "../src/video_decoder.js";

test("av1CodecStringForSize selects spec level for SD, 1080p, 4K, and 8K", () => {
  assert.equal(av1CodecStringForSize(640, 480), "av01.0.04M.08");
  assert.equal(av1CodecStringForSize(1920, 1080), "av01.0.08M.08");
  assert.equal(av1CodecStringForSize(3840, 2160), "av01.0.13M.08");
  assert.equal(av1CodecStringForSize(7680, 4320), "av01.0.16M.08");
});

test("av1CodecStringFromObu extracts seq_level_idx and tier from sequence header OBU", () => {
  // OBU_SEQUENCE_HEADER (type=1 -> (1<<3)|0x02 = 0x0a), size=4, reduced_still=0,
  // timing_present=0, seq_profile=0, seq_level_idx[0]=13 (0x0d << 3 = 0x68), tier=0 (M).
  const obu4k = new Uint8Array([0x0a, 0x04, 0x00, 0x00, 0x00, 13 << 3]);
  assert.equal(av1CodecStringFromObu(obu4k, 1920, 1080), "av01.0.13M.08");

  // High tier bit set (bit 2 -> 0x04) for level 12 (5.0 High).
  const obuHigh = new Uint8Array([0x0a, 0x04, 0x00, 0x00, 0x00, (12 << 3) | 0x04]);
  assert.equal(av1CodecStringFromObu(obuHigh, 1920, 1080), "av01.0.12H.08");

  // Reduced still picture header: seq_profile=0, still=1, reduced=1 (0x18), level=8 (0b01000).
  const obuStill = new Uint8Array([0x0a, 0x03, 0x18 | (8 >> 2), (8 & 0x03) << 6, 0x00]);
  assert.equal(av1CodecStringFromObu(obuStill, 3840, 2160), "av01.0.08M.08");

  // Delta frame (OBU_FRAME = 6) falls back cleanly to coded dimensions.
  const deltaObu = new Uint8Array([0x32, 0x02, 0xaa, 0xbb]);
  assert.equal(av1CodecStringFromObu(deltaObu, 3840, 2160), "av01.0.13M.08");
});

test("extractXkbModifiers maps AltGraph to Mod5 without leaking synthetic Ctrl+Alt", () => {
  const winAltGr = extractXkbModifiers({
    shiftKey: false,
    ctrlKey: true,
    altKey: true,
    metaKey: false,
    getModifierState: (k) => k === "AltGraph" || k === "CapsLock" || k === "NumLock",
  });
  assert.equal(winAltGr.depressed, XKB_MOD_MOD5);
  assert.equal(winAltGr.locked, XKB_MOD_LOCK | XKB_MOD_MOD2);

  const regularCtrlAltShift = extractXkbModifiers({
    shiftKey: true,
    ctrlKey: true,
    altKey: true,
    metaKey: false,
    getModifierState: () => false,
  });
  assert.equal(
    regularCtrlAltShift.depressed,
    XKB_MOD_SHIFT | XKB_MOD_CTRL | XKB_MOD_ALT,
  );
});

test("DOM_CODE_TO_EVDEV covers international, numpad, media, and browser keys", () => {
  assert.equal(DOM_CODE_TO_EVDEV.IntlBackslash, 86);
  assert.equal(DOM_CODE_TO_EVDEV.IntlRo, 89);
  assert.equal(DOM_CODE_TO_EVDEV.IntlYen, 124);
  assert.equal(DOM_CODE_TO_EVDEV.NumpadEqual, 117);
  assert.equal(DOM_CODE_TO_EVDEV.NumpadComma, 121);
  assert.equal(DOM_CODE_TO_EVDEV.MediaPlayPause, 164);
  assert.equal(DOM_CODE_TO_EVDEV.BrowserBack, 158);
  assert.equal(DOM_CODE_TO_EVDEV.BrowserForward, 159);
  assert.equal(DOM_CODE_TO_EVDEV.F24, 194);
});

test("WheelClassifier distinguishes discrete mouse notches from continuous touchpad scroll", () => {
  const wc = new WheelClassifier();

  // Mouse notch: 100px or 120px exact multiple in pixel mode.
  const mouse = wc.classify({ deltaX: 0, deltaY: 120, deltaMode: 0 }, 1000);
  assert.equal(mouse.discrete, true);
  assert.equal(mouse.v120Y, 120);

  // Small touchpad scroll activates continuous mode and debounces a sudden
  // 100px momentum fling within 300 ms so it never falsely flips to discrete.
  const touch1 = wc.classify({ deltaX: 0, deltaY: 7, deltaMode: 0 }, 2000);
  assert.equal(touch1.discrete, false);
  const touchFling = wc.classify({ deltaX: 0, deltaY: 100, deltaMode: 0 }, 2120);
  assert.equal(touchFling.discrete, false);

  // After > 300 ms idle, a 100px notch is classified as discrete again.
  const mouseLater = wc.classify({ deltaX: 0, deltaY: 100, deltaMode: 0 }, 2500);
  assert.equal(mouseLater.discrete, true);
});

test("unpremultiplyBgraToRgba converts premultiplied BGRA to straight RGBA", () => {
  // 50% alpha (a = 128) with premultiplied (B=32, G=64, R=128) -> straight ~(255, 128, 64, 128).
  const bgra = new Uint8Array([
    32, 64, 128, 128, // semi-transparent
    10, 20, 30, 0, // fully transparent -> zeroed
    5, 15, 25, 255, // opaque -> swizzled only
  ]);
  const rgba = unpremultiplyBgraToRgba(bgra);
  assert.equal(rgba[0], 255);
  assert.equal(rgba[1], 128);
  assert.equal(rgba[2], 64);
  assert.equal(rgba[3], 128);
  assert.deepEqual(Array.from(rgba.subarray(4, 8)), [0, 0, 0, 0]);
  assert.deepEqual(Array.from(rgba.subarray(8, 12)), [25, 15, 5, 255]);
});

test("computeCursorLayout preserves HiDPI image-set scale and downscales >128px cursors", () => {
  const hidpi = computeCursorLayout(64, 64, 32, 32, 2, 10, 12);
  assert.equal(hidpi.cssScale, 2);
  assert.equal(hidpi.targetWidth, 64);
  assert.equal(hidpi.hotspotX, 10);
  assert.equal(hidpi.hotspotY, 12);

  const oversized = computeCursorLayout(256, 128, 256, 128, 1, 100, 40);
  assert.equal(oversized.cssScale, 1);
  assert.equal(oversized.targetWidth, 128);
  assert.equal(oversized.targetHeight, 64);
  assert.equal(oversized.hotspotX, 50);
  assert.equal(oversized.hotspotY, 20);
});

test("renderer dirty-rect collapse, 256-byte row pack, and video UV clipping", () => {
  assert.equal(
    shouldCollapseDirtyUpload(100, 100, [{ x: 0, y: 0, w: 10, h: 10 }]),
    false,
  );
  assert.equal(
    shouldCollapseDirtyUpload(100, 100, [{ x: 0, y: 0, w: 100, h: 60 }]),
    true,
  );

  // 4x2 source image; pack 2x2 sub-rect at (1, 0).
  const src = new Uint8Array(4 * 2 * 4);
  src.set([1, 2, 3, 255, 4, 5, 6, 255], 1 * 4); // row 0, x=1..3
  src.set([7, 8, 9, 255, 10, 11, 12, 255], (4 + 1) * 4); // row 1, x=1..3
  const packed = packDirtyRectBgra256(src, 4, 1, 0, 2, 2, new Uint8Array(0));
  assert.equal(packed.bytesPerRow, 256);
  assert.equal(packed.byteLength, 512);
  assert.deepEqual(Array.from(packed.buffer.subarray(0, 8)), [1, 2, 3, 255, 4, 5, 6, 255]);
  assert.deepEqual(Array.from(packed.buffer.subarray(256, 264)), [7, 8, 9, 255, 10, 11, 12, 255]);

  const uv = computeVideoSubRectUvs(
    { bufWidth: 200, bufHeight: 100, dstX: 150, dstY: 50, dstWidth: 100, dstHeight: 100 },
    100,
    100,
  );
  assert.ok(uv);
  assert.equal(uv.dstW, 50);
  assert.equal(uv.dstH, 50);
  assert.equal(uv.u1, 0.5);
  assert.equal(uv.v1, 0.5);
});

test("VideoPlayoutPacer gives 0ms delay on game/LAN and paces jittery WAN video", () => {
  const pacer = new VideoPlayoutPacer();
  let closed = 0;
  const makeOut = (
    contentType: VideoFrameMetadata["contentType"],
    captureTsUs: number,
  ): DecodedVideoOutput => ({
    frame: {
      close() {
        closed += 1;
      },
    } as unknown as VideoFrame,
    meta: {
      clientId: "1",
      surfaceId: "2",
      frameSeq: "1",
      codec: "av1",
      colorSpace: "bt709",
      contentType,
      captureTsUs,
      bufWidth: 1920,
      bufHeight: 1080,
      dstX: 0,
      dstY: 0,
      dstWidth: 1920,
      dstHeight: 1080,
      encodedWidth: 1920,
      encodedHeight: 1080,
      isKeyframe: false,
    },
  });

  // Game content is ALWAYS released immediately even with AV-sync delay set.
  pacer.setAvSyncVideoDelayMs(120);
  assert.ok(pacer.enqueue("1:2", makeOut("game", 100_000), 1000) !== null);

  // LAN steady video (0 ms jitter, 0 ms AV-sync) releases immediately.
  pacer.setAvSyncVideoDelayMs(0);
  assert.ok(pacer.enqueue("1:2", makeOut("video", 100_000), 1000) !== null);
  assert.ok(pacer.enqueue("1:2", makeOut("video", 116_667), 1017) !== null);

  // Sudden WAN burst jitter (~20 ms) holds the video frame and releases on drainReady.
  const held = pacer.enqueue("1:2", makeOut("video", 133_333), 1055);
  assert.equal(held, null);
  assert.equal(pacer.drainReady(1060).length, 0);
  assert.equal(pacer.drainReady(1120).length, 1);
  assert.equal(closed, 0);
});

test("InputCoalescer sums additive motion/axis/relative events and flushes on discrete change", () => {
  const events: string[] = [];
  let flushCount = 0;
  const coalescer = new InputCoalescer({
    emitPointerMotion: (x, y) => events.push(`move:${x},${y}`),
    emitPointerAxis: (x, y, dx, dy, v120X, v120Y, discrete) =>
      events.push(`axis:${x},${y},${dx},${dy},${v120X},${v120Y},${discrete}`),
    emitPointerRelativeMotion: (utime, dx, dy, dxU, dyU) =>
      events.push(`rel:${utime},${dx},${dy},${dxU},${dyU}`),
    onFlushed: () => {
      flushCount += 1;
    },
  });

  coalescer.queueMotion(10, 20);
  coalescer.queueMotion(30, 40);
  coalescer.queueRelativeMotion(100, 2, -3, 2, -3);
  coalescer.queueRelativeMotion(200, 5, 1, 5, 1);
  coalescer.queueAxis(30, 40, 0, 5, 0, 6, false);
  coalescer.queueAxis(30, 40, 0, 7, 0, 8, false);
  // Flipping discrete flushes prior continuous axis immediately.
  coalescer.queueAxis(30, 40, 0, 120, 0, 120, true);
  coalescer.flush();

  assert.deepEqual(events, [
    "move:30,40",
    "rel:200,7,-2,7,-2",
    "axis:30,40,0,12,0,14,false",
    "axis:30,40,0,120,0,120,true",
  ]);
  assert.equal(flushCount, 2);
});

test("buildXkbKeymapString emits valid xkb_keymap blocks for presets", () => {
  const de = buildXkbKeymapString("de");
  assert.ok(de);
  assert.match(de, /xkb_keymap \{/);
  assert.match(de, /pc\+de\+inet\(evdev\)/);
  assert.equal(buildXkbKeymapString("nonexistent"), null);
});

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
import { existsSync, readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import { gzipSync } from "node:zlib";

import {
  AUDIOFWD_MAGIC,
  AudioStreamDecoder,
  HELLO_FLAG_MIC_ENABLED,
  STREAM_MIC,
  STREAM_PLAYBACK,
  encodeAudioClientHandshake,
  encodeAudioPacket,
} from "../src/audio.js";
import {
  LocalPcmRing,
  PiDriftResampler,
  SabPcmRing,
  WebAudioJitterTracker,
  createSabAudioRing,
} from "../src/audio_dsp.js";
import { AvSyncController } from "../src/av_sync.js";
import {
  av1CodecStringForSize,
  av1CodecStringFromObu,
  detectDisplayP3Support,
  h264CodecStringForSize,
  h264CodecStringFromAnnexB,
  h265CodecStringForSize,
  h265CodecStringFromAnnexB,
  videoCodecStringForFrame,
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
  selectCanvasColorSpace,
  shouldCollapseDirtyUpload,
} from "../src/renderer.js";
import {
  TRANSPORT_LANE_BULK,
  TRANSPORT_LANE_INTERACTIVE,
  TRANSPORT_LANE_PRIMARY,
  buildWebTransportOptions,
  buildWebTransportUrl,
  connectDisplayTransport,
} from "../src/transport.js";
import {
  VideoDecoderPool,
  VideoPlayoutPacer,
  buildVideoColorSpace,
  buildVideoDecoderConfig,
  type DecodedVideoOutput,
  type VideoFrameMetadata,
} from "../src/video_decoder.js";
import {
  CMD_COPY_FROM_L1,
  CMD_COPY_RECT,
  CMD_PROMOTE_TO_L1,
  CMD_UPLOAD_CPU_TILE,
  CMD_WGSL_BAND_REPROW,
  CMD_WGSL_PALETTE,
  CMD_WGSL_SOLID,
  VRAM_CMD_MAGIC,
  WGSL_BAND_REPROW_SHADER,
  WGSL_PALETTE_SHADER,
  WGSL_SOLID_SHADER,
  WgslTileDecoder,
  evalWgslBandRepRowCpu,
  evalWgslPaletteCpu,
  evalWgslSolidCpu,
  parseVramCommandStream,
  subgreenFwdRgb,
  subgreenInvBgra,
} from "../src/wgsl_decode.js";
import {
  WORKER_JOB_HEADER_LEN,
  WORKER_RESULT_HEADER_LEN,
  parsePackedWorkerBatch,
  partitionTasksLpt,
} from "../src/worker_pool.js";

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

test("worker_pool parses 28-byte packed jobs and LPT-balances heavy tiles", () => {
  const mkJob = (idx: number, w: number, h: number, payloadLen: number): Uint8Array => {
    const buf = new Uint8Array(WORKER_JOB_HEADER_LEN + payloadLen);
    const dv = new DataView(buf.buffer);
    dv.setUint32(0, idx, true);
    dv.setUint32(4, idx * 8, true);
    dv.setUint32(8, 0, true);
    dv.setUint32(12, w, true);
    dv.setUint32(16, h, true);
    dv.setUint8(20, 0);
    dv.setUint32(24, payloadLen, true);
    return buf;
  };
  const j0 = mkJob(0, 8, 8, 10);
  const j1 = mkJob(1, 8, 8, 200);
  const j2 = mkJob(2, 8, 8, 150);
  const j3 = mkJob(3, 8, 8, 40);
  const batch = new Uint8Array(4 + j0.length + j1.length + j2.length + j3.length);
  new DataView(batch.buffer).setUint32(0, 4, true);
  let pos = 4;
  for (const j of [j0, j1, j2, j3]) {
    batch.set(j, pos);
    pos += j.length;
  }

  const parsed = parsePackedWorkerBatch(batch);
  assert.equal(parsed.count, 4);
  assert.equal(parsed.tasks.length, 4);
  assert.equal(
    parsed.totalOutputBytes,
    4 + 4 * (WORKER_RESULT_HEADER_LEN + 8 * 8 * 4),
  );

  // LPT across 2 workers: worker 0 gets 200+10=210 (or 200+40), worker 1 gets 150+40+10=200.
  const buckets = partitionTasksLpt(parsed.tasks, 2);
  assert.equal(buckets.length, 2);
  const loads = buckets.map((b) => b.reduce((s, t) => s + t.inLen, 0));
  assert.ok(Math.abs(loads[0]! - loads[1]!) <= 30);
});

test("transport builds IPv6 WebTransport URLs, SHA-256 options, and falls back to WebSocket", async () => {
  assert.equal(buildWebTransportUrl("example.com", 4433), "https://example.com:4433/wt");
  assert.equal(buildWebTransportUrl("::1", 4433), "https://[::1]:4433/wt");

  const hashBytes = new Uint8Array(32).fill(0xab);
  const hashB64 = btoa(String.fromCharCode(...hashBytes));
  const opts = buildWebTransportOptions(hashB64);
  assert.equal(opts.serverCertificateHashes?.length, 1);
  assert.equal(opts.serverCertificateHashes?.[0]?.algorithm, "sha-256");

  // Invalid hash length throws.
  assert.throws(() => buildWebTransportOptions(btoa("short")));

  // Mock a WebTransport that writes 3 lane prefixes cleanly.
  const writtenPrefixes: number[] = [];
  class MockWebTransport {
    readonly ready = Promise.resolve();
    readonly closed = new Promise<{ closeCode?: number; reason?: string }>(() => {});
    readonly datagrams = {
      readable: new ReadableStream<Uint8Array>({ start() {} }),
      writable: new WritableStream<Uint8Array>({ write() {} }),
      maxDatagramSize: 1200,
    };
    async createBidirectionalStream(): Promise<WebTransportBidirectionalStream> {
      return {
        readable: new ReadableStream<Uint8Array>({ start() {} }),
        writable: new WritableStream<Uint8Array>({
          write(chunk) {
            if (chunk.byteLength === 1) {
              writtenPrefixes.push(chunk[0]!);
            }
          },
        }),
      };
    }
    close(): void {}
  }

  const wtTransport = await connectDisplayTransport(
    {
      wprsd_connected: true,
      surface_count: 0,
      wtPort: 8443,
      wtCertHash: hashB64,
    },
    { onLaneBytes: () => {}, onClose: () => {}, onError: () => {} },
    {
      wtCtor: MockWebTransport as unknown as typeof WebTransport,
      hostname: "127.0.0.1",
      isSecureContext: true,
    },
  );
  assert.equal(wtTransport.kind, "webtransport");
  assert.equal(wtTransport.multiLane, true);
  assert.deepEqual(
    [...writtenPrefixes].sort((a, b) => a - b),
    [TRANSPORT_LANE_PRIMARY, TRANSPORT_LANE_INTERACTIVE, TRANSPORT_LANE_BULK],
  );
  wtTransport.close();

  // Failing WebTransport falls back transparently to WebSocket.
  class FailingWebTransport {
    readonly ready = Promise.reject(new Error("UDP blocked"));
    readonly closed = Promise.resolve({});
    readonly datagrams = {
      readable: new ReadableStream<Uint8Array>({ start() {} }),
      writable: new WritableStream<Uint8Array>({ write() {} }),
    };
    createBidirectionalStream(): Promise<WebTransportBidirectionalStream> {
      return Promise.reject(new Error("closed"));
    }
    close(): void {}
  }
  const fakeWs = {
    readyState: 1, // OPEN
    binaryType: "arraybuffer",
    bufferedAmount: 0,
    addEventListener() {},
    removeEventListener() {},
    send() {},
    close() {},
  } as unknown as WebSocket;
  // Set globalThis.WebSocket.OPEN if not present in Node.
  const prevWs = (globalThis as { WebSocket?: unknown }).WebSocket;
  if (!prevWs) {
    (globalThis as { WebSocket?: unknown }).WebSocket = { OPEN: 1 };
  }
  try {
    const fallback = await connectDisplayTransport(
      { wprsd_connected: true, surface_count: 0, wtPort: 8443 },
      { onLaneBytes: () => {}, onClose: () => {}, onError: () => {} },
      {
        wtCtor: FailingWebTransport as unknown as typeof WebTransport,
        wsFactory: () => fakeWs,
        wsUrl: "wss://127.0.0.1:8443/ws",
        hostname: "127.0.0.1",
        isSecureContext: true,
      },
    );
    assert.equal(fallback.kind, "websocket");
    assert.equal(fallback.multiLane, false);
    fallback.close();
  } finally {
    if (!prevWs) {
      delete (globalThis as { WebSocket?: unknown }).WebSocket;
    }
  }
});

test("audio protocol encodes mic handshake/packets and strictly validates ClockSync/Ping/Error", () => {
  const hs = encodeAudioClientHandshake({ micEnabled: true });
  const hsView = new DataView(hs.buffer);
  assert.equal(hsView.getUint16(AUDIOFWD_MAGIC.byteLength + 3, false), HELLO_FLAG_MIC_ENABLED);

  const micPkt = encodeAudioPacket(STREAM_MIC, 42, 960n, new Uint8Array([0xfc, 0x01, 0x02]));
  const dec = new AudioStreamDecoder(false);
  const parsed = dec.feed(micPkt);
  assert.equal(parsed.length, 1);
  assert.equal(parsed[0]?.type, "audio_packet");
  if (parsed[0]?.type === "audio_packet") {
    assert.equal(parsed[0].streamId, STREAM_MIC);
    assert.equal(parsed[0].seq, 42);
    assert.equal(parsed[0].timestampSamples, 960n);
  }

  // Valid 17-byte ClockSync frame.
  const csFrame = new Uint8Array(3 + 17);
  const csView = new DataView(csFrame.buffer);
  csView.setUint8(0, 0x08);
  csView.setUint16(1, 17, false);
  csView.setUint8(3, STREAM_PLAYBACK);
  csView.setBigUint64(4, 48000n, false);
  csView.setBigUint64(12, 1_500_000n, false);
  const csOut = dec.feed(csFrame);
  assert.equal(csOut.length, 1);
  assert.equal(csOut[0]?.type, "clock_sync");
  if (csOut[0]?.type === "clock_sync") {
    assert.equal(csOut[0].monotonicUs, 1_500_000n);
  }

  // Strict validation rejects non-empty Ping and >256-byte Error (`35.12.A`).
  assert.throws(() => new AudioStreamDecoder(false).feed(new Uint8Array([0x05, 0x00, 0x01, 0x00])));
  const bigErr = new Uint8Array(3 + 257);
  bigErr[0] = 0x07;
  new DataView(bigErr.buffer).setUint16(1, 257, false);
  assert.throws(() => new AudioStreamDecoder(false).feed(bigErr));
});

test("audio_dsp SAB ring, jitter tracker, PI drift resampler, and clickless fade", () => {
  const sab = createSabAudioRing(48000, 2);
  const ring = new SabPcmRing(sab, 2);
  const input = new Float32Array(2000 * 2);
  for (let i = 0; i < 2000; i++) {
    input[i * 2] = 0.5;
    input[i * 2 + 1] = -0.5;
  }
  assert.equal(ring.pushInterleaved(input), 2000);
  assert.equal(ring.availableFrames(), 2000);

  // Jitter tracker detects gap, drops late, and resets cleanly on silence.
  const jt = new WebAudioJitterTracker();
  assert.equal(jt.onPacket(10, 20).action, "accept");
  assert.equal(jt.onPacket(9, 20).action, "drop_late");
  const gap = jt.onPacket(13, 20);
  assert.equal(gap.action, "gap_conceal");
  assert.equal(gap.missingFrames, 2);
  assert.ok(gap.targetMs > 60);
  jt.onSilence();
  assert.ok(jt.effectiveTargetMs() <= 60);

  // PI drift resampler ramps cleanly from 0 (fade-in), steers ratio within [0.995, 1.005],
  // and fades smoothly toward 0 on underrun (no step click).
  const local = new LocalPcmRing(2);
  local.pushInterleaved(input);
  const resampler = new PiDriftResampler(2, 48000);
  const outL = new Float32Array(128);
  const outR = new Float32Array(128);
  resampler.renderQuantum([outL, outR], local.availableFrames(), 1000, (f) => local.popFrame(f));
  assert.ok(resampler.ratio >= PiDriftResampler.MIN_RATIO);
  assert.ok(resampler.ratio <= PiDriftResampler.MAX_RATIO);
  // First rendered sample starts near 0 (clickless fade-in) and rises smoothly.
  assert.ok(Math.abs(outL[0]!) < 0.05);
  assert.ok(outL[127]! > outL[0]!);
  // Drain to underrun and verify fade-out never jumps abruptly.
  for (let k = 0; k < 25; k++) {
    resampler.renderQuantum([outL, outR], local.availableFrames(), 1000, (f) => local.popFrame(f));
  }
  assert.ok(Math.abs(outL[127]!) < 0.05);
});

test("AvSyncController cancels arbitrary Delta_clock and enforces asymmetric Game vs Video policy", () => {
  const sync = new AvSyncController();
  // Arbitrary huge clock offset: localNowMs = 5_000 ms, remote CLOCK_MONOTONIC = 9_000_000_000 us.
  const remoteBaseUs = 9_000_000_000n;
  const localNowMs = 5000;

  // Scenario 1: Bluetooth A2DP (+200 ms late audio) on `game` -> video delay MUST stay 0 ms!
  sync.recordVideoPresent(localNowMs, Number(remoteBaseUs) - 30_000, "game"); // L_V = 30 ms
  sync.recordAudioClockSync(0n, remoteBaseUs - 30_000n, 48000);
  sync.recordAudioPacket(localNowMs, 0n, 30, 170); // L_A = 30 + 30 + 170 = 230 ms => skew = +200 ms
  const gamePolicy = sync.evaluate(localNowMs);
  assert.equal(gamePolicy.videoDelayMs, 0);
  assert.equal(gamePolicy.audioExtraTargetMs, 0);
  assert.ok(gamePolicy.skewMs !== null && Math.abs(gamePolicy.skewMs - 200) < 1);

  // Scenario 2: Same +200 ms Bluetooth skew on `video` -> slewed video delay caps at 150 ms.
  sync.recordVideoPresent(localNowMs + 16, Number(remoteBaseUs) - 14_000, "video");
  const videoPolicy = sync.evaluate(localNowMs + 16);
  assert.equal(videoPolicy.videoDelayMs, 150);

  // Scenario 3: WAN early audio (-90 ms) on `game` -> video delay 0 ms, audio glides +80 ms.
  const syncEarly = new AvSyncController();
  syncEarly.recordVideoPresent(localNowMs, Number(remoteBaseUs) - 140_000, "game"); // L_V = 140 ms
  syncEarly.recordAudioClockSync(0n, remoteBaseUs - 20_000n, 48000);
  syncEarly.recordAudioPacket(localNowMs, 0n, 20, 10); // L_A = 50 ms => skew = -90 ms
  const earlyPolicy = syncEarly.evaluate(localNowMs);
  assert.equal(earlyPolicy.videoDelayMs, 0);
  assert.equal(earlyPolicy.audioExtraTargetMs, 80);

  // Scenario 4: Stale post-hiccup audio (> 200 ms behind live video) is shed immediately.
  assert.equal(sync.shouldShedStaleAudio(0n, localNowMs + 20), false);
  const staleSync = new AvSyncController();
  staleSync.recordVideoPresent(localNowMs, Number(remoteBaseUs), "video");
  staleSync.recordAudioClockSync(48000n, remoteBaseUs, 48000);
  // Packet 14400 samples (300 ms) behind live video anchor is shed.
  assert.equal(staleSync.shouldShedStaleAudio(48000n - 14400n, localNowMs), true);
  assert.equal(staleSync.shouldShedStaleAudio(48000n - 4800n, localNowMs), false);
});

test("parseVramCommandStream roundtrips all 7 VRAM opcodes and rejects malformed headers", () => {
  // Build a binary stream matching `vram_l1.rs` containing all 7 opcodes.
  const chunks: number[] = [];
  const pushU16 = (v: number): void => {
    chunks.push(v & 0xff, (v >>> 8) & 0xff);
  };
  const pushU32 = (v: number): void => {
    chunks.push(v & 0xff, (v >>> 8) & 0xff, (v >>> 16) & 0xff, (v >>> 24) & 0xff);
  };
  // Header: magic + count = 7
  pushU32(VRAM_CMD_MAGIC);
  pushU32(7);
  // 1. CopyRect
  chunks.push(CMD_COPY_RECT, 0, 0, 0);
  pushU16(4);
  pushU16(8);
  pushU16(12);
  pushU16(16);
  pushU16(32);
  pushU16(24);
  // 2. CopyFromL1
  chunks.push(CMD_COPY_FROM_L1, 0);
  pushU16(515);
  pushU16(0);
  pushU16(0);
  pushU16(256);
  pushU16(0);
  pushU16(128);
  pushU16(128);
  // 3. UploadCpuTile (2x1 = 8 B)
  chunks.push(CMD_UPLOAD_CPU_TILE, 0, 0, 0);
  pushU16(0);
  pushU16(0);
  pushU16(2);
  pushU16(1);
  pushU32(8);
  chunks.push(1, 2, 3, 255, 4, 5, 6, 255);
  // 4. PromoteToL1
  chunks.push(CMD_PROMOTE_TO_L1, 0);
  pushU16(7);
  pushU16(0);
  pushU16(0);
  pushU16(256);
  pushU16(256);
  // 5. WgslSolid
  chunks.push(CMD_WGSL_SOLID, 0, 0, 0, 10, 20, 30, 255);
  pushU16(0);
  pushU16(0);
  pushU16(4);
  pushU16(4);
  // 6. WgslPalette (2-bpp, 4x2 = 8 px -> 2 bytes, 3 colors)
  chunks.push(CMD_WGSL_PALETTE, 2, 0, 0);
  pushU16(4);
  pushU16(0);
  pushU16(4);
  pushU16(2);
  pushU16(3);
  chunks.push(0, 0);
  pushU32(2);
  chunks.push(1, 2, 3, 255, 4, 5, 6, 255, 7, 8, 9, 255);
  chunks.push(0b00_10_01_00, 0b01_00_10_01);
  // 7. WgslBandRepRow (2x2 template+repeat, stateless)
  chunks.push(CMD_WGSL_BAND_REPROW, 0, 0, 0, 0, 0, 0, 255);
  pushU16(0);
  pushU16(4);
  pushU16(2);
  pushU16(2);
  pushU16(0);
  chunks.push(0, 0);
  pushU32(0);
  pushU32(6);
  pushU32(0); // row 0 -> tmpl off 0
  pushU32(0); // row 1 -> tmpl off 0
  const sg0 = subgreenFwdRgb(11, 22, 33);
  const sg1 = subgreenFwdRgb(44, 55, 66);
  chunks.push(sg0[0], sg0[1], sg0[2], sg1[0], sg1[1], sg1[2]);

  const parsed = parseVramCommandStream(new Uint8Array(chunks));
  assert.equal(parsed.length, 7);
  assert.equal(parsed[0]?.op, CMD_COPY_RECT);
  assert.equal(parsed[1]?.op, CMD_COPY_FROM_L1);
  if (parsed[1]?.op === CMD_COPY_FROM_L1) {
    assert.equal(parsed[1].atlasSlot, 515);
  }
  assert.equal(parsed[2]?.op, CMD_UPLOAD_CPU_TILE);
  assert.equal(parsed[3]?.op, CMD_PROMOTE_TO_L1);
  assert.equal(parsed[4]?.op, CMD_WGSL_SOLID);
  assert.equal(parsed[5]?.op, CMD_WGSL_PALETTE);
  assert.equal(parsed[6]?.op, CMD_WGSL_BAND_REPROW);

  // Reject bad magic and truncated stream.
  assert.throws(() => parseVramCommandStream(new Uint8Array([0, 0, 0, 0, 0, 0, 0, 0])));
  assert.throws(() => parseVramCommandStream(new Uint8Array(chunks.slice(0, -1))));
});

test("WGSL CPU reference evaluators match Solid, Palette (1/2/4/8 bpp), and BandRepRow (stateless & SubBg)", () => {
  // 1. Solid
  const surf = new Uint8Array(8 * 8 * 4);
  evalWgslSolidCpu(
    { op: CMD_WGSL_SOLID, bgra: [15, 25, 35, 255], dstX: 2, dstY: 1, w: 3, h: 2 },
    surf,
    8,
  );
  assert.deepEqual(Array.from(surf.subarray((1 * 8 + 2) * 4, (1 * 8 + 3) * 4)), [15, 25, 35, 255]);
  assert.deepEqual(Array.from(surf.subarray(0, 4)), [0, 0, 0, 0]);

  // 2. Palette 1/2/4/8 bpp LSB-first packing
  for (const bpp of [1, 2, 4, 8] as const) {
    const nColors = bpp === 1 ? 2 : bpp === 2 ? 4 : bpp === 4 ? 16 : 32;
    const pal = new Uint8Array(nColors * 4);
    for (let c = 0; c < nColors; c++) {
      pal[c * 4] = c * 5;
      pal[c * 4 + 1] = c * 3 + 1;
      pal[c * 4 + 2] = c * 7 + 2;
      pal[c * 4 + 3] = c % 2 === 0 ? 255 : 128;
    }
    const w = 5;
    const h = 3;
    const nPx = w * h;
    const packedLen =
      bpp === 1
        ? Math.ceil(nPx / 8)
        : bpp === 2
          ? Math.ceil(nPx / 4)
          : bpp === 4
            ? Math.ceil(nPx / 2)
            : nPx;
    const packed = new Uint8Array(packedLen);
    for (let i = 0; i < nPx; i++) {
      const idx = i % nColors;
      if (bpp === 1) packed[i >> 3]! |= idx << (i & 7);
      else if (bpp === 2) packed[i >> 2]! |= idx << ((i & 3) * 2);
      else if (bpp === 4) packed[i >> 1]! |= idx << ((i & 1) * 4);
      else packed[i] = idx;
    }
    const out = new Uint8Array(nPx * 4);
    evalWgslPaletteCpu(
      {
        op: CMD_WGSL_PALETTE,
        bpp,
        dstX: 0,
        dstY: 0,
        w,
        h,
        palCount: nColors,
        paletteBgra: pal,
        packedIndices: packed,
      },
      out,
      w,
    );
    for (let i = 0; i < nPx; i++) {
      const c = i % nColors;
      assert.deepEqual(Array.from(out.subarray(i * 4, i * 4 + 4)), [
        pal[c * 4]!,
        pal[c * 4 + 1]!,
        pal[c * 4 + 2]!,
        pal[c * 4 + 3]!,
      ]);
    }
  }

  // 3. BandRepRow (SubBg dict mode: row 0 template, row 1 small _SC band with 1 active col + 1 blank col)
  const dictBg: readonly [number, number, number] = [30, 34, 42];
  const dictSg = subgreenFwdRgb(dictBg[0], dictBg[1], dictBg[2]);
  const rowDesc = new Uint32Array([0, (2 << 30) | (0 << 8) | 0]);
  const bandHdrs = new Uint32Array([0, 0, 6, 1]); // tmplOff=0, colRankOff=0, dataOff=6, padH=1
  const colRanks = new Uint16Array([0xffff, 0]); // x=0 blank, x=1 active rank 0
  const stream = new Uint8Array([
    1, 2, 3, // tmpl x=0 delta
    4, 5, 6, // tmpl x=1 delta
    10, 20, 30, // active col rank=0 k=0 delta
  ]);
  const bandOut = new Uint8Array(2 * 2 * 4);
  evalWgslBandRepRowCpu(
    {
      op: CMD_WGSL_BAND_REPROW,
      subBg: true,
      solidRgb: dictBg,
      dstX: 0,
      dstY: 0,
      w: 2,
      h: 2,
      nBands: 1,
      rowDescBytes: new Uint8Array(rowDesc.buffer),
      bandHeaderBytes: new Uint8Array(bandHdrs.buffer),
      colRankBytes: new Uint8Array(colRanks.buffer),
      streamBytes: stream,
    },
    bandOut,
    2,
  );
  const expRow0Col0 = subgreenInvBgra(
    (1 + dictSg[0]) & 0xff,
    (2 + dictSg[1]) & 0xff,
    (3 + dictSg[2]) & 0xff,
  );
  const expRow1Col1 = subgreenInvBgra(
    (10 + dictSg[0]) & 0xff,
    (20 + dictSg[1]) & 0xff,
    (30 + dictSg[2]) & 0xff,
  );
  assert.deepEqual(Array.from(bandOut.subarray(0, 4)), Array.from(expRow0Col0));
  // Row 1 col 0 is blank -> equals row 0 template col 0!
  assert.deepEqual(Array.from(bandOut.subarray(8, 12)), Array.from(expRow0Col0));
  // Row 1 col 1 is active -> SubBg dictSg + delta [10,20,30].
  assert.deepEqual(Array.from(bandOut.subarray(12, 16)), Array.from(expRow1Col1));
});

test("WGSL compute shader sources and WgslTileDecoder arena dispatch contract", () => {
  for (const src of [WGSL_SOLID_SHADER, WGSL_PALETTE_SHADER, WGSL_BAND_REPROW_SHADER]) {
    assert.ok(src.includes("texture_storage_2d<bgra8unorm, write>"));
    assert.ok(src.includes("@compute @workgroup_size(16, 16)"));
    assert.ok(src.includes("textureStore(dstTex"));
  }

  // Device without bgra8unorm-storage cleanly returns null (CPU fallback).
  const noStorageDev = {
    features: new Set<string>(),
    createComputePipeline: () => ({ getBindGroupLayout: () => ({}) }),
  } as unknown as GPUDevice;
  assert.equal(WgslTileDecoder.tryCreate(noStorageDev), null);

  // Device WITH bgra8unorm-storage stages multiple dispatches with 256B-aligned offsets.
  const prevGpuBufferUsage = (globalThis as { GPUBufferUsage?: unknown }).GPUBufferUsage;
  (globalThis as { GPUBufferUsage?: unknown }).GPUBufferUsage = {
    COPY_DST: 0x08,
    UNIFORM: 0x40,
    STORAGE: 0x80,
  };
  const dispatches: Array<[number, number]> = [];
  const uniformOffsets: number[] = [];
  let writeBufCalls = 0;
  const mockDev = {
    features: new Set(["bgra8unorm-storage"]),
    queue: {
      writeBuffer: () => {
        writeBufCalls += 1;
      },
    },
    createShaderModule: () => ({}),
    createComputePipeline: () => ({ getBindGroupLayout: () => ({}) }),
    createBuffer: () => ({ destroy: () => {} }),
    createBindGroup: (desc: { entries: Array<{ binding: number; resource: { offset?: number } }> }) => {
      const off = desc.entries[0]?.resource?.offset;
      if (typeof off === "number") {
        uniformOffsets.push(off);
      }
      return {};
    },
  } as unknown as GPUDevice;
  const mockEncoder = {
    beginComputePass: () => ({
      setPipeline: () => {},
      setBindGroup: () => {},
      dispatchWorkgroups: (x: number, y = 1) => {
        dispatches.push([x, y]);
      },
      end: () => {},
    }),
  } as unknown as GPUCommandEncoder;
  try {
    const decoder = WgslTileDecoder.tryCreate(mockDev);
    assert.ok(decoder !== null);
    decoder.beginBatch();
    decoder.stageSolid({ op: CMD_WGSL_SOLID, bgra: [1, 2, 3, 255], dstX: 0, dstY: 0, w: 32, h: 16 });
    decoder.stageSolid({ op: CMD_WGSL_SOLID, bgra: [4, 5, 6, 255], dstX: 32, dstY: 0, w: 17, h: 33 });
    decoder.flushIntoEncoder(mockEncoder, {});
    assert.deepEqual(dispatches, [
      [2, 1],
      [2, 3],
    ]);
    assert.deepEqual(uniformOffsets, [0, 256]);
    assert.equal(writeBufCalls, 1);
    decoder.dispose();
  } finally {
    if (prevGpuBufferUsage === undefined) {
      delete (globalThis as { GPUBufferUsage?: unknown }).GPUBufferUsage;
    } else {
      (globalThis as { GPUBufferUsage?: unknown }).GPUBufferUsage = prevGpuBufferUsage;
    }
  }
});

test("H.264/H.265 WebCodecs Annex-B codec strings, sRGB colorSpace, and decoder codec switching", () => {
  // H.264 SPS parsing (Main 4d 40 1e and High 64 00 28) + fallback.
  const h264MainSps = new Uint8Array([0x00, 0x00, 0x00, 0x01, 0x67, 0x4d, 0x40, 0x1e, 0xda]);
  assert.equal(h264CodecStringFromAnnexB(h264MainSps, 128, 128), "avc1.4d401e");
  const h264HighSps = new Uint8Array([0x00, 0x00, 0x01, 0x67, 0x64, 0x00, 0x28, 0xac]);
  assert.equal(h264CodecStringFromAnnexB(h264HighSps, 1920, 1080), "avc1.640028");
  assert.equal(
    h264CodecStringFromAnnexB(new Uint8Array([0x00, 0x00, 0x01, 0x41]), 1920, 1080),
    h264CodecStringForSize(1920, 1080),
  );

  // H.265 SPS parsing (Main profile 1, level 1.0/30 = 0x1e, progressive/frame-only constraint 0x90).
  const h265Sps = new Uint8Array([
    0x00, 0x00, 0x00, 0x01, 0x42, 0x01, 0x01, 0x01,
    0x60, 0x00, 0x00, 0x03, 0x00, 0x90, 0x00, 0x00,
    0x03, 0x00, 0x00, 0x03, 0x00, 0x1e, 0xa0,
  ]);
  assert.equal(h265CodecStringFromAnnexB(h265Sps, 128, 128, "hvc1"), "hvc1.1.6.L30.90");
  assert.equal(h265CodecStringFromAnnexB(h265Sps, 128, 128, "hev1"), "hev1.1.6.L30.90");
  assert.equal(
    videoCodecStringForFrame(
      "h265",
      new Uint8Array([0x00, 0x00, 0x01, 0x02, 0x01]),
      1920,
      1080,
      "hev1",
    ),
    h265CodecStringForSize(1920, 1080, "hev1"),
  );

  // sRGB transfer (`iec61966-2-1`, `35.10.A`) + Annex-B config fields (`9c`).
  assert.deepEqual(buildVideoColorSpace("bt709_full"), {
    primaries: "bt709",
    transfer: "iec61966-2-1",
    matrix: "bt709",
    fullRange: true,
  });
  assert.deepEqual(buildVideoColorSpace("bt709_limited"), {
    primaries: "bt709",
    transfer: "iec61966-2-1",
    matrix: "bt709",
    fullRange: false,
  });
  const h264Cfg = buildVideoDecoderConfig("h264", "avc1.4d4028", 1920, 1080, "bt709_full");
  assert.deepEqual(h264Cfg.avc, { format: "annexb" });
  assert.equal(h264Cfg.hevc, undefined);
  const h265Cfg = buildVideoDecoderConfig("h265", "hvc1.1.6.L120.B0", 1920, 1080, "bt709_limited");
  assert.deepEqual(h265Cfg.hevc, { format: "annexb" });
  assert.equal(h265Cfg.avc, undefined);

  // `SM1` visible-rect crop trims coded macroblock padding (1920x1088 -> 1920x1080).
  const cropped = computeVideoSubRectUvs(
    {
      bufWidth: 1920,
      bufHeight: 1080,
      dstX: 0,
      dstY: 0,
      dstWidth: 1920,
      dstHeight: 1080,
      encodedWidth: 1920,
      encodedHeight: 1080,
    },
    1920,
    1088,
  );
  assert.ok(cropped !== null);
  assert.equal(cropped.u1, 1.0);
  assert.ok(Math.abs(cropped.v1 - 1080 / 1088) < 1e-6);

  // `VideoDecoderPool` recreates `VideoDecoder` when switching codec family (`9c`).
  const prevVD = (globalThis as { VideoDecoder?: unknown }).VideoDecoder;
  const prevChunk = (globalThis as { EncodedVideoChunk?: unknown }).EncodedVideoChunk;
  const configured: VideoDecoderConfig[] = [];
  let closedCount = 0;
  class MockVideoDecoder {
    state = "unconfigured";
    decodeQueueSize = 0;
    configure(cfg: VideoDecoderConfig): void {
      configured.push(cfg);
      this.state = "configured";
    }
    decode(_chunk: unknown): void {}
    reset(): void {
      this.state = "unconfigured";
    }
    close(): void {
      this.state = "closed";
      closedCount += 1;
    }
  }
  class MockEncodedVideoChunk {
    readonly init: unknown;
    constructor(init: unknown) {
      this.init = init;
    }
  }
  (globalThis as { VideoDecoder?: unknown }).VideoDecoder = MockVideoDecoder;
  (globalThis as { EncodedVideoChunk?: unknown }).EncodedVideoChunk = MockEncodedVideoChunk;
  try {
    const dropped: string[] = [];
    const keyframeReqs: string[] = [];
    const pool = new VideoDecoderPool({
      onFrame: () => {},
      onFrameDecodedAck: () => {},
      onDroppedFrame: (seq) => dropped.push(seq),
      onRequestKeyframe: (cid, sid) => keyframeReqs.push(`${cid}:${sid}`),
    });
    const baseMeta = {
      clientId: "1",
      surfaceId: "2",
      frameSeq: "1",
      codec: "h264",
      colorSpace: "bt709_full",
      contentType: "none" as const,
      captureTsUs: 1000,
      bufWidth: 128,
      bufHeight: 128,
      dstX: 0,
      dstY: 0,
      dstWidth: 128,
      dstHeight: 128,
      encodedWidth: 128,
      encodedHeight: 128,
      isKeyframe: true,
    };
    pool.decode("1:2", baseMeta, h264MainSps);
    assert.equal(configured.length, 1);
    assert.equal(configured[0]!.codec, "avc1.4d401e");
    assert.deepEqual(configured[0]!.avc, { format: "annexb" });

    // Switching to H.265 on a delta frame must drop + request keyframe without recreating yet.
    pool.decode("1:2", { ...baseMeta, frameSeq: "2", codec: "h265", isKeyframe: false }, h265Sps);
    assert.deepEqual(dropped, ["2"]);
    assert.deepEqual(keyframeReqs, ["1:2"]);
    assert.equal(closedCount, 0);

    // Switching to H.265 on a keyframe closes the H.264 decoder and creates a fresh HEVC decoder.
    pool.decode("1:2", { ...baseMeta, frameSeq: "3", codec: "h265", isKeyframe: true }, h265Sps);
    assert.equal(closedCount, 1);
    assert.equal(configured.length, 2);
    assert.equal(configured[1]!.codec, "hvc1.1.6.L30.90");
    assert.deepEqual(configured[1]!.hevc, { format: "annexb" });
    pool.closeAll();
  } finally {
    if (prevVD === undefined) {
      delete (globalThis as { VideoDecoder?: unknown }).VideoDecoder;
    } else {
      (globalThis as { VideoDecoder?: unknown }).VideoDecoder = prevVD;
    }
    if (prevChunk === undefined) {
      delete (globalThis as { EncodedVideoChunk?: unknown }).EncodedVideoChunk;
    } else {
      (globalThis as { EncodedVideoChunk?: unknown }).EncodedVideoChunk = prevChunk;
    }
  }
});

test("Display-P3 SDR canvas color-space selection and capability detection (CM4)", () => {
  const srgbLayer = {
    client_id: "1",
    surface_id: "10",
    x: 0,
    y: 0,
    width: 800,
    height: 600,
    buf_width: 800,
    buf_height: 600,
    opaque: true,
    alpha_multiplier: 1,
    is_popup: false,
    u0: 0,
    v0: 0,
    u1: 1,
    v1: 1,
    transform: 0,
    color_space: "srgb" as const,
  };
  const p3Layer = {
    ...srgbLayer,
    surface_id: "20",
    color_space: "display-p3" as const,
  };

  assert.equal(selectCanvasColorSpace([srgbLayer], true), "srgb");
  assert.equal(selectCanvasColorSpace([p3Layer], false), "srgb");
  assert.equal(selectCanvasColorSpace([srgbLayer, p3Layer], true), "display-p3");
  assert.equal(selectCanvasColorSpace([], true), "srgb");

  // In Node without `globalThis.matchMedia`, `detectDisplayP3Support()` safely returns false.
  assert.equal(detectDisplayP3Support(), false);

  const prevMatchMedia = (globalThis as { matchMedia?: unknown }).matchMedia;
  (globalThis as { matchMedia?: unknown }).matchMedia = (query: string) => ({
    matches: query === "(color-gamut: p3)",
  });
  try {
    assert.equal(detectDisplayP3Support(), true);
  } finally {
    if (prevMatchMedia === undefined) {
      delete (globalThis as { matchMedia?: unknown }).matchMedia;
    } else {
      (globalThis as { matchMedia?: unknown }).matchMedia = prevMatchMedia;
    }
  }
});

test("wprsc_web.wasm size budget, 16B allocator alignment, and Zstd customMem smoke check", async () => {
  const testDir = dirname(fileURLToPath(import.meta.url));
  const candidates: string[] = [];
  if (process.env.WPRS_WEB_WASM) {
    candidates.push(process.env.WPRS_WEB_WASM);
  }
  if (process.env.WPRS_WEB_DIST_DIR) {
    candidates.push(resolve(process.env.WPRS_WEB_DIST_DIR, "wprsc_web.wasm"));
  }
  candidates.push(
    resolve(testDir, "../../wprsc-web-dist/wprsc_web.wasm"),
    resolve(testDir, "../dist/wprsc_web.wasm"),
    resolve(process.cwd(), "crates/wprsc-web/web/dist/wprsc_web.wasm"),
    resolve(process.cwd(), "target/wasm32-unknown-unknown/wasm-release/wprsc_web.wasm"),
  );
  const wasmPath = candidates.find((p) => existsSync(p));
  if (!wasmPath) {
    // Skip cleanly when running pure-TS tests without a compiled wasm bundle.
    return;
  }

  const wasmBytes = readFileSync(wasmPath);
  const gzipBytes = gzipSync(wasmBytes, { level: 9 });
  const MAX_RAW_BYTES = 2 * 1024 * 1024; // 2.0 MiB
  const MAX_GZIP_BYTES = 700 * 1024; // 700 KiB
  assert.ok(
    wasmBytes.byteLength > 0 && wasmBytes.byteLength <= MAX_RAW_BYTES,
    `wprsc_web.wasm raw size ${wasmBytes.byteLength} B exceeds ${MAX_RAW_BYTES} B`,
  );
  assert.ok(
    gzipBytes.byteLength > 0 && gzipBytes.byteLength <= MAX_GZIP_BYTES,
    `wprsc_web.wasm gzip-9 size ${gzipBytes.byteLength} B exceeds ${MAX_GZIP_BYTES} B`,
  );

  interface WprscWebExports {
    memory: WebAssembly.Memory;
    wprsc_web_alloc(size: number): number;
    wprsc_web_dealloc(ptr: number, size: number): void;
    wprsc_web_client_new(cfgPtr: number, cfgLen: number): number;
    wprsc_web_client_free(handle: number): void;
    wprsc_web_worker_new(): number;
    wprsc_web_worker_free(handle: number): void;
  }

  const instantiated = await WebAssembly.instantiate(new Uint8Array(wasmBytes), {});
  const exports = instantiated.instance.exports as unknown as WprscWebExports;
  assert.ok(exports.memory instanceof WebAssembly.Memory);

  const allocSizes = [1, 3, 4, 7, 8, 15, 16, 17, 64, 4096];
  const ptrs: Array<[number, number]> = [];
  for (const sz of allocSizes) {
    const ptr = exports.wprsc_web_alloc(sz) >>> 0;
    assert.ok(ptr !== 0, `wprsc_web_alloc(${sz}) returned null`);
    assert.equal(ptr & 15, 0, `wprsc_web_alloc(${sz}) returned unaligned ptr 0x${ptr.toString(16)}`);
    ptrs.push([ptr, sz]);
  }
  for (const [ptr, sz] of ptrs) {
    exports.wprsc_web_dealloc(ptr, sz);
  }

  // Creating client and worker contexts exercises `speshka::zstd_alloc`'s 16B
  // `ZSTD_customMem` (`ZSTD_createDCtx_advanced`) on live wasm32 linear memory.
  const client = exports.wprsc_web_client_new(0, 0) >>> 0;
  assert.ok(client !== 0, "wprsc_web_client_new returned null");
  const worker = exports.wprsc_web_worker_new() >>> 0;
  assert.ok(worker !== 0, "wprsc_web_worker_new returned null");
  exports.wprsc_web_worker_free(worker);
  exports.wprsc_web_client_free(client);
});

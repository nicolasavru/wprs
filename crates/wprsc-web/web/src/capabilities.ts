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

import type { BrowserCapabilities } from "./types.js";

/** Default display refresh rate in millihertz (`60 Hz`). */
export const DEFAULT_REFRESH_RATE_MHZ = 60_000;

const STANDARD_REFRESH_RATES_HZ = [60, 75, 90, 120, 144, 165, 240];

/**
 * Returns the AV1 Main 8-bit codec string (`av01.0.<level>M.08`) whose level
 * covers `width x height` per Annex A.3 of the AV1 specification (`9b`):
 * - Level 3.0 (`04M`): up to 665,856 luma samples (~720p/SD)
 * - Level 4.0 (`08M`): up to 2,228,224 luma samples (~1080p)
 * - Level 5.1 (`13M`): up to 8,912,896 luma samples (~4K @ 60 fps)
 * - Level 6.0 (`16M`): up to 35,651,584 luma samples (~8K)
 */
export function av1CodecStringForSize(width: number, height: number): string {
  const pixels = Math.max(1, width) * Math.max(1, height);
  const maxDim = Math.max(width, height);
  if (pixels <= 665_856 && maxDim <= 2048) {
    return "av01.0.04M.08"; // Level 3.0 (seq_level_idx = 4)
  }
  if (pixels <= 2_228_224 && maxDim <= 2048) {
    return "av01.0.08M.08"; // Level 4.0 (seq_level_idx = 8)
  }
  if (pixels <= 8_912_896 && maxDim <= 4096) {
    return "av01.0.13M.08"; // Level 5.1 (seq_level_idx = 13)
  }
  return "av01.0.16M.08"; // Level 6.0 (seq_level_idx = 16)
}

/**
 * Parses `seq_level_idx[0]` and `seq_tier[0]` directly from an AV1
 * `OBU_SEQUENCE_HEADER` (type 1) inside an OBU temporal unit when present,
 * falling back to [`av1CodecStringForSize`] for delta frames or non-standard
 * headers (`9b`).
 */
export function av1CodecStringFromObu(
  payload: Uint8Array,
  fallbackWidth: number,
  fallbackHeight: number,
): string {
  let pos = 0;
  while (pos < payload.byteLength) {
    const header = payload[pos]!;
    pos += 1;
    const forbidden = (header & 0x80) !== 0;
    if (forbidden) {
      break;
    }
    const obuType = (header >> 3) & 0x0f;
    const hasExtension = (header & 0x04) !== 0;
    const hasSize = (header & 0x02) !== 0;
    if (hasExtension) {
      if (pos >= payload.byteLength) {
        break;
      }
      pos += 1;
    }
    let obuSize = payload.byteLength - pos;
    if (hasSize) {
      let value = 0;
      let shift = 0;
      let valid = false;
      for (let i = 0; i < 8 && pos < payload.byteLength; i++) {
        const byte = payload[pos]!;
        pos += 1;
        value |= (byte & 0x7f) << shift;
        shift += 7;
        if ((byte & 0x80) === 0) {
          valid = true;
          break;
        }
      }
      if (!valid || pos + value > payload.byteLength) {
        break;
      }
      obuSize = value;
    }
    if (obuType === 1 && obuSize >= 3) {
      // OBU_SEQUENCE_HEADER bit layout:
      // seq_profile (3 bits) | still_picture (1 bit) | reduced_still_picture_header (1 bit)
      const b0 = payload[pos]!;
      const b1 = payload[pos + 1]!;
      const seqProfile = (b0 >> 5) & 0x07;
      const reducedStill = (b0 & 0x08) !== 0;
      let seqLevelIdx: number;
      let tierChar = "M";
      if (reducedStill) {
        // Next 5 bits across b0[2..0] + b1[7..6].
        seqLevelIdx = ((b0 & 0x07) << 2) | ((b1 >> 6) & 0x03);
      } else {
        // Full header: timing_info_present_flag (b0 bit 2), ...
        // When timing_info_present_flag == 0 and initial_display_delay_present_flag == 0
        // (common low-latency streaming case), operating_points_cnt_minus_1 (5 bits)
        // starts at bit 6 of b0 -> byte-aligned parse below for exactness.
        const timingPresent = (b0 & 0x04) !== 0;
        if (!timingPresent && obuSize >= 4) {
          const b2 = payload[pos + 2]!;
          const b3 = payload[pos + 3]!;
          // Bit offsets from start of OBU body:
          // 0..2: seq_profile (3)
          // 3: still_picture (1)
          // 4: reduced_still_picture_header (1)
          // 5: timing_info_present_flag (0)
          // 6: initial_display_delay_present_flag (1)
          // 7..11: operating_points_cnt_minus_1 (5)
          // 12..23: operating_point_idc[0] (12)
          // 24..28: seq_level_idx[0] (5)
          // 29: seq_tier[0] (1, only when seq_level_idx > 7)
          seqLevelIdx = (b3 >> 3) & 0x1f;
          const tierBit = seqLevelIdx > 7 ? (b3 >> 2) & 0x01 : 0;
          tierChar = tierBit === 1 ? "H" : "M";
          // Sanity-check byte 2 read to keep linter happy and avoid unused b2.
          void b2;
        } else {
          return av1CodecStringForSize(fallbackWidth, fallbackHeight);
        }
      }
      if (seqProfile <= 2 && seqLevelIdx <= 31) {
        const lvl = String(seqLevelIdx).padStart(2, "0");
        return `av01.${seqProfile}.${lvl}${tierChar}.08`;
      }
    }
    pos += obuSize;
  }
  return av1CodecStringForSize(fallbackWidth, fallbackHeight);
}

/**
 * Probes the browser's display refresh rate in millihertz using a brief rAF
 * interval measurement, snapping to common panel rates and falling back to
 * `60_000` mHz when hidden or inconclusive (`20.9a.A`).
 */
export async function detectRefreshRateMhz(): Promise<number> {
  if (
    typeof requestAnimationFrame !== "function" ||
    (typeof document !== "undefined" && document.hidden)
  ) {
    return DEFAULT_REFRESH_RATE_MHZ;
  }
  return new Promise((resolve) => {
    const deltas: number[] = [];
    let lastTs = 0;
    const timeout = setTimeout(() => resolve(DEFAULT_REFRESH_RATE_MHZ), 300);
    const step = (ts: number): void => {
      if (lastTs > 0) {
        const dt = ts - lastTs;
        if (dt >= 2 && dt <= 50) {
          deltas.push(dt);
        }
      }
      lastTs = ts;
      if (deltas.length >= 6) {
        clearTimeout(timeout);
        deltas.sort((a, b) => a - b);
        const medianMs = deltas[Math.floor(deltas.length / 2)]!;
        const rawHz = 1000 / medianMs;
        let snappedHz = Math.round(rawHz);
        for (const candidate of STANDARD_REFRESH_RATES_HZ) {
          if (Math.abs(rawHz - candidate) <= Math.max(2, candidate * 0.04)) {
            snappedHz = candidate;
            break;
          }
        }
        const mhz = Math.round(snappedHz * 1000);
        resolve(mhz >= 30_000 && mhz <= 480_000 ? mhz : DEFAULT_REFRESH_RATE_MHZ);
        return;
      }
      requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  });
}

async function probeWebGpu(): Promise<boolean> {
  if (!navigator.gpu) {
    return false;
  }
  try {
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
    return adapter !== null;
  } catch {
    return false;
  }
}

async function probeWebCodecsAv1(): Promise<{ supported: boolean; maxLevel: string | null }> {
  if (typeof VideoDecoder === "undefined" || typeof VideoDecoder.isConfigSupported !== "function") {
    return { supported: false, maxLevel: null };
  }
  // Probe from highest resolution down with `optimizeForLatency: true` (`9b`, `B4`).
  const candidates: ReadonlyArray<{ codec: string; width: number; height: number }> = [
    { codec: "av01.0.13M.08", width: 3840, height: 2160 },
    { codec: "av01.0.08M.08", width: 1920, height: 1080 },
    { codec: "av01.0.04M.08", width: 1280, height: 720 },
  ];
  for (const cand of candidates) {
    try {
      const res = await VideoDecoder.isConfigSupported({
        codec: cand.codec,
        codedWidth: cand.width,
        codedHeight: cand.height,
        hardwareAcceleration: "no-preference",
        optimizeForLatency: true,
      });
      if (res.supported) {
        return { supported: true, maxLevel: cand.codec };
      }
    } catch {
      // Try next lower level.
    }
  }
  return { supported: false, maxLevel: null };
}

async function probeWebCodecsOpus(): Promise<boolean> {
  if (typeof AudioDecoder === "undefined" || typeof AudioDecoder.isConfigSupported !== "function") {
    return false;
  }
  try {
    const res = await AudioDecoder.isConfigSupported({
      codec: "opus",
      sampleRate: 48000,
      numberOfChannels: 2,
    });
    return Boolean(res.supported);
  } catch {
    return false;
  }
}

export async function probeBrowserCapabilities(): Promise<BrowserCapabilities> {
  const [webgpu, av1, webcodecsOpus, refreshRateMhz] = await Promise.all([
    probeWebGpu(),
    probeWebCodecsAv1(),
    probeWebCodecsOpus(),
    detectRefreshRateMhz(),
  ]);
  const sharedArrayBuffer =
    typeof SharedArrayBuffer !== "undefined" && globalThis.crossOriginIsolated === true;
  const hw = typeof navigator.hardwareConcurrency === "number" ? navigator.hardwareConcurrency : 4;
  const workerCount = sharedArrayBuffer ? Math.max(1, Math.min(8, hw - 1)) : 0;

  const warnings: string[] = [];
  if (!webgpu) {
    warnings.push("WebGPU unavailable; using WebGL2 fallback renderer.");
  }
  if (!av1.supported) {
    warnings.push("WebCodecs AV1 unavailable; using pure speshka tile streaming.");
  }
  if (!sharedArrayBuffer) {
    warnings.push(
      "Cross-origin isolation (COOP/COEP) inactive — using single-threaded WASM tile decoding.",
    );
  }

  return {
    webgpu,
    webcodecsAv1: av1.supported,
    av1MaxLevel: av1.maxLevel,
    webcodecsOpus,
    sharedArrayBuffer,
    workerCount,
    refreshRateMhz,
    warnings,
  };
}

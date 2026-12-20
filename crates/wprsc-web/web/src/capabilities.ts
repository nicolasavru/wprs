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

function hexByte(val: number): string {
  return (val & 0xff).toString(16).padStart(2, "0");
}

function reverseBits32(val: number): number {
  let x = val >>> 0;
  let out = 0;
  for (let i = 0; i < 32; i++) {
    out = (out << 1) | (x & 1);
    x >>>= 1;
  }
  return out >>> 0;
}

/**
 * Returns an H.264 Main-profile RFC 6381 codec string (`avc1.4d40<level>`)
 * covering `width x height` (`9c`).
 */
export function h264CodecStringForSize(width: number, height: number): string {
  const pixels = Math.max(1, width) * Math.max(1, height);
  const maxDim = Math.max(width, height);
  if (pixels <= 921_600 && maxDim <= 1280) {
    return "avc1.4d401f"; // Main Level 3.1 (~720p)
  }
  if (pixels <= 2_097_152 && maxDim <= 2048) {
    return "avc1.4d4028"; // Main Level 4.0 (~1080p)
  }
  if (pixels <= 8_912_896 && maxDim <= 4096) {
    return "avc1.4d4033"; // Main Level 5.1 (~4K)
  }
  return "avc1.4d4034"; // Main Level 5.2
}

/**
 * Parses `profile_idc`, constraint flags, and `level_idc` directly from an
 * H.264 Annex-B SPS NAL unit (type 7) when present, falling back to
 * [`h264CodecStringForSize`] for P-frames or non-SPS payloads (`9c`).
 */
export function h264CodecStringFromAnnexB(
  payload: Uint8Array,
  fallbackWidth: number,
  fallbackHeight: number,
): string {
  const len = payload.byteLength;
  for (let i = 0; i + 4 < len; i++) {
    let scLen = 0;
    if (payload[i] === 0 && payload[i + 1] === 0) {
      if (payload[i + 2] === 1) {
        scLen = 3;
      } else if (i + 5 < len && payload[i + 2] === 0 && payload[i + 3] === 1) {
        scLen = 4;
      }
    }
    if (scLen === 0) {
      continue;
    }
    const nalStart = i + scLen;
    if (nalStart + 4 <= len && (payload[nalStart]! & 0x1f) === 7) {
      const profileIdc = payload[nalStart + 1]!;
      const constraints = payload[nalStart + 2]!;
      const levelIdc = payload[nalStart + 3]!;
      if (profileIdc > 0 && levelIdc > 0) {
        return `avc1.${hexByte(profileIdc)}${hexByte(constraints)}${hexByte(levelIdc)}`;
      }
    }
    i = nalStart;
  }
  return h264CodecStringForSize(fallbackWidth, fallbackHeight);
}

/**
 * Returns an H.265/HEVC Main-profile RFC 6381 codec string (`hvc1` or `hev1`)
 * covering `width x height` (`9c`).
 */
export function h265CodecStringForSize(
  width: number,
  height: number,
  prefix: "hvc1" | "hev1" = "hvc1",
): string {
  const pixels = Math.max(1, width) * Math.max(1, height);
  const maxDim = Math.max(width, height);
  if (pixels <= 983_040 && maxDim <= 1280) {
    return `${prefix}.1.6.L93.B0`; // Main Level 3.1
  }
  if (pixels <= 2_228_224 && maxDim <= 2048) {
    return `${prefix}.1.6.L120.B0`; // Main Level 4.0
  }
  if (pixels <= 8_912_896 && maxDim <= 4096) {
    return `${prefix}.1.6.L153.B0`; // Main Level 5.1
  }
  return `${prefix}.1.6.L180.B0`; // Main Level 6.0
}

/**
 * Parses `profile_tier_level` directly from an H.265 Annex-B SPS NAL unit
 * (NAL type 33) into an ISO/IEC 14496-15 §E.3 codec string when present,
 * falling back to [`h265CodecStringForSize`] for P-frames (`9c`).
 */
export function h265CodecStringFromAnnexB(
  payload: Uint8Array,
  fallbackWidth: number,
  fallbackHeight: number,
  prefix: "hvc1" | "hev1" = "hvc1",
): string {
  const len = payload.byteLength;
  for (let i = 0; i + 5 < len; i++) {
    let scLen = 0;
    if (payload[i] === 0 && payload[i + 1] === 0) {
      if (payload[i + 2] === 1) {
        scLen = 3;
      } else if (i + 6 < len && payload[i + 2] === 0 && payload[i + 3] === 1) {
        scLen = 4;
      }
    }
    if (scLen === 0) {
      continue;
    }
    const nalStart = i + scLen;
    if (nalStart + 2 < len && ((payload[nalStart]! >> 1) & 0x3f) === 33) {
      // Unescape the first 14 RBSP bytes of SPS (`sps_vps_id/max_sub_layers/nesting`
      // = 1 byte, followed by 12-byte `profile_tier_level`).
      const rbsp: number[] = [];
      let zeros = 0;
      for (let j = nalStart + 2; j < len && rbsp.length < 14; j++) {
        const b = payload[j]!;
        if (zeros >= 2 && b === 0x03) {
          zeros = 0;
          continue;
        }
        rbsp.push(b);
        zeros = b === 0 ? zeros + 1 : 0;
      }
      if (rbsp.length >= 13) {
        const ptl0 = rbsp[1]!;
        const profileSpace = (ptl0 >> 6) & 0x03;
        const tierFlag = (ptl0 >> 5) & 0x01;
        const profileIdc = ptl0 & 0x1f;
        const compatRaw =
          ((rbsp[2]! << 24) | (rbsp[3]! << 16) | (rbsp[4]! << 8) | rbsp[5]!) >>> 0;
        const compatRev = reverseBits32(compatRaw);
        const levelIdc = rbsp[12]!;
        const spaceTag = ["", "A", "B", "C"][profileSpace] ?? "";
        const tierTag = tierFlag === 1 ? "H" : "L";
        // Trim trailing zero constraint indicator bytes (keep at least 1 byte).
        let lastNonZero = 11;
        while (lastNonZero > 6 && rbsp[lastNonZero] === 0) {
          lastNonZero -= 1;
        }
        const constraints: string[] = [];
        for (let k = 6; k <= lastNonZero; k++) {
          constraints.push(rbsp[k]!.toString(16).toUpperCase());
        }
        if (profileIdc > 0 && levelIdc > 0) {
          return `${prefix}.${spaceTag}${profileIdc}.${compatRev.toString(16).toUpperCase()}.${tierTag}${levelIdc}.${constraints.join(".")}`;
        }
      }
    }
    i = nalStart;
  }
  return h265CodecStringForSize(fallbackWidth, fallbackHeight, prefix);
}

/**
 * Selects the RFC 6381 WebCodecs `codec` string for an incoming `VideoFrame`
 * (`"av1"`, `"h264"`, or `"h265"`, `9c`).
 */
export function videoCodecStringForFrame(
  codec: string,
  payload: Uint8Array,
  fallbackWidth: number,
  fallbackHeight: number,
  hevcPrefix: "hvc1" | "hev1" = "hvc1",
): string {
  if (codec === "h264") {
    return h264CodecStringFromAnnexB(payload, fallbackWidth, fallbackHeight);
  }
  if (codec === "h265") {
    return h265CodecStringFromAnnexB(payload, fallbackWidth, fallbackHeight, hevcPrefix);
  }
  return av1CodecStringFromObu(payload, fallbackWidth, fallbackHeight);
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

async function probeWebCodecsH264(): Promise<{ supported: boolean; maxLevel: string | null }> {
  if (typeof VideoDecoder === "undefined" || typeof VideoDecoder.isConfigSupported !== "function") {
    return { supported: false, maxLevel: null };
  }
  const candidates: ReadonlyArray<{ codec: string; width: number; height: number }> = [
    { codec: "avc1.640033", width: 3840, height: 2160 },
    { codec: "avc1.4d4033", width: 3840, height: 2160 },
    { codec: "avc1.4d4028", width: 1920, height: 1080 },
    { codec: "avc1.4d401f", width: 1280, height: 720 },
  ];
  for (const cand of candidates) {
    try {
      const res = await VideoDecoder.isConfigSupported({
        codec: cand.codec,
        codedWidth: cand.width,
        codedHeight: cand.height,
        avc: { format: "annexb" },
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

async function probeWebCodecsH265(): Promise<{ supported: boolean; maxLevel: string | null }> {
  if (typeof VideoDecoder === "undefined" || typeof VideoDecoder.isConfigSupported !== "function") {
    return { supported: false, maxLevel: null };
  }
  const candidates: ReadonlyArray<{ codec: string; width: number; height: number }> = [
    { codec: "hvc1.1.6.L153.B0", width: 3840, height: 2160 },
    { codec: "hev1.1.6.L153.B0", width: 3840, height: 2160 },
    { codec: "hvc1.1.6.L120.B0", width: 1920, height: 1080 },
    { codec: "hev1.1.6.L120.B0", width: 1920, height: 1080 },
    { codec: "hvc1.1.6.L93.B0", width: 1280, height: 720 },
    { codec: "hev1.1.6.L93.B0", width: 1280, height: 720 },
  ];
  for (const cand of candidates) {
    try {
      const res = await VideoDecoder.isConfigSupported({
        codec: cand.codec,
        codedWidth: cand.width,
        codedHeight: cand.height,
        hevc: { format: "annexb" },
        hardwareAcceleration: "no-preference",
        optimizeForLatency: true,
      });
      if (res.supported) {
        return { supported: true, maxLevel: cand.codec };
      }
    } catch {
      // Try next candidate.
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

/**
 * Returns `true` when the browser reports a wide-gamut Display-P3 output via
 * CSS Media Queries Level 4 `(color-gamut: p3)` (`CM4`).
 */
export function detectDisplayP3Support(): boolean {
  if (typeof globalThis.matchMedia !== "function") {
    return false;
  }
  try {
    return globalThis.matchMedia("(color-gamut: p3)").matches;
  } catch {
    return false;
  }
}

export async function probeBrowserCapabilities(): Promise<BrowserCapabilities> {
  const [webgpu, av1, h264, h265, webcodecsOpus, refreshRateMhz] = await Promise.all([
    probeWebGpu(),
    probeWebCodecsAv1(),
    probeWebCodecsH264(),
    probeWebCodecsH265(),
    probeWebCodecsOpus(),
    detectRefreshRateMhz(),
  ]);
  const displayP3 = detectDisplayP3Support();
  const sharedArrayBuffer =
    typeof SharedArrayBuffer !== "undefined" && globalThis.crossOriginIsolated === true;
  const hw = typeof navigator.hardwareConcurrency === "number" ? navigator.hardwareConcurrency : 4;
  const workerCount = sharedArrayBuffer ? Math.max(1, Math.min(8, hw - 1)) : 0;

  const warnings: string[] = [];
  if (!webgpu) {
    warnings.push("WebGPU unavailable; using WebGL2 fallback renderer.");
  }
  if (!av1.supported && !h264.supported && !h265.supported) {
    warnings.push("WebCodecs video unavailable; using pure speshka tile streaming.");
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
    webcodecsH264: h264.supported,
    h264MaxLevel: h264.maxLevel,
    webcodecsH265: h265.supported,
    h265MaxLevel: h265.maxLevel,
    webcodecsOpus,
    displayP3,
    sharedArrayBuffer,
    workerCount,
    refreshRateMhz,
    warnings,
  };
}

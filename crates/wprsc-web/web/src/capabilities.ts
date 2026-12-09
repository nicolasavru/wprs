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

export interface BrowserCapabilities {
  isSecureContext: boolean;
  sharedArrayBuffer: boolean;
  webgpu: boolean;
  webgl2: boolean;
  webcodecsAv1: boolean;
  webcodecsOpus: boolean;
  asyncClipboard: boolean;
  keyboardLock: boolean;
  fallbackNotices: string[];
}

const AV1_CODEC_CANDIDATES = [
  "av01.0.08M.08",
  "av01.0.04M.08",
];

async function probeAv1WebCodecs(): Promise<boolean> {
  if (typeof VideoDecoder === "undefined" || typeof VideoDecoder.isConfigSupported !== "function") {
    return false;
  }
  for (const codec of AV1_CODEC_CANDIDATES) {
    try {
      const support = await VideoDecoder.isConfigSupported({
        codec,
        codedWidth: 1280,
        codedHeight: 720,
      });
      if (support.supported) {
        return true;
      }
    } catch {
      // Try next profile.
    }
  }
  return false;
}

async function probeOpusWebCodecs(): Promise<boolean> {
  if (typeof AudioDecoder === "undefined" || typeof AudioDecoder.isConfigSupported !== "function") {
    return false;
  }
  try {
    const support = await AudioDecoder.isConfigSupported({
      codec: "opus",
      sampleRate: 48000,
      numberOfChannels: 2,
    });
    return Boolean(support.supported);
  } catch {
    return false;
  }
}

async function probeWebGpu(): Promise<boolean> {
  if (typeof navigator === "undefined" || !navigator.gpu) {
    return false;
  }
  try {
    const adapter = await navigator.gpu.requestAdapter({
      powerPreference: "high-performance",
    });
    return adapter !== null;
  } catch {
    return false;
  }
}

function probeWebGl2(): boolean {
  if (typeof document === "undefined") {
    return false;
  }
  try {
    const canvas = document.createElement("canvas");
    return canvas.getContext("webgl2") !== null;
  } catch {
    return false;
  }
}

/** Builds concise non-blocking fallback notices for degraded origins. */
export function buildFallbackNotices(
  caps: Omit<BrowserCapabilities, "fallbackNotices">,
): string[] {
  const notices: string[] = [];
  if (!caps.isSecureContext) {
    notices.push(
      "Plain HTTP origin (non-Secure Context): falling back to WebGL2 + single-threaded WASM speshka decoding; WebGPU, WebCodecs AV1, SharedArrayBuffer, Async Clipboard, and Keyboard Lock require HTTPS or localhost.",
    );
    return notices;
  }
  if (!caps.webgpu) {
    notices.push("WebGPU unavailable; using WebGL2 (.bgra shader swizzle) renderer.");
  }
  if (!caps.webcodecsAv1) {
    notices.push("WebCodecs AV1 unavailable; streaming speshka tiles only.");
  }
  if (!caps.sharedArrayBuffer) {
    notices.push(
      "SharedArrayBuffer unavailable (missing COOP/COEP isolation); using single-threaded WASM tile decoding.",
    );
  }
  return notices;
}

/** Probes browser graphics, codec, threading, and input capabilities. */
export async function detectBrowserCapabilities(): Promise<BrowserCapabilities> {
  const isSecureContext =
    typeof window !== "undefined" ? Boolean(window.isSecureContext) : false;
  const sharedArrayBuffer =
    typeof SharedArrayBuffer !== "undefined" &&
    typeof self !== "undefined" &&
    Boolean(self.crossOriginIsolated);

  const [webgpu, webcodecsAv1, webcodecsOpus] = await Promise.all([
    probeWebGpu(),
    probeAv1WebCodecs(),
    probeOpusWebCodecs(),
  ]);
  const webgl2 = probeWebGl2();
  const asyncClipboard =
    isSecureContext &&
    typeof navigator !== "undefined" &&
    typeof navigator.clipboard !== "undefined";
  const keyboardLock =
    isSecureContext &&
    typeof navigator !== "undefined" &&
    typeof navigator.keyboard?.lock === "function";

  const base = {
    isSecureContext,
    sharedArrayBuffer,
    webgpu,
    webgl2,
    webcodecsAv1,
    webcodecsOpus,
    asyncClipboard,
    keyboardLock,
  };
  return {
    ...base,
    fallbackNotices: buildFallbackNotices(base),
  };
}

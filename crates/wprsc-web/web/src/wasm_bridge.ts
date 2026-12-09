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

import type { ClientAction, ClientInput, WebClientConfig } from "./types.js";

export interface WprscWebWasmExports extends WebAssembly.Exports {
  memory: WebAssembly.Memory;
  wprsc_web_alloc(len: number): number;
  wprsc_web_free(ptr: number, len: number): void;
  wprsc_web_new(configPtr: number, configLen: number): number;
  wprsc_web_destroy(handle: number): void;
  wprsc_web_last_error_ptr(handle: number): number;
  wprsc_web_last_error_len(handle: number): number;
  wprsc_web_start_handshake(handle: number): number;
  wprsc_web_feed_bytes(handle: number, ptr: number, len: number): number;
  wprsc_web_take_outbound(handle: number): number;
  wprsc_web_outbound_ptr(handle: number): number;
  wprsc_web_poll_action(handle: number): number;
  wprsc_web_action_ptr(handle: number): number;
  wprsc_web_push_input(handle: number, ptr: number, len: number): number;
  wprsc_web_surface_pixels_ptr(
    handle: number,
    cidLo: number,
    cidHi: number,
    sidLo: number,
    sidHi: number,
  ): number;
  wprsc_web_surface_pixels_len(
    handle: number,
    cidLo: number,
    cidHi: number,
    sidLo: number,
    sidHi: number,
  ): number;
  wprsc_web_cursor_pixels_ptr(handle: number): number;
  wprsc_web_cursor_pixels_len(handle: number): number;
  wprsc_web_video_payload_ptr(
    handle: number,
    pidLo: number,
    pidHi: number,
  ): number;
  wprsc_web_video_payload_len(
    handle: number,
    pidLo: number,
    pidHi: number,
  ): number;
  wprsc_web_release_video_payload(
    handle: number,
    pidLo: number,
    pidHi: number,
  ): void;
  wprsc_web_clipboard_data_ptr(handle: number): number;
  wprsc_web_clipboard_data_len(handle: number): number;
  wprsc_web_publish_clipboard(
    handle: number,
    mimePtr: number,
    mimeLen: number,
    dataPtr: number,
    dataLen: number,
  ): number;
  wprsc_web_parallel_jobs_ptr(handle: number): number;
  wprsc_web_parallel_jobs_len(handle: number): number;
  wprsc_web_finish_parallel_frame(
    handle: number,
    jobLo: number,
    jobHi: number,
    decodedPtr: number,
    decodedLen: number,
  ): number;
  wprsc_web_worker_new(): number;
  wprsc_web_worker_destroy(worker: number): void;
  wprsc_web_worker_decode_tile(
    worker: number,
    jobPtr: number,
    jobLen: number,
  ): number;
  wprsc_web_worker_output_ptr(worker: number): number;
  wprsc_web_worker_last_error_ptr(worker: number): number;
  wprsc_web_worker_last_error_len(worker: number): number;
}

const textEncoder = new TextEncoder();
const textDecoder = new TextDecoder();

/** Splits a decimal unsigned 64-bit string into `(lo, hi)` unsigned 32-bit halves. */
export function splitU64String(id: string): [number, number] {
  const value = BigInt(id);
  const lo = Number(value & 0xffff_ffffn) >>> 0;
  const hi = Number((value >> 32n) & 0xffff_ffffn) >>> 0;
  return [lo, hi];
}

/** Instantiates `wprsc_web.wasm` from a URL (streaming) or raw bytes. */
export async function instantiateWprscWasm(
  source: string | URL | BufferSource | WebAssembly.Module,
): Promise<{ module: WebAssembly.Module; exports: WprscWebWasmExports }> {
  if (source instanceof WebAssembly.Module) {
    const instance = await WebAssembly.instantiate(source, {});
    return {
      module: source,
      exports: instance.exports as WprscWebWasmExports,
    };
  }
  if (typeof source === "string" || source instanceof URL) {
    if (typeof WebAssembly.instantiateStreaming === "function") {
      try {
        const res = await fetch(source);
        if (!res.ok) {
          throw new Error(`Failed to fetch WASM (${res.status} ${res.statusText}).`);
        }
        const streamed = await WebAssembly.instantiateStreaming(res, {});
        return {
          module: streamed.module,
          exports: streamed.instance.exports as WprscWebWasmExports,
        };
      } catch {
        // Fall through to ArrayBuffer instantiation when streaming is unsupported.
      }
    }
    const res = await fetch(source);
    if (!res.ok) {
      throw new Error(`Failed to fetch WASM (${res.status} ${res.statusText}).`);
    }
    const bytes = await res.arrayBuffer();
    const compiled = await WebAssembly.instantiate(bytes, {});
    return {
      module: compiled.module,
      exports: compiled.instance.exports as WprscWebWasmExports,
    };
  }
  const compiled = await WebAssembly.instantiate(source, {});
  return {
    module: compiled.module,
    exports: compiled.instance.exports as WprscWebWasmExports,
  };
}

/**
 * Typed zero-`wasm-bindgen` bridge around a single `wprsc_web.wasm`
 * [`WebClientHandle`] providing zero-copy `Uint8Array` views into WASM linear
 * memory for WebGPU/WebGL2 texture uploads and WebCodecs video chunks.
 */
export class WasmClient {
  readonly exports: WprscWebWasmExports;
  private handle: number;

  constructor(exports: WprscWebWasmExports, config: WebClientConfig) {
    this.exports = exports;
    const cfgBytes = textEncoder.encode(JSON.stringify(config));
    const ptr = this.copyToWasm(cfgBytes);
    try {
      const handle = exports.wprsc_web_new(ptr, cfgBytes.byteLength);
      if (handle === 0) {
        throw new Error("wprsc_web_new failed to initialize WebClient.");
      }
      this.handle = handle;
    } finally {
      if (ptr !== 0) {
        exports.wprsc_web_free(ptr, cfgBytes.byteLength);
      }
    }
  }

  private assertAlive(): number {
    if (this.handle === 0) {
      throw new Error("WasmClient has been disposed.");
    }
    return this.handle;
  }

  private copyToWasm(bytes: Uint8Array): number {
    if (bytes.byteLength === 0) {
      return 0;
    }
    const ptr = this.exports.wprsc_web_alloc(bytes.byteLength);
    if (ptr === 0) {
      throw new Error(`WASM allocation failed for ${bytes.byteLength} bytes.`);
    }
    new Uint8Array(this.exports.memory.buffer, ptr, bytes.byteLength).set(bytes);
    return ptr;
  }

  lastError(): string {
    const h = this.assertAlive();
    const len = this.exports.wprsc_web_last_error_len(h);
    if (len === 0) {
      return "";
    }
    const ptr = this.exports.wprsc_web_last_error_ptr(h);
    return textDecoder.decode(
      new Uint8Array(this.exports.memory.buffer, ptr, len),
    );
  }

  startHandshake(): void {
    const h = this.assertAlive();
    if (this.exports.wprsc_web_start_handshake(h) !== 0) {
      throw new Error(this.lastError() || "start_handshake failed.");
    }
  }

  feedBytes(bytes: Uint8Array): void {
    const h = this.assertAlive();
    if (bytes.byteLength === 0) {
      return;
    }
    const ptr = this.copyToWasm(bytes);
    try {
      if (this.exports.wprsc_web_feed_bytes(h, ptr, bytes.byteLength) !== 0) {
        throw new Error(this.lastError() || "feed_bytes failed.");
      }
    } finally {
      this.exports.wprsc_web_free(ptr, bytes.byteLength);
    }
  }

  takeOutbound(): Uint8Array | null {
    const h = this.assertAlive();
    const len = this.exports.wprsc_web_take_outbound(h);
    if (len === 0) {
      return null;
    }
    const ptr = this.exports.wprsc_web_outbound_ptr(h);
    // Copy out before WebSocket.send so subsequent WASM memory growth cannot
    // detach the underlying ArrayBuffer.
    return new Uint8Array(this.exports.memory.buffer, ptr, len).slice();
  }

  pollAction(): ClientAction | null {
    const h = this.assertAlive();
    const len = this.exports.wprsc_web_poll_action(h);
    if (len === 0) {
      return null;
    }
    const ptr = this.exports.wprsc_web_action_ptr(h);
    const json = textDecoder.decode(
      new Uint8Array(this.exports.memory.buffer, ptr, len),
    );
    return JSON.parse(json) as ClientAction;
  }

  pushInput(input: ClientInput): void {
    const h = this.assertAlive();
    const bytes = textEncoder.encode(JSON.stringify(input));
    const ptr = this.copyToWasm(bytes);
    try {
      if (this.exports.wprsc_web_push_input(h, ptr, bytes.byteLength) !== 0) {
        throw new Error(this.lastError() || "push_input failed.");
      }
    } finally {
      this.exports.wprsc_web_free(ptr, bytes.byteLength);
    }
  }

  /**
   * Returns a zero-copy `Uint8Array` view directly over WASM linear memory for
   * the surface's BGRA8 pixel buffer. Valid only until the next mutating WASM
   * call.
   */
  surfacePixelsView(clientId: string, surfaceId: string): Uint8Array | null {
    const h = this.assertAlive();
    const [cidLo, cidHi] = splitU64String(clientId);
    const [sidLo, sidHi] = splitU64String(surfaceId);
    const len = this.exports.wprsc_web_surface_pixels_len(
      h,
      cidLo,
      cidHi,
      sidLo,
      sidHi,
    );
    if (len === 0) {
      return null;
    }
    const ptr = this.exports.wprsc_web_surface_pixels_ptr(
      h,
      cidLo,
      cidHi,
      sidLo,
      sidHi,
    );
    if (ptr === 0) {
      return null;
    }
    return new Uint8Array(this.exports.memory.buffer, ptr, len);
  }

  cursorPixelsView(): Uint8Array | null {
    const h = this.assertAlive();
    const len = this.exports.wprsc_web_cursor_pixels_len(h);
    if (len === 0) {
      return null;
    }
    const ptr = this.exports.wprsc_web_cursor_pixels_ptr(h);
    if (ptr === 0) {
      return null;
    }
    return new Uint8Array(this.exports.memory.buffer, ptr, len);
  }

  /** Returns a copy of a retained `VideoFrame` AV1 OBU payload and releases it. */
  takeVideoPayload(payloadId: string): Uint8Array | null {
    const h = this.assertAlive();
    const [lo, hi] = splitU64String(payloadId);
    const len = this.exports.wprsc_web_video_payload_len(h, lo, hi);
    if (len === 0) {
      return null;
    }
    const ptr = this.exports.wprsc_web_video_payload_ptr(h, lo, hi);
    if (ptr === 0) {
      return null;
    }
    const copy = new Uint8Array(this.exports.memory.buffer, ptr, len).slice();
    this.exports.wprsc_web_release_video_payload(h, lo, hi);
    return copy;
  }

  clipboardDataCopy(): Uint8Array {
    const h = this.assertAlive();
    const len = this.exports.wprsc_web_clipboard_data_len(h);
    if (len === 0) {
      return new Uint8Array(0);
    }
    const ptr = this.exports.wprsc_web_clipboard_data_ptr(h);
    return new Uint8Array(this.exports.memory.buffer, ptr, len).slice();
  }

  publishClipboard(mimeType: string, data: Uint8Array): boolean {
    const h = this.assertAlive();
    const mimeBytes = textEncoder.encode(mimeType);
    const mimePtr = this.copyToWasm(mimeBytes);
    const dataPtr = this.copyToWasm(data);
    try {
      const rc = this.exports.wprsc_web_publish_clipboard(
        h,
        mimePtr,
        mimeBytes.byteLength,
        dataPtr,
        data.byteLength,
      );
      if (rc < 0) {
        throw new Error(this.lastError() || "publish_clipboard failed.");
      }
      return rc === 1;
    } finally {
      if (mimePtr !== 0) {
        this.exports.wprsc_web_free(mimePtr, mimeBytes.byteLength);
      }
      if (dataPtr !== 0) {
        this.exports.wprsc_web_free(dataPtr, data.byteLength);
      }
    }
  }

  parallelJobsCopy(): Uint8Array | null {
    const h = this.assertAlive();
    const len = this.exports.wprsc_web_parallel_jobs_len(h);
    if (len === 0) {
      return null;
    }
    const ptr = this.exports.wprsc_web_parallel_jobs_ptr(h);
    if (ptr === 0) {
      return null;
    }
    return new Uint8Array(this.exports.memory.buffer, ptr, len).slice();
  }

  finishParallelFrame(jobId: string, decodedBatch: Uint8Array): void {
    const h = this.assertAlive();
    const [lo, hi] = splitU64String(jobId);
    const ptr = this.copyToWasm(decodedBatch);
    try {
      if (
        this.exports.wprsc_web_finish_parallel_frame(
          h,
          lo,
          hi,
          ptr,
          decodedBatch.byteLength,
        ) !== 0
      ) {
        throw new Error(this.lastError() || "finish_parallel_frame failed.");
      }
    } finally {
      if (ptr !== 0) {
        this.exports.wprsc_web_free(ptr, decodedBatch.byteLength);
      }
    }
  }

  dispose(): void {
    if (this.handle !== 0) {
      this.exports.wprsc_web_destroy(this.handle);
      this.handle = 0;
    }
  }
}

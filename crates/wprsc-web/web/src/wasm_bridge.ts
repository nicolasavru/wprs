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

import { splitU64 } from "./types.js";
import type { ClientAction, ClientInput, WebClientConfig } from "./types.js";

export interface WprscWebExports extends WebAssembly.Exports {
  memory: WebAssembly.Memory;
  wprsc_web_alloc(size: number): number;
  wprsc_web_dealloc(ptr: number, size: number): void;
  wprsc_web_client_new(cfgPtr: number, cfgLen: number): number;
  wprsc_web_reset_for_reconnect(handle: number, cfgPtr: number, cfgLen: number): number;
  wprsc_web_client_free(handle: number): void;
  wprsc_web_start_handshake(handle: number): number;
  wprsc_web_feed_bytes(handle: number, ptr: number, len: number): number;
  wprsc_web_feed_lane_bytes(handle: number, lane: number, ptr: number, len: number): number;
  wprsc_web_push_input_json(handle: number, ptr: number, len: number): number;
  wprsc_web_pointer_motion(handle: number, x: number, y: number): number;
  wprsc_web_pointer_button(handle: number, x: number, y: number, button: number, pressed: number): number;
  wprsc_web_pointer_axis(
    handle: number,
    x: number,
    y: number,
    dx: number,
    dy: number,
    v120X: number,
    v120Y: number,
    discrete: number,
    stopX: number,
    stopY: number,
  ): number;
  wprsc_web_pointer_relative_motion(
    handle: number,
    utimeLo: number,
    utimeHi: number,
    dx: number,
    dy: number,
    dxUnaccel: number,
    dyUnaccel: number,
  ): number;
  wprsc_web_pointer_leave(handle: number): number;
  wprsc_web_keyboard_key(handle: number, evdevCode: number, pressed: number): number;
  wprsc_web_keyboard_modifiers(
    handle: number,
    depressed: number,
    latched: number,
    locked: number,
    group: number,
  ): number;
  wprsc_web_frame_ack(handle: number, seqLo: number, seqHi: number): number;
  wprsc_web_heartbeat(handle: number, seqLo: number, seqHi: number): number;
  wprsc_web_publish_clipboard(
    handle: number,
    mimePtr: number,
    mimeLen: number,
    dataPtr: number,
    dataLen: number,
  ): number;
  wprsc_web_publish_clipboard_multi(handle: number, ptr: number, len: number): number;
  wprsc_web_take_outbound(handle: number): number;
  wprsc_web_outbound_ptr(handle: number): number;
  wprsc_web_take_interactive_outbound(handle: number): number;
  wprsc_web_interactive_outbound_ptr(handle: number): number;
  wprsc_web_take_bulk_chunk(handle: number): number;
  wprsc_web_bulk_chunk_ptr(handle: number): number;
  wprsc_web_has_bulk_outbound(handle: number): number;
  wprsc_web_poll_action(handle: number): number;
  wprsc_web_action_ptr(handle: number): number;
  wprsc_web_last_error_len(handle: number): number;
  wprsc_web_last_error_ptr(handle: number): number;
  wprsc_web_surface_pixels_ptr(
    handle: number,
    cLo: number,
    cHi: number,
    sLo: number,
    sHi: number,
  ): number;
  wprsc_web_surface_pixels_len(
    handle: number,
    cLo: number,
    cHi: number,
    sLo: number,
    sHi: number,
  ): number;
  wprsc_web_vram_cmds_ptr(handle: number): number;
  wprsc_web_vram_cmds_len(handle: number): number;
  wprsc_web_video_payload_ptr(handle: number, idLo: number, idHi: number): number;
  wprsc_web_video_payload_len(handle: number, idLo: number, idHi: number): number;
  wprsc_web_release_video_payload(handle: number, idLo: number, idHi: number): number;
  wprsc_web_clipboard_ptr(handle: number): number;
  wprsc_web_clipboard_len(handle: number): number;
  wprsc_web_cursor_pixels_ptr(handle: number): number;
  wprsc_web_cursor_pixels_len(handle: number): number;
  wprsc_web_worker_dict_sync_ptr(handle: number, syncLo: number, syncHi: number): number;
  wprsc_web_worker_dict_sync_len(handle: number, syncLo: number, syncHi: number): number;
  wprsc_web_release_worker_dict_sync(handle: number, syncLo: number, syncHi: number): void;
  wprsc_web_chunk_jobs_ptr(handle: number, chunkId: number): number;
  wprsc_web_chunk_jobs_len(handle: number, chunkId: number): number;
  wprsc_web_finish_tile_chunk(
    handle: number,
    frameLo: number,
    frameHi: number,
    chunkId: number,
    ptr: number,
    len: number,
  ): number;
  wprsc_web_fallback_tile_chunk(
    handle: number,
    frameLo: number,
    frameHi: number,
    chunkId: number,
  ): number;
  wprsc_web_worker_new(): number;
  wprsc_web_worker_free(handle: number): void;
  wprsc_web_worker_apply_dict_sync(handle: number, ptr: number, len: number): number;
  wprsc_web_worker_decode_tile(handle: number, ptr: number, len: number): number;
  wprsc_web_worker_result_ptr(handle: number): number;
  wprsc_web_worker_result_tile_idx(handle: number): number;
  wprsc_web_worker_result_rect(handle: number, field: number): number;
  wprsc_web_worker_last_error_len(handle: number): number;
  wprsc_web_worker_last_error_ptr(handle: number): number;
}

const textEncoder = new TextEncoder();
const textDecoder = new TextDecoder();

export async function loadWasmModule(wasmUrl = "./wprsc_web.wasm"): Promise<WebAssembly.Module> {
  const resp = await fetch(wasmUrl, { credentials: "same-origin" });
  if (!resp.ok) {
    throw new Error(`Failed to fetch WASM bundle (${resp.status})`);
  }
  const ct = resp.headers.get("content-type") ?? "";
  if (typeof WebAssembly.compileStreaming === "function" && ct.includes("application/wasm")) {
    try {
      return await WebAssembly.compileStreaming(resp.clone());
    } catch {
      // Fall back to ArrayBuffer compilation below using the already-fetched response.
    }
  }
  const bytes = await resp.arrayBuffer();
  return WebAssembly.compile(bytes);
}

/**
 * High-level wrapper over `wprsc_web.wasm` C-ABI exports with a safe `u32`
 * handle, zero-copy linear memory views, direct numeric high-frequency input
 * exports, and leak-free temporary staging buffers.
 */
export class WasmClient {
  readonly exports: WprscWebExports;
  private handle: number;

  private constructor(exports: WprscWebExports, handle: number) {
    this.exports = exports;
    this.handle = handle;
  }

  static async instantiate(
    module: WebAssembly.Module,
    config: WebClientConfig,
  ): Promise<WasmClient> {
    const instance = await WebAssembly.instantiate(module, {});
    const exports = instance.exports as WprscWebExports;
    const cfgBytes = textEncoder.encode(JSON.stringify(config));
    const ptr = exports.wprsc_web_alloc(cfgBytes.byteLength);
    if (ptr === 0 && cfgBytes.byteLength > 0) {
      throw new Error("WASM alloc failed for client config");
    }
    let handle = 0;
    try {
      if (cfgBytes.byteLength > 0) {
        new Uint8Array(exports.memory.buffer, ptr, cfgBytes.byteLength).set(cfgBytes);
      }
      handle = exports.wprsc_web_client_new(ptr, cfgBytes.byteLength);
    } finally {
      if (ptr !== 0) {
        exports.wprsc_web_dealloc(ptr, cfgBytes.byteLength);
      }
    }
    if (handle === 0) {
      throw new Error("wprsc_web_client_new returned invalid handle");
    }
    return new WasmClient(exports, handle);
  }

  private assertAlive(): number {
    if (this.handle === 0) {
      throw new Error("WasmClient has been disposed");
    }
    return this.handle;
  }

  private lastError(): string {
    if (this.handle === 0) {
      return "client disposed";
    }
    const len = this.exports.wprsc_web_last_error_len(this.handle);
    if (len === 0) {
      return "unknown WASM error";
    }
    const ptr = this.exports.wprsc_web_last_error_ptr(this.handle);
    if (ptr === 0) {
      return "unknown WASM error";
    }
    return textDecoder.decode(new Uint8Array(this.exports.memory.buffer, ptr, len));
  }

  private withWasmBytes<T>(data: Uint8Array, fn: (ptr: number, len: number) => T): T {
    if (data.byteLength === 0) {
      return fn(0, 0);
    }
    const ptr = this.exports.wprsc_web_alloc(data.byteLength);
    if (ptr === 0) {
      throw new Error(`WASM alloc failed for ${data.byteLength} bytes`);
    }
    try {
      new Uint8Array(this.exports.memory.buffer, ptr, data.byteLength).set(data);
      return fn(ptr, data.byteLength);
    } finally {
      this.exports.wprsc_web_dealloc(ptr, data.byteLength);
    }
  }

  resetForReconnect(config: WebClientConfig): void {
    const h = this.assertAlive();
    const cfgBytes = textEncoder.encode(JSON.stringify(config));
    const rc = this.withWasmBytes(cfgBytes, (ptr, len) =>
      this.exports.wprsc_web_reset_for_reconnect(h, ptr, len),
    );
    if (rc < 0) {
      throw new Error(`reset_for_reconnect failed: ${this.lastError()}`);
    }
  }

  startHandshake(): void {
    const h = this.assertAlive();
    if (this.exports.wprsc_web_start_handshake(h) < 0) {
      throw new Error(`start_handshake failed: ${this.lastError()}`);
    }
  }

  feedBytes(data: Uint8Array): void {
    this.feedLaneBytes(0, data);
  }

  feedLaneBytes(lane: 0 | 1 | 2, data: Uint8Array): void {
    if (data.byteLength === 0) {
      return;
    }
    const h = this.assertAlive();
    const rc = this.withWasmBytes(data, (ptr, len) =>
      this.exports.wprsc_web_feed_lane_bytes(h, lane, ptr, len),
    );
    if (rc < 0) {
      throw new Error(`feed_lane_bytes(${lane}) failed: ${this.lastError()}`);
    }
  }

  pushInput(input: ClientInput): void {
    const h = this.assertAlive();
    const bytes = textEncoder.encode(JSON.stringify(input));
    const rc = this.withWasmBytes(bytes, (ptr, len) =>
      this.exports.wprsc_web_push_input_json(h, ptr, len),
    );
    if (rc < 0) {
      throw new Error(`push_input failed: ${this.lastError()}`);
    }
  }

  pointerMotion(x: number, y: number): void {
    const h = this.assertAlive();
    if (this.exports.wprsc_web_pointer_motion(h, x, y) < 0) {
      throw new Error(`pointer_motion failed: ${this.lastError()}`);
    }
  }

  pointerButton(x: number, y: number, button: number, pressed: boolean): void {
    const h = this.assertAlive();
    if (this.exports.wprsc_web_pointer_button(h, x, y, button, pressed ? 1 : 0) < 0) {
      throw new Error(`pointer_button failed: ${this.lastError()}`);
    }
  }

  pointerAxis(
    x: number,
    y: number,
    dx: number,
    dy: number,
    v120X: number,
    v120Y: number,
    discrete: boolean,
    stopX: boolean,
    stopY: boolean,
  ): void {
    const h = this.assertAlive();
    const rc = this.exports.wprsc_web_pointer_axis(
      h,
      x,
      y,
      dx,
      dy,
      v120X | 0,
      v120Y | 0,
      discrete ? 1 : 0,
      stopX ? 1 : 0,
      stopY ? 1 : 0,
    );
    if (rc < 0) {
      throw new Error(`pointer_axis failed: ${this.lastError()}`);
    }
  }

  pointerRelativeMotion(
    utimeUs: number,
    dx: number,
    dy: number,
    dxUnaccel: number,
    dyUnaccel: number,
  ): void {
    const h = this.assertAlive();
    const [lo, hi] = splitU64(String(Math.max(0, Math.trunc(utimeUs))));
    const rc = this.exports.wprsc_web_pointer_relative_motion(
      h,
      lo,
      hi,
      dx,
      dy,
      dxUnaccel,
      dyUnaccel,
    );
    if (rc < 0) {
      throw new Error(`pointer_relative_motion failed: ${this.lastError()}`);
    }
  }

  pointerLeave(): void {
    const h = this.assertAlive();
    if (this.exports.wprsc_web_pointer_leave(h) < 0) {
      throw new Error(`pointer_leave failed: ${this.lastError()}`);
    }
  }

  keyboardKey(evdevCode: number, pressed: boolean): void {
    const h = this.assertAlive();
    if (this.exports.wprsc_web_keyboard_key(h, evdevCode >>> 0, pressed ? 1 : 0) < 0) {
      throw new Error(`keyboard_key failed: ${this.lastError()}`);
    }
  }

  keyboardModifiers(depressed: number, latched: number, locked: number, group: number): void {
    const h = this.assertAlive();
    const rc = this.exports.wprsc_web_keyboard_modifiers(
      h,
      depressed >>> 0,
      latched >>> 0,
      locked >>> 0,
      group >>> 0,
    );
    if (rc < 0) {
      throw new Error(`keyboard_modifiers failed: ${this.lastError()}`);
    }
  }

  frameAck(seqStr: string): void {
    const h = this.assertAlive();
    const [lo, hi] = splitU64(seqStr);
    if (this.exports.wprsc_web_frame_ack(h, lo, hi) < 0) {
      throw new Error(`frame_ack failed: ${this.lastError()}`);
    }
  }

  heartbeat(seq: number): void {
    const h = this.assertAlive();
    const [lo, hi] = splitU64(String(Math.max(0, Math.trunc(seq))));
    if (this.exports.wprsc_web_heartbeat(h, lo, hi) < 0) {
      throw new Error(`heartbeat failed: ${this.lastError()}`);
    }
  }

  publishClipboard(mimeType: string, data: Uint8Array): boolean {
    const h = this.assertAlive();
    const mimeBytes = textEncoder.encode(mimeType);
    const mimePtr = mimeBytes.byteLength > 0 ? this.exports.wprsc_web_alloc(mimeBytes.byteLength) : 0;
    if (mimeBytes.byteLength > 0 && mimePtr === 0) {
      throw new Error("WASM alloc failed for clipboard MIME type");
    }
    let dataPtr = 0;
    try {
      dataPtr = data.byteLength > 0 ? this.exports.wprsc_web_alloc(data.byteLength) : 0;
      if (data.byteLength > 0 && dataPtr === 0) {
        throw new Error(`WASM alloc failed for ${data.byteLength} clipboard bytes`);
      }
      // Refresh `memory.buffer` view AFTER both allocations (`memory.grow`).
      if (mimeBytes.byteLength > 0) {
        new Uint8Array(this.exports.memory.buffer, mimePtr, mimeBytes.byteLength).set(mimeBytes);
      }
      if (data.byteLength > 0) {
        new Uint8Array(this.exports.memory.buffer, dataPtr, data.byteLength).set(data);
      }
      const rc = this.exports.wprsc_web_publish_clipboard(
        h,
        mimePtr,
        mimeBytes.byteLength,
        dataPtr,
        data.byteLength,
      );
      if (rc < 0) {
        throw new Error(`publish_clipboard failed: ${this.lastError()}`);
      }
      return rc === 1;
    } finally {
      if (dataPtr !== 0) {
        this.exports.wprsc_web_dealloc(dataPtr, data.byteLength);
      }
      if (mimePtr !== 0) {
        this.exports.wprsc_web_dealloc(mimePtr, mimeBytes.byteLength);
      }
    }
  }

  publishClipboardMulti(entries: ReadonlyArray<{ mimeType: string; data: Uint8Array }>): boolean {
    const h = this.assertAlive();
    if (entries.length === 0) {
      return false;
    }
    const encoded = entries.map((entry) => ({
      mime: textEncoder.encode(entry.mimeType),
      data: entry.data,
    }));
    let totalLen = 4;
    for (const item of encoded) {
      totalLen += 4 + item.mime.byteLength + 4 + item.data.byteLength;
    }
    const buf = new Uint8Array(totalLen);
    const dv = new DataView(buf.buffer);
    dv.setUint32(0, encoded.length, true);
    let pos = 4;
    for (const item of encoded) {
      dv.setUint32(pos, item.mime.byteLength, true);
      pos += 4;
      buf.set(item.mime, pos);
      pos += item.mime.byteLength;
      dv.setUint32(pos, item.data.byteLength, true);
      pos += 4;
      buf.set(item.data, pos);
      pos += item.data.byteLength;
    }
    const rc = this.withWasmBytes(buf, (ptr, len) =>
      this.exports.wprsc_web_publish_clipboard_multi(h, ptr, len),
    );
    if (rc < 0) {
      throw new Error(`publish_clipboard_multi failed: ${this.lastError()}`);
    }
    return rc === 1;
  }

  takeOutbound(): Uint8Array | null {
    const h = this.assertAlive();
    const len = this.exports.wprsc_web_take_outbound(h);
    if (len === 0) {
      return null;
    }
    const ptr = this.exports.wprsc_web_outbound_ptr(h);
    if (ptr === 0) {
      return null;
    }
    // Copy out before the next WASM call can grow or overwrite staging memory.
    return new Uint8Array(this.exports.memory.buffer, ptr, len).slice();
  }

  takeInteractiveOutbound(): Uint8Array | null {
    const h = this.assertAlive();
    const len = this.exports.wprsc_web_take_interactive_outbound(h);
    if (len === 0) {
      return null;
    }
    const ptr = this.exports.wprsc_web_interactive_outbound_ptr(h);
    if (ptr === 0) {
      return null;
    }
    return new Uint8Array(this.exports.memory.buffer, ptr, len).slice();
  }

  hasBulkOutbound(): boolean {
    if (this.handle === 0) {
      return false;
    }
    return this.exports.wprsc_web_has_bulk_outbound(this.handle) !== 0;
  }

  takeBulkChunk(): Uint8Array | null {
    const h = this.assertAlive();
    const len = this.exports.wprsc_web_take_bulk_chunk(h);
    if (len === 0) {
      return null;
    }
    const ptr = this.exports.wprsc_web_bulk_chunk_ptr(h);
    if (ptr === 0) {
      return null;
    }
    return new Uint8Array(this.exports.memory.buffer, ptr, len).slice();
  }

  pollActions(): ClientAction[] {
    const h = this.assertAlive();
    const out: ClientAction[] = [];
    for (;;) {
      const len = this.exports.wprsc_web_poll_action(h);
      if (len === 0) {
        break;
      }
      const ptr = this.exports.wprsc_web_action_ptr(h);
      if (ptr === 0) {
        break;
      }
      const json = textDecoder.decode(new Uint8Array(this.exports.memory.buffer, ptr, len));
      out.push(JSON.parse(json) as ClientAction);
    }
    return out;
  }

  /**
   * Returns a live zero-copy `Uint8Array` view over the surface's tight BGRA
   * pixel buffer inside WASM linear memory. Must be uploaded to GPU before the
   * next WASM call that may mutate or grow linear memory.
   */
  surfacePixelsView(clientId: string, surfaceId: string): Uint8Array | null {
    const h = this.assertAlive();
    const [cLo, cHi] = splitU64(clientId);
    const [sLo, sHi] = splitU64(surfaceId);
    const len = this.exports.wprsc_web_surface_pixels_len(h, cLo, cHi, sLo, sHi);
    if (len === 0) {
      return null;
    }
    const ptr = this.exports.wprsc_web_surface_pixels_ptr(h, cLo, cHi, sLo, sHi);
    if (ptr === 0) {
      return null;
    }
    return new Uint8Array(this.exports.memory.buffer, ptr, len);
  }

  /**
   * Returns a live zero-copy `Uint8Array` view over the binary WebGPU VRAM
   * command stream staged by the latest `vram_frame_ready` action.
   */
  vramCmdsView(): Uint8Array | null {
    const h = this.assertAlive();
    const len = this.exports.wprsc_web_vram_cmds_len(h);
    if (len === 0) {
      return null;
    }
    const ptr = this.exports.wprsc_web_vram_cmds_ptr(h);
    if (ptr === 0) {
      return null;
    }
    return new Uint8Array(this.exports.memory.buffer, ptr, len);
  }

  /**
   * Reads a queued `VideoFrame` AV1 OBU payload view and releases it right
   * after the caller finishes passing it to WebCodecs `EncodedVideoChunk`.
   */
  withVideoPayload<T>(payloadId: string, fn: (bytes: Uint8Array) => T): T | null {
    const h = this.assertAlive();
    const [lo, hi] = splitU64(payloadId);
    try {
      const len = this.exports.wprsc_web_video_payload_len(h, lo, hi);
      if (len === 0) {
        return null;
      }
      const ptr = this.exports.wprsc_web_video_payload_ptr(h, lo, hi);
      if (ptr === 0) {
        return null;
      }
      return fn(new Uint8Array(this.exports.memory.buffer, ptr, len));
    } finally {
      this.exports.wprsc_web_release_video_payload(h, lo, hi);
    }
  }

  latestClipboardBytesCopy(): Uint8Array {
    const h = this.assertAlive();
    const len = this.exports.wprsc_web_clipboard_len(h);
    if (len === 0) {
      return new Uint8Array(0);
    }
    const ptr = this.exports.wprsc_web_clipboard_ptr(h);
    if (ptr === 0) {
      return new Uint8Array(0);
    }
    return new Uint8Array(this.exports.memory.buffer, ptr, len).slice();
  }

  cursorPixelsCopy(): Uint8Array | null {
    const h = this.assertAlive();
    const len = this.exports.wprsc_web_cursor_pixels_len(h);
    if (len === 0) {
      return null;
    }
    const ptr = this.exports.wprsc_web_cursor_pixels_ptr(h);
    if (ptr === 0) {
      return null;
    }
    return new Uint8Array(this.exports.memory.buffer, ptr, len).slice();
  }

  takeWorkerDictSyncCopy(syncId: string): Uint8Array | null {
    const h = this.assertAlive();
    const [lo, hi] = splitU64(syncId);
    try {
      const len = this.exports.wprsc_web_worker_dict_sync_len(h, lo, hi);
      if (len === 0) {
        return null;
      }
      const ptr = this.exports.wprsc_web_worker_dict_sync_ptr(h, lo, hi);
      if (ptr === 0) {
        return null;
      }
      return new Uint8Array(this.exports.memory.buffer, ptr, len).slice();
    } finally {
      this.exports.wprsc_web_release_worker_dict_sync(h, lo, hi);
    }
  }

  chunkJobsCopy(chunkId: number): Uint8Array | null {
    const h = this.assertAlive();
    const len = this.exports.wprsc_web_chunk_jobs_len(h, chunkId);
    if (len === 0) {
      return null;
    }
    const ptr = this.exports.wprsc_web_chunk_jobs_ptr(h, chunkId);
    if (ptr === 0) {
      return null;
    }
    return new Uint8Array(this.exports.memory.buffer, ptr, len).slice();
  }

  finishTileChunk(frameId: string, chunkId: number, decodedBatch: Uint8Array): void {
    const h = this.assertAlive();
    const [lo, hi] = splitU64(frameId);
    const rc = this.withWasmBytes(decodedBatch, (ptr, len) =>
      this.exports.wprsc_web_finish_tile_chunk(h, lo, hi, chunkId, ptr, len),
    );
    if (rc < 0) {
      throw new Error(`finish_tile_chunk failed: ${this.lastError()}`);
    }
  }

  fallbackTileChunk(frameId: string, chunkId: number): void {
    const h = this.assertAlive();
    const [lo, hi] = splitU64(frameId);
    const rc = this.exports.wprsc_web_fallback_tile_chunk(h, lo, hi, chunkId);
    if (rc < 0) {
      throw new Error(`fallback_tile_chunk failed: ${this.lastError()}`);
    }
  }

  dispose(): void {
    if (this.handle !== 0) {
      this.exports.wprsc_web_client_free(this.handle);
      this.handle = 0;
    }
  }
}

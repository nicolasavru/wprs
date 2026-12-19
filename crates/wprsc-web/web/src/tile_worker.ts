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

import type { WprscWebExports } from "./wasm_bridge.js";

/** Matches `worker.rs::WORKER_RESULT_HEADER_LEN` (6 x u32 LE = 24 bytes). */
const WORKER_RESULT_HEADER_LEN = 24;

interface WorkerInitMessage {
  type: "init";
  module: WebAssembly.Module;
}

interface WorkerSyncDictsMessage {
  type: "sync_dicts";
  seq: number;
  bytes: Uint8Array;
}

interface WorkerDecodeTask {
  tileIdx: number;
  x: number;
  y: number;
  w: number;
  h: number;
  inOffset: number;
  inLen: number;
  outOffset: number;
}

interface WorkerBatchMessage {
  type: "decode_batch";
  seq: number;
  inputSab: SharedArrayBuffer;
  outputSab: SharedArrayBuffer;
  tasks: WorkerDecodeTask[];
}

type InboundMessage =
  | WorkerInitMessage
  | WorkerSyncDictsMessage
  | WorkerBatchMessage;

const decoder = new TextDecoder();
let wasmExports: WprscWebExports | null = null;
let workerHandle = 0;
let scratchPtr = 0;
let scratchCap = 0;

function ensureScratch(len: number): number {
  if (!wasmExports) {
    throw new Error("Worker WASM not initialized.");
  }
  if (len <= scratchCap && scratchPtr !== 0) {
    return scratchPtr;
  }
  if (scratchPtr !== 0) {
    wasmExports.wprsc_web_dealloc(scratchPtr, scratchCap);
    scratchPtr = 0;
    scratchCap = 0;
  }
  const nextCap = Math.max(len, 64 * 1024);
  const ptr = wasmExports.wprsc_web_alloc(nextCap);
  if (ptr === 0) {
    throw new Error(`Worker WASM alloc failed for ${nextCap} bytes.`);
  }
  scratchPtr = ptr;
  scratchCap = nextCap;
  return ptr;
}

function readWorkerError(): string {
  if (!wasmExports || workerHandle === 0) {
    return "Worker WASM not initialized.";
  }
  const len = wasmExports.wprsc_web_worker_last_error_len(workerHandle);
  if (len === 0) {
    return "Worker tile decode failed.";
  }
  const ptr = wasmExports.wprsc_web_worker_last_error_ptr(workerHandle);
  return decoder.decode(new Uint8Array(wasmExports.memory.buffer, ptr, len));
}

interface WorkerScopeLike {
  onmessage: ((ev: MessageEvent<InboundMessage>) => Promise<void>) | null;
  postMessage(message: unknown): void;
}

const workerScope = self as unknown as WorkerScopeLike;

workerScope.onmessage = async (ev: MessageEvent<InboundMessage>): Promise<void> => {
  const msg = ev.data;
  if (msg.type === "init") {
    try {
      const instance = await WebAssembly.instantiate(msg.module, {});
      wasmExports = instance.exports as WprscWebExports;
      workerHandle = wasmExports.wprsc_web_worker_new();
      if (workerHandle === 0) {
        workerScope.postMessage({
          type: "init_error",
          error: "wprsc_web_worker_new returned null.",
        });
        return;
      }
      workerScope.postMessage({ type: "ready" });
    } catch (err) {
      workerScope.postMessage({
        type: "init_error",
        error: err instanceof Error ? err.message : String(err),
      });
    }
    return;
  }

  if (msg.type === "sync_dicts") {
    if (!wasmExports || workerHandle === 0) {
      workerScope.postMessage({
        type: "sync_error",
        seq: msg.seq,
        error: "Worker not initialized.",
      });
      return;
    }
    try {
      const ptr = ensureScratch(msg.bytes.byteLength);
      new Uint8Array(wasmExports.memory.buffer, ptr, msg.bytes.byteLength).set(msg.bytes);
      const rc = wasmExports.wprsc_web_worker_apply_dict_sync(
        workerHandle,
        ptr,
        msg.bytes.byteLength,
      );
      if (rc < 0) {
        throw new Error(readWorkerError());
      }
      workerScope.postMessage({ type: "sync_done", seq: msg.seq });
    } catch (err) {
      workerScope.postMessage({
        type: "sync_error",
        seq: msg.seq,
        error: err instanceof Error ? err.message : String(err),
      });
    }
    return;
  }

  if (msg.type === "decode_batch") {
    if (!wasmExports || workerHandle === 0) {
      workerScope.postMessage({
        type: "batch_error",
        seq: msg.seq,
        error: "Worker not initialized.",
      });
      return;
    }
    try {
      const inputView = new Uint8Array(msg.inputSab);
      const outputBytes = new Uint8Array(msg.outputSab);
      const outputDataView = new DataView(msg.outputSab);

      for (const task of msg.tasks) {
        // Reuse single grow-only linear-memory scratch buffer (`W2`) instead of
        // per-tile alloc/dealloc churn.
        const jobPtr = ensureScratch(task.inLen);
        new Uint8Array(wasmExports.memory.buffer, jobPtr, task.inLen).set(
          inputView.subarray(task.inOffset, task.inOffset + task.inLen),
        );
        const decodedLen = wasmExports.wprsc_web_worker_decode_tile(
          workerHandle,
          jobPtr,
          task.inLen,
        );
        if (decodedLen < 0) {
          throw new Error(readWorkerError());
        }
        const expectedLen = task.w * task.h * 4;
        if (decodedLen !== expectedLen) {
          throw new Error(
            `Decoded tile size mismatch: got ${decodedLen}, expected ${expectedLen}.`,
          );
        }
        const outPtr = wasmExports.wprsc_web_worker_result_ptr(workerHandle);
        if (outPtr === 0 && decodedLen > 0) {
          throw new Error("Worker result pointer was null.");
        }
        outputDataView.setUint32(task.outOffset, task.tileIdx, true);
        outputDataView.setUint32(task.outOffset + 4, task.x, true);
        outputDataView.setUint32(task.outOffset + 8, task.y, true);
        outputDataView.setUint32(task.outOffset + 12, task.w, true);
        outputDataView.setUint32(task.outOffset + 16, task.h, true);
        outputDataView.setUint32(task.outOffset + 20, decodedLen, true);
        outputBytes.set(
          new Uint8Array(wasmExports.memory.buffer, outPtr, decodedLen),
          task.outOffset + WORKER_RESULT_HEADER_LEN,
        );
      }
      workerScope.postMessage({ type: "batch_done", seq: msg.seq });
    } catch (err) {
      workerScope.postMessage({
        type: "batch_error",
        seq: msg.seq,
        error: err instanceof Error ? err.message : String(err),
      });
    }
  }
};

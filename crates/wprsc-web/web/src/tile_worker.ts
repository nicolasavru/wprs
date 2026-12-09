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

import type { WprscWebWasmExports } from "./wasm_bridge.js";

interface WorkerInitMessage {
  type: "init";
  module: WebAssembly.Module;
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

type InboundMessage = WorkerInitMessage | WorkerBatchMessage;

const decoder = new TextDecoder();
let wasmExports: WprscWebWasmExports | null = null;
let workerHandle = 0;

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
      wasmExports = instance.exports as WprscWebWasmExports;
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
        const jobPtr = wasmExports.wprsc_web_alloc(task.inLen);
        if (jobPtr === 0) {
          throw new Error(`Worker WASM alloc failed for ${task.inLen} bytes.`);
        }
        try {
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
          const outPtr = wasmExports.wprsc_web_worker_output_ptr(workerHandle);
          outputDataView.setUint32(task.outOffset, task.tileIdx, true);
          outputDataView.setUint32(task.outOffset + 4, task.x, true);
          outputDataView.setUint32(task.outOffset + 8, task.y, true);
          outputDataView.setUint32(task.outOffset + 12, task.w, true);
          outputDataView.setUint32(task.outOffset + 16, task.h, true);
          outputBytes.set(
            new Uint8Array(wasmExports.memory.buffer, outPtr, decodedLen),
            task.outOffset + 20,
          );
        } finally {
          wasmExports.wprsc_web_free(jobPtr, task.inLen);
        }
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

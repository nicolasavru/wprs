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

interface ParsedJobMeta {
  tileIdx: number;
  x: number;
  y: number;
  w: number;
  h: number;
  inOffset: number;
  inLen: number;
  outOffset: number;
}

interface WorkerResponse {
  type: "ready" | "init_error" | "batch_done" | "batch_error";
  seq?: number;
  error?: string;
}

const ENTRY_HEADER_LEN = 24;
const DECODED_ENTRY_HEADER_LEN = 20;

/**
 * Parallel Web Worker pool using `SharedArrayBuffer` to decode `speshka`
 * Zstd/JPEG/Palette tiles concurrently across CPU cores while the main thread
 * preserves deterministic lockstep S3-FIFO `ClientTileCache` order.
 */
export class TileWorkerPool {
  private readonly workers: Worker[] = [];
  private seq = 0;
  private inputSab: SharedArrayBuffer;
  private outputSab: SharedArrayBuffer;

  private constructor(workers: Worker[]) {
    this.workers = workers;
    this.inputSab = new SharedArrayBuffer(1024 * 1024);
    this.outputSab = new SharedArrayBuffer(4 * 1024 * 1024);
  }

  /**
   * Creates and initializes a worker pool if `SharedArrayBuffer` and
   * `crossOriginIsolated` are active; returns `null` otherwise.
   */
  static async tryCreate(
    wasmModule: WebAssembly.Module,
    workerUrl: string | URL = "./tile_worker.js",
  ): Promise<TileWorkerPool | null> {
    if (
      typeof SharedArrayBuffer === "undefined" ||
      typeof Worker === "undefined" ||
      !self.crossOriginIsolated
    ) {
      return null;
    }
    const hw = typeof navigator !== "undefined" ? navigator.hardwareConcurrency || 2 : 2;
    const count = Math.max(2, Math.min(hw - 1, 6));
    const workers: Worker[] = [];

    try {
      await Promise.all(
        Array.from({ length: count }, async () => {
          const worker = new Worker(workerUrl, { type: "module" });
          workers.push(worker);
          await new Promise<void>((resolve, reject) => {
            const onMessage = (ev: MessageEvent<WorkerResponse>): void => {
              worker.removeEventListener("message", onMessage);
              worker.removeEventListener("error", onError);
              if (ev.data.type === "ready") {
                resolve();
              } else {
                reject(new Error(ev.data.error ?? "Worker init failed."));
              }
            };
            const onError = (err: ErrorEvent): void => {
              worker.removeEventListener("message", onMessage);
              worker.removeEventListener("error", onError);
              reject(new Error(err.message || "Worker script failed to load."));
            };
            worker.addEventListener("message", onMessage);
            worker.addEventListener("error", onError);
            worker.postMessage({ type: "init", module: wasmModule });
          });
        }),
      );
      return new TileWorkerPool(workers);
    } catch {
      for (const w of workers) {
        w.terminate();
      }
      return null;
    }
  }

  get workerCount(): number {
    return this.workers.length;
  }

  /**
   * Decodes a packed batch produced by `wprsc_web_parallel_jobs_ptr` in
   * parallel across the worker pool and returns the packed decoded batch ready
   * for `wprsc_web_finish_parallel_frame`.
   */
  async decodeBatch(packedBatch: Uint8Array): Promise<Uint8Array> {
    if (packedBatch.byteLength < 4) {
      throw new Error("Packed worker batch truncated.");
    }
    const view = new DataView(
      packedBatch.buffer,
      packedBatch.byteOffset,
      packedBatch.byteLength,
    );
    const count = view.getUint32(0, true);
    const tasks: ParsedJobMeta[] = [];
    let inPos = 4;
    let outPos = 4;

    for (let i = 0; i < count; i++) {
      if (inPos + ENTRY_HEADER_LEN > packedBatch.byteLength) {
        throw new Error("Packed worker batch entry truncated.");
      }
      const tileIdx = view.getUint32(inPos, true);
      const x = view.getUint32(inPos + 4, true);
      const y = view.getUint32(inPos + 8, true);
      const w = view.getUint32(inPos + 12, true);
      const h = view.getUint32(inPos + 16, true);
      const jobLen = view.getUint32(inPos + 20, true);
      const jobOffset = inPos + ENTRY_HEADER_LEN;
      if (jobOffset + jobLen > packedBatch.byteLength) {
        throw new Error("Packed worker batch job payload truncated.");
      }
      tasks.push({
        tileIdx,
        x,
        y,
        w,
        h,
        inOffset: jobOffset,
        inLen: jobLen,
        outOffset: outPos,
      });
      inPos = jobOffset + jobLen;
      outPos += DECODED_ENTRY_HEADER_LEN + w * h * 4;
    }

    if (this.inputSab.byteLength < packedBatch.byteLength) {
      this.inputSab = new SharedArrayBuffer(
        Math.max(packedBatch.byteLength, this.inputSab.byteLength * 2),
      );
    }
    if (this.outputSab.byteLength < outPos) {
      this.outputSab = new SharedArrayBuffer(
        Math.max(outPos, this.outputSab.byteLength * 2),
      );
    }

    new Uint8Array(this.inputSab, 0, packedBatch.byteLength).set(packedBatch);
    new DataView(this.outputSab).setUint32(0, count, true);

    const activeWorkers = Math.min(this.workers.length, tasks.length);
    const buckets: ParsedJobMeta[][] = Array.from(
      { length: activeWorkers },
      () => [],
    );
    for (let i = 0; i < tasks.length; i++) {
      const task = tasks[i];
      const bucket = buckets[i % activeWorkers];
      if (task && bucket) {
        bucket.push(task);
      }
    }

    const seq = ++this.seq;
    await Promise.all(
      buckets.map((workerTasks, idx) => {
        const worker = this.workers[idx];
        if (!worker || workerTasks.length === 0) {
          return Promise.resolve();
        }
        return new Promise<void>((resolve, reject) => {
          const cleanup = (): void => {
            worker.removeEventListener("message", onMessage);
            worker.removeEventListener("error", onError);
            worker.removeEventListener("messageerror", onMessageError);
          };
          const onMessage = (ev: MessageEvent<WorkerResponse>): void => {
            if (ev.data.seq !== seq) {
              return;
            }
            cleanup();
            if (ev.data.type === "batch_done") {
              resolve();
            } else {
              reject(new Error(ev.data.error ?? "Worker batch decode failed."));
            }
          };
          const onError = (err: ErrorEvent): void => {
            cleanup();
            reject(new Error(err.message || "Worker crashed during tile decode."));
          };
          const onMessageError = (): void => {
            cleanup();
            reject(new Error("Worker message deserialization failed."));
          };
          worker.addEventListener("message", onMessage);
          worker.addEventListener("error", onError);
          worker.addEventListener("messageerror", onMessageError);
          worker.postMessage({
            type: "decode_batch",
            seq,
            inputSab: this.inputSab,
            outputSab: this.outputSab,
            tasks: workerTasks,
          });
        });
      }),
    );

    // Copy out into a plain Uint8Array before passing into WASM memory.
    return new Uint8Array(this.outputSab, 0, outPos).slice();
  }

  dispose(): void {
    for (const w of this.workers) {
      w.terminate();
    }
    this.workers.length = 0;
  }
}

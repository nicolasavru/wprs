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

/** Matches `worker.rs::WORKER_JOB_HEADER_LEN` (28 bytes). */
export const WORKER_JOB_HEADER_LEN = 28;

/** Matches `worker.rs::WORKER_RESULT_HEADER_LEN` (24 bytes). */
export const WORKER_RESULT_HEADER_LEN = 24;

const MAX_RETAINED_SLOT_INPUT_BYTES = 2 * 1024 * 1024;
const MAX_RETAINED_SLOT_OUTPUT_BYTES = 8 * 1024 * 1024;
const CHUNK_TIMEOUT_MS = 10_000;

export interface ParsedJobMeta {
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
  type: "ready" | "init_error" | "sync_done" | "sync_error" | "batch_done" | "batch_error";
  seq?: number;
  error?: string;
}

interface SabChunkSlot {
  inputSab: SharedArrayBuffer;
  outputSab: SharedArrayBuffer;
  inUse: boolean;
}

/**
 * Pure parser for a packed batch produced by `worker.rs::pack_worker_tile_batch`
 * (28-byte job header) computing exact output offsets for the 24-byte decoded
 * result batch format.
 */
export function parsePackedWorkerBatch(packedBatch: Uint8Array): {
  count: number;
  tasks: ParsedJobMeta[];
  totalOutputBytes: number;
} {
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
    if (inPos + WORKER_JOB_HEADER_LEN > packedBatch.byteLength) {
      throw new Error("Packed worker batch entry truncated.");
    }
    const tileIdx = view.getUint32(inPos, true);
    const x = view.getUint32(inPos + 4, true);
    const y = view.getUint32(inPos + 8, true);
    const w = view.getUint32(inPos + 12, true);
    const h = view.getUint32(inPos + 16, true);
    const payloadLen = view.getUint32(inPos + 24, true);
    const jobLen = WORKER_JOB_HEADER_LEN + payloadLen;
    if (inPos + jobLen > packedBatch.byteLength) {
      throw new Error("Packed worker batch job payload truncated.");
    }
    tasks.push({
      tileIdx,
      x,
      y,
      w,
      h,
      inOffset: inPos,
      inLen: jobLen,
      outOffset: outPos,
    });
    inPos += jobLen;
    outPos += WORKER_RESULT_HEADER_LEN + w * h * 4;
  }
  if (inPos !== packedBatch.byteLength) {
    throw new Error(`Packed worker batch has ${packedBatch.byteLength - inPos} trailing bytes.`);
  }
  return { count, tasks, totalOutputBytes: outPos };
}

/**
 * Assigns tasks across `workerCount` buckets using Longest-Processing-Time
 * (LPT) scheduling weighted by compressed payload length so heavy JPEG/Zstd
 * tiles never tail-stall a single worker (`W2`).
 */
export function partitionTasksLpt(
  tasks: readonly ParsedJobMeta[],
  workerCount: number,
): ParsedJobMeta[][] {
  const active = Math.max(1, Math.min(workerCount, tasks.length));
  const buckets: ParsedJobMeta[][] = Array.from({ length: active }, () => []);
  const loads = new Array<number>(active).fill(0);
  const sorted = [...tasks].sort((a, b) => b.inLen - a.inLen);
  for (const task of sorted) {
    let best = 0;
    for (let i = 1; i < active; i++) {
      if (loads[i]! < loads[best]!) {
        best = i;
      }
    }
    buckets[best]!.push(task);
    loads[best] = loads[best]! + task.inLen;
  }
  return buckets;
}

/**
 * Streaming parallel Web Worker pool (`27.1`, `B12`, `W2`):
 * - Allocates per-in-flight-chunk isolated `SharedArrayBuffer` slots so
 *   concurrent chunks and reconnects NEVER resize or alias an active SAB.
 * - Replicates `20.2.B` `BandDictOp` updates across all workers (and retains
 *   history since last reset to replay onto any respawned worker).
 * - Uses LPT tile partitioning and bounded per-chunk timeouts.
 */
export class TileWorkerPool {
  private readonly workers: Worker[] = [];
  private readonly slots: SabChunkSlot[] = [];
  private readonly dictHistory: Uint8Array[] = [];
  private seq = 0;
  private generation = 0;
  private dictSyncChain: Promise<void> = Promise.resolve();

  private constructor(workers: Worker[]) {
    this.workers = workers;
  }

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
   * Invalidates in-flight generations on reconnect and trims oversized idle
   * `SharedArrayBuffer` slots without reallocating buffers currently held by
   * workers (`B12`, `S14`).
   */
  resetForReconnect(): void {
    this.generation += 1;
    for (let i = this.slots.length - 1; i >= 0; i--) {
      const slot = this.slots[i]!;
      if (!slot.inUse) {
        if (
          slot.inputSab.byteLength > MAX_RETAINED_SLOT_INPUT_BYTES ||
          slot.outputSab.byteLength > MAX_RETAINED_SLOT_OUTPUT_BYTES ||
          this.slots.length > 2
        ) {
          this.slots.splice(i, 1);
        }
      }
    }
  }

  /**
   * Broadcasts an encoded `BandDictOp` sync batch (`reset` + ops) to every
   * worker in strict order ahead of subsequent `decodeBatch` calls (`27.1`).
   */
  syncDicts(bytes: Uint8Array): Promise<void> {
    if (this.workers.length === 0 || bytes.byteLength === 0) {
      return Promise.resolve();
    }
    const copy = bytes.slice();
    if (copy[0] !== 0) {
      this.dictHistory.length = 0;
    }
    this.dictHistory.push(copy);

    const run = this.dictSyncChain.then(async () => {
      const seq = ++this.seq;
      await Promise.all(
        this.workers.map((worker) => this.postSyncToWorker(worker, seq, copy)),
      );
    });
    this.dictSyncChain = run.catch(() => {});
    return run;
  }

  private postSyncToWorker(worker: Worker, seq: number, bytes: Uint8Array): Promise<void> {
    return new Promise<void>((resolve, reject) => {
      const timer = setTimeout(() => {
        cleanup();
        reject(new Error("Worker dict sync timed out."));
      }, CHUNK_TIMEOUT_MS);
      const cleanup = (): void => {
        clearTimeout(timer);
        worker.removeEventListener("message", onMessage);
        worker.removeEventListener("error", onError);
        worker.removeEventListener("messageerror", onMessageError);
      };
      const onMessage = (ev: MessageEvent<WorkerResponse>): void => {
        if (ev.data.seq !== seq) return;
        cleanup();
        if (ev.data.type === "sync_done") {
          resolve();
        } else {
          reject(new Error(ev.data.error ?? "Worker dict sync failed."));
        }
      };
      const onError = (err: ErrorEvent): void => {
        cleanup();
        reject(new Error(err.message || "Worker crashed during dict sync."));
      };
      const onMessageError = (): void => {
        cleanup();
        reject(new Error("Worker dict sync message deserialization failed."));
      };
      worker.addEventListener("message", onMessage);
      worker.addEventListener("error", onError);
      worker.addEventListener("messageerror", onMessageError);
      worker.postMessage({ type: "sync_dicts", seq, bytes });
    });
  }

  private acquireSlot(inputBytes: number, outputBytes: number): SabChunkSlot {
    for (const slot of this.slots) {
      if (!slot.inUse) {
        if (slot.inputSab.byteLength < inputBytes) {
          slot.inputSab = new SharedArrayBuffer(
            Math.max(inputBytes, slot.inputSab.byteLength * 2),
          );
        }
        if (slot.outputSab.byteLength < outputBytes) {
          slot.outputSab = new SharedArrayBuffer(
            Math.max(outputBytes, slot.outputSab.byteLength * 2),
          );
        }
        slot.inUse = true;
        return slot;
      }
    }
    const slot: SabChunkSlot = {
      inputSab: new SharedArrayBuffer(Math.max(256 * 1024, inputBytes)),
      outputSab: new SharedArrayBuffer(Math.max(1024 * 1024, outputBytes)),
      inUse: true,
    };
    this.slots.push(slot);
    return slot;
  }

  private releaseSlot(slot: SabChunkSlot): void {
    slot.inUse = false;
    if (
      slot.inputSab.byteLength > MAX_RETAINED_SLOT_INPUT_BYTES ||
      slot.outputSab.byteLength > MAX_RETAINED_SLOT_OUTPUT_BYTES
    ) {
      const idx = this.slots.indexOf(slot);
      if (idx >= 0) {
        this.slots.splice(idx, 1);
      }
    }
  }

  /**
   * Decodes a streaming chunk batch produced by `wprsc_web_chunk_jobs_ptr` in
   * parallel across the worker pool and returns the packed decoded result batch.
   */
  async decodeBatch(packedBatch: Uint8Array): Promise<Uint8Array> {
    await this.dictSyncChain;
    const gen = this.generation;
    const { count, tasks, totalOutputBytes } = parsePackedWorkerBatch(packedBatch);
    if (count === 0) {
      return new Uint8Array([0, 0, 0, 0]);
    }

    const slot = this.acquireSlot(packedBatch.byteLength, totalOutputBytes);
    try {
      new Uint8Array(slot.inputSab, 0, packedBatch.byteLength).set(packedBatch);
      new DataView(slot.outputSab).setUint32(0, count, true);

      const buckets = partitionTasksLpt(tasks, this.workers.length);
      const seq = ++this.seq;
      await Promise.all(
        buckets.map((workerTasks, idx) => {
          const worker = this.workers[idx];
          if (!worker || workerTasks.length === 0) {
            return Promise.resolve();
          }
          return new Promise<void>((resolve, reject) => {
            const timer = setTimeout(() => {
              cleanup();
              reject(new Error("Worker tile chunk decode timed out."));
            }, CHUNK_TIMEOUT_MS);
            const cleanup = (): void => {
              clearTimeout(timer);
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
              inputSab: slot.inputSab,
              outputSab: slot.outputSab,
              tasks: workerTasks,
            });
          });
        }),
      );

      if (gen !== this.generation) {
        throw new Error("Worker pool generation invalidated during reconnect.");
      }
      return new Uint8Array(slot.outputSab, 0, totalOutputBytes).slice();
    } finally {
      this.releaseSlot(slot);
    }
  }

  dispose(): void {
    this.generation += 1;
    for (const w of this.workers) {
      w.terminate();
    }
    this.workers.length = 0;
    this.slots.length = 0;
    this.dictHistory.length = 0;
  }
}

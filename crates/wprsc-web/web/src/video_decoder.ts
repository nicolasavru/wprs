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

import { videoCodecStringForFrame } from "./capabilities.js";
import type { VideoContentType } from "./types.js";

export interface VideoFrameMetadata {
  clientId: string;
  surfaceId: string;
  frameSeq: string;
  codec: string;
  colorSpace: string;
  contentType: VideoContentType;
  captureTsUs: number;
  bufWidth: number;
  bufHeight: number;
  dstX: number;
  dstY: number;
  dstWidth: number;
  dstHeight: number;
  encodedWidth: number;
  encodedHeight: number;
  isKeyframe: boolean;
}

export interface DecodedVideoOutput {
  frame: VideoFrame;
  meta: VideoFrameMetadata;
}

export interface VideoDecoderCallbacks {
  onFrame: (out: DecodedVideoOutput) => void;
  /** Emitted immediately on decode completion (before playout pacing) so
   * `wprsd` flow-control credits are never starved (`E6`). */
  onFrameDecodedAck: (frameSeq: string) => void;
  /** Emitted when a queued/dropped frame skips output so ack credits stay balanced (`W4`). */
  onDroppedFrame: (frameSeq: string) => void;
  /** Requests a Picture Loss Indication (AV1 keyframe) without resetting tile cache (`B3`). */
  onRequestKeyframe: (clientId: string, surfaceId: string) => void;
}

const MAX_DECODE_QUEUE_SIZE = 4;
const KEYFRAME_REQUEST_COOLDOWN_MS = 1000;
const MAX_PENDING_META = 16;

/** Maximum paced video hold window on jittery WAN links (`E6`). */
const MAX_JITTER_HOLD_MS = 60;
/** Maximum allowed AV-sync video delay (`E7` / `E6`), strictly on `video` content. */
export const MAX_AV_SYNC_VIDEO_DELAY_MS = 150;
/** Maximum slew rate (`16 ms/s`) when gliding AV-sync video delay. */
const MAX_AV_SYNC_SLEW_MS_PER_SEC = 16;
/** LAN jitter cutoff (`< 4 ms` => `0 ms` playout buffer). */
const LAN_JITTER_CUTOFF_MS = 4;
const MAX_PACER_QUEUE = 6;

interface PacedEntry {
  out: DecodedVideoOutput;
  releaseAtMs: number;
}

/**
 * Adaptive WebCodecs video playout pacer gated strictly on `contentType === "video"`
 * (`43.4.A` `E6`):
 * - `game`, `none`, `photo`: `0 ms` delay (immediate presentation).
 * - `video` on LAN (inter-arrival jitter `< 4 ms` and no AV-sync delay): `0 ms` delay.
 * - `video` on jittery WAN: holds `16..60 ms` and releases at most 1 frame per
 *   display `rAF` so bursty arrivals do not overwrite each other.
 * - Optional AV-sync target delay (`0..=150 ms`, slewed `<= 16 ms/s`) for
 *   Bluetooth/high-latency audio sinks (`E7`), strictly gated on `video`.
 */
export class VideoPlayoutPacer {
  private readonly queues = new Map<string, PacedEntry[]>();
  private lastArrivalMs = new Map<string, number>();
  private lastPtsUs = new Map<string, number>();
  private jitterEwmaMs = new Map<string, number>();
  private targetAvSyncDelayMs = 0;
  private currentAvSyncDelayMs = 0;
  private lastSlewMs = 0;

  setAvSyncVideoDelayMs(targetMs: number): void {
    this.targetAvSyncDelayMs = Math.max(0, Math.min(MAX_AV_SYNC_VIDEO_DELAY_MS, targetMs));
  }

  currentAvSyncDelay(): number {
    return this.currentAvSyncDelayMs;
  }

  /**
   * Enqueues a decoded frame or returns it immediately when pacing is bypassed
   * (`0 ms` on `game`/`none`/`photo` or low-jitter LAN without AV-sync delay).
   */
  enqueue(surfaceKey: string, out: DecodedVideoOutput, nowMs: number): DecodedVideoOutput | null {
    // Never delay interactive desktop or gaming frames (`E6`).
    if (out.meta.contentType !== "video") {
      this.dropSurface(surfaceKey);
      return out;
    }

    // Track inter-arrival jitter vs PTS delta.
    const prevArr = this.lastArrivalMs.get(surfaceKey);
    const prevPts = this.lastPtsUs.get(surfaceKey);
    let jitterMs = this.jitterEwmaMs.get(surfaceKey) ?? 0;
    if (prevArr !== undefined && prevPts !== undefined && out.meta.captureTsUs > prevPts) {
      const arrivalDeltaMs = nowMs - prevArr;
      const ptsDeltaMs = (out.meta.captureTsUs - prevPts) / 1000;
      const sampleJitter = Math.abs(arrivalDeltaMs - ptsDeltaMs);
      jitterMs = jitterMs === 0 ? sampleJitter : jitterMs * 0.8 + sampleJitter * 0.2;
      this.jitterEwmaMs.set(surfaceKey, jitterMs);
    }
    this.lastArrivalMs.set(surfaceKey, nowMs);
    this.lastPtsUs.set(surfaceKey, out.meta.captureTsUs);

    this.advanceSlew(nowMs);

    const jitterHoldMs =
      jitterMs < LAN_JITTER_CUTOFF_MS
        ? 0
        : Math.max(16, Math.min(MAX_JITTER_HOLD_MS, Math.round(jitterMs * 2)));
    const totalDelayMs = Math.max(jitterHoldMs, this.currentAvSyncDelayMs);

    const existing = this.queues.get(surfaceKey);
    if (totalDelayMs <= 0 && (!existing || existing.length === 0)) {
      return out;
    }

    const q = existing ?? [];
    if (!existing) {
      this.queues.set(surfaceKey, q);
    }
    // Bound queue depth cleanly (closing oldest dropped VideoFrame to prevent GPU leaks).
    while (q.length >= MAX_PACER_QUEUE) {
      const dropped = q.shift()!;
      dropped.out.frame.close();
    }
    q.push({ out, releaseAtMs: nowMs + totalDelayMs });
    return null;
  }

  /**
   * Pops at most one ready frame per surface at `nowMs` (typically called once
   * per `requestAnimationFrame`), preserving smooth cadence without burst drops.
   */
  drainReady(nowMs: number): DecodedVideoOutput[] {
    this.advanceSlew(nowMs);
    const ready: DecodedVideoOutput[] = [];
    for (const [key, q] of this.queues) {
      if (q.length === 0) {
        this.queues.delete(key);
        continue;
      }
      // If multiple frames are already past due, skip stale intermediate ones
      // so latency catches up while still presenting the freshest due frame.
      let picked: PacedEntry | null = null;
      while (q.length > 0 && q[0]!.releaseAtMs <= nowMs) {
        if (picked) {
          picked.out.frame.close();
        }
        picked = q.shift()!;
      }
      if (picked) {
        ready.push(picked.out);
      }
      if (q.length === 0) {
        this.queues.delete(key);
      }
    }
    return ready;
  }

  hasPending(): boolean {
    return this.queues.size > 0;
  }

  dropSurface(surfaceKey: string): void {
    const q = this.queues.get(surfaceKey);
    if (q) {
      for (const entry of q) {
        entry.out.frame.close();
      }
      this.queues.delete(surfaceKey);
    }
    this.lastArrivalMs.delete(surfaceKey);
    this.lastPtsUs.delete(surfaceKey);
    this.jitterEwmaMs.delete(surfaceKey);
  }

  clear(): void {
    for (const q of this.queues.values()) {
      for (const entry of q) {
        entry.out.frame.close();
      }
    }
    this.queues.clear();
    this.lastArrivalMs.clear();
    this.lastPtsUs.clear();
    this.jitterEwmaMs.clear();
    this.currentAvSyncDelayMs = 0;
    this.targetAvSyncDelayMs = 0;
    this.lastSlewMs = 0;
  }

  private advanceSlew(nowMs: number): void {
    if (this.lastSlewMs === 0) {
      this.lastSlewMs = nowMs;
      return;
    }
    const dtSec = Math.max(0, Math.min(0.5, (nowMs - this.lastSlewMs) / 1000));
    this.lastSlewMs = nowMs;
    const maxStep = MAX_AV_SYNC_SLEW_MS_PER_SEC * dtSec;
    const diff = this.targetAvSyncDelayMs - this.currentAvSyncDelayMs;
    if (Math.abs(diff) <= maxStep) {
      this.currentAvSyncDelayMs = this.targetAvSyncDelayMs;
    } else {
      this.currentAvSyncDelayMs += Math.sign(diff) * maxStep;
    }
  }
}

interface PendingMetaEntry {
  timestamp: number;
  meta: VideoFrameMetadata;
}

interface SurfaceDecoderState {
  decoder: VideoDecoder;
  codec: string;
  codecString: string;
  codedWidth: number;
  codedHeight: number;
  colorSpace: string;
  epoch: number;
  awaitingKeyframe: boolean;
  syntheticPts: number;
  pending: PendingMetaEntry[];
}

export function buildVideoColorSpace(cs: string): VideoColorSpaceInit {
  // Desktop frames are encoded with sRGB transfer (`TC_SRGB=13`, `iec61966-2-1`)
  // and BT.709 primaries/matrix (`35.10.A`, `CM3`).
  return {
    primaries: "bt709",
    transfer: "iec61966-2-1",
    matrix: "bt709",
    fullRange: cs === "bt709_full",
  };
}

export function buildVideoDecoderConfig(
  codec: string,
  codecString: string,
  codedWidth: number,
  codedHeight: number,
  colorSpace: string,
): VideoDecoderConfig {
  const cfg: VideoDecoderConfig = {
    codec: codecString,
    codedWidth,
    codedHeight,
    colorSpace: buildVideoColorSpace(colorSpace),
    hardwareAcceleration: "no-preference",
    optimizeForLatency: true,
  };
  if (codec === "h264") {
    cfg.avc = { format: "annexb" };
  } else if (codec === "h265") {
    cfg.hevc = { format: "annexb" };
  }
  return cfg;
}

/**
 * Manages per-surface WebCodecs `VideoDecoder` instances for AV1, H.264, and
 * H.265 sub-rect and full-surface video frames (`9b`, `9c`, `B2`, `B3`, `B4`, `W4`, `E6`).
 */
export class VideoDecoderPool {
  private readonly cb: VideoDecoderCallbacks;
  private readonly decoders = new Map<string, SurfaceDecoderState>();
  /** Per-surface monotonic generation incremented on every `speshka` frame or
   * eviction so stale async `VideoFrame` outputs are discarded (`B2`). */
  private readonly surfaceEpochs = new Map<string, number>();
  /** Separate PLI cooldown tracker that survives decoder disposal (`B3`). */
  private readonly lastKeyframeRequestMs = new Map<string, number>();
  /** Surfaces waiting for a keyframe prior to decoder creation (`B3`). */
  private readonly awaitingKeyframeSet = new Set<string>();
  private hevcPrefix: "hvc1" | "hev1" = "hvc1";
  readonly pacer = new VideoPlayoutPacer();
  private rafId: number | null = null;

  constructor(cb: VideoDecoderCallbacks) {
    this.cb = cb;
  }

  setHevcPrefix(prefix: "hvc1" | "hev1"): void {
    this.hevcPrefix = prefix;
  }

  /**
   * Called whenever a `speshka` tile frame arrives for `surfaceKey` (`B2`):
   * bumps the surface epoch so any in-flight WebCodecs frame is ignored, drops
   * paced video frames, and closes the idle `VideoDecoder`.
   */
  onSpeshkaFrame(surfaceKey: string): void {
    const nextEpoch = (this.surfaceEpochs.get(surfaceKey) ?? 0) + 1;
    this.surfaceEpochs.set(surfaceKey, nextEpoch);
    this.pacer.dropSurface(surfaceKey);
    const existing = this.decoders.get(surfaceKey);
    if (existing) {
      this.closeState(surfaceKey, existing);
    }
    this.awaitingKeyframeSet.delete(surfaceKey);
  }

  decode(surfaceKey: string, meta: VideoFrameMetadata, payload: Uint8Array): void {
    if (typeof VideoDecoder === "undefined") {
      this.cb.onDroppedFrame(meta.frameSeq);
      return;
    }

    // Check `awaitingKeyframe` BEFORE creating a `VideoDecoder` (`B3`).
    let state = this.decoders.get(surfaceKey);
    const waitingKey = state ? state.awaitingKeyframe : this.awaitingKeyframeSet.has(surfaceKey);
    if ((!state || waitingKey) && !meta.isKeyframe) {
      this.awaitingKeyframeSet.add(surfaceKey);
      this.maybeRequestKeyframe(surfaceKey, meta.clientId, meta.surfaceId);
      this.cb.onDroppedFrame(meta.frameSeq);
      return;
    }

    const codecString =
      meta.isKeyframe || !state || state.codec !== meta.codec
        ? videoCodecStringForFrame(
            meta.codec,
            payload,
            meta.encodedWidth,
            meta.encodedHeight,
            this.hevcPrefix,
          )
        : state.codecString;

    // Recreate `VideoDecoder` cleanly when switching codec family (e.g. AV1 <-> H.264/H.265, `9c`).
    if (state && state.codec !== meta.codec) {
      if (!meta.isKeyframe) {
        state.awaitingKeyframe = true;
        this.awaitingKeyframeSet.add(surfaceKey);
        this.maybeRequestKeyframe(surfaceKey, meta.clientId, meta.surfaceId);
        this.cb.onDroppedFrame(meta.frameSeq);
        return;
      }
      this.closeState(surfaceKey, state);
      state = undefined;
    }

    if (!state || state.decoder.state === "closed") {
      const created = this.createSurfaceDecoder(
        surfaceKey,
        meta.clientId,
        meta.surfaceId,
        meta.codec,
        codecString,
        meta.encodedWidth,
        meta.encodedHeight,
        meta.colorSpace,
      );
      if (!created) {
        this.awaitingKeyframeSet.add(surfaceKey);
        this.maybeRequestKeyframe(surfaceKey, meta.clientId, meta.surfaceId);
        this.cb.onDroppedFrame(meta.frameSeq);
        return;
      }
      state = created;
      this.decoders.set(surfaceKey, state);
    } else if (
      state.codedWidth !== meta.encodedWidth ||
      state.codedHeight !== meta.encodedHeight ||
      state.colorSpace !== meta.colorSpace ||
      (meta.isKeyframe && state.codecString !== codecString)
    ) {
      // In-place reconfigure on resize / color-space / codec level change (`B4`, `35.9.A`).
      if (!meta.isKeyframe) {
        state.awaitingKeyframe = true;
        this.awaitingKeyframeSet.add(surfaceKey);
        this.maybeRequestKeyframe(surfaceKey, meta.clientId, meta.surfaceId);
        this.cb.onDroppedFrame(meta.frameSeq);
        return;
      }
      try {
        state.decoder.configure(
          buildVideoDecoderConfig(
            meta.codec,
            codecString,
            meta.encodedWidth,
            meta.encodedHeight,
            meta.colorSpace,
          ),
        );
        state.codecString = codecString;
        state.codedWidth = meta.encodedWidth;
        state.codedHeight = meta.encodedHeight;
        state.colorSpace = meta.colorSpace;
      } catch {
        this.closeState(surfaceKey, state);
        this.awaitingKeyframeSet.add(surfaceKey);
        this.maybeRequestKeyframe(surfaceKey, meta.clientId, meta.surfaceId);
        this.cb.onDroppedFrame(meta.frameSeq);
        return;
      }
    }

    // Backpressure guard (`W4`): bound decode queue depth so slow SW decoders
    // shed delta frames and recover cleanly with a PLI keyframe.
    if (state.decoder.decodeQueueSize >= MAX_DECODE_QUEUE_SIZE) {
      if (!meta.isKeyframe) {
        state.awaitingKeyframe = true;
        this.awaitingKeyframeSet.add(surfaceKey);
        this.maybeRequestKeyframe(surfaceKey, meta.clientId, meta.surfaceId);
        this.cb.onDroppedFrame(meta.frameSeq);
        return;
      }
      try {
        state.decoder.reset();
        state.decoder.configure(
          buildVideoDecoderConfig(
            meta.codec,
            codecString,
            meta.encodedWidth,
            meta.encodedHeight,
            meta.colorSpace,
          ),
        );
        for (const dropped of state.pending) {
          this.cb.onDroppedFrame(dropped.meta.frameSeq);
        }
        state.pending.length = 0;
      } catch {
        this.closeState(surfaceKey, state);
        this.cb.onDroppedFrame(meta.frameSeq);
        return;
      }
    }

    if (meta.isKeyframe) {
      state.awaitingKeyframe = false;
      this.awaitingKeyframeSet.delete(surfaceKey);
    }

    // Pass real `capture_ts_us` PTS when available (`E6`); ensure monotonic
    // timestamp so WebCodecs matches `pending` entries unambiguously.
    let ts = meta.captureTsUs > 0 ? meta.captureTsUs : state.syntheticPts + 16_667;
    if (ts <= state.syntheticPts) {
      ts = state.syntheticPts + 1;
    }
    state.syntheticPts = ts;

    while (state.pending.length >= MAX_PENDING_META) {
      const evicted = state.pending.shift()!;
      this.cb.onDroppedFrame(evicted.meta.frameSeq);
    }
    state.pending.push({ timestamp: ts, meta });

    try {
      const chunk = new EncodedVideoChunk({
        type: meta.isKeyframe ? "key" : "delta",
        timestamp: ts,
        data: payload,
      });
      state.decoder.decode(chunk);
    } catch {
      const failed = state.pending.pop();
      if (failed) {
        this.cb.onDroppedFrame(failed.meta.frameSeq);
      }
      this.closeState(surfaceKey, state);
      this.awaitingKeyframeSet.add(surfaceKey);
      this.maybeRequestKeyframe(surfaceKey, meta.clientId, meta.surfaceId);
    }
  }

  private createSurfaceDecoder(
    surfaceKey: string,
    clientId: string,
    surfaceId: string,
    codec: string,
    codecString: string,
    codedWidth: number,
    codedHeight: number,
    colorSpace: string,
  ): SurfaceDecoderState | null {
    const epoch = (this.surfaceEpochs.get(surfaceKey) ?? 0) + 1;
    this.surfaceEpochs.set(surfaceKey, epoch);
    const state: SurfaceDecoderState = {
      decoder: null as unknown as VideoDecoder,
      codec,
      codecString,
      codedWidth,
      codedHeight,
      colorSpace,
      epoch,
      awaitingKeyframe: true,
      syntheticPts: 0,
      pending: [],
    };
    try {
      const decoder = new VideoDecoder({
        output: (frame: VideoFrame) => {
          this.handleDecodedOutput(surfaceKey, state, frame);
        },
        error: () => {
          this.closeState(surfaceKey, state);
          this.awaitingKeyframeSet.add(surfaceKey);
          this.maybeRequestKeyframe(surfaceKey, clientId, surfaceId);
        },
      });
      decoder.configure(
        buildVideoDecoderConfig(codec, codecString, codedWidth, codedHeight, colorSpace),
      );
      state.decoder = decoder;
      return state;
    } catch {
      return null;
    }
  }

  private handleDecodedOutput(
    surfaceKey: string,
    state: SurfaceDecoderState,
    frame: VideoFrame,
  ): void {
    // Discard stale output from a superseded decoder or after a speshka frame (`B2`).
    if (this.surfaceEpochs.get(surfaceKey) !== state.epoch) {
      frame.close();
      return;
    }
    let metaEntry: PendingMetaEntry | undefined;
    const matchIdx = state.pending.findIndex((p) => p.timestamp === frame.timestamp);
    if (matchIdx >= 0) {
      // Evict any earlier unmatched pending entries cleanly (`W4`).
      for (let i = 0; i < matchIdx; i++) {
        this.cb.onDroppedFrame(state.pending[i]!.meta.frameSeq);
      }
      metaEntry = state.pending[matchIdx];
      state.pending.splice(0, matchIdx + 1);
    } else if (state.pending.length > 0) {
      metaEntry = state.pending.shift();
    }
    if (!metaEntry) {
      frame.close();
      return;
    }

    // Ack immediately upon decode completion so playout pacing never stalls `wprsd` (`E6`).
    this.cb.onFrameDecodedAck(metaEntry.meta.frameSeq);

    const out: DecodedVideoOutput = { frame, meta: metaEntry.meta };
    const nowMs = typeof performance !== "undefined" ? performance.now() : Date.now();
    const immediate = this.pacer.enqueue(surfaceKey, out, nowMs);
    if (immediate) {
      this.cb.onFrame(immediate);
    } else {
      this.ensurePacerLoop();
    }
  }

  private ensurePacerLoop(): void {
    if (this.rafId !== null || typeof requestAnimationFrame !== "function") {
      return;
    }
    const tick = (): void => {
      this.rafId = null;
      const nowMs = typeof performance !== "undefined" ? performance.now() : Date.now();
      const ready = this.pacer.drainReady(nowMs);
      for (const out of ready) {
        this.cb.onFrame(out);
      }
      if (this.pacer.hasPending()) {
        this.ensurePacerLoop();
      }
    };
    this.rafId = requestAnimationFrame(tick);
  }

  private maybeRequestKeyframe(surfaceKey: string, clientId: string, surfaceId: string): void {
    const now = typeof performance !== "undefined" ? performance.now() : Date.now();
    const prev = this.lastKeyframeRequestMs.get(surfaceKey) ?? -1e9;
    if (now - prev >= KEYFRAME_REQUEST_COOLDOWN_MS) {
      this.lastKeyframeRequestMs.set(surfaceKey, now);
      this.cb.onRequestKeyframe(clientId, surfaceId);
    }
  }

  private closeState(surfaceKey: string, state: SurfaceDecoderState): void {
    if (this.decoders.get(surfaceKey) === state) {
      this.decoders.delete(surfaceKey);
    }
    for (const entry of state.pending) {
      this.cb.onDroppedFrame(entry.meta.frameSeq);
    }
    state.pending.length = 0;
    try {
      if (state.decoder && state.decoder.state !== "closed") {
        state.decoder.close();
      }
    } catch {
      // Ignore already-closed decoder errors.
    }
  }

  deleteSurface(surfaceKey: string): void {
    this.surfaceEpochs.set(surfaceKey, (this.surfaceEpochs.get(surfaceKey) ?? 0) + 1);
    this.pacer.dropSurface(surfaceKey);
    this.awaitingKeyframeSet.delete(surfaceKey);
    this.lastKeyframeRequestMs.delete(surfaceKey);
    const existing = this.decoders.get(surfaceKey);
    if (existing) {
      this.closeState(surfaceKey, existing);
    }
  }

  closeAll(): void {
    if (this.rafId !== null && typeof cancelAnimationFrame === "function") {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
    this.pacer.clear();
    for (const [key, state] of this.decoders) {
      this.surfaceEpochs.set(key, (this.surfaceEpochs.get(key) ?? 0) + 1);
      try {
        if (state.decoder && state.decoder.state !== "closed") {
          state.decoder.close();
        }
      } catch {
        // Ignore close errors.
      }
      state.pending.length = 0;
    }
    this.decoders.clear();
    this.awaitingKeyframeSet.clear();
    this.lastKeyframeRequestMs.clear();
  }
}

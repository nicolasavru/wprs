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

/**
 * Pure real-time audio DSP primitives shared between `audio_worklet.ts`,
 * `audio.ts`, and Node unit tests (`35.12.A` / `43.5.A E7`):
 * - Lock-free SPSC `SharedArrayBuffer` PCM ring buffer (plus plain array fallback
 *   when `crossOriginIsolated` is false).
 * - Sequence-aware adaptive jitter buffer tracker (`40..240 ms`).
 * - PI-controlled 4-tap cubic Hermite (Catmull-Rom) fractional drift resampler
 *   (`±0.5%` ratio clamp) absorbing crystal drift and smoothly refilling/gliding
 *   for AV lip-sync without whole-frame drops or clicks.
 * - Clickless `5 ms` fade-out on underrun and fade-in on resume.
 */

export const SAB_RING_CAPACITY_FRAMES = 16384; // Power of 2 (~341 ms @ 48 kHz)
export const SAB_RING_MASK = SAB_RING_CAPACITY_FRAMES - 1;

/** Control header `Int32Array` indices inside `SabAudioRing`. */
export const SAB_CTRL_WRITE_IDX = 0;
export const SAB_CTRL_READ_IDX = 1;
export const SAB_CTRL_TARGET_FRAMES = 2;
export const SAB_CTRL_CHANNELS = 3;
export const SAB_CTRL_SAMPLE_RATE = 4;
export const SAB_CTRL_RESET_GEN = 5;
export const SAB_CTRL_INTS = 8;
export const SAB_CTRL_BYTES = SAB_CTRL_INTS * 4;

/** Creates a `SharedArrayBuffer` backing a stereo/mono SPSC ring buffer. */
export function createSabAudioRing(sampleRate: number, channels: number): SharedArrayBuffer {
  const ch = Math.max(1, Math.min(2, channels));
  const pcmBytes = SAB_RING_CAPACITY_FRAMES * ch * 4;
  const sab = new SharedArrayBuffer(SAB_CTRL_BYTES + pcmBytes);
  const ctrl = new Int32Array(sab, 0, SAB_CTRL_INTS);
  Atomics.store(ctrl, SAB_CTRL_WRITE_IDX, 0);
  Atomics.store(ctrl, SAB_CTRL_READ_IDX, 0);
  Atomics.store(ctrl, SAB_CTRL_TARGET_FRAMES, Math.round((sampleRate * 60) / 1000));
  Atomics.store(ctrl, SAB_CTRL_CHANNELS, ch);
  Atomics.store(ctrl, SAB_CTRL_SAMPLE_RATE, sampleRate);
  Atomics.store(ctrl, SAB_CTRL_RESET_GEN, 0);
  return sab;
}

/**
 * Lock-free Single-Producer Single-Consumer ring view over a
 * `SharedArrayBuffer` (`AudioDecoder` main thread -> `AudioWorklet` audio thread).
 */
export class SabPcmRing {
  readonly ctrl: Int32Array;
  readonly pcm: Float32Array;
  readonly channels: number;

  constructor(sab: SharedArrayBuffer, channels: number) {
    this.channels = Math.max(1, Math.min(2, channels));
    this.ctrl = new Int32Array(sab, 0, SAB_CTRL_INTS);
    this.pcm = new Float32Array(
      sab,
      SAB_CTRL_BYTES,
      SAB_RING_CAPACITY_FRAMES * this.channels,
    );
  }

  availableFrames(): number {
    const w = Atomics.load(this.ctrl, SAB_CTRL_WRITE_IDX) >>> 0;
    const r = Atomics.load(this.ctrl, SAB_CTRL_READ_IDX) >>> 0;
    return (w - r) >>> 0;
  }

  setTargetFrames(frames: number): void {
    const clamped = Math.max(128, Math.min(SAB_RING_CAPACITY_FRAMES - 512, Math.round(frames)));
    Atomics.store(this.ctrl, SAB_CTRL_TARGET_FRAMES, clamped);
  }

  targetFrames(): number {
    return Atomics.load(this.ctrl, SAB_CTRL_TARGET_FRAMES);
  }

  /**
   * Producer-side push of interleaved float32 PCM frames. Drops oldest if
   * full? No — in SPSC the consumer owns `readIdx`, so on overflow drop the
   * excess incoming tail (or caller sheds before pushing) so `readIdx` is
   * never raced.
   */
  pushInterleaved(interleaved: Float32Array): number {
    const numFrames = Math.floor(interleaved.length / this.channels);
    if (numFrames <= 0) {
      return 0;
    }
    const w = Atomics.load(this.ctrl, SAB_CTRL_WRITE_IDX) >>> 0;
    const r = Atomics.load(this.ctrl, SAB_CTRL_READ_IDX) >>> 0;
    const used = (w - r) >>> 0;
    const free = Math.max(0, SAB_RING_CAPACITY_FRAMES - 1 - used);
    const toWrite = Math.min(numFrames, free);
    const ch = this.channels;
    for (let i = 0; i < toWrite; i++) {
      const slot = ((w + i) & SAB_RING_MASK) * ch;
      const src = i * ch;
      for (let c = 0; c < ch; c++) {
        this.pcm[slot + c] = interleaved[src + c]!;
      }
    }
    Atomics.store(this.ctrl, SAB_CTRL_WRITE_IDX, (w + toWrite) | 0);
    return toWrite;
  }

  /** Consumer-side pop of one frame into `out[0..channels]`. Returns false on empty. */
  popFrame(out: Float32Array): boolean {
    const w = Atomics.load(this.ctrl, SAB_CTRL_WRITE_IDX) >>> 0;
    const r = Atomics.load(this.ctrl, SAB_CTRL_READ_IDX) >>> 0;
    if (w === r) {
      return false;
    }
    const slot = (r & SAB_RING_MASK) * this.channels;
    for (let c = 0; c < this.channels; c++) {
      out[c] = this.pcm[slot + c]!;
    }
    Atomics.store(this.ctrl, SAB_CTRL_READ_IDX, (r + 1) | 0);
    return true;
  }

  /** Requests consumer-side flush/reset cleanly via monotonic reset generation. */
  requestReset(): void {
    Atomics.add(this.ctrl, SAB_CTRL_RESET_GEN, 1);
  }

  /** Consumer-side drain executed when `SAB_CTRL_RESET_GEN` advances. */
  consumerDrainAll(): void {
    const w = Atomics.load(this.ctrl, SAB_CTRL_WRITE_IDX);
    Atomics.store(this.ctrl, SAB_CTRL_READ_IDX, w);
  }
}

/**
 * Plain non-SAB circular PCM ring used inside `AudioWorkletProcessor` when
 * `crossOriginIsolated` is false and PCM arrives over `MessagePort`.
 */
export class LocalPcmRing {
  private readonly pcm: Float32Array;
  private readonly channels: number;
  private writeIdx = 0;
  private readIdx = 0;

  constructor(channels: number) {
    this.channels = Math.max(1, Math.min(2, channels));
    this.pcm = new Float32Array(SAB_RING_CAPACITY_FRAMES * this.channels);
  }

  availableFrames(): number {
    return (this.writeIdx - this.readIdx) >>> 0;
  }

  pushInterleaved(interleaved: Float32Array): number {
    const numFrames = Math.floor(interleaved.length / this.channels);
    const used = this.availableFrames();
    const free = Math.max(0, SAB_RING_CAPACITY_FRAMES - 1 - used);
    const toWrite = Math.min(numFrames, free);
    const ch = this.channels;
    for (let i = 0; i < toWrite; i++) {
      const slot = ((this.writeIdx + i) & SAB_RING_MASK) * ch;
      const src = i * ch;
      for (let c = 0; c < ch; c++) {
        this.pcm[slot + c] = interleaved[src + c]!;
      }
    }
    this.writeIdx = (this.writeIdx + toWrite) >>> 0;
    return toWrite;
  }

  popFrame(out: Float32Array): boolean {
    if (this.writeIdx === this.readIdx) {
      return false;
    }
    const slot = (this.readIdx & SAB_RING_MASK) * this.channels;
    for (let c = 0; c < this.channels; c++) {
      out[c] = this.pcm[slot + c]!;
    }
    this.readIdx = (this.readIdx + 1) >>> 0;
    return true;
  }

  clear(): void {
    this.readIdx = this.writeIdx;
  }
}

/** Signed wrapping 32-bit sequence difference `a - b`. */
export function seqDiff32(a: number, b: number): number {
  return (a - b) | 0;
}

export interface JitterDecision {
  action: "accept" | "drop_late" | "gap_conceal";
  missingFrames: number;
  targetMs: number;
}

/**
 * Sequence-aware adaptive jitter tracker (`40..240 ms`) for incoming
 * `AUDIOFWD` packets (`35.12.A`). Detects gaps, rejects late/duplicate packets,
 * expands target depth on loss/jitter, and gently decays back toward `40 ms`
 * during steady clean playout.
 */
export class WebAudioJitterTracker {
  static readonly MIN_TARGET_MS = 40;
  static readonly INITIAL_TARGET_MS = 60;
  static readonly MAX_TARGET_MS = 240;

  private expectedSeq: number | null = null;
  private targetMs = WebAudioJitterTracker.INITIAL_TARGET_MS;
  private steadyCount = 0;
  private extraAvSyncTargetMs = 0;

  setExtraAvSyncTargetMs(extraMs: number): void {
    this.extraAvSyncTargetMs = Math.max(0, Math.min(120, extraMs));
  }

  effectiveTargetMs(): number {
    return Math.min(
      WebAudioJitterTracker.MAX_TARGET_MS,
      this.targetMs + this.extraAvSyncTargetMs,
    );
  }

  onSilence(): void {
    // Explicit DTX silence gap: reset sequence expectation and decay any stale
    // spike so the next talkspurt primes cleanly without double-audio overlap.
    this.expectedSeq = null;
    this.steadyCount = 0;
    this.targetMs = Math.max(
      WebAudioJitterTracker.MIN_TARGET_MS,
      Math.min(this.targetMs, WebAudioJitterTracker.INITIAL_TARGET_MS),
    );
  }

  reset(): void {
    this.expectedSeq = null;
    this.targetMs = WebAudioJitterTracker.INITIAL_TARGET_MS;
    this.steadyCount = 0;
    this.extraAvSyncTargetMs = 0;
  }

  onPacket(seq: number, frameDurationMs: number): JitterDecision {
    if (this.expectedSeq === null) {
      this.expectedSeq = (seq + 1) >>> 0;
      return { action: "accept", missingFrames: 0, targetMs: this.effectiveTargetMs() };
    }

    const diff = seqDiff32(seq, this.expectedSeq);
    if (diff < 0) {
      // Late or duplicate packet.
      this.steadyCount = 0;
      return { action: "drop_late", missingFrames: 0, targetMs: this.effectiveTargetMs() };
    }
    if (diff === 0) {
      this.expectedSeq = (seq + 1) >>> 0;
      this.steadyCount += 1;
      if (this.steadyCount >= 150 && this.targetMs > WebAudioJitterTracker.MIN_TARGET_MS) {
        this.targetMs = Math.max(WebAudioJitterTracker.MIN_TARGET_MS, this.targetMs - 10);
        this.steadyCount = 0;
      }
      return { action: "accept", missingFrames: 0, targetMs: this.effectiveTargetMs() };
    }

    // Sequence gap (`diff > 0`): bump jitter target and request PLC/silence fill
    // up to a bounded 5-frame concealment window before resyncing.
    this.expectedSeq = (seq + 1) >>> 0;
    this.steadyCount = 0;
    const bump = Math.min(80, diff * frameDurationMs);
    this.targetMs = Math.min(WebAudioJitterTracker.MAX_TARGET_MS, this.targetMs + bump);
    const missingFrames = diff <= 5 ? diff : 0;
    return {
      action: missingFrames > 0 ? "gap_conceal" : "accept",
      missingFrames,
      targetMs: this.effectiveTargetMs(),
    };
  }
}

/**
 * 4-tap cubic Hermite (Catmull-Rom) fractional drift resampler steered by a
 * gentle PI controller (`ratio` clamped to `[0.995, 1.005]`, `±0.5%` = imperceptible
 * pitch shift) paired with clickless `5 ms` underrun fade-out / resume fade-in
 * (`35.12.A` / `43.5.A E7`).
 */
export class PiDriftResampler {
  static readonly MIN_RATIO = 0.995;
  static readonly MAX_RATIO = 1.005;

  private readonly channels: number;
  private readonly sampleRate: number;
  private readonly fadeSamples: number;
  // 4-sample history per channel: h[c * 4 + 0..3] (oldest to newest).
  private readonly hist: Float32Array;
  private readonly scratchFrame: Float32Array;
  private phase = 0;
  private initialized = false;
  private integralErr = 0;
  private currentRatio = 1.0;
  private fadeGain = 0;
  private inUnderrun = true;
  private primed = false;

  constructor(channels: number, sampleRate: number) {
    this.channels = Math.max(1, Math.min(2, channels));
    this.sampleRate = Math.max(8000, sampleRate);
    this.fadeSamples = Math.max(32, Math.round((this.sampleRate * 5) / 1000)); // 5 ms
    this.hist = new Float32Array(this.channels * 4);
    this.scratchFrame = new Float32Array(this.channels);
  }

  get ratio(): number {
    return this.currentRatio;
  }

  reset(): void {
    this.hist.fill(0);
    this.phase = 0;
    this.initialized = false;
    this.integralErr = 0;
    this.currentRatio = 1.0;
    this.fadeGain = 0;
    this.inUnderrun = true;
    this.primed = false;
  }

  private pushHistoryFrame(frame: Float32Array): void {
    for (let c = 0; c < this.channels; c++) {
      const base = c * 4;
      this.hist[base] = this.hist[base + 1]!;
      this.hist[base + 1] = this.hist[base + 2]!;
      this.hist[base + 2] = this.hist[base + 3]!;
      this.hist[base + 3] = frame[c]!;
    }
  }

  private hermiteSample(channel: number, t: number): number {
    const base = channel * 4;
    const y0 = this.hist[base]!;
    const y1 = this.hist[base + 1]!;
    const y2 = this.hist[base + 2]!;
    const y3 = this.hist[base + 3]!;
    const c0 = y1;
    const c1 = 0.5 * (y2 - y0);
    const c2 = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3;
    const c3 = 0.5 * (y3 - y0) + 1.5 * (y1 - y2);
    return ((c3 * t + c2) * t + c1) * t + c0;
  }

  /**
   * Renders `numOutFrames` (typically `128`) into planar `outputs[ch]` arrays,
   * pulling input frames via `popFrame` while steering buffer occupancy toward
   * `targetFrames`.
   */
  renderQuantum(
    outputs: readonly Float32Array[],
    availableFrames: number,
    targetFrames: number,
    popFrame: (out: Float32Array) => boolean,
  ): void {
    const outLen = outputs[0]?.length ?? 0;
    if (outLen === 0) {
      return;
    }
    const safeTarget = Math.max(256, targetFrames);

    // Wait until buffer reaches half target on initial/post-underrun priming.
    if (!this.primed) {
      if (availableFrames < Math.max(256, Math.floor(safeTarget * 0.6))) {
        for (let c = 0; c < outputs.length; c++) {
          outputs[c]!.fill(0);
        }
        return;
      }
      this.primed = true;
      this.inUnderrun = false;
    }

    // Update PI drift ratio once per quantum (e.g., 375 Hz @ 48 kHz / 128).
    const errorFrames = availableFrames - safeTarget;
    const normErr = errorFrames / this.sampleRate; // seconds of occupancy error
    const dt = outLen / this.sampleRate;
    this.integralErr = Math.max(-0.5, Math.min(0.5, this.integralErr + normErr * dt));
    const kp = 0.04;
    const ki = 0.008;
    const rawRatio = 1.0 + kp * normErr + ki * this.integralErr;
    this.currentRatio = Math.max(
      PiDriftResampler.MIN_RATIO,
      Math.min(PiDriftResampler.MAX_RATIO, rawRatio),
    );

    const fadeStep = 1.0 / this.fadeSamples;

    // Prime 4-tap history on first audible sample.
    if (!this.initialized) {
      let ok = true;
      for (let i = 0; i < 4; i++) {
        if (!popFrame(this.scratchFrame)) {
          ok = false;
          break;
        }
        this.pushHistoryFrame(this.scratchFrame);
      }
      if (!ok) {
        this.primed = false;
        for (let c = 0; c < outputs.length; c++) {
          outputs[c]!.fill(0);
        }
        return;
      }
      this.initialized = true;
      this.inUnderrun = false;
      this.phase = 0;
    }

    for (let i = 0; i < outLen; i++) {
      while (this.phase >= 1.0) {
        if (popFrame(this.scratchFrame)) {
          this.pushHistoryFrame(this.scratchFrame);
          this.phase -= 1.0;
          this.inUnderrun = false;
        } else {
          this.inUnderrun = true;
          this.primed = false;
          break;
        }
      }

      if (this.inUnderrun) {
        // Clickless fade-out holding last valid sample smoothly to 0.
        this.fadeGain = Math.max(0, this.fadeGain - fadeStep);
        for (let c = 0; c < outputs.length; c++) {
          const srcCh = Math.min(c, this.channels - 1);
          outputs[c]![i] = this.hist[srcCh * 4 + 2]! * this.fadeGain;
        }
      } else {
        // Clickless fade-in on resume after silence/underrun.
        this.fadeGain = Math.min(1.0, this.fadeGain + fadeStep);
        for (let c = 0; c < outputs.length; c++) {
          const srcCh = Math.min(c, this.channels - 1);
          outputs[c]![i] = this.hermiteSample(srcCh, this.phase) * this.fadeGain;
        }
        this.phase += this.currentRatio;
      }
    }
  }
}

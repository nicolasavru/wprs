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

import {
  LocalPcmRing,
  PiDriftResampler,
  SAB_CTRL_RESET_GEN,
  SabPcmRing,
} from "./audio_dsp.js";

declare const sampleRate: number;

interface WorkletInitMessage {
  type: "init";
  sab: SharedArrayBuffer | null;
  channels: number;
  targetFrames: number;
}

interface WorkletPcmMessage {
  type: "pcm";
  interleaved: Float32Array;
}

interface WorkletTargetMessage {
  type: "target";
  targetFrames: number;
}

interface WorkletResetMessage {
  type: "reset";
}

type PlaybackWorkletMessage =
  | WorkletInitMessage
  | WorkletPcmMessage
  | WorkletTargetMessage
  | WorkletResetMessage;

/**
 * Real-time `AudioWorkletProcessor` draining decoded Opus PCM from either a
 * lock-free `SharedArrayBuffer` ring or a `MessagePort` ring fallback through
 * a PI-controlled cubic Hermite drift resampler with clickless fade (`35.12.A`).
 */
class WprsAudioProcessor extends AudioWorkletProcessor {
  private sabRing: SabPcmRing | null = null;
  private localRing: LocalPcmRing | null = null;
  private resampler: PiDriftResampler;
  private targetFrames: number;
  private lastResetGen = 0;
  private telemetryCounter = 0;

  constructor(options?: unknown) {
    super();
    const opts = (
      options as
        | {
            processorOptions?: {
              channels?: number;
              targetFrames?: number;
              sab?: SharedArrayBuffer | null;
            };
          }
        | undefined
    )?.processorOptions;
    const channels = Math.max(1, Math.min(2, opts?.channels ?? 2));
    this.targetFrames = opts?.targetFrames ?? Math.round((sampleRate * 60) / 1000);
    this.resampler = new PiDriftResampler(channels, sampleRate);
    if (opts?.sab) {
      this.sabRing = new SabPcmRing(opts.sab, channels);
      this.lastResetGen = Atomics.load(this.sabRing.ctrl, SAB_CTRL_RESET_GEN);
    } else {
      this.localRing = new LocalPcmRing(channels);
    }

    this.port.onmessage = (ev: MessageEvent<PlaybackWorkletMessage>) => {
      const msg = ev.data;
      switch (msg.type) {
        case "init":
          this.targetFrames = msg.targetFrames;
          this.resampler = new PiDriftResampler(msg.channels, sampleRate);
          if (msg.sab) {
            this.sabRing = new SabPcmRing(msg.sab, msg.channels);
            this.localRing = null;
            this.lastResetGen = Atomics.load(this.sabRing.ctrl, SAB_CTRL_RESET_GEN);
          } else {
            this.sabRing = null;
            this.localRing = new LocalPcmRing(msg.channels);
          }
          break;
        case "pcm":
          this.localRing?.pushInterleaved(msg.interleaved);
          break;
        case "target":
          this.targetFrames = msg.targetFrames;
          break;
        case "reset":
          this.localRing?.clear();
          this.resampler.reset();
          break;
      }
    };
  }

  override process(_inputs: Float32Array[][], outputs: Float32Array[][]): boolean {
    const out = outputs[0];
    if (!out || out.length === 0) {
      return true;
    }

    let available = 0;
    let target = this.targetFrames;
    if (this.sabRing) {
      const gen = Atomics.load(this.sabRing.ctrl, SAB_CTRL_RESET_GEN);
      if (gen !== this.lastResetGen) {
        this.lastResetGen = gen;
        this.sabRing.consumerDrainAll();
        this.resampler.reset();
      }
      available = this.sabRing.availableFrames();
      target = this.sabRing.targetFrames();
      const ring = this.sabRing;
      this.resampler.renderQuantum(out, available, target, (frame) => ring.popFrame(frame));
    } else if (this.localRing) {
      available = this.localRing.availableFrames();
      const ring = this.localRing;
      this.resampler.renderQuantum(out, available, target, (frame) => ring.popFrame(frame));
    } else {
      for (const ch of out) {
        ch.fill(0);
      }
    }

    // Report queued audio depth to main thread at ~4 Hz for AV lip-sync (`E7`).
    this.telemetryCounter += 1;
    if (this.telemetryCounter >= 96) {
      this.telemetryCounter = 0;
      const queuedMs = (available * 1000) / sampleRate;
      this.port.postMessage({
        type: "telemetry",
        queuedMs,
        ratio: this.resampler.ratio,
      });
    }
    return true;
  }
}

/**
 * Lightweight microphone capture `AudioWorkletProcessor` batching 128-sample
 * WebAudio quanta into `960`-sample (`20 ms` @ 48 kHz) mono `Float32Array`
 * frames transferred to the main thread's WebCodecs Opus `AudioEncoder`
 * (`35.12.A` / `35.14.A` reverse mic).
 */
class WprsMicProcessor extends AudioWorkletProcessor {
  private readonly frameSamples: number;
  private accum: Float32Array;
  private pos = 0;

  constructor(options?: unknown) {
    super();
    const opts = (options as { processorOptions?: { frameSamples?: number } } | undefined)
      ?.processorOptions;
    this.frameSamples = opts?.frameSamples ?? 960;
    this.accum = new Float32Array(this.frameSamples);
  }

  override process(inputs: Float32Array[][]): boolean {
    const input = inputs[0]?.[0];
    if (!input || input.length === 0) {
      return true;
    }
    let srcOff = 0;
    while (srcOff < input.length) {
      const take = Math.min(input.length - srcOff, this.frameSamples - this.pos);
      this.accum.set(input.subarray(srcOff, srcOff + take), this.pos);
      this.pos += take;
      srcOff += take;
      if (this.pos === this.frameSamples) {
        const chunk = this.accum;
        this.accum = new Float32Array(this.frameSamples);
        this.pos = 0;
        this.port.postMessage({ type: "mic_pcm", samples: chunk }, [chunk.buffer]);
      }
    }
    return true;
  }
}

if (typeof registerProcessor === "function") {
  registerProcessor("wprs-audio-processor", WprsAudioProcessor);
  registerProcessor("wprs-mic-processor", WprsMicProcessor);
}

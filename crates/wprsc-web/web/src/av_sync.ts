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

import type { VideoContentType } from "./types.js";

/** Maximum stale audio age behind live video capture before shedding (`E7`). */
export const STALE_AUDIO_SHED_MS = 200;

/** Early-audio ITU-R BT.1359 imperceptible boundary (`-15 ms`). */
export const EARLY_AUDIO_THRESHOLD_MS = -15;

/** Late-audio ITU-R BT.1359 imperceptible boundary (`+45 ms`). */
export const LATE_AUDIO_THRESHOLD_MS = 45;

/** Maximum video delay allowed strictly on `ContentType::Video` (`150 ms`). */
export const MAX_LIPSYNC_VIDEO_DELAY_MS = 150;

export interface AvSyncPolicy {
  /** Measured A/V skew `L_A - L_V` in ms (`+` audio late, `-` audio early), or `null` if unanchored. */
  skewMs: number | null;
  /** Extra audio jitter target delay in ms to glide early audio smoothly via PI resampler. */
  audioExtraTargetMs: number;
  /** Video playout delay in ms (strictly `0` on `game`/`none`/`photo`, `<= 150` on `video`). */
  videoDelayMs: number;
}

/**
 * In-tab zero-NTP shared-host `CLOCK_MONOTONIC` lip-sync controller (`43.5.A E7`):
 *
 * `wprsd` and `audiofwdd` share the remote host's kernel `CLOCK_MONOTONIC`, and
 * `video_decoder.ts` + `audio.ts` share the browser tab's `performance.now()`.
 * Computing:
 *   `Offset_V = localNowMs - videoCaptureUs / 1000 = Delta_clock + L_V`
 *   `Offset_A = (localNowMs + queuedAudioMs + sinkLatencyMs) - audioCaptureUs / 1000 = Delta_clock + L_A`
 *   `skewMs = Offset_A - Offset_V = L_A - L_V`
 * cancels `Delta_clock` algebraically with zero NTP/PTP clock synchronization.
 */
export class AvSyncController {
  private videoOffsetMs: number | null = null;
  private videoUpdatedLocalMs = -1e9;
  private latestVideoCaptureUs = 0;
  private activeContentType: VideoContentType = "none";

  private audioAnchorSamples: bigint | null = null;
  private audioAnchorMonotonicUs: bigint | null = null;
  private audioSampleRate = 48000;
  private audioOffsetMs: number | null = null;
  private audioUpdatedLocalMs = -1e9;

  /** Records a presented WebCodecs video frame with its remote `CLOCK_MONOTONIC` PTS. */
  recordVideoPresent(
    localNowMs: number,
    captureTsUs: number,
    contentType: VideoContentType,
  ): void {
    this.activeContentType = contentType;
    if (!Number.isFinite(captureTsUs) || captureTsUs <= 0) {
      return;
    }
    this.latestVideoCaptureUs = captureTsUs;
    const sampleOffset = localNowMs - captureTsUs / 1000;
    if (this.videoOffsetMs === null || localNowMs - this.videoUpdatedLocalMs > 2000) {
      this.videoOffsetMs = sampleOffset;
    } else {
      // 10-frame EWMA (`alpha = 0.2`) smoothing out single-frame rAF phase noise.
      this.videoOffsetMs = this.videoOffsetMs * 0.8 + sampleOffset * 0.2;
    }
    this.videoUpdatedLocalMs = localNowMs;
  }

  /** Records an `audiofwdd` `Frame::ClockSync` anchor mapping `timestamp_samples -> monotonic_us`. */
  recordAudioClockSync(
    timestampSamples: bigint,
    monotonicUs: bigint,
    sampleRate: number,
  ): void {
    if (sampleRate <= 0 || monotonicUs <= 0n) {
      return;
    }
    this.audioAnchorSamples = timestampSamples;
    this.audioAnchorMonotonicUs = monotonicUs;
    this.audioSampleRate = sampleRate;
  }

  /** Computes the remote `CLOCK_MONOTONIC` capture timestamp (µs) for an audio packet. */
  estimateAudioCaptureUs(packetTimestampSamples: bigint): number | null {
    if (this.audioAnchorSamples === null || this.audioAnchorMonotonicUs === null) {
      return null;
    }
    const deltaSamples = packetTimestampSamples - this.audioAnchorSamples;
    const deltaUs = (deltaSamples * 1_000_000n) / BigInt(this.audioSampleRate);
    const estUs = this.audioAnchorMonotonicUs + deltaUs;
    if (estUs <= 0n) {
      return null;
    }
    return Number(estUs);
  }

  /**
   * Returns `true` when an incoming audio packet is `> 200 ms` older than the
   * latest live video frame (e.g. post-hiccup stale queue replay), signaling
   * immediate shedding (`E7` Regime 5).
   */
  shouldShedStaleAudio(packetTimestampSamples: bigint, localNowMs: number): boolean {
    if (localNowMs - this.videoUpdatedLocalMs > 2000 || this.latestVideoCaptureUs <= 0) {
      return false;
    }
    const audioCapUs = this.estimateAudioCaptureUs(packetTimestampSamples);
    if (audioCapUs === null) {
      return false;
    }
    return this.latestVideoCaptureUs - audioCapUs > STALE_AUDIO_SHED_MS * 1000;
  }

  /**
   * Updates `Offset_A` from an arriving audio packet, queued worklet buffer
   * depth, and browser `audioCtx.baseLatency + audioCtx.outputLatency`.
   */
  recordAudioPacket(
    localNowMs: number,
    packetTimestampSamples: bigint,
    queuedAudioMs: number,
    sinkLatencyMs: number,
  ): void {
    const audioCapUs = this.estimateAudioCaptureUs(packetTimestampSamples);
    if (audioCapUs === null) {
      return;
    }
    const playLocalMs = localNowMs + Math.max(0, queuedAudioMs) + Math.max(0, sinkLatencyMs);
    const sampleOffset = playLocalMs - audioCapUs / 1000;
    if (this.audioOffsetMs === null || localNowMs - this.audioUpdatedLocalMs > 2000) {
      this.audioOffsetMs = sampleOffset;
    } else {
      this.audioOffsetMs = this.audioOffsetMs * 0.8 + sampleOffset * 0.2;
    }
    this.audioUpdatedLocalMs = localNowMs;
  }

  /**
   * Evaluates asymmetric zero-penalty A/V lip-sync policy (`E7`):
   * - Interactive desktop (`none`/`photo`) and `game`: NEVER delay video (`0 ms`);
   *   glide early audio (`skewMs < -15 ms`) via PI resampler (`<= 80 ms`).
   * - Passive `video`: glide early audio (`<= 120 ms`) OR gently slew video delay
   *   (`<= 150 ms`) when audio is late (`skewMs > +45 ms`, e.g., Bluetooth A2DP).
   */
  evaluate(localNowMs: number): AvSyncPolicy {
    if (
      this.videoOffsetMs === null ||
      this.audioOffsetMs === null ||
      localNowMs - this.videoUpdatedLocalMs > 2000 ||
      localNowMs - this.audioUpdatedLocalMs > 2000
    ) {
      return { skewMs: null, audioExtraTargetMs: 0, videoDelayMs: 0 };
    }

    const skewMs = this.audioOffsetMs - this.videoOffsetMs;
    if (this.activeContentType !== "video") {
      const audioExtraTargetMs =
        skewMs < EARLY_AUDIO_THRESHOLD_MS ? Math.min(80, Math.round(-skewMs)) : 0;
      return { skewMs, audioExtraTargetMs, videoDelayMs: 0 };
    }

    if (skewMs < EARLY_AUDIO_THRESHOLD_MS) {
      return {
        skewMs,
        audioExtraTargetMs: Math.min(120, Math.round(-skewMs)),
        videoDelayMs: 0,
      };
    }
    if (skewMs > LATE_AUDIO_THRESHOLD_MS) {
      const videoDelayMs = Math.max(
        0,
        Math.min(MAX_LIPSYNC_VIDEO_DELAY_MS, Math.round(skewMs - 20)),
      );
      return { skewMs, audioExtraTargetMs: 0, videoDelayMs };
    }
    return { skewMs, audioExtraTargetMs: 0, videoDelayMs: 0 };
  }

  reset(): void {
    this.videoOffsetMs = null;
    this.audioOffsetMs = null;
    this.audioAnchorSamples = null;
    this.audioAnchorMonotonicUs = null;
    this.latestVideoCaptureUs = 0;
    this.activeContentType = "none";
  }
}

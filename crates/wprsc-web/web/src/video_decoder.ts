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

import type { DisplayRenderer } from "./renderer.js";
import type { ClientAction } from "./types.js";

type VideoFrameAction = Extract<ClientAction, { type: "video_frame_ready" }>;

interface PendingVideoMeta {
  clientId: string;
  surfaceId: string;
  frameSeq: string;
  surfaceWidth: number;
  surfaceHeight: number;
  dstX: number;
  dstY: number;
  dstWidth: number;
  dstHeight: number;
}

interface SurfaceDecoderState {
  decoder: VideoDecoder;
  encodedWidth: number;
  encodedHeight: number;
  awaitingKeyframe: boolean;
  lastResyncMs: number;
  pending: Map<number, PendingVideoMeta>;
}

const AV1_CODEC_STRING = "av01.0.08M.08";
const RESYNC_COOLDOWN_MS = 500;

/**
 * Manages per-surface WebCodecs `VideoDecoder` instances for AV1 OBUs,
 * supporting both full-surface frames and sub-rect `(dst_x, dst_y, dst_w,
 * dst_h)` regions composited onto hybrid surfaces.
 */
export class VideoDecoderManager {
  private readonly renderer: DisplayRenderer;
  private readonly onFramePainted: (frameSeq: string) => void;
  private readonly onRequestResync: (clientId: string, surfaceId: string) => void;
  private readonly decoders = new Map<string, SurfaceDecoderState>();
  private nextTimestamp = 1;

  constructor(
    renderer: DisplayRenderer,
    onFramePainted: (frameSeq: string) => void,
    onRequestResync: (clientId: string, surfaceId: string) => void,
  ) {
    this.renderer = renderer;
    this.onFramePainted = onFramePainted;
    this.onRequestResync = onRequestResync;
  }

  private createSurfaceDecoder(
    key: string,
    clientId: string,
    surfaceId: string,
    encodedWidth: number,
    encodedHeight: number,
  ): SurfaceDecoderState {
    const pending = new Map<number, PendingVideoMeta>();
    const state: SurfaceDecoderState = {
      decoder: new VideoDecoder({
        output: (frame: VideoFrame) => {
          try {
            const meta = pending.get(frame.timestamp);
            pending.delete(frame.timestamp);
            if (!meta) {
              return;
            }
            this.renderer.uploadVideoFrame({
              clientId: meta.clientId,
              surfaceId: meta.surfaceId,
              surfaceWidth: meta.surfaceWidth,
              surfaceHeight: meta.surfaceHeight,
              dstX: meta.dstX,
              dstY: meta.dstY,
              dstWidth: meta.dstWidth,
              dstHeight: meta.dstHeight,
              frame,
            });
            this.onFramePainted(meta.frameSeq);
          } finally {
            frame.close();
          }
        },
        error: () => {
          // Ack any queued frames so server pacing credits do not stall, then
          // reset the decoder and ask for a keyframe resync.
          for (const meta of pending.values()) {
            this.onFramePainted(meta.frameSeq);
          }
          pending.clear();
          state.awaitingKeyframe = true;
          this.destroyDecoderKey(key);
          this.maybeRequestResync(state, clientId, surfaceId);
        },
      }),
      encodedWidth,
      encodedHeight,
      awaitingKeyframe: true,
      lastResyncMs: 0,
      pending,
    };

    state.decoder.configure({
      codec: AV1_CODEC_STRING,
      codedWidth: encodedWidth,
      codedHeight: encodedHeight,
      optimizeForLatency: true,
    });
    this.decoders.set(key, state);
    return state;
  }

  private maybeRequestResync(
    state: SurfaceDecoderState | undefined,
    clientId: string,
    surfaceId: string,
  ): void {
    const now = performance.now();
    if (state && now - state.lastResyncMs < RESYNC_COOLDOWN_MS) {
      return;
    }
    if (state) {
      state.lastResyncMs = now;
    }
    this.onRequestResync(clientId, surfaceId);
  }

  private destroyDecoderKey(key: string, ackPending = true): void {
    const existing = this.decoders.get(key);
    if (!existing) {
      return;
    }
    this.decoders.delete(key);
    if (ackPending) {
      for (const meta of existing.pending.values()) {
        this.onFramePainted(meta.frameSeq);
      }
    }
    existing.pending.clear();
    try {
      if (existing.decoder.state !== "closed") {
        existing.decoder.close();
      }
    } catch {
      // Ignore double-close on errored decoders.
    }
  }

  decodeFrame(action: VideoFrameAction, payload: Uint8Array): void {
    if (typeof VideoDecoder === "undefined" || action.codec !== "av1") {
      this.onFramePainted(action.frame_seq);
      return;
    }
    const key = `${action.client_id}:${action.surface_id}`;
    let state = this.decoders.get(key);

    if (
      !state ||
      state.decoder.state === "closed" ||
      (action.is_keyframe &&
        (state.encodedWidth !== action.encoded_width ||
          state.encodedHeight !== action.encoded_height))
    ) {
      this.destroyDecoderKey(key);
      state = this.createSurfaceDecoder(
        key,
        action.client_id,
        action.surface_id,
        action.encoded_width,
        action.encoded_height,
      );
    }

    if (state.awaitingKeyframe && !action.is_keyframe) {
      this.maybeRequestResync(state, action.client_id, action.surface_id);
      this.onFramePainted(action.frame_seq);
      return;
    }

    const timestamp = this.nextTimestamp++;
    state.pending.set(timestamp, {
      clientId: action.client_id,
      surfaceId: action.surface_id,
      frameSeq: action.frame_seq,
      surfaceWidth: action.width,
      surfaceHeight: action.height,
      dstX: action.dst_x,
      dstY: action.dst_y,
      dstWidth: action.dst_width,
      dstHeight: action.dst_height,
    });

    try {
      const chunk = new EncodedVideoChunk({
        type: action.is_keyframe ? "key" : "delta",
        timestamp,
        data: payload,
      });
      state.decoder.decode(chunk);
      if (action.is_keyframe) {
        state.awaitingKeyframe = false;
      }
    } catch {
      state.pending.delete(timestamp);
      state.awaitingKeyframe = true;
      this.destroyDecoderKey(key);
      this.maybeRequestResync(undefined, action.client_id, action.surface_id);
      this.onFramePainted(action.frame_seq);
    }
  }

  removeSurface(clientId: string, surfaceId: string): void {
    this.destroyDecoderKey(`${clientId}:${surfaceId}`);
  }

  /** Closes all active decoders without emitting `frame_ack`s (used on reconnect/logout). */
  reset(): void {
    for (const key of Array.from(this.decoders.keys())) {
      this.destroyDecoderKey(key, false);
    }
  }

  dispose(): void {
    for (const key of Array.from(this.decoders.keys())) {
      this.destroyDecoderKey(key);
    }
  }
}

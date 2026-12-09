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

/** 9-byte `audiofwd` stream header (`AUDIOFWD\x01`). */
export const AUDIOFWD_MAGIC = new Uint8Array([
  0x41, 0x55, 0x44, 0x49, 0x4f, 0x46, 0x57, 0x44, 0x01,
]);

const FRAME_HEADER_LEN = 3;
const MAX_PAYLOAD_LEN = 4096;
const AUDIO_PACKET_HEADER_LEN = 13;

const KIND_CLIENT_HELLO = 0x01;
const KIND_SERVER_HELLO = 0x02;
const KIND_AUDIO_PACKET = 0x03;
const KIND_SILENCE = 0x04;
const KIND_PING = 0x05;
const KIND_PONG = 0x06;
const KIND_ERROR = 0x07;

export const STREAM_PLAYBACK = 0;

export type AudioWireFrame =
  | {
      type: "server_hello";
      sampleRate: number;
      channels: number;
      frameSamples: number;
      bitrateBps: number;
      dtxEnabled: boolean;
      flags: number;
    }
  | {
      type: "audio_packet";
      streamId: number;
      seq: number;
      timestampSamples: bigint;
      opusData: Uint8Array;
    }
  | {
      type: "silence";
      streamId: number;
      seq: number;
      timestampSamples: bigint;
    }
  | { type: "ping" }
  | { type: "pong" }
  | { type: "error"; message: string };

const utf8Decoder = new TextDecoder();

/**
 * Encodes `AUDIOFWD\x01` + `ClientHello` (with default playback parameters and
 * reverse mic disabled).
 */
export function encodeAudioClientHandshake(
  requestedBitrateKbps?: number,
  requestedDtx?: boolean,
): Uint8Array {
  let presentMask = 0;
  let bitrateRaw = 0;
  if (requestedBitrateKbps !== undefined) {
    presentMask |= 0x01;
    bitrateRaw = requestedBitrateKbps;
  }
  if (requestedDtx !== undefined) {
    presentMask |= 0x02;
    if (requestedDtx) {
      presentMask |= 0x04;
    }
  }
  const out = new Uint8Array(AUDIOFWD_MAGIC.byteLength + FRAME_HEADER_LEN + 6);
  out.set(AUDIOFWD_MAGIC, 0);
  const view = new DataView(out.buffer);
  const off = AUDIOFWD_MAGIC.byteLength;
  view.setUint8(off, KIND_CLIENT_HELLO);
  view.setUint16(off + 1, 6, false);
  view.setUint16(off + 3, 0, false); // flags = 0 (playback only)
  view.setUint8(off + 5, presentMask);
  view.setUint16(off + 6, bitrateRaw, false);
  view.setUint8(off + 8, 0); // reserved
  return out;
}

/** Encodes a `Pong` reply frame (`[0x06, 0x00, 0x00]`). */
export function encodeAudioPong(): Uint8Array {
  return new Uint8Array([KIND_PONG, 0, 0]);
}

/**
 * Incremental byte-stream parser for the `AUDIOFWD\x01` wire protocol over
 * `/ws-audio`.
 */
export class AudioStreamDecoder {
  private buf: Uint8Array = new Uint8Array(0);
  private offset = 0;
  private magicValidated = false;

  feed(chunk: Uint8Array): AudioWireFrame[] {
    if (chunk.byteLength === 0) {
      return [];
    }
    const remaining = this.buf.byteLength - this.offset;
    const merged = new Uint8Array(remaining + chunk.byteLength);
    if (remaining > 0) {
      merged.set(this.buf.subarray(this.offset), 0);
    }
    merged.set(chunk, remaining);
    this.buf = merged;
    this.offset = 0;

    const frames: AudioWireFrame[] = [];
    if (!this.magicValidated) {
      if (this.buf.byteLength < AUDIOFWD_MAGIC.byteLength) {
        return frames;
      }
      for (let i = 0; i < AUDIOFWD_MAGIC.byteLength; i++) {
        if (this.buf[i] !== AUDIOFWD_MAGIC[i]) {
          throw new Error("Invalid audiofwd protocol magic header.");
        }
      }
      this.offset = AUDIOFWD_MAGIC.byteLength;
      this.magicValidated = true;
    }

    while (this.buf.byteLength - this.offset >= FRAME_HEADER_LEN) {
      const view = new DataView(
        this.buf.buffer,
        this.buf.byteOffset + this.offset,
        this.buf.byteLength - this.offset,
      );
      const kind = view.getUint8(0);
      const payloadLen = view.getUint16(1, false);
      if (payloadLen > MAX_PAYLOAD_LEN) {
        throw new Error(`audiofwd frame payload length ${payloadLen} exceeds limit.`);
      }
      if (this.buf.byteLength - this.offset < FRAME_HEADER_LEN + payloadLen) {
        break;
      }
      const payloadStart = this.offset + FRAME_HEADER_LEN;
      const payload = this.buf.subarray(payloadStart, payloadStart + payloadLen);
      this.offset = payloadStart + payloadLen;
      frames.push(this.parseFrame(kind, payload));
    }

    if (this.offset === this.buf.byteLength) {
      this.buf = new Uint8Array(0);
      this.offset = 0;
    }
    return frames;
  }

  private parseFrame(kind: number, payload: Uint8Array): AudioWireFrame {
    const view = new DataView(payload.buffer, payload.byteOffset, payload.byteLength);
    switch (kind) {
      case KIND_SERVER_HELLO: {
        if (payload.byteLength !== 14) {
          throw new Error("ServerHello payload must be 14 bytes.");
        }
        const sampleRate = view.getUint32(0, false);
        const channels = view.getUint8(4);
        const frameSamples = view.getUint16(5, false);
        const bitrateBps = view.getUint32(7, false);
        if (sampleRate === 0 || channels === 0 || frameSamples === 0 || bitrateBps === 0) {
          throw new Error("ServerHello numeric parameters must be non-zero.");
        }
        return {
          type: "server_hello",
          sampleRate,
          channels,
          frameSamples,
          bitrateBps,
          dtxEnabled: view.getUint8(11) !== 0,
          flags: view.getUint16(12, false),
        };
      }
      case KIND_AUDIO_PACKET: {
        if (payload.byteLength <= AUDIO_PACKET_HEADER_LEN) {
          throw new Error("AudioPacket payload truncated.");
        }
        return {
          type: "audio_packet",
          streamId: view.getUint8(0),
          seq: view.getUint32(1, false),
          timestampSamples: view.getBigUint64(5, false),
          opusData: payload.slice(AUDIO_PACKET_HEADER_LEN),
        };
      }
      case KIND_SILENCE: {
        if (payload.byteLength !== AUDIO_PACKET_HEADER_LEN) {
          throw new Error("Silence payload must be 13 bytes.");
        }
        return {
          type: "silence",
          streamId: view.getUint8(0),
          seq: view.getUint32(1, false),
          timestampSamples: view.getBigUint64(5, false),
        };
      }
      case KIND_PING:
        return { type: "ping" };
      case KIND_PONG:
        return { type: "pong" };
      case KIND_ERROR:
        return { type: "error", message: utf8Decoder.decode(payload) };
      default:
        throw new Error(`Unknown audiofwd frame kind 0x${kind.toString(16)}.`);
    }
  }
}

export type AudioPlayerState = "unavailable" | "disconnected" | "muted" | "playing";

/**
 * Optional Opus playback client connecting to `/ws-audio` and decoding
 * `AUDIOFWD\x01` frames via WebCodecs `AudioDecoder` + Web Audio API.
 */
export class WebAudioPlayer {
  private readonly wsUrl: string;
  private readonly onStateChange: (state: AudioPlayerState) => void;
  private ws: WebSocket | null = null;
  private decoder: AudioDecoder | null = null;
  private audioCtx: AudioContext | null = null;
  private gainNode: GainNode | null = null;
  private streamDecoder = new AudioStreamDecoder();
  private sampleRate = 48000;
  private channels = 2;
  private nextPlayTime = 0;
  private muted = true;
  private disposed = false;

  constructor(wsUrl: string, onStateChange: (state: AudioPlayerState) => void) {
    this.wsUrl = wsUrl;
    this.onStateChange = onStateChange;
  }

  get isMuted(): boolean {
    return this.muted;
  }

  /** Connects to `/ws-audio` if WebCodecs `AudioDecoder` is available. */
  connect(): void {
    if (this.disposed) {
      return;
    }
    if (
      typeof AudioDecoder === "undefined" ||
      typeof AudioContext === "undefined"
    ) {
      this.onStateChange("unavailable");
      return;
    }
    if (this.ws && (this.ws.readyState === WebSocket.OPEN || this.ws.readyState === WebSocket.CONNECTING)) {
      return;
    }

    this.streamDecoder = new AudioStreamDecoder();
    const ws = new WebSocket(this.wsUrl);
    ws.binaryType = "arraybuffer";
    this.ws = ws;

    ws.addEventListener("open", () => {
      if (this.disposed || this.ws !== ws) {
        return;
      }
      ws.send(encodeAudioClientHandshake());
      this.emitState();
    });

    ws.addEventListener("message", (ev: MessageEvent) => {
      if (this.disposed || this.ws !== ws || !(ev.data instanceof ArrayBuffer)) {
        return;
      }
      try {
        const frames = this.streamDecoder.feed(new Uint8Array(ev.data));
        for (const frame of frames) {
          this.handleFrame(frame, ws);
        }
      } catch {
        this.disconnectSocket();
        this.onStateChange("unavailable");
      }
    });

    ws.addEventListener("error", () => {
      if (this.ws === ws) {
        this.disconnectSocket();
        this.onStateChange("unavailable");
      }
    });

    ws.addEventListener("close", () => {
      if (this.ws === ws) {
        this.ws = null;
        this.closeDecoder();
        this.onStateChange("disconnected");
      }
    });
  }

  /** Unlocks `AudioContext` on user gesture and toggles mute state. */
  async setMuted(muted: boolean): Promise<void> {
    this.muted = muted;
    if (!muted) {
      this.ensureAudioContext();
      if (this.audioCtx && this.audioCtx.state === "suspended") {
        try {
          await this.audioCtx.resume();
        } catch {
          // Will resume on next user gesture.
        }
      }
      if (!this.ws || this.ws.readyState === WebSocket.CLOSED) {
        this.connect();
      }
    }
    if (this.gainNode) {
      this.gainNode.gain.value = this.muted ? 0 : 1;
    }
    this.emitState();
  }

  private ensureAudioContext(): void {
    if (this.audioCtx) {
      return;
    }
    const ctx = new AudioContext({
      sampleRate: this.sampleRate,
      latencyHint: "interactive",
    });
    const gain = ctx.createGain();
    gain.gain.value = this.muted ? 0 : 1;
    gain.connect(ctx.destination);
    this.audioCtx = ctx;
    this.gainNode = gain;
    this.nextPlayTime = 0;
  }

  private handleFrame(frame: AudioWireFrame, ws: WebSocket): void {
    switch (frame.type) {
      case "server_hello":
        this.sampleRate = frame.sampleRate;
        this.channels = frame.channels;
        this.initDecoder(frame.sampleRate, frame.channels);
        this.emitState();
        break;
      case "audio_packet": {
        if (frame.streamId !== STREAM_PLAYBACK || !this.decoder || this.decoder.state !== "configured") {
          break;
        }
        const timestampUs = Number(
          (frame.timestampSamples * 1_000_000n) / BigInt(this.sampleRate),
        );
        try {
          this.decoder.decode(
            new EncodedAudioChunk({
              type: "key",
              timestamp: timestampUs,
              data: frame.opusData,
            }),
          );
        } catch {
          // Ignore isolated malformed Opus packets.
        }
        break;
      }
      case "silence":
        // Explicit DTX gap: reset jitter anchor so the next audible packet
        // starts fresh without accumulating stale scheduling delay.
        this.nextPlayTime = 0;
        break;
      case "ping":
        if (ws.readyState === WebSocket.OPEN) {
          ws.send(encodeAudioPong());
        }
        break;
      case "pong":
        break;
      case "error":
        this.disconnectSocket();
        this.onStateChange("unavailable");
        break;
    }
  }

  private initDecoder(sampleRate: number, channels: number): void {
    this.closeDecoder();
    this.decoder = new AudioDecoder({
      output: (audioData: AudioData) => {
        try {
          this.scheduleAudioData(audioData);
        } finally {
          audioData.close();
        }
      },
      error: () => {
        this.closeDecoder();
      },
    });
    this.decoder.configure({
      codec: "opus",
      sampleRate,
      numberOfChannels: channels,
    });
  }

  private scheduleAudioData(data: AudioData): void {
    if (this.muted || !this.audioCtx || !this.gainNode || this.audioCtx.state !== "running") {
      return;
    }
    const numFrames = data.numberOfFrames;
    const numChannels = Math.min(data.numberOfChannels, this.channels);
    if (numFrames <= 0 || numChannels <= 0) {
      return;
    }

    const buffer = this.audioCtx.createBuffer(numChannels, numFrames, data.sampleRate);
    try {
      for (let ch = 0; ch < numChannels; ch++) {
        const dest = buffer.getChannelData(ch);
        data.copyTo(dest, { planeIndex: ch, format: "f32-planar" });
      }
    } catch {
      // Fallback for decoders delivering interleaved f32 or s16 without
      // copyTo format conversion support.
      if (data.format === "f32") {
        const interleaved = new Float32Array(numFrames * numChannels);
        data.copyTo(interleaved, { planeIndex: 0 });
        for (let ch = 0; ch < numChannels; ch++) {
          const dest = buffer.getChannelData(ch);
          for (let i = 0; i < numFrames; i++) {
            dest[i] = interleaved[i * numChannels + ch] ?? 0;
          }
        }
      } else if (data.format === "s16") {
        const interleaved = new Int16Array(numFrames * numChannels);
        data.copyTo(interleaved, { planeIndex: 0 });
        for (let ch = 0; ch < numChannels; ch++) {
          const dest = buffer.getChannelData(ch);
          for (let i = 0; i < numFrames; i++) {
            dest[i] = (interleaved[i * numChannels + ch] ?? 0) / 32768;
          }
        }
      } else {
        return;
      }
    }

    const now = this.audioCtx.currentTime;
    if (this.nextPlayTime < now + 0.005 || this.nextPlayTime > now + 0.25) {
      this.nextPlayTime = now + 0.03;
    }
    const source = this.audioCtx.createBufferSource();
    source.buffer = buffer;
    source.connect(this.gainNode);
    source.start(this.nextPlayTime);
    this.nextPlayTime += buffer.duration;
  }

  private emitState(): void {
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) {
      this.onStateChange("disconnected");
      return;
    }
    this.onStateChange(this.muted ? "muted" : "playing");
  }

  private closeDecoder(): void {
    if (this.decoder) {
      try {
        if (this.decoder.state !== "closed") {
          this.decoder.close();
        }
      } catch {
        // Ignore close races.
      }
      this.decoder = null;
    }
  }

  private disconnectSocket(): void {
    if (this.ws) {
      const ws = this.ws;
      this.ws = null;
      try {
        ws.close();
      } catch {
        // Ignore already-closed sockets.
      }
    }
    this.closeDecoder();
  }

  dispose(): void {
    this.disposed = true;
    this.disconnectSocket();
    if (this.audioCtx) {
      void this.audioCtx.close();
      this.audioCtx = null;
      this.gainNode = null;
    }
  }
}

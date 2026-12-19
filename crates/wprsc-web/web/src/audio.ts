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
  SabPcmRing,
  WebAudioJitterTracker,
  createSabAudioRing,
} from "./audio_dsp.js";
import type { AvSyncController } from "./av_sync.js";
import type { DisplayTransport } from "./transport.js";

/** 9-byte `audiofwd` stream header (`AUDIOFWD\x01`). */
export const AUDIOFWD_MAGIC = new Uint8Array([
  0x41, 0x55, 0x44, 0x49, 0x4f, 0x46, 0x57, 0x44, 0x01,
]);

const FRAME_HEADER_LEN = 3;
const MAX_PAYLOAD_LEN = 4096;
const AUDIO_PACKET_HEADER_LEN = 13;
const CLOCK_SYNC_PAYLOAD_LEN = 17;
const MAX_ERROR_MESSAGE_LEN = 256;

const KIND_CLIENT_HELLO = 0x01;
const KIND_SERVER_HELLO = 0x02;
const KIND_AUDIO_PACKET = 0x03;
const KIND_SILENCE = 0x04;
const KIND_PING = 0x05;
const KIND_PONG = 0x06;
const KIND_ERROR = 0x07;
const KIND_CLOCK_SYNC = 0x08;

export const STREAM_PLAYBACK = 0;
export const STREAM_MIC = 1;
export const HELLO_FLAG_MIC_ENABLED = 0x0001;
export const HELLO_FLAG_FRAME_10MS = 0x0002;

const MAX_DECODE_QUEUE_SIZE = 8;
const KEEPALIVE_INTERVAL_MS = 15_000;
const KEEPALIVE_TIMEOUT_MS = 10_000;
const MAX_DECODER_RECOVERY_ATTEMPTS = 3;
const DECODER_RECOVERY_WINDOW_MS = 10_000;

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
  | { type: "error"; message: string }
  | {
      type: "clock_sync";
      streamId: number;
      timestampSamples: bigint;
      monotonicUs: bigint;
    };

const utf8Decoder = new TextDecoder();

/**
 * Encodes `AUDIOFWD\x01` + `ClientHello` with optional reverse-mic flag and
 * codec preferences (`35.12.A` / `35.14.A`).
 */
export function encodeAudioClientHandshake(options?: {
  micEnabled?: boolean;
  frame10ms?: boolean;
  requestedBitrateKbps?: number;
  requestedDtx?: boolean;
}): Uint8Array {
  let flags = 0;
  if (options?.micEnabled) {
    flags |= HELLO_FLAG_MIC_ENABLED;
  }
  if (options?.frame10ms) {
    flags |= HELLO_FLAG_FRAME_10MS;
  }
  let presentMask = 0;
  let bitrateRaw = 0;
  if (options?.requestedBitrateKbps !== undefined) {
    presentMask |= 0x01;
    bitrateRaw = options.requestedBitrateKbps;
  }
  if (options?.requestedDtx !== undefined) {
    presentMask |= 0x02;
    if (options.requestedDtx) {
      presentMask |= 0x04;
    }
  }
  const out = new Uint8Array(AUDIOFWD_MAGIC.byteLength + FRAME_HEADER_LEN + 6);
  out.set(AUDIOFWD_MAGIC, 0);
  const view = new DataView(out.buffer);
  const off = AUDIOFWD_MAGIC.byteLength;
  view.setUint8(off, KIND_CLIENT_HELLO);
  view.setUint16(off + 1, 6, false);
  view.setUint16(off + 3, flags, false);
  view.setUint8(off + 5, presentMask);
  view.setUint16(off + 6, bitrateRaw, false);
  view.setUint8(off + 8, 0);
  return out;
}

/** Encodes a `Ping` frame (`[0x05, 0x00, 0x00]`). */
export function encodeAudioPing(): Uint8Array {
  return new Uint8Array([KIND_PING, 0, 0]);
}

/** Encodes a `Pong` reply frame (`[0x06, 0x00, 0x00]`). */
export function encodeAudioPong(): Uint8Array {
  return new Uint8Array([KIND_PONG, 0, 0]);
}

/** Encodes an outbound `AudioPacket` frame (used for `STREAM_MIC` reverse mic). */
export function encodeAudioPacket(
  streamId: number,
  seq: number,
  timestampSamples: bigint,
  opusData: Uint8Array,
): Uint8Array {
  const payloadLen = AUDIO_PACKET_HEADER_LEN + opusData.byteLength;
  if (opusData.byteLength === 0 || payloadLen > MAX_PAYLOAD_LEN) {
    throw new Error(`Invalid outbound Opus packet length ${opusData.byteLength}.`);
  }
  const out = new Uint8Array(FRAME_HEADER_LEN + payloadLen);
  const view = new DataView(out.buffer);
  view.setUint8(0, KIND_AUDIO_PACKET);
  view.setUint16(1, payloadLen, false);
  view.setUint8(3, streamId & 0xff);
  view.setUint32(4, seq >>> 0, false);
  view.setBigUint64(8, timestampSamples, false);
  out.set(opusData, FRAME_HEADER_LEN + AUDIO_PACKET_HEADER_LEN);
  return out;
}

/**
 * Incremental byte-stream (and datagram) parser for `AUDIOFWD\x01` enforcing
 * strict frame validation (`35.12.A`) with zero-copy fast path when no partial
 * bytes are buffered.
 */
export class AudioStreamDecoder {
  private buf: Uint8Array = new Uint8Array(0);
  private offset = 0;
  private magicValidated: boolean;

  constructor(expectMagic = true) {
    this.magicValidated = !expectMagic;
  }

  feed(chunk: Uint8Array): AudioWireFrame[] {
    if (chunk.byteLength === 0) {
      return [];
    }
    const remaining = this.buf.byteLength - this.offset;
    let src: Uint8Array;
    let pos: number;
    if (remaining === 0) {
      src = chunk;
      pos = 0;
    } else {
      const merged = new Uint8Array(remaining + chunk.byteLength);
      merged.set(this.buf.subarray(this.offset), 0);
      merged.set(chunk, remaining);
      src = merged;
      pos = 0;
    }

    const frames: AudioWireFrame[] = [];
    if (!this.magicValidated) {
      if (src.byteLength - pos < AUDIOFWD_MAGIC.byteLength) {
        this.saveRemainder(src, pos);
        return frames;
      }
      for (let i = 0; i < AUDIOFWD_MAGIC.byteLength; i++) {
        if (src[pos + i] !== AUDIOFWD_MAGIC[i]) {
          throw new Error("Invalid audiofwd protocol magic header.");
        }
      }
      pos += AUDIOFWD_MAGIC.byteLength;
      this.magicValidated = true;
    }

    while (src.byteLength - pos >= FRAME_HEADER_LEN) {
      const view = new DataView(src.buffer, src.byteOffset + pos, src.byteLength - pos);
      const kind = view.getUint8(0);
      const payloadLen = view.getUint16(1, false);
      if (payloadLen > MAX_PAYLOAD_LEN) {
        throw new Error(`audiofwd frame payload length ${payloadLen} exceeds limit.`);
      }
      if (src.byteLength - pos < FRAME_HEADER_LEN + payloadLen) {
        break;
      }
      const payloadStart = pos + FRAME_HEADER_LEN;
      const payload = src.subarray(payloadStart, payloadStart + payloadLen);
      pos = payloadStart + payloadLen;
      frames.push(parseAudioWireFrame(kind, payload));
    }

    this.saveRemainder(src, pos);
    return frames;
  }

  private saveRemainder(src: Uint8Array, pos: number): void {
    const rem = src.byteLength - pos;
    if (rem === 0) {
      this.buf = new Uint8Array(0);
      this.offset = 0;
    } else {
      this.buf = src.slice(pos);
      this.offset = 0;
    }
  }
}

/** Parses one validated `AUDIOFWD` frame payload (also usable directly per QUIC datagram). */
export function parseAudioWireFrame(kind: number, payload: Uint8Array): AudioWireFrame {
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
      const dtxRaw = view.getUint8(11);
      if (
        sampleRate < 8000 ||
        sampleRate > 192000 ||
        channels < 1 ||
        channels > 2 ||
        frameSamples < 120 ||
        frameSamples > 5760 ||
        bitrateBps === 0 ||
        (dtxRaw !== 0 && dtxRaw !== 1)
      ) {
        throw new Error("ServerHello parameters out of valid range.");
      }
      return {
        type: "server_hello",
        sampleRate,
        channels,
        frameSamples,
        bitrateBps,
        dtxEnabled: dtxRaw === 1,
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
      if (payload.byteLength !== 0) {
        throw new Error("Ping payload must be 0 bytes.");
      }
      return { type: "ping" };
    case KIND_PONG:
      if (payload.byteLength !== 0) {
        throw new Error("Pong payload must be 0 bytes.");
      }
      return { type: "pong" };
    case KIND_ERROR:
      if (payload.byteLength > MAX_ERROR_MESSAGE_LEN) {
        throw new Error(`Error message exceeds ${MAX_ERROR_MESSAGE_LEN} bytes.`);
      }
      return { type: "error", message: utf8Decoder.decode(payload) };
    case KIND_CLOCK_SYNC:
      if (payload.byteLength !== CLOCK_SYNC_PAYLOAD_LEN) {
        throw new Error("ClockSync payload must be 17 bytes.");
      }
      return {
        type: "clock_sync",
        streamId: view.getUint8(0),
        timestampSamples: view.getBigUint64(1, false),
        monotonicUs: view.getBigUint64(9, false),
      };
    default:
      throw new Error(`Unknown audiofwd frame kind 0x${kind.toString(16)}.`);
  }
}

export type AudioPlayerState =
  | "unavailable"
  | "disconnected"
  | "connecting"
  | "muted"
  | "suspended"
  | "playing";

export type MicState = "unavailable" | "off" | "active";

export interface WebAudioPlayerOptions {
  wsUrl: string;
  avSync?: AvSyncController;
  onStateChange: (state: AudioPlayerState, detail?: string) => void;
  onMicStateChange?: (state: MicState, detail?: string) => void;
  onAvSyncVideoDelay?: (delayMs: number) => void;
}

/**
 * Production real-time browser audio + reverse-mic client (`35.12.A`, `35.14.A`,
 * `43.5.A E7`):
 * - Lazy connect strictly on user unmute or mic enable (0% idle CPU & zero
 *   native `audiofwd` displacement while muted).
 * - Uses WebTransport QUIC datagrams when attached, falling back cleanly to
 *   `/ws-audio` WebSocket.
 * - `AudioWorklet` SPSC `SharedArrayBuffer` (or `MessagePort` fallback) +
 *   sequence jitter tracker + PI Hermite drift resampler + clickless fade.
 * - WebCodecs `AudioDecoder` queue shedding (`<= 8`), rate-limited error
 *   recovery, `s16-planar`/`f32-planar`/`f32`/`s16` support, `Ping`/`Pong`
 *   keepalives, `AudioContext.statechange` sync, and opt-in `STREAM_MIC`
 *   capture via `AudioWorklet` + WebCodecs `AudioEncoder`.
 */
export class WebAudioPlayer {
  private readonly wsUrl: string;
  private readonly avSync: AvSyncController | null;
  private readonly onStateChange: (state: AudioPlayerState, detail?: string) => void;
  private readonly onMicStateChange: ((state: MicState, detail?: string) => void) | null;
  private readonly onAvSyncVideoDelay: ((delayMs: number) => void) | null;

  private ws: WebSocket | null = null;
  private wtTransport: DisplayTransport | null = null;
  private wtAudioActive = false;
  private serverAudioAvailable = true;

  private decoder: AudioDecoder | null = null;
  private decoderRecoveryTimes: number[] = [];
  private audioCtx: AudioContext | null = null;
  private gainNode: GainNode | null = null;
  private workletNode: AudioWorkletNode | null = null;
  private sabRing: SabPcmRing | null = null;
  private workletLoaded = false;

  private streamDecoder = new AudioStreamDecoder(true);
  private readonly jitter = new WebAudioJitterTracker();
  private sampleRate = 48000;
  private channels = 2;
  private frameSamples = 960;
  private lastQueuedMs = 0;

  private muted = true;
  private micEnabled = false;
  private micStream: MediaStream | null = null;
  private micSource: MediaStreamAudioSourceNode | null = null;
  private micWorklet: AudioWorkletNode | null = null;
  private micEncoder: AudioEncoder | null = null;
  private micSeq = 0;
  private micTimestampSamples = 0n;

  private pingTimer: number | null = null;
  private pongDeadlineTimer: number | null = null;
  private disposed = false;

  constructor(options: WebAudioPlayerOptions) {
    this.wsUrl = options.wsUrl;
    this.avSync = options.avSync ?? null;
    this.onStateChange = options.onStateChange;
    this.onMicStateChange = options.onMicStateChange ?? null;
    this.onAvSyncVideoDelay = options.onAvSyncVideoDelay ?? null;
  }

  get isMuted(): boolean {
    return this.muted;
  }

  get isMicEnabled(): boolean {
    return this.micEnabled;
  }

  setServerAudioAvailable(available: boolean): void {
    this.serverAudioAvailable = available;
    if (!available) {
      this.disconnectTransport();
      this.muted = true;
      this.onStateChange("unavailable", "Audio forwarding not configured on this server.");
      this.onMicStateChange?.("unavailable", "Audio forwarding not configured on this server.");
    } else if (this.muted) {
      this.onStateChange("disconnected");
      this.onMicStateChange?.(this.micEnabled ? "active" : "off");
    }
  }

  /** Attaches or detaches the active WebTransport display transport for audio datagrams. */
  attachDisplayTransport(transport: DisplayTransport | null): void {
    if (this.wtTransport && this.wtTransport !== transport) {
      this.wtTransport.setAudioDatagramHandler(null);
    }
    this.wtTransport = transport?.kind === "webtransport" ? transport : null;
    if (this.wtTransport && (!this.muted || this.micEnabled)) {
      this.disconnectWebSocket();
      this.connectOverWebTransport();
    } else if (!this.wtTransport && this.wtAudioActive) {
      this.wtAudioActive = false;
      if (!this.muted || this.micEnabled) {
        this.connectWebSocket();
      }
    }
  }

  /** Unlocks `AudioContext` on user gesture and lazily connects/disconnects audio (`35.12.A`). */
  async setMuted(muted: boolean): Promise<void> {
    if (this.disposed) return;
    if (!this.serverAudioAvailable) {
      this.onStateChange("unavailable", "Audio forwarding not configured on this server.");
      return;
    }
    if (
      !muted &&
      (typeof AudioDecoder === "undefined" || typeof AudioContext === "undefined")
    ) {
      this.onStateChange("unavailable", "WebCodecs AudioDecoder unavailable in this browser.");
      return;
    }

    this.muted = muted;
    if (!muted) {
      await this.ensureAudioPipeline(this.sampleRate, this.channels);
      if (this.audioCtx && this.audioCtx.state === "suspended") {
        try {
          await this.audioCtx.resume();
        } catch {
          // Will reflect "suspended" via emitState.
        }
      }
      if (this.gainNode) {
        this.gainNode.gain.value = 1;
      }
      this.connectTransport();
    } else {
      if (this.gainNode) {
        this.gainNode.gain.value = 0;
      }
      this.resetPlaybackBuffer();
      if (!this.micEnabled) {
        this.disconnectTransport();
      }
    }
    this.emitState();
  }

  /** Enables or disables opt-in browser reverse microphone forwarding (`STREAM_MIC`). */
  async setMicEnabled(enabled: boolean): Promise<void> {
    if (this.disposed) return;
    if (!this.serverAudioAvailable) {
      this.onMicStateChange?.("unavailable", "Audio forwarding not configured on this server.");
      return;
    }
    if (!enabled) {
      this.stopMicCapture();
      this.micEnabled = false;
      this.onMicStateChange?.("off");
      if (this.muted) {
        this.disconnectTransport();
      }
      return;
    }

    if (
      typeof AudioEncoder === "undefined" ||
      !navigator.mediaDevices ||
      typeof navigator.mediaDevices.getUserMedia !== "function"
    ) {
      this.onMicStateChange?.("unavailable", "Browser microphone / WebCodecs AudioEncoder unavailable.");
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
          channelCount: 1,
          sampleRate: 48000,
        },
      });
      await this.ensureAudioPipeline(this.sampleRate, this.channels);
      if (!this.audioCtx) {
        stream.getTracks().forEach((t) => t.stop());
        this.onMicStateChange?.("unavailable", "AudioContext failed to initialize.");
        return;
      }
      if (this.audioCtx.state === "suspended") {
        await this.audioCtx.resume().catch(() => {});
      }

      this.micSeq = 0;
      this.micTimestampSamples = 0n;
      const encoder = new AudioEncoder({
        output: (chunk) => {
          const buf = new Uint8Array(chunk.byteLength);
          chunk.copyTo(buf);
          const pkt = encodeAudioPacket(
            STREAM_MIC,
            this.micSeq++,
            this.micTimestampSamples,
            buf,
          );
          this.micTimestampSamples += 960n;
          this.sendWireBytes(pkt);
        },
        error: () => {
          this.stopMicCapture();
          this.micEnabled = false;
          this.onMicStateChange?.("off", "Microphone encoder error.");
        },
      });
      encoder.configure({
        codec: "opus",
        sampleRate: 48000,
        numberOfChannels: 1,
        bitrate: 32_000,
      });

      const src = this.audioCtx.createMediaStreamSource(stream);
      const micNode = new AudioWorkletNode(this.audioCtx, "wprs-mic-processor", {
        numberOfInputs: 1,
        numberOfOutputs: 0,
        channelCount: 1,
        processorOptions: { frameSamples: 960 },
      });
      micNode.port.onmessage = (
        ev: MessageEvent<{ type: string; samples?: Float32Array<ArrayBuffer> }>,
      ) => {
        if (ev.data.type !== "mic_pcm" || !ev.data.samples || !this.micEncoder) {
          return;
        }
        if (this.micEncoder.state !== "configured" || this.micEncoder.encodeQueueSize > 4) {
          return;
        }
        const pcm = ev.data.samples;
        const audioData = new AudioData({
          format: "f32",
          sampleRate: this.audioCtx?.sampleRate ?? 48000,
          numberOfFrames: pcm.length,
          numberOfChannels: 1,
          timestamp: Math.round(performance.now() * 1000),
          data: pcm,
        });
        try {
          this.micEncoder.encode(audioData);
        } finally {
          audioData.close();
        }
      };
      src.connect(micNode);

      this.micStream = stream;
      this.micSource = src;
      this.micWorklet = micNode;
      this.micEncoder = encoder;
      this.micEnabled = true;
      this.onMicStateChange?.("active");

      // Re-handshake with `HELLO_FLAG_MIC_ENABLED` so audiofwdd opens virtual mic.
      this.disconnectTransport();
      this.connectTransport();
    } catch (err) {
      this.stopMicCapture();
      this.micEnabled = false;
      this.onMicStateChange?.(
        "off",
        err instanceof Error ? err.message : "Microphone permission denied.",
      );
    }
  }

  private stopMicCapture(): void {
    if (this.micWorklet) {
      this.micWorklet.port.onmessage = null;
      try {
        this.micWorklet.disconnect();
      } catch {
        // Ignore.
      }
      this.micWorklet = null;
    }
    if (this.micSource) {
      try {
        this.micSource.disconnect();
      } catch {
        // Ignore.
      }
      this.micSource = null;
    }
    if (this.micEncoder) {
      try {
        if (this.micEncoder.state !== "closed") {
          this.micEncoder.close();
        }
      } catch {
        // Ignore.
      }
      this.micEncoder = null;
    }
    if (this.micStream) {
      for (const track of this.micStream.getTracks()) {
        track.stop();
      }
      this.micStream = null;
    }
  }

  private connectTransport(): void {
    if (this.wtTransport) {
      this.connectOverWebTransport();
    } else {
      this.connectWebSocket();
    }
  }

  private connectOverWebTransport(): void {
    const wt = this.wtTransport;
    if (!wt || this.wtAudioActive) {
      return;
    }
    this.wtAudioActive = true;
    this.streamDecoder = new AudioStreamDecoder(true);
    this.jitter.reset();
    wt.setAudioDatagramHandler((dgram) => {
      if (this.disposed || !this.wtAudioActive) return;
      try {
        // Server's `AudioShedQueue` sends AUDIOFWD\x01 prefix on ServerHello or
        // raw framed messages per datagram.
        const frames = this.streamDecoder.feed(dgram);
        for (const f of frames) {
          this.handleFrame(f);
        }
      } catch {
        // Drop isolated malformed datagram.
      }
    });
    const hs = encodeAudioClientHandshake({ micEnabled: this.micEnabled });
    wt.sendAudioDatagram(hs);
    this.startKeepalive();
    this.emitState();
  }

  private connectWebSocket(): void {
    if (
      this.disposed ||
      (this.ws &&
        (this.ws.readyState === WebSocket.OPEN || this.ws.readyState === WebSocket.CONNECTING))
    ) {
      return;
    }
    this.streamDecoder = new AudioStreamDecoder(true);
    this.jitter.reset();
    const ws = new WebSocket(this.wsUrl);
    ws.binaryType = "arraybuffer";
    this.ws = ws;
    this.onStateChange("connecting");

    ws.addEventListener("open", () => {
      if (this.disposed || this.ws !== ws) return;
      ws.send(encodeAudioClientHandshake({ micEnabled: this.micEnabled }));
      this.startKeepalive();
      this.emitState();
    });

    ws.addEventListener("message", (ev: MessageEvent) => {
      if (this.disposed || this.ws !== ws || !(ev.data instanceof ArrayBuffer)) {
        return;
      }
      try {
        const frames = this.streamDecoder.feed(new Uint8Array(ev.data));
        for (const frame of frames) {
          this.handleFrame(frame);
        }
      } catch (err) {
        this.disconnectWebSocket();
        // Reset muted = true on unexpected close so one click reconnects cleanly (`35.12.A`).
        this.muted = true;
        this.onStateChange(
          "disconnected",
          err instanceof Error ? err.message : "Audio protocol error.",
        );
      }
    });

    ws.addEventListener("error", () => {
      if (this.ws === ws) {
        // Transient error (e.g. 503 during audiofwdd restart): do NOT permanently
        // disable audio button (`35.12.A`).
        this.disconnectWebSocket();
        this.muted = true;
        this.onStateChange("disconnected", "Audio connection interrupted; click to retry.");
      }
    });

    ws.addEventListener("close", () => {
      if (this.ws === ws) {
        this.ws = null;
        this.stopKeepalive();
        this.closeDecoder();
        this.muted = true;
        this.onStateChange("disconnected");
      }
    });
  }

  private sendWireBytes(bytes: Uint8Array): void {
    if (this.wtAudioActive && this.wtTransport) {
      this.wtTransport.sendAudioDatagram(bytes);
    } else if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(bytes);
    }
  }

  private startKeepalive(): void {
    this.stopKeepalive();
    this.pingTimer = window.setInterval(() => {
      if (this.disposed || (!this.wtAudioActive && (!this.ws || this.ws.readyState !== WebSocket.OPEN))) {
        return;
      }
      this.sendWireBytes(encodeAudioPing());
      if (this.pongDeadlineTimer !== null) {
        window.clearTimeout(this.pongDeadlineTimer);
      }
      this.pongDeadlineTimer = window.setTimeout(() => {
        this.pongDeadlineTimer = null;
        this.disconnectTransport();
        this.muted = true;
        this.onStateChange("disconnected", "Audio keepalive timed out.");
      }, KEEPALIVE_TIMEOUT_MS);
    }, KEEPALIVE_INTERVAL_MS);
  }

  private stopKeepalive(): void {
    if (this.pingTimer !== null) {
      window.clearInterval(this.pingTimer);
      this.pingTimer = null;
    }
    if (this.pongDeadlineTimer !== null) {
      window.clearTimeout(this.pongDeadlineTimer);
      this.pongDeadlineTimer = null;
    }
  }

  private async ensureAudioPipeline(sampleRate: number, channels: number): Promise<void> {
    if (this.audioCtx && this.audioCtx.sampleRate !== sampleRate) {
      // Recreate AudioContext when server sampleRate differs (`35.12.A`).
      this.teardownAudioContext();
    }
    if (!this.audioCtx) {
      const ctx = new AudioContext({
        sampleRate,
        latencyHint: "interactive",
      });
      ctx.addEventListener("statechange", () => {
        this.emitState();
      });
      const gain = ctx.createGain();
      gain.gain.value = this.muted ? 0 : 1;
      gain.connect(ctx.destination);
      this.audioCtx = ctx;
      this.gainNode = gain;
      this.workletLoaded = false;
    }

    if (!this.workletNode && this.audioCtx.audioWorklet) {
      if (!this.workletLoaded) {
        await this.audioCtx.audioWorklet.addModule("./audio_worklet.js");
        this.workletLoaded = true;
      }
      const useSab =
        typeof SharedArrayBuffer !== "undefined" && globalThis.crossOriginIsolated === true;
      const sab = useSab ? createSabAudioRing(sampleRate, channels) : null;
      this.sabRing = sab ? new SabPcmRing(sab, channels) : null;
      const targetFrames = Math.round((sampleRate * this.jitter.effectiveTargetMs()) / 1000);
      const node = new AudioWorkletNode(this.audioCtx, "wprs-audio-processor", {
        numberOfInputs: 0,
        numberOfOutputs: 1,
        outputChannelCount: [channels],
        processorOptions: {
          channels,
          targetFrames,
          sab,
        },
      });
      node.port.onmessage = (
        ev: MessageEvent<{ type: string; queuedMs?: number }>,
      ) => {
        if (ev.data.type === "telemetry" && typeof ev.data.queuedMs === "number") {
          this.lastQueuedMs = ev.data.queuedMs;
        }
      };
      node.connect(this.gainNode!);
      this.workletNode = node;
    }
  }

  private resetPlaybackBuffer(): void {
    if (this.sabRing) {
      this.sabRing.requestReset();
    } else if (this.workletNode) {
      this.workletNode.port.postMessage({ type: "reset" });
    }
  }

  private updateWorkletTarget(targetMs: number): void {
    const targetFrames = Math.round((this.sampleRate * targetMs) / 1000);
    if (this.sabRing) {
      this.sabRing.setTargetFrames(targetFrames);
    } else if (this.workletNode) {
      this.workletNode.port.postMessage({ type: "target", targetFrames });
    }
  }

  private getSinkLatencyMs(): number {
    if (!this.audioCtx) return 0;
    const base = typeof this.audioCtx.baseLatency === "number" ? this.audioCtx.baseLatency : 0;
    const out =
      typeof (this.audioCtx as { outputLatency?: number }).outputLatency === "number"
        ? (this.audioCtx as { outputLatency: number }).outputLatency
        : 0;
    return (base + out) * 1000;
  }

  private handleFrame(frame: AudioWireFrame): void {
    switch (frame.type) {
      case "server_hello":
        this.sampleRate = frame.sampleRate;
        this.channels = frame.channels;
        this.frameSamples = frame.frameSamples;
        void this.ensureAudioPipeline(frame.sampleRate, frame.channels).then(() => {
          this.initDecoder(frame.sampleRate, frame.channels);
          this.emitState();
        });
        break;

      case "clock_sync":
        if (frame.streamId === STREAM_PLAYBACK && this.avSync) {
          this.avSync.recordAudioClockSync(
            frame.timestampSamples,
            frame.monotonicUs,
            this.sampleRate,
          );
        }
        break;

      case "audio_packet": {
        if (frame.streamId !== STREAM_PLAYBACK || this.muted) {
          break;
        }
        if (!this.decoder || this.decoder.state !== "configured") {
          this.maybeRecoverDecoder();
          break;
        }
        const nowMs = performance.now();
        // Shed stale post-hiccup audio (`> 200 ms` behind live video, `E7`).
        if (this.avSync && this.avSync.shouldShedStaleAudio(frame.timestampSamples, nowMs)) {
          break;
        }
        const frameDurationMs = (this.frameSamples * 1000) / this.sampleRate;
        const decision = this.jitter.onPacket(frame.seq, frameDurationMs);
        if (decision.action === "drop_late") {
          break;
        }

        // Update zero-NTP lip-sync controller and apply asymmetric policy (`E7`).
        if (this.avSync) {
          const queuedMs = this.sabRing
            ? (this.sabRing.availableFrames() * 1000) / this.sampleRate
            : this.lastQueuedMs;
          this.avSync.recordAudioPacket(
            nowMs,
            frame.timestampSamples,
            queuedMs,
            this.getSinkLatencyMs(),
          );
          const policy = this.avSync.evaluate(nowMs);
          this.jitter.setExtraAvSyncTargetMs(policy.audioExtraTargetMs);
          this.onAvSyncVideoDelay?.(policy.videoDelayMs);
        }
        this.updateWorkletTarget(this.jitter.effectiveTargetMs());

        // Cap `AudioDecoder.decodeQueueSize <= 8` to prevent background tab bloat (`35.12.A`).
        if (this.decoder.decodeQueueSize > MAX_DECODE_QUEUE_SIZE) {
          try {
            this.decoder.reset();
            this.decoder.configure({
              codec: "opus",
              sampleRate: this.sampleRate,
              numberOfChannels: this.channels,
            });
          } catch {
            this.maybeRecoverDecoder();
          }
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
          this.maybeRecoverDecoder();
        }
        break;
      }

      case "silence":
        this.jitter.onSilence();
        this.updateWorkletTarget(this.jitter.effectiveTargetMs());
        break;

      case "ping":
        this.sendWireBytes(encodeAudioPong());
        break;

      case "pong":
        if (this.pongDeadlineTimer !== null) {
          window.clearTimeout(this.pongDeadlineTimer);
          this.pongDeadlineTimer = null;
        }
        break;

      case "error":
        this.disconnectTransport();
        this.muted = true;
        this.onStateChange("disconnected", frame.message || "Audio server error.");
        break;
    }
  }

  private initDecoder(sampleRate: number, channels: number): void {
    this.closeDecoder();
    if (typeof AudioDecoder === "undefined") {
      return;
    }
    this.decoder = new AudioDecoder({
      output: (audioData: AudioData) => {
        try {
          this.pushDecodedAudioData(audioData);
        } finally {
          audioData.close();
        }
      },
      error: () => {
        this.closeDecoder();
        this.maybeRecoverDecoder();
      },
    });
    this.decoder.configure({
      codec: "opus",
      sampleRate,
      numberOfChannels: channels,
    });
  }

  private maybeRecoverDecoder(): void {
    if (this.disposed || this.muted) {
      return;
    }
    const now = performance.now();
    this.decoderRecoveryTimes = this.decoderRecoveryTimes.filter(
      (t) => now - t < DECODER_RECOVERY_WINDOW_MS,
    );
    if (this.decoderRecoveryTimes.length >= MAX_DECODER_RECOVERY_ATTEMPTS) {
      this.disconnectTransport();
      this.muted = true;
      this.onStateChange("disconnected", "Audio decoder error; click to reconnect.");
      return;
    }
    this.decoderRecoveryTimes.push(now);
    this.initDecoder(this.sampleRate, this.channels);
  }

  private pushDecodedAudioData(data: AudioData): void {
    if (this.muted || !this.workletNode) {
      return;
    }
    const numFrames = data.numberOfFrames;
    const numChannels = Math.min(data.numberOfChannels, this.channels);
    if (numFrames <= 0 || numChannels <= 0) {
      return;
    }

    const interleaved = new Float32Array(numFrames * this.channels);
    const fmt = data.format;
    try {
      if (fmt === "f32" && numChannels === this.channels) {
        data.copyTo(interleaved, { planeIndex: 0 });
      } else if (fmt === "f32-planar") {
        const plane = new Float32Array(numFrames);
        for (let ch = 0; ch < numChannels; ch++) {
          data.copyTo(plane, { planeIndex: ch });
          for (let i = 0; i < numFrames; i++) {
            interleaved[i * this.channels + ch] = plane[i]!;
          }
        }
      } else if (fmt === "s16-planar") {
        const plane = new Int16Array(numFrames);
        for (let ch = 0; ch < numChannels; ch++) {
          data.copyTo(plane, { planeIndex: ch });
          for (let i = 0; i < numFrames; i++) {
            interleaved[i * this.channels + ch] = plane[i]! / 32768;
          }
        }
      } else if (fmt === "s16") {
        const raw = new Int16Array(numFrames * data.numberOfChannels);
        data.copyTo(raw, { planeIndex: 0 });
        for (let i = 0; i < numFrames; i++) {
          for (let ch = 0; ch < numChannels; ch++) {
            interleaved[i * this.channels + ch] = raw[i * data.numberOfChannels + ch]! / 32768;
          }
        }
      } else {
        // Ask browser to convert to f32-planar.
        const plane = new Float32Array(numFrames);
        for (let ch = 0; ch < numChannels; ch++) {
          data.copyTo(plane, { planeIndex: ch, format: "f32-planar" });
          for (let i = 0; i < numFrames; i++) {
            interleaved[i * this.channels + ch] = plane[i]!;
          }
        }
      }
      // Duplicate mono into stereo if needed.
      if (numChannels === 1 && this.channels === 2) {
        for (let i = 0; i < numFrames; i++) {
          interleaved[i * 2 + 1] = interleaved[i * 2]!;
        }
      }
    } catch {
      return;
    }

    if (this.sabRing) {
      this.sabRing.pushInterleaved(interleaved);
    } else {
      this.workletNode.port.postMessage(
        { type: "pcm", interleaved },
        [interleaved.buffer],
      );
    }
  }

  private emitState(): void {
    if (!this.serverAudioAvailable) {
      this.onStateChange("unavailable");
      return;
    }
    const connected =
      this.wtAudioActive || (this.ws !== null && this.ws.readyState === WebSocket.OPEN);
    if (!connected) {
      this.onStateChange("disconnected");
      return;
    }
    if (this.muted) {
      this.onStateChange("muted");
      return;
    }
    if (this.audioCtx && this.audioCtx.state !== "running") {
      this.onStateChange("suspended", "Audio playback suspended by browser; click to resume.");
      return;
    }
    this.onStateChange("playing");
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

  private disconnectWebSocket(): void {
    if (this.ws) {
      const ws = this.ws;
      this.ws = null;
      try {
        ws.close();
      } catch {
        // Ignore already-closed sockets.
      }
    }
  }

  private disconnectTransport(): void {
    this.stopKeepalive();
    this.disconnectWebSocket();
    if (this.wtAudioActive) {
      this.wtAudioActive = false;
      this.wtTransport?.setAudioDatagramHandler(null);
    }
    this.closeDecoder();
    this.onAvSyncVideoDelay?.(0);
  }

  private teardownAudioContext(): void {
    if (this.workletNode) {
      this.workletNode.port.onmessage = null;
      try {
        this.workletNode.disconnect();
      } catch {
        // Ignore.
      }
      this.workletNode = null;
    }
    this.sabRing = null;
    if (this.audioCtx) {
      void this.audioCtx.close();
      this.audioCtx = null;
      this.gainNode = null;
    }
    this.workletLoaded = false;
  }

  disconnect(): void {
    this.stopMicCapture();
    this.micEnabled = false;
    this.muted = true;
    this.disconnectTransport();
    this.avSync?.reset();
    this.onMicStateChange?.("off");
    this.emitState();
  }

  dispose(): void {
    this.disposed = true;
    this.disconnect();
    this.teardownAudioContext();
  }
}

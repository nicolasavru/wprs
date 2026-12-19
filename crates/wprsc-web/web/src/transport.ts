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

import { buildWebSocketUrl } from "./api.js";
import type { SessionStatusResponse } from "./types.js";

/** Matches `wprs_protocol::transport::TransportLane` wire discriminants. */
export const TRANSPORT_LANE_PRIMARY = 0 as const;
export const TRANSPORT_LANE_INTERACTIVE = 1 as const;
export const TRANSPORT_LANE_BULK = 2 as const;
export type TransportLane =
  | typeof TRANSPORT_LANE_PRIMARY
  | typeof TRANSPORT_LANE_INTERACTIVE
  | typeof TRANSPORT_LANE_BULK;

export const DEFAULT_WT_CONNECT_TIMEOUT_MS = 3000;

export interface DisplayTransportCallbacks {
  onLaneBytes: (lane: TransportLane, data: Uint8Array) => void;
  onAudioDatagram?: (data: Uint8Array) => void;
  onClose: (reason: string) => void;
  onError: (message: string) => void;
}

export interface DisplayTransport {
  readonly kind: "webtransport" | "websocket";
  readonly multiLane: boolean;
  sendLane(lane: TransportLane, data: Uint8Array): void;
  sendAudioDatagram(data: Uint8Array): boolean;
  setAudioDatagramHandler(handler: ((data: Uint8Array) => void) | null): void;
  bufferedBulkBytes(): number;
  close(): void;
}

/**
 * Decodes standard base64 into a plain `Uint8Array` (works in both browser
 * and Node without polyfills).
 */
export function decodeBase64Bytes(b64: string): Uint8Array<ArrayBuffer> {
  const clean = b64.trim();
  const bin = atob(clean);
  const out = new Uint8Array(new ArrayBuffer(bin.length));
  for (let i = 0; i < bin.length; i++) {
    out[i] = bin.charCodeAt(i);
  }
  return out;
}

/**
 * Builds the `https://<host>:<wtPort>/wt` WebTransport endpoint URL, properly
 * bracketing IPv6 literals.
 */
export function buildWebTransportUrl(hostname: string, wtPort: number): string {
  const host =
    hostname.includes(":") && !hostname.startsWith("[") ? `[${hostname}]` : hostname;
  return `https://${host}:${wtPort}/wt`;
}

/**
 * Builds `WebTransportOptions` including `serverCertificateHashes` when the
 * proxy advertises a self-signed SHA-256 leaf digest (`wtCertHash`).
 */
export function buildWebTransportOptions(wtCertHash?: string): WebTransportOptions {
  if (!wtCertHash) {
    return {};
  }
  const digest = decodeBase64Bytes(wtCertHash);
  if (digest.byteLength !== 32) {
    throw new Error(`Invalid wtCertHash length ${digest.byteLength}: expected 32 SHA-256 bytes.`);
  }
  return {
    serverCertificateHashes: [{ algorithm: "sha-256", value: digest }],
  };
}

class WebSocketDisplayTransport implements DisplayTransport {
  readonly kind = "websocket" as const;
  readonly multiLane = false;
  private readonly ws: WebSocket;
  private closed = false;

  constructor(ws: WebSocket, callbacks: DisplayTransportCallbacks) {
    this.ws = ws;
    ws.onmessage = (ev) => {
      if (this.closed || !(ev.data instanceof ArrayBuffer)) {
        return;
      }
      callbacks.onLaneBytes(TRANSPORT_LANE_PRIMARY, new Uint8Array(ev.data));
    };
    ws.onerror = () => {
      if (!this.closed) {
        callbacks.onError("WebSocket display error.");
      }
    };
    ws.onclose = (ev) => {
      if (!this.closed) {
        this.closed = true;
        callbacks.onClose(ev.reason || `WebSocket closed (${ev.code}).`);
      }
    };
  }

  sendLane(_lane: TransportLane, data: Uint8Array): void {
    if (!this.closed && this.ws.readyState === WebSocket.OPEN && data.byteLength > 0) {
      this.ws.send(data);
    }
  }

  sendAudioDatagram(_data: Uint8Array): boolean {
    return false;
  }

  setAudioDatagramHandler(_handler: ((data: Uint8Array) => void) | null): void {
    // WebSocket transport uses dedicated `/ws-audio`.
  }

  bufferedBulkBytes(): number {
    return this.ws.bufferedAmount;
  }

  close(): void {
    if (this.closed) return;
    this.closed = true;
    this.ws.onopen = null;
    this.ws.onmessage = null;
    this.ws.onerror = null;
    this.ws.onclose = null;
    try {
      this.ws.close();
    } catch {
      // Ignore already-closed sockets.
    }
  }
}

interface LaneWriter {
  writer: WritableStreamDefaultWriter<Uint8Array>;
  chain: Promise<void>;
  queuedBytes: number;
}

class WebTransportDisplayTransport implements DisplayTransport {
  readonly kind = "webtransport" as const;
  readonly multiLane = true;
  private readonly wt: WebTransport;
  private readonly lanes: Record<TransportLane, LaneWriter>;
  private readonly datagramWriter: WritableStreamDefaultWriter<Uint8Array> | null;
  private audioHandler: ((data: Uint8Array) => void) | null;
  private closed = false;

  constructor(
    wt: WebTransport,
    streams: Record<TransportLane, WebTransportBidirectionalStream>,
    callbacks: DisplayTransportCallbacks,
  ) {
    this.wt = wt;
    this.audioHandler = callbacks.onAudioDatagram ?? null;
    this.lanes = {
      [TRANSPORT_LANE_PRIMARY]: {
        writer: streams[TRANSPORT_LANE_PRIMARY].writable.getWriter(),
        chain: Promise.resolve(),
        queuedBytes: 0,
      },
      [TRANSPORT_LANE_INTERACTIVE]: {
        writer: streams[TRANSPORT_LANE_INTERACTIVE].writable.getWriter(),
        chain: Promise.resolve(),
        queuedBytes: 0,
      },
      [TRANSPORT_LANE_BULK]: {
        writer: streams[TRANSPORT_LANE_BULK].writable.getWriter(),
        chain: Promise.resolve(),
        queuedBytes: 0,
      },
    };
    this.datagramWriter = wt.datagrams ? wt.datagrams.writable.getWriter() : null;

    this.pumpLaneReader(TRANSPORT_LANE_PRIMARY, streams[TRANSPORT_LANE_PRIMARY].readable, callbacks);
    this.pumpLaneReader(
      TRANSPORT_LANE_INTERACTIVE,
      streams[TRANSPORT_LANE_INTERACTIVE].readable,
      callbacks,
    );
    this.pumpLaneReader(TRANSPORT_LANE_BULK, streams[TRANSPORT_LANE_BULK].readable, callbacks);
    this.pumpDatagrams();

    void wt.closed.then(
      (info) => {
        if (!this.closed) {
          this.closed = true;
          callbacks.onClose(info?.reason || `WebTransport closed (${info?.closeCode ?? 0}).`);
        }
      },
      (err) => {
        if (!this.closed) {
          this.closed = true;
          callbacks.onError(err instanceof Error ? err.message : String(err));
          callbacks.onClose("WebTransport connection lost.");
        }
      },
    );
  }

  private pumpLaneReader(
    lane: TransportLane,
    readable: ReadableStream<Uint8Array>,
    callbacks: DisplayTransportCallbacks,
  ): void {
    const reader = readable.getReader();
    void (async () => {
      try {
        for (;;) {
          const { value, done } = await reader.read();
          if (done || this.closed) {
            break;
          }
          if (value && value.byteLength > 0) {
            callbacks.onLaneBytes(lane, value);
          }
        }
      } catch (err) {
        if (!this.closed) {
          callbacks.onError(err instanceof Error ? err.message : String(err));
        }
      } finally {
        reader.releaseLock();
      }
    })();
  }

  private pumpDatagrams(): void {
    if (!this.wt.datagrams) {
      return;
    }
    const reader = this.wt.datagrams.readable.getReader();
    void (async () => {
      try {
        for (;;) {
          const { value, done } = await reader.read();
          if (done || this.closed) {
            break;
          }
          if (value && value.byteLength > 0 && this.audioHandler) {
            this.audioHandler(value);
          }
        }
      } catch {
        // Transport closing.
      } finally {
        reader.releaseLock();
      }
    })();
  }

  sendLane(lane: TransportLane, data: Uint8Array): void {
    if (this.closed || data.byteLength === 0) {
      return;
    }
    const target = this.lanes[lane];
    const copy = data.slice();
    target.queuedBytes += copy.byteLength;
    target.chain = target.chain
      .then(async () => {
        if (this.closed) return;
        await target.writer.write(copy);
      })
      .catch(() => {
        // Surface via wt.closed.
      })
      .finally(() => {
        target.queuedBytes = Math.max(0, target.queuedBytes - copy.byteLength);
      });
  }

  sendAudioDatagram(data: Uint8Array): boolean {
    if (this.closed || !this.datagramWriter || data.byteLength === 0) {
      return false;
    }
    const maxSize = this.wt.datagrams.maxDatagramSize;
    if (maxSize !== undefined && data.byteLength > maxSize) {
      return false;
    }
    void this.datagramWriter.write(data).catch(() => {
      // Unreliable datagram drop is non-fatal.
    });
    return true;
  }

  setAudioDatagramHandler(handler: ((data: Uint8Array) => void) | null): void {
    this.audioHandler = handler;
  }

  bufferedBulkBytes(): number {
    return this.lanes[TRANSPORT_LANE_BULK].queuedBytes;
  }

  close(): void {
    if (this.closed) return;
    this.closed = true;
    this.audioHandler = null;
    try {
      this.wt.close({ closeCode: 0, reason: "client disconnect" });
    } catch {
      // Ignore already-closed transport.
    }
  }
}

async function openWebTransportLanes(
  wt: WebTransport,
): Promise<Record<TransportLane, WebTransportBidirectionalStream>> {
  const [primary, interactive, bulk] = await Promise.all([
    wt.createBidirectionalStream({ sendOrder: 0 }),
    wt.createBidirectionalStream({ sendOrder: 10 }),
    wt.createBidirectionalStream({ sendOrder: -10 }),
  ]);

  // Write the 1-byte `TransportLane` prefix to each bidirectional stream (`20.8.A`).
  const writePrefix = async (
    stream: WebTransportBidirectionalStream,
    lane: TransportLane,
  ): Promise<void> => {
    const writer = stream.writable.getWriter();
    try {
      await writer.write(new Uint8Array([lane]));
    } finally {
      writer.releaseLock();
    }
  };
  await Promise.all([
    writePrefix(primary, TRANSPORT_LANE_PRIMARY),
    writePrefix(interactive, TRANSPORT_LANE_INTERACTIVE),
    writePrefix(bulk, TRANSPORT_LANE_BULK),
  ]);

  return {
    [TRANSPORT_LANE_PRIMARY]: primary,
    [TRANSPORT_LANE_INTERACTIVE]: interactive,
    [TRANSPORT_LANE_BULK]: bulk,
  };
}

/**
 * Attempts a 3-lane WebTransport connection when advertised by `/api/session`
 * (`wtPort`) and supported by the browser, transparently falling back to
 * WebSocket (`/ws`) on unsupported browsers, TLS/UDP blocks, or handshake
 * timeout (`20.8.A`).
 */
export async function connectDisplayTransport(
  session: SessionStatusResponse | null,
  callbacks: DisplayTransportCallbacks,
  options?: {
    wtCtor?: typeof WebTransport;
    wsFactory?: (url: string) => WebSocket;
    wsUrl?: string;
    hostname?: string;
    isSecureContext?: boolean;
    timeoutMs?: number;
  },
): Promise<DisplayTransport> {
  const wtCtor = options?.wtCtor ?? (typeof WebTransport !== "undefined" ? WebTransport : undefined);
  const secure = options?.isSecureContext ?? (typeof window !== "undefined" ? window.isSecureContext : false);
  const timeoutMs = options?.timeoutMs ?? DEFAULT_WT_CONNECT_TIMEOUT_MS;

  if (wtCtor && secure && session?.wtPort && session.wtPort > 0) {
    const hostname = options?.hostname ?? window.location.hostname;
    let wt: WebTransport | null = null;
    try {
      const url = buildWebTransportUrl(hostname, session.wtPort);
      const wtOpts = buildWebTransportOptions(session.wtCertHash);
      wt = new wtCtor(url, wtOpts);
      const instance = wt;
      const streams = await new Promise<Record<TransportLane, WebTransportBidirectionalStream>>(
        (resolve, reject) => {
          const timer = setTimeout(() => {
            reject(new Error(`WebTransport connect timed out after ${timeoutMs} ms.`));
          }, timeoutMs);
          void instance.ready
            .then(() => openWebTransportLanes(instance))
            .then((opened) => {
              clearTimeout(timer);
              resolve(opened);
            })
            .catch((err) => {
              clearTimeout(timer);
              reject(err);
            });
        },
      );
      return new WebTransportDisplayTransport(wt, streams, callbacks);
    } catch {
      if (wt) {
        try {
          wt.close({ closeCode: 0, reason: "fallback to websocket" });
        } catch {
          // Ignore close error on failed handshake.
        }
      }
      // Fall through cleanly to WebSocket.
    }
  }

  const wsUrl = options?.wsUrl ?? buildWebSocketUrl("/ws");
  const ws = options?.wsFactory ? options.wsFactory(wsUrl) : new WebSocket(wsUrl);
  ws.binaryType = "arraybuffer";
  await new Promise<void>((resolve, reject) => {
    if (ws.readyState === WebSocket.OPEN) {
      resolve();
      return;
    }
    const onOpen = (): void => {
      cleanup();
      resolve();
    };
    const onErr = (): void => {
      cleanup();
      reject(new Error("WebSocket display connection failed."));
    };
    const cleanup = (): void => {
      ws.removeEventListener("open", onOpen);
      ws.removeEventListener("error", onErr);
      ws.removeEventListener("close", onErr);
    };
    ws.addEventListener("open", onOpen);
    ws.addEventListener("error", onErr);
    ws.addEventListener("close", onErr);
  });
  return new WebSocketDisplayTransport(ws, callbacks);
}

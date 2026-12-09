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

const utf8Encoder = new TextEncoder();
const utf8Decoder = new TextDecoder();

const MIME_TEXT_UTF8 = "text/plain;charset=utf-8";
const MIME_PNG = "image/png";

function bytesEqual(a: Uint8Array, b: Uint8Array): boolean {
  if (a.byteLength !== b.byteLength) {
    return false;
  }
  for (let i = 0; i < a.byteLength; i++) {
    if (a[i] !== b[i]) {
      return false;
    }
  }
  return true;
}

/**
 * Bidirectional browser <-> Wayland clipboard bridge supporting UTF-8 text and
 * PNG images via Async Clipboard API (with `paste` event fallback on plain
 * HTTP origins) and echo-loop suppression.
 */
export class ClipboardBridge {
  private readonly publishToRemote: (mimeType: string, data: Uint8Array) => void;
  private lastMime: string | null = null;
  private lastBytes: Uint8Array | null = null;

  constructor(publishToRemote: (mimeType: string, data: Uint8Array) => void) {
    this.publishToRemote = publishToRemote;
  }

  /** Applies a clipboard payload received from the remote Wayland session. */
  async applyRemoteClipboard(mimeType: string, data: Uint8Array): Promise<void> {
    this.lastMime = mimeType;
    this.lastBytes = data.slice();

    if (
      typeof navigator === "undefined" ||
      !navigator.clipboard ||
      typeof window === "undefined" ||
      !window.isSecureContext
    ) {
      return;
    }

    try {
      if (mimeType === MIME_PNG) {
        if (
          typeof ClipboardItem !== "undefined" &&
          typeof navigator.clipboard.write === "function"
        ) {
          const copy = new Uint8Array(data.byteLength);
          copy.set(data);
          const blob = new Blob([copy], { type: MIME_PNG });
          await navigator.clipboard.write([new ClipboardItem({ [MIME_PNG]: blob })]);
        }
        return;
      }
      if (mimeType.startsWith("text/plain") && typeof navigator.clipboard.writeText === "function") {
        await navigator.clipboard.writeText(utf8Decoder.decode(data));
      }
    } catch {
      // Browsers deny clipboard writes when the document lacks focus or user
      // gesture; ignore quietly without disrupting the session.
    }
  }

  /** Reads the local browser clipboard via Async Clipboard API and syncs changes. */
  async syncLocalToRemote(): Promise<void> {
    if (
      typeof navigator === "undefined" ||
      !navigator.clipboard ||
      typeof window === "undefined" ||
      !window.isSecureContext
    ) {
      return;
    }

    try {
      if (typeof navigator.clipboard.read === "function") {
        const items = await navigator.clipboard.read();
        for (const item of items) {
          if (item.types.includes(MIME_PNG)) {
            const blob = await item.getType(MIME_PNG);
            const bytes = new Uint8Array(await blob.arrayBuffer());
            this.maybePublish(MIME_PNG, bytes);
            return;
          }
          if (item.types.includes("text/plain")) {
            const blob = await item.getType("text/plain");
            const text = await blob.text();
            this.maybePublish(MIME_TEXT_UTF8, utf8Encoder.encode(text));
            return;
          }
        }
        return;
      }
      if (typeof navigator.clipboard.readText === "function") {
        const text = await navigator.clipboard.readText();
        this.maybePublish(MIME_TEXT_UTF8, utf8Encoder.encode(text));
      }
    } catch {
      // Clipboard read permission denied or unsupported; ignore cleanly.
    }
  }

  /** Fallback handler for DOM `paste` events (also works on non-Secure Contexts). */
  async handlePasteEvent(ev: ClipboardEvent): Promise<void> {
    const dt = ev.clipboardData;
    if (!dt) {
      return;
    }
    for (const item of Array.from(dt.items)) {
      if (item.type === MIME_PNG) {
        const file = item.getAsFile();
        if (file) {
          const bytes = new Uint8Array(await file.arrayBuffer());
          this.maybePublish(MIME_PNG, bytes);
          return;
        }
      }
    }
    const text = dt.getData("text/plain");
    if (text.length > 0) {
      this.maybePublish(MIME_TEXT_UTF8, utf8Encoder.encode(text));
    }
  }

  private maybePublish(mimeType: string, data: Uint8Array): void {
    if (
      this.lastMime === mimeType &&
      this.lastBytes !== null &&
      bytesEqual(this.lastBytes, data)
    ) {
      return;
    }
    this.lastMime = mimeType;
    this.lastBytes = data.slice();
    this.publishToRemote(mimeType, data);
  }
}

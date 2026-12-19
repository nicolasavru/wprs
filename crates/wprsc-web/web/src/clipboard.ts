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

const textEncoder = new TextEncoder();
const textDecoder = new TextDecoder();

export interface ClipboardEntry {
  mimeType: string;
  data: Uint8Array;
}

export interface ClipboardBridgeCallbacks {
  publishMulti: (entries: ReadonlyArray<ClipboardEntry>) => boolean;
  onStatusToast: (msg: string) => void;
}

/**
 * Bidirectional browser Async Clipboard <-> `wprs` selection bridge (`B8`):
 * - Syncs simultaneous `image/png` and `text/plain` entries in one multi-MIME
 *   offer so neither clobbers the other.
 * - Falls back cleanly from `navigator.clipboard.read()` failures to
 *   `navigator.clipboard.readText()`.
 * - Retains remote clipboard payloads that failed a transient permission/focus
 *   check and retries them automatically on the next user gesture.
 */
export class ClipboardBridge {
  private readonly cb: ClipboardBridgeCallbacks;
  private pendingRemoteWrite: { mimeType: string; bytes: Uint8Array } | null = null;
  private asyncReadAvailable = true;

  constructor(cb: ClipboardBridgeCallbacks) {
    this.cb = cb;
  }

  /** Returns `true` when browser Async Clipboard read is currently usable. */
  isAsyncReadAvailable(): boolean {
    return (
      this.asyncReadAvailable &&
      typeof navigator !== "undefined" &&
      typeof navigator.clipboard !== "undefined" &&
      (typeof navigator.clipboard.read === "function" ||
        typeof navigator.clipboard.readText === "function")
    );
  }

  /**
   * Attempts to write remote clipboard content received from `wprsd` into the
   * browser clipboard, retaining it for gesture retry if the tab lacks focus.
   */
  async writeFromRemote(mimeType: string, bytes: Uint8Array): Promise<boolean> {
    if (!navigator.clipboard) {
      this.pendingRemoteWrite = { mimeType, bytes: bytes.slice() };
      return false;
    }
    try {
      if (mimeType.toLowerCase() === "image/png" && typeof ClipboardItem !== "undefined") {
        const blobBytes = new Uint8Array(bytes.byteLength);
        blobBytes.set(bytes);
        const blob = new Blob([blobBytes], { type: "image/png" });
        await navigator.clipboard.write([new ClipboardItem({ "image/png": blob })]);
        this.pendingRemoteWrite = null;
        return true;
      }
      if (mimeType.startsWith("text/") || mimeType === "UTF8_STRING") {
        const text = textDecoder.decode(bytes);
        await navigator.clipboard.writeText(text);
        this.pendingRemoteWrite = null;
        return true;
      }
      return false;
    } catch {
      this.pendingRemoteWrite = { mimeType, bytes: bytes.slice() };
      return false;
    }
  }

  /** Retries any deferred remote clipboard write inside a user gesture. */
  retryPendingRemoteWrite(): void {
    const pending = this.pendingRemoteWrite;
    if (!pending) {
      return;
    }
    this.pendingRemoteWrite = null;
    void this.writeFromRemote(pending.mimeType, pending.bytes);
  }

  /**
   * Reads local browser clipboard (both `image/png` and `text/plain` if
   * present) and publishes them in a single multi-MIME offer.
   */
  async syncLocalToRemote(showToast = false): Promise<boolean> {
    if (!navigator.clipboard) {
      this.asyncReadAvailable = false;
      return false;
    }
    const entries: ClipboardEntry[] = [];
    let readSucceeded = false;

    if (typeof navigator.clipboard.read === "function") {
      try {
        const items = await navigator.clipboard.read();
        readSucceeded = true;
        for (const item of items) {
          if (item.types.includes("image/png")) {
            const blob = await item.getType("image/png");
            const data = new Uint8Array(await blob.arrayBuffer());
            if (data.byteLength > 0) {
              entries.push({ mimeType: "image/png", data });
            }
          }
          if (item.types.includes("text/plain")) {
            const blob = await item.getType("text/plain");
            const text = await blob.text();
            if (text.length > 0) {
              entries.push({
                mimeType: "text/plain;charset=utf-8",
                data: textEncoder.encode(text),
              });
            }
          }
        }
      } catch {
        // Fall through to `readText()` below (e.g. Firefox or image permission denied).
      }
    }

    if (!readSucceeded && typeof navigator.clipboard.readText === "function") {
      try {
        const text = await navigator.clipboard.readText();
        readSucceeded = true;
        if (text.length > 0) {
          entries.push({
            mimeType: "text/plain;charset=utf-8",
            data: textEncoder.encode(text),
          });
        }
      } catch {
        this.asyncReadAvailable = false;
        return false;
      }
    }

    if (!readSucceeded) {
      this.asyncReadAvailable = false;
      return false;
    }
    this.asyncReadAvailable = true;
    if (entries.length === 0) {
      return false;
    }
    const offered = this.cb.publishMulti(entries);
    if (offered && showToast) {
      const label = entries.some((e) => e.mimeType === "image/png")
        ? "Synced clipboard to remote"
        : "Synced text clipboard to remote";
      this.cb.onStatusToast(label);
    }
    return offered;
  }

  /**
   * Publishes clipboard contents from a DOM `paste` event fallback when Async
   * Clipboard read permission is unavailable (`B8`).
   */
  async syncFromPasteEvent(dataTransfer: DataTransfer | null): Promise<boolean> {
    if (!dataTransfer) {
      return false;
    }
    const entries: ClipboardEntry[] = [];
    for (const item of Array.from(dataTransfer.items)) {
      if (item.type === "image/png") {
        const file = item.getAsFile();
        if (file) {
          const data = new Uint8Array(await file.arrayBuffer());
          if (data.byteLength > 0) {
            entries.push({ mimeType: "image/png", data });
          }
        }
      }
    }
    const text = dataTransfer.getData("text/plain");
    if (text.length > 0) {
      entries.push({
        mimeType: "text/plain;charset=utf-8",
        data: textEncoder.encode(text),
      });
    }
    if (entries.length === 0) {
      return false;
    }
    return this.cb.publishMulti(entries);
  }

  clearPending(): void {
    this.pendingRemoteWrite = null;
  }
}

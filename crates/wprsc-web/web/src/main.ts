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
  buildWebSocketUrl,
  extractAndStripHashToken,
  getAuthStatus,
  getSessionStatus,
  getTargets,
  launchApp,
  loginWithPam,
  loginWithToken,
  logoutSession,
  startDesktop,
} from "./api.js";
import { WebAudioPlayer } from "./audio.js";
import type { AudioPlayerState, MicState } from "./audio.js";
import { AvSyncController } from "./av_sync.js";
import { DEFAULT_REFRESH_RATE_MHZ, probeBrowserCapabilities } from "./capabilities.js";
import { ClipboardBridge } from "./clipboard.js";
import { CursorController } from "./cursor.js";
import {
  DOM_CODE_TO_EVDEV,
  MODIFIER_EVDEV_CODES,
  WheelClassifier,
  domMouseButtonToEvdev,
  extractXkbModifiers,
} from "./evdev.js";
import { InputCoalescer } from "./input_coalescer.js";
import { buildXkbKeymapString } from "./keymaps.js";
import { createDisplayRenderer } from "./renderer.js";
import type { DisplayRenderer } from "./renderer.js";
import { surfaceKeyStr } from "./types.js";
import type {
  AppTarget,
  AuthStatusResponse,
  BrowserCapabilities,
  ClientAction,
  CompositeLayer,
  SessionStatusResponse,
  ToplevelSummary,
  WebClientConfig,
} from "./types.js";
import {
  TRANSPORT_LANE_BULK,
  TRANSPORT_LANE_INTERACTIVE,
  TRANSPORT_LANE_PRIMARY,
  connectDisplayTransport,
} from "./transport.js";
import type { DisplayTransport, TransportLane } from "./transport.js";
import { VideoDecoderPool } from "./video_decoder.js";
import { WasmClient, loadWasmModule } from "./wasm_bridge.js";
import { TileWorkerPool } from "./worker_pool.js";

const MAX_WS_QUEUE_FRAMES = 64;
const BULK_LOW_WATERMARK_BYTES = 64 * 1024;
const CLIPBOARD_PASTE_TIMEOUT_MS = 150;
const AXIS_STOP_DEBOUNCE_MS = 150;

function byId<T extends HTMLElement>(id: string): T {
  const el = document.getElementById(id);
  if (!el) {
    throw new Error(`Missing required DOM element #${id}`);
  }
  return el as T;
}

const elShell = byId<HTMLDivElement>("app-shell");
const elFsHoverZone = byId<HTMLDivElement>("fs-hover-zone");
const elTopbar = byId<HTMLElement>("topbar");
const elStatusPill = byId<HTMLSpanElement>("status-pill");
const elToplevelTabs = byId<HTMLElement>("toplevel-tabs");
const elBtnLauncher = byId<HTMLButtonElement>("btn-launcher");
const elBtnAudio = byId<HTMLButtonElement>("btn-audio");
const elBtnMic = byId<HTMLButtonElement>("btn-mic");
const elBtnClipboard = byId<HTMLButtonElement>("btn-clipboard");
const elBtnFullscreen = byId<HTMLButtonElement>("btn-fullscreen");
const elBtnLogout = byId<HTMLButtonElement>("btn-logout");
const elNoticeBanner = byId<HTMLDivElement>("notice-banner");
const elNoticeText = byId<HTMLSpanElement>("notice-text");
const elNoticeDismiss = byId<HTMLButtonElement>("notice-dismiss");
const elLauncherDrawer = byId<HTMLElement>("launcher-drawer");
const elDrawerClose = byId<HTMLButtonElement>("drawer-close");
const elKeymapSelect = byId<HTMLSelectElement>("keymap-select");
const elDrawerDesktopSection = byId<HTMLDivElement>("drawer-desktop-section");
const elDrawerDeSelect = byId<HTMLSelectElement>("drawer-de-select");
const elBtnDrawerStartDesktop = byId<HTMLButtonElement>("btn-drawer-start-desktop");
const elDrawerApps = byId<HTMLDivElement>("drawer-apps");
const elStage = byId<HTMLElement>("stage");
const elCanvas = byId<HTMLCanvasElement>("display-canvas");
const elImeInput = byId<HTMLTextAreaElement>("ime-input");
const elLoginView = byId<HTMLElement>("login-view");
const elLoginSubtitle = byId<HTMLParagraphElement>("login-subtitle");
const elLoginForm = byId<HTMLFormElement>("login-form");
const elPamFields = byId<HTMLDivElement>("pam-fields");
const elTokenFields = byId<HTMLDivElement>("token-fields");
const elLoginUsername = byId<HTMLInputElement>("login-username");
const elLoginPassword = byId<HTMLInputElement>("login-password");
const elLoginToken = byId<HTMLInputElement>("login-token");
const elLoginError = byId<HTMLParagraphElement>("login-error");
const elLoginSubmit = byId<HTMLButtonElement>("login-submit");
const elLandingView = byId<HTMLElement>("landing-view");
const elLandingDesktopSection = byId<HTMLDivElement>("landing-desktop-section");
const elLandingDeSelect = byId<HTMLSelectElement>("landing-de-select");
const elBtnLandingStartDesktop = byId<HTMLButtonElement>("btn-landing-start-desktop");
const elLandingApps = byId<HTMLDivElement>("landing-apps");
const elLandingStatus = byId<HTMLParagraphElement>("landing-status");
const elDisconnectView = byId<HTMLElement>("disconnect-view");
const elDisconnectTitle = byId<HTMLHeadingElement>("disconnect-title");
const elDisconnectMessage = byId<HTMLParagraphElement>("disconnect-message");
const elBtnReconnect = byId<HTMLButtonElement>("btn-reconnect");
const elBtnDisconnectLogout = byId<HTMLButtonElement>("btn-disconnect-logout");
const elToast = byId<HTMLDivElement>("toast");

let authStatus: AuthStatusResponse | null = null;
let sessionStatus: SessionStatusResponse | null = null;
let capabilities: BrowserCapabilities | null = null;
let wasmModule: WebAssembly.Module | null = null;
let wasmClient: WasmClient | null = null;
let renderer: DisplayRenderer | null = null;
let rendererRecreating = false;
let workerPool: TileWorkerPool | null = null;
let transport: DisplayTransport | null = null;
let wsGen = 0;
let wsQueue: Array<{ lane: TransportLane; data: Uint8Array }> = [];
let wsQueueDropped = false;
let wsProcessing = false;
let handshakeAccepted = false;
let initialSyncComplete = false;
let currentLayers: CompositeLayer[] = [];
let currentToplevels: ToplevelSummary[] = [];
let activeVideoSurfaces = new Set<string>();
let stageWidth = 1280;
let stageHeight = 720;
let stagePhysWidth = 1280;
let stagePhysHeight = 720;
let stageDpr = window.devicePixelRatio || 1;
let heartbeatSeq = 1;
let heartbeatTimer: number | null = null;
let bulkPumpTimer: number | null = null;
let reconnectTimer: number | null = null;
let reconnectAttempt = 0;
let intentionalDisconnect = false;
let displaced = false;
let lastModDepressed = 0;
let lastModLocked = 0;
let pointerLockDesired = false;
let textInputActive = false;
let imeComposing = false;
let toastTimer: number | null = null;
let axisStopTimer: number | null = null;
let lastAxisPos = { x: 0, y: 0 };
let dprMediaQuery: MediaQueryList | null = null;
const pressedButtons = new Set<number>();
const pressedKeys = new Set<number>();

const cursorCtrl = new CursorController(elCanvas);
const wheelClassifier = new WheelClassifier();

const clipboardBridge = new ClipboardBridge({
  publishMulti: (entries) => {
    if (!wasmClient || !handshakeAccepted) {
      return false;
    }
    const offered = wasmClient.publishClipboardMulti(entries);
    flushOutbound();
    return offered;
  },
  onStatusToast: (msg) => showToast(msg),
});

const avSync = new AvSyncController();

const audioPlayer = new WebAudioPlayer({
  wsUrl: buildWebSocketUrl("/ws-audio"),
  avSync,
  onStateChange: (state, detail) => {
    updateAudioButton(state, detail);
  },
  onMicStateChange: (state, detail) => {
    updateMicButton(state, detail);
  },
  onAvSyncVideoDelay: (delayMs) => {
    videoPool.pacer.setAvSyncVideoDelayMs(delayMs);
  },
});

const videoPool = new VideoDecoderPool({
  onFrame: ({ frame, meta }) => {
    if (!renderer) {
      frame.close();
      return;
    }
    avSync.recordVideoPresent(performance.now(), meta.captureTsUs, meta.contentType);
    const key = surfaceKeyStr(meta.clientId, meta.surfaceId);
    activeVideoSurfaces.add(key);
    renderer.uploadVideoFrame(key, frame, {
      bufWidth: meta.bufWidth,
      bufHeight: meta.bufHeight,
      dstX: meta.dstX,
      dstY: meta.dstY,
      dstWidth: meta.dstWidth,
      dstHeight: meta.dstHeight,
      encodedWidth: meta.encodedWidth,
      encodedHeight: meta.encodedHeight,
    });
    renderer.render(currentLayers);
  },
  onFrameDecodedAck: (frameSeq) => {
    if (wasmClient && handshakeAccepted) {
      wasmClient.frameAck(frameSeq);
      flushOutbound();
    }
  },
  onDroppedFrame: (frameSeq) => {
    if (wasmClient && handshakeAccepted) {
      wasmClient.frameAck(frameSeq);
      flushOutbound();
    }
  },
  onRequestKeyframe: (clientId, surfaceId) => {
    if (wasmClient && handshakeAccepted) {
      wasmClient.pushInput({
        request_video_keyframe: { client_id: clientId, surface_id: surfaceId },
      });
      flushOutbound();
    }
  },
});

const inputCoalescer = new InputCoalescer({
  emitPointerMotion: (x, y) => {
    wasmClient?.pointerMotion(x, y);
  },
  emitPointerAxis: (x, y, dx, dy, v120X, v120Y, discrete) => {
    wasmClient?.pointerAxis(x, y, dx, dy, v120X, v120Y, discrete, false, false);
  },
  emitPointerRelativeMotion: (utimeUs, dx, dy, dxUnaccel, dyUnaccel) => {
    wasmClient?.pointerRelativeMotion(utimeUs, dx, dy, dxUnaccel, dyUnaccel);
  },
  onFlushed: () => {
    flushOutbound();
  },
});

// ============================================================================
// UI helpers
// ============================================================================

function showToast(msg: string, durationMs = 2400): void {
  elToast.textContent = msg;
  elToast.classList.remove("hidden");
  if (toastTimer !== null) {
    window.clearTimeout(toastTimer);
  }
  toastTimer = window.setTimeout(() => {
    elToast.classList.add("hidden");
    toastTimer = null;
  }, durationMs);
}

function setStatusPill(text: string, state: "idle" | "connected" | "error"): void {
  elStatusPill.textContent = text;
  elStatusPill.classList.remove("status-connected", "status-error");
  if (state === "connected") {
    elStatusPill.classList.add("status-connected");
  } else if (state === "error") {
    elStatusPill.classList.add("status-error");
  }
}

function updateAudioButton(state: AudioPlayerState, detail?: string): void {
  elBtnAudio.disabled = state === "unavailable";
  elBtnAudio.classList.toggle("active", state === "playing");
  if (state === "playing") {
    elBtnAudio.textContent = "Audio: On";
  } else if (state === "connecting") {
    elBtnAudio.textContent = "Audio: …";
  } else if (state === "suspended") {
    elBtnAudio.textContent = "Audio: Paused";
  } else if (state === "unavailable") {
    elBtnAudio.textContent = "Audio: N/A";
  } else {
    elBtnAudio.textContent = "Audio: Off";
  }
  if (detail) {
    elBtnAudio.title = detail;
  }
}

function updateMicButton(state: MicState, detail?: string): void {
  elBtnMic.disabled = state === "unavailable";
  elBtnMic.classList.toggle("active", state === "active");
  if (state === "active") {
    elBtnMic.textContent = "Mic: On";
  } else if (state === "unavailable") {
    elBtnMic.textContent = "Mic: N/A";
  } else {
    elBtnMic.textContent = "Mic: Off";
  }
  if (detail) {
    elBtnMic.title = detail;
  }
}

function showOverlay(which: "none" | "login" | "landing" | "disconnect"): void {
  elLoginView.classList.toggle("hidden", which !== "login");
  elLandingView.classList.toggle("hidden", which !== "landing");
  elDisconnectView.classList.toggle("hidden", which !== "disconnect");
}

function showDisconnect(title: string, message: string, allowReconnect: boolean): void {
  elDisconnectTitle.textContent = title;
  elDisconnectMessage.textContent = message;
  elBtnReconnect.classList.toggle("hidden", !allowReconnect);
  elBtnDisconnectLogout.classList.toggle(
    "hidden",
    !authStatus || (authStatus.auth_mode !== "pam" && authStatus.auth_mode !== "token"),
  );
  showOverlay("disconnect");
}

function renderToplevelTabs(): void {
  elToplevelTabs.replaceChildren();
  for (const tl of currentToplevels) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = tl.active ? "tab-btn active" : "tab-btn";
    btn.title = tl.title;
    btn.addEventListener("click", () => {
      if (!wasmClient || !handshakeAccepted) return;
      inputCoalescer.flush();
      wasmClient.pushInput({
        activate_toplevel: { client_id: tl.client_id, surface_id: tl.surface_id },
      });
      flushOutbound();
      elCanvas.focus();
    });

    const label = document.createElement("span");
    label.className = "tab-label";
    label.textContent = tl.title;
    btn.appendChild(label);

    const close = document.createElement("span");
    close.className = "tab-close";
    close.textContent = "\u00d7";
    close.title = `Close ${tl.title}`;
    close.addEventListener("click", (ev) => {
      ev.stopPropagation();
      if (!wasmClient || !handshakeAccepted) return;
      inputCoalescer.flush();
      wasmClient.pushInput({
        close_toplevel: { client_id: tl.client_id, surface_id: tl.surface_id },
      });
      flushOutbound();
    });
    btn.appendChild(close);
    elToplevelTabs.appendChild(btn);
  }
}

function populateTargetLists(targets: AppTarget[], des: string[]): void {
  const fillSelect = (sel: HTMLSelectElement, sec: HTMLElement): void => {
    sel.replaceChildren();
    if (des.length === 0) {
      sec.classList.add("hidden");
      return;
    }
    sec.classList.remove("hidden");
    for (const de of des) {
      const opt = document.createElement("option");
      opt.value = de;
      opt.textContent = de;
      sel.appendChild(opt);
    }
  };
  fillSelect(elLandingDeSelect, elLandingDesktopSection);
  fillSelect(elDrawerDeSelect, elDrawerDesktopSection);

  const fillGrid = (container: HTMLElement, closeDrawer: boolean): void => {
    container.replaceChildren();
    if (targets.length === 0) {
      const empty = document.createElement("div");
      empty.className = "status-msg";
      empty.textContent = "No launchable applications configured.";
      container.appendChild(empty);
      return;
    }
    for (const target of targets) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "app-btn";
      btn.textContent = target.name;
      btn.title = target.id;
      btn.addEventListener("click", async () => {
        btn.disabled = true;
        try {
          await launchApp(target.id);
          showToast(`Launched ${target.name}`);
          if (closeDrawer) {
            elLauncherDrawer.classList.add("hidden");
          } else {
            elLandingStatus.textContent = `Starting ${target.name}…`;
          }
        } catch (err) {
          showToast(err instanceof Error ? err.message : "Failed to launch app", 3500);
        } finally {
          btn.disabled = false;
        }
      });
      container.appendChild(btn);
    }
  };
  fillGrid(elLandingApps, false);
  fillGrid(elDrawerApps, true);
}

// ============================================================================
// Viewport sizing (ResizeObserver device-pixel-content-box + DPR fallback, `B10`)
// ============================================================================

function applyViewportDimensions(
  logicalW: number,
  logicalH: number,
  dpr: number,
  physW: number,
  physH: number,
): void {
  const w = Math.max(320, Math.round(logicalW));
  const h = Math.max(240, Math.round(logicalH));
  const safeDpr = Number.isFinite(dpr) && dpr > 0 ? dpr : 1;
  const pw = Math.max(1, Math.round(physW > 0 ? physW : w * safeDpr));
  const ph = Math.max(1, Math.round(physH > 0 ? physH : h * safeDpr));

  const changed =
    w !== stageWidth ||
    h !== stageHeight ||
    pw !== stagePhysWidth ||
    ph !== stagePhysHeight ||
    Math.abs(safeDpr - stageDpr) > 0.001;

  stageWidth = w;
  stageHeight = h;
  stagePhysWidth = pw;
  stagePhysHeight = ph;
  stageDpr = safeDpr;

  renderer?.resize(stageWidth, stageHeight, stageDpr, stagePhysWidth, stagePhysHeight);
  renderer?.render(currentLayers);
  if (changed && wasmClient && handshakeAccepted) {
    wasmClient.pushInput({
      viewport_resize: {
        width: stageWidth,
        height: stageHeight,
        scale_factor: stageDpr,
        physical_width: stagePhysWidth,
        physical_height: stagePhysHeight,
        refresh_rate_mhz: capabilities?.refreshRateMhz ?? DEFAULT_REFRESH_RATE_MHZ,
      },
    });
    flushOutbound();
  }
}

function measureStageNow(): void {
  const rect = elStage.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const w = Math.max(320, Math.round(rect.width));
  const h = Math.max(240, Math.round(rect.height));
  applyViewportDimensions(w, h, dpr, Math.round(w * dpr), Math.round(h * dpr));
}

function watchDprChanges(): void {
  if (dprMediaQuery) {
    dprMediaQuery.onchange = null;
  }
  const dpr = window.devicePixelRatio || 1;
  dprMediaQuery = window.matchMedia(`(resolution: ${dpr}dppx)`);
  dprMediaQuery.onchange = () => {
    measureStageNow();
    watchDprChanges();
  };
}

function setupViewportObserver(): void {
  if (typeof ResizeObserver === "function") {
    const ro = new ResizeObserver((entries) => {
      const entry = entries[0];
      if (!entry) return;
      const rect = entry.contentRect;
      const dpr = window.devicePixelRatio || 1;
      const dpcb = entry.devicePixelContentBoxSize?.[0];
      const physW = dpcb ? dpcb.inlineSize : Math.round(rect.width * dpr);
      const physH = dpcb ? dpcb.blockSize : Math.round(rect.height * dpr);
      applyViewportDimensions(rect.width, rect.height, dpr, physW, physH);
    });
    try {
      ro.observe(elStage, { box: "device-pixel-content-box" as ResizeObserverBoxOptions });
    } catch {
      ro.observe(elStage);
    }
  }
  window.addEventListener("resize", measureStageNow);
  watchDprChanges();
}

// ============================================================================
// GPU Context-Loss Recovery (`B1`)
// ============================================================================

async function handleRendererContextLost(previousBackend: "webgpu" | "webgl2"): Promise<void> {
  if (rendererRecreating) {
    return;
  }
  rendererRecreating = true;
  try {
    showToast("Graphics context lost — recovering…", 2500);
    if (renderer) {
      renderer.dispose();
      renderer = null;
    }
    const preferWebGpu = previousBackend !== "webgpu" && (capabilities?.webgpu ?? false);
    const next = await createDisplayRenderer(
      elCanvas,
      preferWebGpu,
      () => {
        void handleRendererContextLost(next.backend);
      },
      capabilities?.displayP3 ?? false,
    );
    renderer = next;
    renderer.resize(stageWidth, stageHeight, stageDpr, stagePhysWidth, stagePhysHeight);

    // Notify WASM client that VRAM textures & L1 atlas were lost (`62.3.3`),
    // re-uploading any CPU-backed surfaces (such as cursors or WebGL2 fallback).
    if (wasmClient) {
      if (handshakeAccepted) {
        wasmClient.pushInput({
          vram_lost: {
            vram_l1_enabled: renderer.supportsVramL1,
            vram_wgsl_enabled: renderer.supportsWgslDirectWrite,
          },
        });
      }
      for (const layer of currentLayers) {
        const key = surfaceKeyStr(layer.client_id, layer.surface_id);
        const px = wasmClient.surfacePixelsView(layer.client_id, layer.surface_id);
        if (px && layer.buf_width > 0 && layer.buf_height > 0) {
          renderer.uploadSurfaceBgra(key, layer.buf_width, layer.buf_height, px, true, []);
        }
        if (activeVideoSurfaces.has(key) && handshakeAccepted) {
          wasmClient.pushInput({
            request_video_keyframe: {
              client_id: layer.client_id,
              surface_id: layer.surface_id,
            },
          });
        }
      }
      flushOutbound();
    }
    renderer.render(currentLayers);
  } catch (err) {
    showToast(
      `Renderer recovery failed: ${err instanceof Error ? err.message : String(err)}`,
      4000,
    );
  } finally {
    rendererRecreating = false;
  }
}

// ============================================================================
// Display WebSocket & WASM protocol loop (`9d`, `P3`, `R12`, `S5`/`S14`)
// ============================================================================

function flushOutbound(): void {
  if (!wasmClient || !transport) {
    return;
  }
  const interactive = wasmClient.takeInteractiveOutbound();
  if (interactive && interactive.byteLength > 0) {
    transport.sendLane(TRANSPORT_LANE_INTERACTIVE, interactive);
  }
  const bytes = wasmClient.takeOutbound();
  if (bytes && bytes.byteLength > 0) {
    transport.sendLane(TRANSPORT_LANE_PRIMARY, bytes);
  }
  pumpBulkOutbound();
}

/**
 * Drains paced 16 KiB bulk outbound chunks (such as large clipboard replies)
 * behind interactive traffic without stalling input (`57.3.A` `P3`).
 */
function pumpBulkOutbound(): void {
  if (!wasmClient || !transport) {
    return;
  }
  while (
    wasmClient.hasBulkOutbound() &&
    transport.bufferedBulkBytes() < BULK_LOW_WATERMARK_BYTES
  ) {
    const chunk = wasmClient.takeBulkChunk();
    if (!chunk || chunk.byteLength === 0) {
      break;
    }
    transport.sendLane(TRANSPORT_LANE_BULK, chunk);
  }
  if (wasmClient.hasBulkOutbound() && bulkPumpTimer === null) {
    bulkPumpTimer = window.setTimeout(() => {
      bulkPumpTimer = null;
      pumpBulkOutbound();
    }, 16);
  }
}

function stopHeartbeat(): void {
  if (heartbeatTimer !== null) {
    window.clearInterval(heartbeatTimer);
    heartbeatTimer = null;
  }
}

function startHeartbeat(): void {
  stopHeartbeat();
  heartbeatTimer = window.setInterval(() => {
    if (!wasmClient || !handshakeAccepted || !transport) {
      return;
    }
    wasmClient.heartbeat(heartbeatSeq++);
    flushOutbound();
  }, 5000);
}

function clearAxisStopTimer(): void {
  if (axisStopTimer !== null) {
    window.clearTimeout(axisStopTimer);
    axisStopTimer = null;
  }
}

function releaseAllHeldInputs(): void {
  inputCoalescer.flush();
  if (wasmClient && handshakeAccepted) {
    for (const btn of pressedButtons) {
      wasmClient.pointerButton(lastAxisPos.x, lastAxisPos.y, btn, false);
    }
    for (const code of pressedKeys) {
      wasmClient.keyboardKey(code, false);
    }
    if (lastModDepressed !== 0) {
      wasmClient.keyboardModifiers(0, 0, lastModLocked, 0);
    }
    flushOutbound();
  }
  pressedButtons.clear();
  pressedKeys.clear();
  lastModDepressed = 0;
}

/**
 * Cleans up transient socket/input/video state on disconnect (`R12`), while
 * keeping `wasmClient` alive for in-tab tile-cache resumption (`9d`).
 */
function teardownDisplaySocket(): void {
  wsGen += 1;
  stopHeartbeat();
  clearAxisStopTimer();
  if (bulkPumpTimer !== null) {
    window.clearTimeout(bulkPumpTimer);
    bulkPumpTimer = null;
  }
  if (reconnectTimer !== null) {
    window.clearTimeout(reconnectTimer);
    reconnectTimer = null;
  }
  inputCoalescer.reset();
  wheelClassifier.reset();
  pressedButtons.clear();
  pressedKeys.clear();
  lastModDepressed = 0;
  lastModLocked = 0;
  pointerLockDesired = false;
  textInputActive = false;
  imeComposing = false;
  activeVideoSurfaces.clear();

  if (document.pointerLockElement === elCanvas && typeof document.exitPointerLock === "function") {
    try {
      document.exitPointerLock();
    } catch {
      // Ignore exitPointerLock errors when document is unfocused.
    }
  }
  cursorCtrl.reset();
  workerPool?.resetForReconnect();
  audioPlayer.attachDisplayTransport(null);

  if (transport) {
    transport.close();
    transport = null;
  }
  wsQueue = [];
  wsQueueDropped = false;
  wsProcessing = false;
  handshakeAccepted = false;
  initialSyncComplete = false;
  videoPool.closeAll();
  avSync.reset();
  renderer?.clearSurfaces();
  currentLayers = [];
  currentToplevels = [];
  renderToplevelTabs();
}

function buildClientConfig(multiLane: boolean): WebClientConfig {
  const caps = capabilities;
  const vramL1 = renderer?.supportsVramL1 ?? false;
  const vramWgsl = renderer?.supportsWgslDirectWrite ?? false;
  return {
    viewport_width: stageWidth,
    viewport_height: stageHeight,
    physical_width: stagePhysWidth,
    physical_height: stagePhysHeight,
    scale_factor: stageDpr,
    refresh_rate_mhz: caps?.refreshRateMhz ?? DEFAULT_REFRESH_RATE_MHZ,
    av1_supported: caps?.webcodecsAv1 ?? false,
    h264_supported: caps?.webcodecsH264 ?? false,
    h265_supported: caps?.webcodecsH265 ?? false,
    tile_cache_l2_mib: 64,
    tile_cache_l1_mib: vramL1 ? 0 : 32,
    parallel_workers: workerPool !== null && workerPool.workerCount > 0,
    multi_lane: multiLane,
    vram_l1_enabled: vramL1,
    vram_wgsl_enabled: vramWgsl,
    display_p3_supported: caps?.displayP3 ?? false,
  };
}

function scheduleReconnect(): void {
  if (intentionalDisconnect || displaced || reconnectTimer !== null) {
    return;
  }
  const delayMs = Math.min(8000, 500 * Math.pow(2, reconnectAttempt));
  reconnectAttempt += 1;
  setStatusPill(`Reconnecting in ${Math.round(delayMs / 1000)}s…`, "error");
  reconnectTimer = window.setTimeout(() => {
    reconnectTimer = null;
    void connectDisplay();
  }, delayMs);
}

async function drainWsQueue(gen: number): Promise<void> {
  if (wsProcessing) {
    return;
  }
  wsProcessing = true;
  try {
    while (wsQueue.length > 0 && gen === wsGen && wasmClient) {
      const item = wsQueue.shift()!;
      try {
        wasmClient.feedLaneBytes(item.lane, item.data);
        await processPendingActions(gen);
        flushOutbound();
      } catch (err) {
        // Flush any ProtocolError / BufferResync outbound before tearing down (`S5`).
        flushOutbound();
        const msg = err instanceof Error ? err.message : String(err);
        setStatusPill("Protocol Error", "error");
        showDisconnect("Protocol Error", msg, true);
        teardownDisplaySocket();
        return;
      }
    }
    if (wsQueueDropped && gen === wsGen && wasmClient && handshakeAccepted) {
      wsQueueDropped = false;
      for (const layer of currentLayers) {
        wasmClient.pushInput({
          request_buffer_resync: {
            client_id: layer.client_id,
            surface_id: layer.surface_id,
          },
        });
      }
      flushOutbound();
    }
  } finally {
    wsProcessing = false;
  }
}

async function processPendingActions(gen: number): Promise<void> {
  if (!wasmClient) {
    return;
  }
  for (;;) {
    if (gen !== wsGen || !wasmClient) {
      return;
    }
    const actions = wasmClient.pollActions();
    if (actions.length === 0) {
      return;
    }
    for (const action of actions) {
      if (gen !== wsGen) {
        return;
      }
      await handleClientAction(action, gen);
    }
  }
}

async function handleClientAction(action: ClientAction, gen: number): Promise<void> {
  switch (action.type) {
    case "handshake_accepted":
      handshakeAccepted = true;
      reconnectAttempt = 0;
      setStatusPill("Connected", "connected");
      showOverlay("none");
      startHeartbeat();
      // Sync current keyboard layout preset if non-default.
      if (elKeymapSelect.value !== "us") {
        const km = buildXkbKeymapString(elKeymapSelect.value);
        if (km && wasmClient) {
          wasmClient.pushInput({ set_keymap: { keymap: km } });
        }
      }
      // Report current visibility if tab opened in background (`W3`).
      if (document.hidden && wasmClient) {
        wasmClient.pushInput({ visibility_changed: { visible: false } });
      }
      flushOutbound();
      break;

    case "handshake_rejected":
      intentionalDisconnect = true;
      setStatusPill("Rejected", "error");
      showDisconnect(
        "Connection Rejected",
        `Server rejected handshake (${action.status}, server version ${action.server_version}).`,
        true,
      );
      teardownDisplaySocket();
      break;

    case "displaced":
      displaced = true;
      setStatusPill("Displaced", "error");
      showDisconnect(
        "Session Displaced",
        "Another client connected to this wprs session.",
        true,
      );
      teardownDisplaySocket();
      break;

    case "capabilities_updated":
      break;

    case "initial_sync_complete":
      initialSyncComplete = true;
      if (currentToplevels.length === 0) {
        showOverlay("landing");
      } else {
        showOverlay("none");
        elCanvas.focus();
      }
      break;

    case "toplevels_changed":
      currentToplevels = action.toplevels;
      renderToplevelTabs();
      if (currentToplevels.length > 0) {
        showOverlay("none");
      } else if (initialSyncComplete) {
        showOverlay("landing");
      }
      break;

    case "composite_changed":
      currentLayers = action.layers;
      renderer?.render(currentLayers);
      break;

    case "surface_frame_ready": {
      currentLayers = action.layers;
      const key = surfaceKeyStr(action.client_id, action.surface_id);
      // Notify WebCodecs decoder pool so stale async VideoFrames never overwrite
      // this newer speshka frame (`B2`).
      videoPool.onSpeshkaFrame(key);
      activeVideoSurfaces.delete(key);
      if (wasmClient && renderer) {
        const pixels = wasmClient.surfacePixelsView(action.client_id, action.surface_id);
        if (pixels) {
          renderer.uploadSurfaceBgra(
            key,
            action.width,
            action.height,
            pixels,
            action.full_upload,
            action.dirty_rects,
          );
        }
        renderer.render(currentLayers);
      }
      break;
    }

    case "vram_frame_ready": {
      currentLayers = action.layers;
      const key = surfaceKeyStr(action.client_id, action.surface_id);
      videoPool.onSpeshkaFrame(key);
      activeVideoSurfaces.delete(key);
      if (wasmClient && renderer) {
        const cmds = wasmClient.vramCmdsView();
        if (cmds && cmds.byteLength > 0) {
          renderer.executeVramCommands(key, action.width, action.height, cmds);
        }
        renderer.render(currentLayers);
      }
      break;
    }

    case "sync_worker_dicts": {
      if (!wasmClient || !workerPool) {
        return;
      }
      const syncBytes = wasmClient.takeWorkerDictSyncCopy(action.sync_id);
      if (syncBytes && syncBytes.byteLength > 0) {
        try {
          await workerPool.syncDicts(syncBytes);
        } catch {
          // If worker dict sync fails, individual chunks fall back inline cleanly.
        }
      }
      break;
    }

    case "decode_tile_chunk": {
      if (!wasmClient) {
        return;
      }
      const frameId = action.frame_id;
      const chunkId = action.chunk_id;
      if (!workerPool) {
        wasmClient.fallbackTileChunk(frameId, chunkId);
        flushOutbound();
        return;
      }
      const batch = wasmClient.chunkJobsCopy(chunkId);
      if (!batch) {
        return;
      }
      // Dispatch chunk asynchronously onto the Web Worker pool so subsequent
      // streaming chunks in the same frame decode concurrently (`27.1`).
      void workerPool
        .decodeBatch(batch)
        .then(
          async (decoded) => {
            if (gen !== wsGen || !wasmClient) return;
            wasmClient.finishTileChunk(frameId, chunkId, decoded);
            await processPendingActions(gen);
            flushOutbound();
            void drainWsQueue(gen);
          },
          async () => {
            if (gen !== wsGen || !wasmClient) return;
            // Seamless 1T inline fallback on worker timeout or crash (`27.1`).
            try {
              wasmClient.fallbackTileChunk(frameId, chunkId);
              await processPendingActions(gen);
              flushOutbound();
              void drainWsQueue(gen);
            } catch (err) {
              const msg = err instanceof Error ? err.message : String(err);
              setStatusPill("Protocol Error", "error");
              showDisconnect("Decode Error", msg, true);
              teardownDisplaySocket();
            }
          },
        );
      break;
    }

    case "video_frame_ready": {
      currentLayers = action.layers;
      if (!wasmClient) {
        return;
      }
      const key = surfaceKeyStr(action.client_id, action.surface_id);
      const captureTsUs = Number(BigInt(action.capture_ts_us));
      wasmClient.withVideoPayload(action.payload_id, (payload) => {
        videoPool.decode(
          key,
          {
            clientId: action.client_id,
            surfaceId: action.surface_id,
            frameSeq: action.frame_seq,
            codec: action.codec,
            colorSpace: action.color_space,
            contentType: action.content_type,
            captureTsUs: Number.isFinite(captureTsUs) ? captureTsUs : 0,
            bufWidth: action.buf_width,
            bufHeight: action.buf_height,
            dstX: action.dst_x,
            dstY: action.dst_y,
            dstWidth: action.dst_width,
            dstHeight: action.dst_height,
            encodedWidth: action.encoded_width,
            encodedHeight: action.encoded_height,
            isKeyframe: action.is_keyframe,
          },
          payload.slice(),
        );
      });
      break;
    }

    case "cursor_changed":
      cursorCtrl.apply(action.cursor, () => wasmClient?.cursorPixelsCopy() ?? null);
      break;

    case "clipboard_received":
      if (wasmClient) {
        const bytes = wasmClient.latestClipboardBytesCopy();
        void clipboardBridge.writeFromRemote(action.mime_type, bytes);
      }
      break;

    case "pointer_constraint_changed":
      pointerLockDesired = action.locked;
      if (action.locked) {
        requestCanvasPointerLock();
      } else if (
        document.pointerLockElement === elCanvas &&
        typeof document.exitPointerLock === "function"
      ) {
        try {
          document.exitPointerLock();
        } catch {
          // Ignore exitPointerLock failure.
        }
      }
      break;

    case "text_input_changed":
      textInputActive = action.active;
      if (action.active && document.activeElement === elCanvas) {
        elImeInput.value = "";
        elImeInput.focus({ preventScroll: true });
      } else if (!action.active && document.activeElement === elImeInput) {
        imeComposing = false;
        elImeInput.value = "";
        elCanvas.focus({ preventScroll: true });
      }
      break;

    case "heartbeat_ack":
      break;

    case "protocol_error":
      showToast(`Protocol error: ${action.message}`, 4000);
      break;
  }
}

async function connectDisplay(): Promise<void> {
  teardownDisplaySocket();
  displaced = false;
  intentionalDisconnect = false;
  setStatusPill("Connecting…", "idle");

  if (!wasmModule) {
    wasmModule = await loadWasmModule("./wprsc_web.wasm");
  }
  const caps = capabilities;
  if (!renderer) {
    const created = await createDisplayRenderer(
      elCanvas,
      caps?.webgpu ?? false,
      () => {
        void handleRendererContextLost(created.backend);
      },
      caps?.displayP3 ?? false,
    );
    renderer = created;
  }
  measureStageNow();

  if (caps && caps.workerCount > 0 && !workerPool) {
    workerPool = await TileWorkerPool.tryCreate(wasmModule);
  }

  const gen = wsGen;
  let connected: DisplayTransport;
  try {
    connected = await connectDisplayTransport(sessionStatus, {
      onLaneBytes: (lane, data) => {
        if (gen !== wsGen) return;
        // Bound wsQueue to protect WASM RAM under runaway server push (`S5`/`S14`).
        if (wsQueue.length >= MAX_WS_QUEUE_FRAMES && lane === TRANSPORT_LANE_PRIMARY) {
          wsQueueDropped = true;
        }
        wsQueue.push({ lane, data });
        void drainWsQueue(gen);
      },
      onError: () => {
        if (gen !== wsGen) return;
        setStatusPill("Error", "error");
      },
      onClose: (reason) => {
        if (gen !== wsGen) return;
        teardownDisplaySocket();
        if (reason.includes("4401")) {
          setStatusPill("Signed out", "error");
          void refreshAuthAndConnect();
          return;
        }
        if (displaced || intentionalDisconnect) {
          return;
        }
        setStatusPill("Disconnected", "error");
        scheduleReconnect();
      },
    });
  } catch (err) {
    if (gen !== wsGen) return;
    setStatusPill("Disconnected", "error");
    showToast(err instanceof Error ? err.message : "Display connection failed.", 3000);
    scheduleReconnect();
    return;
  }
  if (gen !== wsGen) {
    connected.close();
    return;
  }

  transport = connected;
  audioPlayer.attachDisplayTransport(connected);

  const cfg = buildClientConfig(connected.multiLane);
  // Preserve WasmClient across in-tab reconnects so ClientTileCache resumes (`9d`).
  if (wasmClient) {
    wasmClient.resetForReconnect(cfg);
  } else {
    wasmClient = await WasmClient.instantiate(wasmModule, cfg);
  }
  wasmClient.startHandshake();
  flushOutbound();
}

// ============================================================================
// Pointer Lock (`B11`), Input Forwarding (`30.1.A`, `B5`, `B6`, `B7`, `B8`, `B11`)
// ============================================================================

function requestCanvasPointerLock(): void {
  try {
    const p = elCanvas.requestPointerLock({ unadjustedMovement: true });
    if (p && typeof (p as Promise<void>).catch === "function") {
      void (p as Promise<void>).catch((err: unknown) => {
        if (err instanceof DOMException && err.name === "NotSupportedError") {
          try {
            const p2 = elCanvas.requestPointerLock();
            if (p2 && typeof (p2 as Promise<void>).catch === "function") {
              void (p2 as Promise<void>).catch(() => {});
            }
          } catch {
            // Ignore pointer lock denial.
          }
        }
      });
    }
  } catch {
    try {
      elCanvas.requestPointerLock();
    } catch {
      // Ignore pointer lock denial.
    }
  }
}

function pointerCoords(ev: PointerEvent | WheelEvent): { x: number; y: number } {
  const rect = elCanvas.getBoundingClientRect();
  const scaleX = rect.width > 0 ? stageWidth / rect.width : 1;
  const scaleY = rect.height > 0 ? stageHeight / rect.height : 1;
  return {
    x: (ev.clientX - rect.left) * scaleX,
    y: (ev.clientY - rect.top) * scaleY,
  };
}

function syncModifiers(ev: KeyboardEvent): void {
  if (!wasmClient || !handshakeAccepted) return;
  const { depressed, locked } = extractXkbModifiers(ev);
  if (depressed !== lastModDepressed || locked !== lastModLocked) {
    lastModDepressed = depressed;
    lastModLocked = locked;
    wasmClient.keyboardModifiers(depressed, 0, locked, 0);
  }
}

function shouldCaptureKeyboard(): boolean {
  if (!handshakeAccepted) return false;
  if (!elLoginView.classList.contains("hidden")) return false;
  if (!elLandingView.classList.contains("hidden")) return false;
  if (!elDisconnectView.classList.contains("hidden")) return false;
  if (!elLauncherDrawer.classList.contains("hidden")) return false;
  const active = document.activeElement;
  if (active === elImeInput) {
    return true;
  }
  if (active && elTopbar.contains(active)) {
    return false;
  }
  if (
    active instanceof HTMLInputElement ||
    active instanceof HTMLTextAreaElement ||
    active instanceof HTMLSelectElement
  ) {
    return false;
  }
  return true;
}

function syncClipboardWithTimeout(): Promise<boolean> {
  return new Promise((resolve) => {
    let settled = false;
    const timer = window.setTimeout(() => {
      if (!settled) {
        settled = true;
        resolve(false);
      }
    }, CLIPBOARD_PASTE_TIMEOUT_MS);
    void clipboardBridge.syncLocalToRemote(false).then(
      (ok) => {
        if (!settled) {
          settled = true;
          window.clearTimeout(timer);
          resolve(ok);
        }
      },
      () => {
        if (!settled) {
          settled = true;
          window.clearTimeout(timer);
          resolve(false);
        }
      },
    );
  });
}

function wireInputHandlers(): void {
  elCanvas.addEventListener("contextmenu", (ev) => ev.preventDefault());

  elCanvas.addEventListener("pointermove", (ev) => {
    if (!wasmClient || !handshakeAccepted) return;
    if (document.pointerLockElement === elCanvas) {
      const coalesced =
        typeof ev.getCoalescedEvents === "function" ? ev.getCoalescedEvents() : [ev];
      const samples = coalesced.length > 0 ? coalesced : [ev];
      for (const sample of samples) {
        if (sample.movementX !== 0 || sample.movementY !== 0) {
          inputCoalescer.queueRelativeMotion(
            Math.round(sample.timeStamp * 1000),
            sample.movementX,
            sample.movementY,
            sample.movementX,
            sample.movementY,
          );
        }
      }
      return;
    }
    const coalesced =
      typeof ev.getCoalescedEvents === "function" ? ev.getCoalescedEvents() : [ev];
    const last = coalesced.length > 0 ? coalesced[coalesced.length - 1]! : ev;
    const pos = pointerCoords(last);
    lastAxisPos = pos;
    inputCoalescer.queueMotion(pos.x, pos.y);
  });

  elCanvas.addEventListener("pointerdown", (ev) => {
    if (!wasmClient || !handshakeAccepted) return;
    ev.preventDefault();
    clipboardBridge.retryPendingRemoteWrite();
    if (textInputActive) {
      elImeInput.focus({ preventScroll: true });
    } else {
      elCanvas.focus({ preventScroll: true });
    }
    if (pointerLockDesired && document.pointerLockElement !== elCanvas) {
      requestCanvasPointerLock();
    }
    try {
      elCanvas.setPointerCapture(ev.pointerId);
    } catch {
      // Ignore synthetic pointer events without an active pointerId.
    }
    const btn = domMouseButtonToEvdev(ev.button);
    if (btn === null) return;
    const pos = pointerCoords(ev);
    lastAxisPos = pos;
    inputCoalescer.flush();
    pressedButtons.add(btn);
    wasmClient.pointerButton(pos.x, pos.y, btn, true);
    flushOutbound();
  });

  elCanvas.addEventListener("pointerup", (ev) => {
    if (!wasmClient || !handshakeAccepted) return;
    ev.preventDefault();
    const btn = domMouseButtonToEvdev(ev.button);
    if (btn === null) return;
    const pos = pointerCoords(ev);
    lastAxisPos = pos;
    inputCoalescer.flush();
    pressedButtons.delete(btn);
    wasmClient.pointerButton(pos.x, pos.y, btn, false);
    flushOutbound();
  });

  elCanvas.addEventListener("pointercancel", () => {
    releaseAllHeldInputs();
  });

  elCanvas.addEventListener("pointerleave", () => {
    if (!wasmClient || !handshakeAccepted) return;
    if (document.pointerLockElement === elCanvas) return;
    if (pressedButtons.size > 0) return;
    inputCoalescer.flush();
    wasmClient.pointerLeave();
    flushOutbound();
  });

  elCanvas.addEventListener(
    "wheel",
    (ev) => {
      if (!wasmClient || !handshakeAccepted) return;
      ev.preventDefault();
      const pos = pointerCoords(ev);
      lastAxisPos = pos;
      const sample = wheelClassifier.classify(ev, performance.now());
      inputCoalescer.queueAxis(
        pos.x,
        pos.y,
        sample.dx,
        sample.dy,
        sample.v120X,
        sample.v120Y,
        sample.discrete,
      );
      if (!sample.discrete) {
        clearAxisStopTimer();
        axisStopTimer = window.setTimeout(() => {
          axisStopTimer = null;
          if (!wasmClient || !handshakeAccepted) return;
          inputCoalescer.flush();
          wasmClient.pointerAxis(
            lastAxisPos.x,
            lastAxisPos.y,
            0,
            0,
            0,
            0,
            false,
            true,
            true,
          );
          flushOutbound();
        }, AXIS_STOP_DEBOUNCE_MS);
      }
    },
    { passive: false },
  );

  document.addEventListener("pointerlockchange", () => {
    if (!wasmClient || !handshakeAccepted) return;
    const locked = document.pointerLockElement === elCanvas;
    wasmClient.pushInput({ pointer_lock_changed: { locked } });
    flushOutbound();
  });

  window.addEventListener("keydown", (ev) => {
    if (!shouldCaptureKeyboard() || !wasmClient) return;
    // Ignore IME composition keydowns (`B6`).
    if (ev.isComposing || ev.keyCode === 229 || imeComposing) {
      return;
    }
    clipboardBridge.retryPendingRemoteWrite();

    const evdev = DOM_CODE_TO_EVDEV[ev.code];
    if (evdev === undefined) return;

    // Serialize Ctrl+V / Shift+Insert behind bounded local clipboard sync (`B8`).
    const isCtrlV = (ev.ctrlKey || ev.metaKey) && !ev.altKey && ev.code === "KeyV";
    const isShiftInsert = ev.shiftKey && !ev.ctrlKey && !ev.altKey && ev.code === "Insert";
    if (isCtrlV || isShiftInsert) {
      if (!clipboardBridge.isAsyncReadAvailable() && isCtrlV) {
        // Leave default browser paste un-prevented so `paste` listener fires
        // and forwards clipboard + KeyV right after (`B8`).
        return;
      }
      ev.preventDefault();
      inputCoalescer.flush();
      void syncClipboardWithTimeout().then(() => {
        if (!wasmClient || !handshakeAccepted) return;
        pressedKeys.add(evdev);
        wasmClient.keyboardKey(evdev, true);
        syncModifiers(ev);
        flushOutbound();
      });
      return;
    }

    ev.preventDefault();
    inputCoalescer.flush();
    pressedKeys.add(evdev);
    wasmClient.keyboardKey(evdev, true);
    // Send modifiers AFTER key event (`B5`) so remote apps see key + updated mods.
    syncModifiers(ev);
    flushOutbound();
  });

  window.addEventListener("keyup", (ev) => {
    if (!shouldCaptureKeyboard() || !wasmClient) return;
    if (ev.isComposing || ev.keyCode === 229 || imeComposing) {
      return;
    }
    const evdev = DOM_CODE_TO_EVDEV[ev.code];
    if (evdev === undefined) return;
    ev.preventDefault();
    inputCoalescer.flush();
    pressedKeys.delete(evdev);
    wasmClient.keyboardKey(evdev, false);
    // On macOS, browsers swallow `keyup` for non-modifier keys held alongside
    // Meta/Command; release any orphaned non-modifier keys when Meta releases (`B7`).
    if (ev.code === "MetaLeft" || ev.code === "MetaRight" || ev.code === "OSLeft" || ev.code === "OSRight") {
      for (const held of Array.from(pressedKeys)) {
        if (!MODIFIER_EVDEV_CODES.has(held)) {
          pressedKeys.delete(held);
          wasmClient.keyboardKey(held, false);
        }
      }
    }
    syncModifiers(ev);
    flushOutbound();
  });

  // DOM paste fallback when Async Clipboard read permission is denied (`B8`).
  window.addEventListener("paste", (ev) => {
    if (!shouldCaptureKeyboard() || !wasmClient || !handshakeAccepted) return;
    ev.preventDefault();
    void clipboardBridge.syncFromPasteEvent(ev.clipboardData).then(() => {
      if (!wasmClient || !handshakeAccepted) return;
      inputCoalescer.flush();
      const keyV = DOM_CODE_TO_EVDEV["KeyV"]!;
      wasmClient.keyboardKey(keyV, true);
      wasmClient.keyboardKey(keyV, false);
      flushOutbound();
    });
  });

  // Hidden `<textarea>` IME bridge (`zwp_text_input_v3`, `B6`).
  elImeInput.addEventListener("compositionstart", () => {
    imeComposing = true;
  });
  elImeInput.addEventListener("compositionupdate", (ev) => {
    if (!wasmClient || !handshakeAccepted || !textInputActive) return;
    const text = ev.data || "";
    const byteLen = new TextEncoder().encode(text).byteLength;
    wasmClient.pushInput({
      text_input_preedit: {
        text: text.length > 0 ? text : null,
        cursor_begin: byteLen,
        cursor_end: byteLen,
      },
    });
    flushOutbound();
  });
  elImeInput.addEventListener("compositionend", (ev) => {
    imeComposing = false;
    elImeInput.value = "";
    if (!wasmClient || !handshakeAccepted || !textInputActive) return;
    const committed = ev.data || "";
    if (committed.length > 0) {
      wasmClient.pushInput({ text_input_commit: { text: committed } });
    } else {
      wasmClient.pushInput({
        text_input_preedit: { text: null, cursor_begin: -1, cursor_end: -1 },
      });
    }
    flushOutbound();
  });
  elImeInput.addEventListener("input", () => {
    if (imeComposing) return;
    const text = elImeInput.value;
    elImeInput.value = "";
    if (text.length > 0 && wasmClient && handshakeAccepted && textInputActive) {
      wasmClient.pushInput({ text_input_commit: { text } });
      flushOutbound();
    }
  });

  window.addEventListener("blur", () => {
    releaseAllHeldInputs();
  });

  document.addEventListener("visibilitychange", () => {
    if (!wasmClient || !handshakeAccepted) return;
    wasmClient.pushInput({ visibility_changed: { visible: !document.hidden } });
    flushOutbound();
  });

  window.addEventListener("focus", () => {
    if (handshakeAccepted) {
      void clipboardBridge.syncLocalToRemote(false);
    }
  });
}

// ============================================================================
// Topbar, Fullscreen, Launcher, Keymap, Auth
// ============================================================================

function wireChromeControls(): void {
  elNoticeDismiss.addEventListener("click", () => {
    elNoticeBanner.classList.add("hidden");
  });

  elBtnLauncher.addEventListener("click", () => {
    elLauncherDrawer.classList.toggle("hidden");
    if (!elLauncherDrawer.classList.contains("hidden")) {
      void loadTargets();
    }
  });

  elDrawerClose.addEventListener("click", () => {
    elLauncherDrawer.classList.add("hidden");
    elCanvas.focus();
  });

  elKeymapSelect.addEventListener("change", () => {
    const keymap = buildXkbKeymapString(elKeymapSelect.value);
    if (keymap && wasmClient && handshakeAccepted) {
      wasmClient.pushInput({ set_keymap: { keymap } });
      flushOutbound();
      showToast(`Keyboard layout: ${elKeymapSelect.options[elKeymapSelect.selectedIndex]?.text ?? elKeymapSelect.value}`);
    }
  });

  const handleStartDesktop = async (selectEl: HTMLSelectElement, btn: HTMLButtonElement): Promise<void> => {
    btn.disabled = true;
    try {
      const de = selectEl.value || undefined;
      await startDesktop(de);
      showToast(`Starting ${de ?? "desktop"}…`);
      elLauncherDrawer.classList.add("hidden");
      elLandingStatus.textContent = "Starting desktop environment…";
    } catch (err) {
      showToast(err instanceof Error ? err.message : "Failed to start desktop", 3500);
    } finally {
      btn.disabled = false;
    }
  };
  elBtnLandingStartDesktop.addEventListener("click", () => {
    void handleStartDesktop(elLandingDeSelect, elBtnLandingStartDesktop);
  });
  elBtnDrawerStartDesktop.addEventListener("click", () => {
    void handleStartDesktop(elDrawerDeSelect, elBtnDrawerStartDesktop);
  });

  elBtnAudio.addEventListener("click", () => {
    if (!(capabilities?.webcodecsOpus ?? false)) {
      updateAudioButton("unavailable", "WebCodecs Opus AudioDecoder unavailable.");
      return;
    }
    void audioPlayer.setMuted(!audioPlayer.isMuted);
  });

  elBtnMic.addEventListener("click", () => {
    void audioPlayer.setMicEnabled(!audioPlayer.isMicEnabled);
  });

  elBtnClipboard.addEventListener("click", () => {
    void clipboardBridge.syncLocalToRemote(true);
  });

  elBtnFullscreen.addEventListener("click", () => {
    if (document.fullscreenElement) {
      void document.exitFullscreen();
    } else {
      void elShell.requestFullscreen();
    }
  });

  document.addEventListener("fullscreenchange", () => {
    const isFs = Boolean(document.fullscreenElement);
    elShell.classList.toggle("is-fullscreen", isFs);
    elShell.classList.remove("topbar-revealed");
    elBtnFullscreen.textContent = isFs ? "Exit Fullscreen" : "Fullscreen";
    measureStageNow();
  });

  elFsHoverZone.addEventListener("mouseenter", () => {
    if (elShell.classList.contains("is-fullscreen")) {
      elShell.classList.add("topbar-revealed");
    }
  });

  elTopbar.addEventListener("mouseleave", () => {
    if (elShell.classList.contains("is-fullscreen")) {
      elShell.classList.remove("topbar-revealed");
    }
  });

  const handleLogout = async (): Promise<void> => {
    intentionalDisconnect = true;
    teardownDisplaySocket();
    if (wasmClient) {
      wasmClient.dispose();
      wasmClient = null;
    }
    audioPlayer.disconnect();
    clipboardBridge.clearPending();
    await logoutSession();
    await refreshAuthAndConnect();
  };
  elBtnLogout.addEventListener("click", () => void handleLogout());
  elBtnDisconnectLogout.addEventListener("click", () => void handleLogout());

  elBtnReconnect.addEventListener("click", () => {
    reconnectAttempt = 0;
    void connectDisplay();
  });

  elLoginForm.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    elLoginError.classList.add("hidden");
    elLoginSubmit.disabled = true;
    try {
      const mode = authStatus?.auth_mode ?? "pam";
      const res =
        mode === "token"
          ? await loginWithToken(elLoginToken.value.trim())
          : await loginWithPam(elLoginUsername.value.trim(), elLoginPassword.value);
      if (!res.ok) {
        elLoginError.textContent = res.retryAfterSecs
          ? `${res.error} Retry after ${res.retryAfterSecs}s.`
          : res.error;
        elLoginError.classList.remove("hidden");
        return;
      }
      elLoginPassword.value = "";
      elLoginToken.value = "";
      await refreshAuthAndConnect();
    } catch (err) {
      elLoginError.textContent = err instanceof Error ? err.message : "Login request failed.";
      elLoginError.classList.remove("hidden");
    } finally {
      elLoginSubmit.disabled = false;
    }
  });
}

async function loadTargets(): Promise<void> {
  try {
    const res = await getTargets();
    populateTargetLists(res.targets, res.desktop_environments);
  } catch {
    // Non-fatal if target list is unavailable before auth completes.
  }
}

async function refreshAuthAndConnect(): Promise<void> {
  const hashToken = extractAndStripHashToken();
  authStatus = await getAuthStatus();

  if (!authStatus.authenticated && hashToken && authStatus.auth_mode === "token") {
    const loginRes = await loginWithToken(hashToken);
    if (loginRes.ok) {
      authStatus = await getAuthStatus();
    } else {
      elLoginError.textContent = loginRes.error;
      elLoginError.classList.remove("hidden");
    }
  }

  const showLogout = authStatus.auth_mode === "pam" || authStatus.auth_mode === "token";
  elBtnLogout.classList.toggle("hidden", !showLogout || !authStatus.authenticated);

  if (!authStatus.authenticated) {
    teardownDisplaySocket();
    setStatusPill("Sign in", "idle");
    const isToken = authStatus.auth_mode === "token";
    elPamFields.classList.toggle("hidden", isToken);
    elTokenFields.classList.toggle("hidden", !isToken);
    elLoginSubtitle.textContent = isToken
      ? "Enter your access token to connect."
      : "Sign in with your system account credentials.";
    showOverlay("login");
    if (isToken) {
      elLoginToken.focus();
    } else {
      elLoginUsername.focus();
    }
    return;
  }

  showOverlay("none");
  const [session] = await Promise.all([
    getSessionStatus().catch(() => null),
    loadTargets(),
  ]);
  sessionStatus = session;
  if (session && session.audio_available === false) {
    audioPlayer.setServerAudioAvailable(false);
  } else {
    audioPlayer.setServerAudioAvailable(true);
  }
  await connectDisplay();
}

async function bootstrap(): Promise<void> {
  wireChromeControls();
  wireInputHandlers();
  setupViewportObserver();
  measureStageNow();

  capabilities = await probeBrowserCapabilities();
  if (capabilities.h265MaxLevel?.startsWith("hev1.")) {
    videoPool.setHevcPrefix("hev1");
  }
  if (capabilities.warnings.length > 0) {
    elNoticeText.textContent = capabilities.warnings.join(" ");
    elNoticeBanner.classList.remove("hidden");
  }

  try {
    await refreshAuthAndConnect();
  } catch (err) {
    setStatusPill("Error", "error");
    showDisconnect(
      "Unable to reach wprs proxy",
      err instanceof Error ? err.message : String(err),
      true,
    );
  }
}

void bootstrap();

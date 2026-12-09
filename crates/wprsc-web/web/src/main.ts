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
import { WebAudioPlayer, type AudioPlayerState } from "./audio.js";
import {
  detectBrowserCapabilities,
  type BrowserCapabilities,
} from "./capabilities.js";
import { ClipboardBridge } from "./clipboard.js";
import { cursorActionToCss } from "./cursor.js";
import {
  convertWheelDelta,
  domCodeToEvdev,
  domMouseButtonToLinux,
  modifiersFromKeyboardEvent,
} from "./evdev.js";
import { createDisplayRenderer, type DisplayRenderer } from "./renderer.js";
import type {
  AuthMode,
  AuthStatusResponse,
  ClientAction,
  ClientInput,
  CompositeLayer,
  SessionStatusResponse,
  TargetsResponse,
  ToplevelSummary,
} from "./types.js";
import { VideoDecoderManager } from "./video_decoder.js";
import {
  instantiateWprscWasm,
  WasmClient,
  type WprscWebWasmExports,
} from "./wasm_bridge.js";
import { TileWorkerPool } from "./worker_pool.js";

function requireEl<T extends HTMLElement>(id: string): T {
  const el = document.getElementById(id);
  if (!el) {
    throw new Error(`Missing required DOM element #${id}.`);
  }
  return el as T;
}

class WprsWebApp {
  private readonly appShell = requireEl<HTMLDivElement>("app-shell");
  private readonly fsHoverZone = requireEl<HTMLDivElement>("fs-hover-zone");
  private readonly topbar = requireEl<HTMLElement>("topbar");
  private readonly connBadge = requireEl<HTMLSpanElement>("conn-badge");
  private readonly toplevelTabs = requireEl<HTMLElement>("toplevel-tabs");
  private readonly btnLauncher = requireEl<HTMLButtonElement>("btn-launcher");
  private readonly btnAudio = requireEl<HTMLButtonElement>("btn-audio");
  private readonly btnPointerLock = requireEl<HTMLButtonElement>("btn-pointer-lock");
  private readonly btnFullscreen = requireEl<HTMLButtonElement>("btn-fullscreen");
  private readonly btnLogout = requireEl<HTMLButtonElement>("btn-logout");

  private readonly noticeBanner = requireEl<HTMLDivElement>("notice-banner");
  private readonly noticeText = requireEl<HTMLSpanElement>("notice-text");
  private readonly noticeDismiss = requireEl<HTMLButtonElement>("notice-dismiss");

  private readonly launcherDrawer = requireEl<HTMLDivElement>("launcher-drawer");
  private readonly drawerClose = requireEl<HTMLButtonElement>("drawer-close");
  private readonly drawerDeSection = requireEl<HTMLDivElement>("drawer-de-section");
  private readonly drawerDeSelect = requireEl<HTMLSelectElement>("drawer-de-select");
  private readonly drawerStartDe = requireEl<HTMLButtonElement>("drawer-start-de");
  private readonly drawerAppsSection = requireEl<HTMLDivElement>("drawer-apps-section");
  private readonly drawerAppsList = requireEl<HTMLDivElement>("drawer-apps-list");
  private readonly drawerStatus = requireEl<HTMLParagraphElement>("drawer-status");

  private readonly stage = requireEl<HTMLElement>("stage");
  private readonly canvas = requireEl<HTMLCanvasElement>("display-canvas");

  private readonly loginView = requireEl<HTMLElement>("login-view");
  private readonly loginSubtitle = requireEl<HTMLParagraphElement>("login-subtitle");
  private readonly loginForm = requireEl<HTMLFormElement>("login-form");
  private readonly loginPamFields = requireEl<HTMLDivElement>("login-pam-fields");
  private readonly loginTokenFields = requireEl<HTMLDivElement>("login-token-fields");
  private readonly inputUsername = requireEl<HTMLInputElement>("input-username");
  private readonly inputPassword = requireEl<HTMLInputElement>("input-password");
  private readonly inputToken = requireEl<HTMLInputElement>("input-token");
  private readonly loginError = requireEl<HTMLParagraphElement>("login-error");
  private readonly loginSubmit = requireEl<HTMLButtonElement>("login-submit");

  private readonly landingView = requireEl<HTMLElement>("landing-view");
  private readonly landingDeSection = requireEl<HTMLDivElement>("landing-de-section");
  private readonly landingDeSelect = requireEl<HTMLSelectElement>("landing-de-select");
  private readonly landingStartDe = requireEl<HTMLButtonElement>("landing-start-de");
  private readonly landingAppsSection = requireEl<HTMLDivElement>("landing-apps-section");
  private readonly landingAppsList = requireEl<HTMLDivElement>("landing-apps-list");
  private readonly landingEmptyHint = requireEl<HTMLParagraphElement>("landing-empty-hint");
  private readonly landingStatus = requireEl<HTMLParagraphElement>("landing-status");

  private readonly disconnectView = requireEl<HTMLElement>("disconnect-view");
  private readonly disconnectTitle = requireEl<HTMLHeadingElement>("disconnect-title");
  private readonly disconnectMessage = requireEl<HTMLParagraphElement>("disconnect-message");
  private readonly btnReconnect = requireEl<HTMLButtonElement>("btn-reconnect");
  private readonly btnForceReconnect = requireEl<HTMLButtonElement>("btn-force-reconnect");

  private readonly toastEl = requireEl<HTMLDivElement>("toast");

  private caps: BrowserCapabilities | null = null;
  private authMode: AuthMode = "none";
  private sessionInfo: SessionStatusResponse | null = null;
  private wasmModule: WebAssembly.Module | null = null;
  private wasmExports: WprscWebWasmExports | null = null;
  private workerPool: TileWorkerPool | null = null;
  private renderer: DisplayRenderer | null = null;
  private videoManager: VideoDecoderManager | null = null;
  private audioPlayer: WebAudioPlayer | null = null;
  private wasmClient: WasmClient | null = null;
  private ws: WebSocket | null = null;
  private wsGen = 0;
  private wsQueue: Promise<void> = Promise.resolve();
  private heartbeatTimer: number | null = null;
  private heartbeatSeq = 1n;
  private resizeTimer: number | null = null;
  private toastTimer: number | null = null;
  private loginRetryTimer: number | null = null;
  private fsHideTimer: number | null = null;
  private keyboardLocked = false;
  private loggedOut = false;

  private currentToplevels: ToplevelSummary[] = [];
  private currentLayers: CompositeLayer[] = [];
  private renderPending = false;
  private stageWidth = 1280;
  private stageHeight = 720;
  private dpr = 1;

  private readonly pressedKeys = new Set<number>();
  private lastModDepressed = 0;
  private lastModLocked = 0;

  private readonly clipboardBridge: ClipboardBridge;

  constructor() {
    this.clipboardBridge = new ClipboardBridge((mimeType, data) => {
      if (!this.wasmClient) {
        return;
      }
      if (this.wasmClient.publishClipboard(mimeType, data)) {
        this.flushOutbound();
      }
    });
    this.bindUiEvents();
  }

  async boot(): Promise<void> {
    const hashToken = extractAndStripHashToken();
    const caps = await detectBrowserCapabilities();
    this.caps = caps;

    if (caps.fallbackNotices.length > 0) {
      this.noticeText.textContent = caps.fallbackNotices.join(" ");
      this.noticeBanner.classList.remove("hidden");
    }

    let hashLoginError: string | null = null;
    if (hashToken) {
      const loginRes = await loginWithToken(hashToken);
      if (!loginRes.ok) {
        hashLoginError = loginRes.error;
      }
    }

    let authStatus: AuthStatusResponse;
    try {
      authStatus = await getAuthStatus();
    } catch (err) {
      this.showDisconnect(
        "Server Unreachable",
        err instanceof Error ? err.message : String(err),
        false,
      );
      return;
    }

    this.authMode = authStatus.auth_mode;
    if (
      !authStatus.authenticated &&
      (authStatus.auth_mode === "pam" || authStatus.auth_mode === "token")
    ) {
      this.showLoginView(authStatus.auth_mode, hashLoginError);
      return;
    }

    await this.enterSession(authStatus);
  }

  private bindUiEvents(): void {
    this.noticeDismiss.addEventListener("click", () => {
      this.noticeBanner.classList.add("hidden");
    });

    this.loginForm.addEventListener("submit", (ev) => {
      ev.preventDefault();
      void this.handleLoginSubmit();
    });

    this.btnLauncher.addEventListener("click", () => {
      const opening = this.launcherDrawer.classList.contains("hidden");
      this.launcherDrawer.classList.toggle("hidden", !opening);
      if (opening) {
        void this.refreshTargets();
      }
    });
    this.drawerClose.addEventListener("click", () => {
      this.launcherDrawer.classList.add("hidden");
    });

    this.landingStartDe.addEventListener("click", () => {
      void this.handleStartDesktop(
        this.landingDeSelect.value || undefined,
        this.landingStatus,
        this.landingStartDe,
      );
    });
    this.drawerStartDe.addEventListener("click", () => {
      void this.handleStartDesktop(
        this.drawerDeSelect.value || undefined,
        this.drawerStatus,
        this.drawerStartDe,
      );
    });

    this.btnAudio.addEventListener("click", () => {
      if (!this.audioPlayer) {
        return;
      }
      void this.audioPlayer.setMuted(!this.audioPlayer.isMuted);
    });

    this.btnPointerLock.addEventListener("click", () => {
      if (document.pointerLockElement === this.canvas) {
        document.exitPointerLock();
      } else {
        this.canvas.requestPointerLock?.();
      }
    });

    this.btnFullscreen.addEventListener("click", () => {
      void this.toggleFullscreen();
    });

    this.btnLogout.addEventListener("click", () => {
      void this.handleLogout();
    });

    this.btnReconnect.addEventListener("click", () => {
      this.disconnectView.classList.add("hidden");
      void this.connectDisplay(false);
    });
    this.btnForceReconnect.addEventListener("click", () => {
      this.disconnectView.classList.add("hidden");
      void this.connectDisplay(true);
    });

    // Fullscreen topbar hover reveal
    this.fsHoverZone.addEventListener("mouseenter", () => {
      if (this.fsHideTimer !== null) {
        window.clearTimeout(this.fsHideTimer);
        this.fsHideTimer = null;
      }
      this.appShell.classList.add("topbar-revealed");
    });
    this.topbar.addEventListener("mouseenter", () => {
      if (this.fsHideTimer !== null) {
        window.clearTimeout(this.fsHideTimer);
        this.fsHideTimer = null;
      }
    });
    this.topbar.addEventListener("mouseleave", () => {
      if (!document.fullscreenElement) {
        return;
      }
      if (!this.launcherDrawer.classList.contains("hidden")) {
        return;
      }
      this.fsHideTimer = window.setTimeout(() => {
        this.appShell.classList.remove("topbar-revealed");
        this.fsHideTimer = null;
      }, 350);
    });

    document.addEventListener("fullscreenchange", () => {
      const isFs = Boolean(document.fullscreenElement);
      this.appShell.classList.toggle("is-fullscreen", isFs);
      this.appShell.classList.remove("topbar-revealed");
      this.btnFullscreen.classList.toggle("active", isFs);
      this.btnFullscreen.textContent = isFs ? "Exit FS" : "Fullscreen";
      if (!isFs && this.keyboardLocked) {
        navigator.keyboard?.unlock?.();
        this.keyboardLocked = false;
      }
      this.sendInput({ type: "set_fullscreen", fullscreen: isFs });
      this.scheduleViewportResize(true);
    });

    document.addEventListener("pointerlockchange", () => {
      const locked = document.pointerLockElement === this.canvas;
      this.btnPointerLock.classList.toggle("active", locked);
      this.btnPointerLock.textContent = locked ? "Unlock Mouse" : "Lock Mouse";
      if (locked) {
        this.showToast("Pointer Lock active — press Escape to release.");
      }
    });

    this.bindInputEvents();
  }

  private bindInputEvents(): void {
    const observer = new ResizeObserver(() => {
      this.scheduleViewportResize(false);
    });
    observer.observe(this.stage);

    this.canvas.addEventListener("contextmenu", (ev) => {
      ev.preventDefault();
    });

    this.canvas.addEventListener("pointerdown", (ev) => {
      this.launcherDrawer.classList.add("hidden");
      this.canvas.focus({ preventScroll: true });
      this.sendInput({ type: "keyboard_focus", focused: true });

      const linuxBtn = domMouseButtonToLinux(ev.button);
      if (linuxBtn === undefined) {
        return;
      }
      const { x, y } = this.pointerCoords(ev);
      this.sendInput({
        type: "pointer_button",
        x,
        y,
        button: linuxBtn,
        pressed: true,
      });
    });

    this.canvas.addEventListener("pointerup", (ev) => {
      const linuxBtn = domMouseButtonToLinux(ev.button);
      if (linuxBtn === undefined) {
        return;
      }
      const { x, y } = this.pointerCoords(ev);
      this.sendInput({
        type: "pointer_button",
        x,
        y,
        button: linuxBtn,
        pressed: false,
      });
    });

    this.canvas.addEventListener("pointermove", (ev) => {
      if (document.pointerLockElement === this.canvas) {
        if (ev.movementX === 0 && ev.movementY === 0) {
          return;
        }
        const utimeUs = BigInt(Math.max(0, Math.round(ev.timeStamp * 1000))).toString();
        this.sendInput({
          type: "pointer_relative_motion",
          utime_us: utimeUs,
          dx: ev.movementX,
          dy: ev.movementY,
          dx_unaccel: ev.movementX,
          dy_unaccel: ev.movementY,
        });
        return;
      }
      const { x, y } = this.pointerCoords(ev);
      this.sendInput({ type: "pointer_motion", x, y });
    });

    this.canvas.addEventListener("pointerleave", () => {
      if (document.pointerLockElement === this.canvas) {
        return;
      }
      this.sendInput({ type: "pointer_leave" });
    });

    this.canvas.addEventListener(
      "wheel",
      (ev) => {
        ev.preventDefault();
        const { x, y } = this.pointerCoords(ev);
        const axis = convertWheelDelta(ev.deltaX, ev.deltaY, ev.deltaMode);
        this.sendInput({
          type: "pointer_axis",
          x,
          y,
          dx: axis.dx,
          dy: axis.dy,
          v120_x: axis.v120_x,
          v120_y: axis.v120_y,
          discrete: axis.discrete,
        });
      },
      { passive: false },
    );

    window.addEventListener("keydown", (ev) => {
      if (!this.shouldCaptureKeyboard()) {
        return;
      }
      const code = domCodeToEvdev(ev.code);
      if (code === undefined) {
        return;
      }
      // Best-effort local clipboard sync before paste shortcuts reach the app.
      if (
        ((ev.ctrlKey || ev.metaKey) && ev.code === "KeyV") ||
        (ev.shiftKey && ev.code === "Insert")
      ) {
        void this.clipboardBridge.syncLocalToRemote();
      }
      ev.preventDefault();
      this.syncModifiers(ev);
      const state = ev.repeat ? "repeated" : "pressed";
      this.pressedKeys.add(code);
      this.sendInput({ type: "keyboard_key", evdev_code: code, state });
    });

    window.addEventListener("keyup", (ev) => {
      if (!this.shouldCaptureKeyboard() && !this.pressedKeys.has(domCodeToEvdev(ev.code) ?? -1)) {
        return;
      }
      const code = domCodeToEvdev(ev.code);
      if (code === undefined) {
        return;
      }
      ev.preventDefault();
      this.syncModifiers(ev);
      this.pressedKeys.delete(code);
      this.sendInput({ type: "keyboard_key", evdev_code: code, state: "released" });
    });

    window.addEventListener("blur", () => {
      this.releaseAllKeys();
      this.sendInput({ type: "keyboard_focus", focused: false });
    });

    window.addEventListener("focus", () => {
      if (this.shouldCaptureKeyboard()) {
        void this.clipboardBridge.syncLocalToRemote();
      }
    });

    window.addEventListener("paste", (ev) => {
      if (this.shouldCaptureKeyboard()) {
        void this.clipboardBridge.handlePasteEvent(ev);
      }
    });

    document.addEventListener("visibilitychange", () => {
      if (document.hidden) {
        this.releaseAllKeys();
        this.sendInput({ type: "keyboard_focus", focused: false });
      }
    });
  }

  private pointerCoords(ev: PointerEvent | WheelEvent): { x: number; y: number } {
    const rect = this.canvas.getBoundingClientRect();
    const x = Math.max(0, Math.min(rect.width, ev.clientX - rect.left));
    const y = Math.max(0, Math.min(rect.height, ev.clientY - rect.top));
    return { x, y };
  }

  private shouldCaptureKeyboard(): boolean {
    if (!this.wasmClient || !this.ws || this.ws.readyState !== WebSocket.OPEN) {
      return false;
    }
    if (
      !this.loginView.classList.contains("hidden") ||
      !this.disconnectView.classList.contains("hidden") ||
      !this.landingView.classList.contains("hidden")
    ) {
      return false;
    }
    const active = document.activeElement;
    if (
      active instanceof HTMLInputElement ||
      active instanceof HTMLTextAreaElement ||
      active instanceof HTMLSelectElement
    ) {
      return false;
    }
    return true;
  }

  private syncModifiers(ev: KeyboardEvent): void {
    const mods = modifiersFromKeyboardEvent(ev);
    if (
      mods.depressed === this.lastModDepressed &&
      mods.locked === this.lastModLocked
    ) {
      return;
    }
    this.lastModDepressed = mods.depressed;
    this.lastModLocked = mods.locked;
    this.sendInput({
      type: "keyboard_modifiers",
      depressed: mods.depressed,
      latched: 0,
      locked: mods.locked,
      layout_index: 0,
    });
  }

  private releaseAllKeys(): void {
    for (const code of this.pressedKeys) {
      this.sendInput({
        type: "keyboard_key",
        evdev_code: code,
        state: "released",
      });
    }
    this.pressedKeys.clear();
    if (this.lastModDepressed !== 0) {
      this.lastModDepressed = 0;
      this.sendInput({
        type: "keyboard_modifiers",
        depressed: 0,
        latched: 0,
        locked: this.lastModLocked,
        layout_index: 0,
      });
    }
  }

  private showLoginView(mode: AuthMode, initialError: string | null): void {
    this.topbar.classList.add("hidden");
    this.landingView.classList.add("hidden");
    this.disconnectView.classList.add("hidden");
    this.loginView.classList.remove("hidden");

    const isPam = mode === "pam";
    this.loginPamFields.classList.toggle("hidden", !isPam);
    this.loginTokenFields.classList.toggle("hidden", isPam);
    this.loginSubtitle.textContent = isPam
      ? "Sign in with your Linux account credentials."
      : "Enter the session access token to connect.";

    if (initialError) {
      this.loginError.textContent = initialError;
      this.loginError.classList.remove("hidden");
    } else {
      this.loginError.classList.add("hidden");
    }

    if (isPam) {
      this.inputUsername.focus();
    } else {
      this.inputToken.focus();
    }
  }

  private async handleLoginSubmit(): Promise<void> {
    this.loginError.classList.add("hidden");
    this.loginSubmit.disabled = true;
    try {
      const res =
        this.authMode === "pam"
          ? await loginWithPam(this.inputUsername.value.trim(), this.inputPassword.value)
          : await loginWithToken(this.inputToken.value.trim());

      if (!res.ok) {
        if (res.status === 429 && res.retryAfterSecs) {
          this.startLoginRateLimitCountdown(res.retryAfterSecs, res.error);
        } else {
          this.loginError.textContent = res.error;
          this.loginError.classList.remove("hidden");
          this.loginSubmit.disabled = false;
        }
        return;
      }

      this.inputPassword.value = "";
      this.inputToken.value = "";
      this.loginView.classList.add("hidden");
      this.loginSubmit.disabled = false;
      const status = await getAuthStatus();
      await this.enterSession(status);
    } catch (err) {
      this.loginError.textContent =
        err instanceof Error ? err.message : "Login request failed.";
      this.loginError.classList.remove("hidden");
      this.loginSubmit.disabled = false;
    }
  }

  private startLoginRateLimitCountdown(seconds: number, baseMsg: string): void {
    if (this.loginRetryTimer !== null) {
      window.clearInterval(this.loginRetryTimer);
    }
    let remaining = seconds;
    const render = (): void => {
      this.loginError.textContent = `${baseMsg} Try again in ${remaining}s.`;
      this.loginError.classList.remove("hidden");
    };
    render();
    this.loginRetryTimer = window.setInterval(() => {
      remaining -= 1;
      if (remaining <= 0) {
        if (this.loginRetryTimer !== null) {
          window.clearInterval(this.loginRetryTimer);
          this.loginRetryTimer = null;
        }
        this.loginSubmit.disabled = false;
        this.loginError.classList.add("hidden");
      } else {
        render();
      }
    }, 1000);
  }

  private async enterSession(authStatus: AuthStatusResponse): Promise<void> {
    this.loggedOut = false;
    this.authMode = authStatus.auth_mode;
    this.loginView.classList.add("hidden");
    this.topbar.classList.remove("hidden");
    this.btnLogout.classList.toggle(
      "hidden",
      authStatus.auth_mode !== "pam" && authStatus.auth_mode !== "token",
    );

    const caps = this.caps ?? (await detectBrowserCapabilities());
    this.caps = caps;

    if (!this.renderer) {
      try {
        this.renderer = await createDisplayRenderer(this.canvas, caps.webgpu);
      } catch (err) {
        this.showDisconnect(
          "Graphics Unavailable",
          err instanceof Error ? err.message : String(err),
          false,
        );
        return;
      }
      this.videoManager = new VideoDecoderManager(
        this.renderer,
        (frameSeq) => {
          this.scheduleRender();
          this.sendInput({ type: "frame_ack", seq: frameSeq });
        },
        (clientId, surfaceId) => {
          this.sendInput({
            type: "request_resync",
            client_id: clientId,
            surface_id: surfaceId,
          });
        },
      );
    }

    if (!this.wasmModule || !this.wasmExports) {
      try {
        const wasm = await instantiateWprscWasm("./wprsc_web.wasm");
        this.wasmModule = wasm.module;
        this.wasmExports = wasm.exports;
      } catch (err) {
        this.showDisconnect(
          "WASM Load Failed",
          err instanceof Error ? err.message : String(err),
          false,
        );
        return;
      }
    }

    if (caps.sharedArrayBuffer && !this.workerPool && this.wasmModule) {
      this.workerPool = await TileWorkerPool.tryCreate(
        this.wasmModule,
        "./tile_worker.js",
      );
    }

    await this.refreshSessionAndTargets();
    await this.connectDisplay(false);
    this.initAudio();
  }

  private async refreshSessionAndTargets(): Promise<void> {
    try {
      const [session, targets] = await Promise.all([
        getSessionStatus(),
        getTargets(),
      ]);
      this.sessionInfo = session;
      this.populateTargets(targets);
      if (
        session.surface_count === 0 &&
        !session.auto_start_desktop &&
        this.currentToplevels.length === 0
      ) {
        this.landingView.classList.remove("hidden");
      }
    } catch {
      // Session/targets query is advisory; /ws connection proceeds regardless.
    }
  }

  private async refreshTargets(): Promise<void> {
    try {
      const targets = await getTargets();
      this.populateTargets(targets);
    } catch {
      // Ignore transient refresh errors.
    }
  }

  private populateTargets(targets: TargetsResponse): void {
    const hasDes = targets.desktop_environments.length > 0;
    const hasApps = targets.apps.length > 0;

    this.landingDeSection.classList.toggle("hidden", !hasDes);
    this.drawerDeSection.classList.toggle("hidden", !hasDes);
    this.landingAppsSection.classList.toggle("hidden", !hasApps);
    this.drawerAppsSection.classList.toggle("hidden", !hasApps);
    this.landingEmptyHint.classList.toggle("hidden", hasDes || hasApps);

    const fillSelect = (select: HTMLSelectElement): void => {
      const prev = select.value;
      select.replaceChildren();
      for (const de of targets.desktop_environments) {
        const opt = document.createElement("option");
        opt.value = de;
        opt.textContent = de;
        select.appendChild(opt);
      }
      if (prev && targets.desktop_environments.includes(prev)) {
        select.value = prev;
      }
    };
    fillSelect(this.landingDeSelect);
    fillSelect(this.drawerDeSelect);

    const fillApps = (
      container: HTMLDivElement,
      statusEl: HTMLParagraphElement,
    ): void => {
      container.replaceChildren();
      for (const app of targets.apps) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "app-btn";
        btn.textContent = app.name;
        btn.title = app.name;
        btn.addEventListener("click", () => {
          void this.handleLaunchApp(app.id, app.name, statusEl, btn);
        });
        container.appendChild(btn);
      }
    };
    fillApps(this.landingAppsList, this.landingStatus);
    fillApps(this.drawerAppsList, this.drawerStatus);
  }

  private async handleStartDesktop(
    de: string | undefined,
    statusEl: HTMLParagraphElement,
    button: HTMLButtonElement,
  ): Promise<void> {
    button.disabled = true;
    statusEl.textContent = de
      ? `Starting ${de} desktop environment...`
      : "Starting desktop environment...";
    statusEl.classList.remove("hidden");
    try {
      const res = await startDesktop(de);
      statusEl.textContent = res.started
        ? `Started ${res.de ?? "desktop"}; waiting for windows...`
        : "Desktop service is already running.";
      this.launcherDrawer.classList.add("hidden");
    } catch (err) {
      statusEl.textContent =
        err instanceof Error ? err.message : "Failed to start desktop.";
    } finally {
      button.disabled = false;
    }
  }

  private async handleLaunchApp(
    targetId: string,
    name: string,
    statusEl: HTMLParagraphElement,
    button: HTMLButtonElement,
  ): Promise<void> {
    button.disabled = true;
    statusEl.textContent = `Launching ${name}...`;
    statusEl.classList.remove("hidden");
    try {
      await launchApp(targetId);
      statusEl.textContent = `Launched ${name}.`;
      this.launcherDrawer.classList.add("hidden");
    } catch (err) {
      statusEl.textContent =
        err instanceof Error ? err.message : `Failed to launch ${name}.`;
    } finally {
      button.disabled = false;
    }
  }

  private initAudio(): void {
    if (!this.caps?.webcodecsOpus) {
      this.btnAudio.disabled = true;
      this.btnAudio.textContent = "Audio N/A";
      return;
    }
    this.audioPlayer?.dispose();
    this.audioPlayer = new WebAudioPlayer(
      buildWebSocketUrl("/ws-audio"),
      (state: AudioPlayerState) => {
        switch (state) {
          case "unavailable":
            this.btnAudio.disabled = true;
            this.btnAudio.classList.remove("active");
            this.btnAudio.textContent = "Audio N/A";
            break;
          case "disconnected":
            this.btnAudio.disabled = false;
            this.btnAudio.classList.remove("active");
            this.btnAudio.textContent = "Audio Off";
            break;
          case "muted":
            this.btnAudio.disabled = false;
            this.btnAudio.classList.remove("active");
            this.btnAudio.textContent = "Audio Off";
            break;
          case "playing":
            this.btnAudio.disabled = false;
            this.btnAudio.classList.add("active");
            this.btnAudio.textContent = "Audio On";
            break;
        }
      },
    );
    this.audioPlayer.connect();
  }

  private async connectDisplay(force: boolean): Promise<void> {
    if (!this.wasmExports || !this.caps) {
      return;
    }
    this.teardownDisplaySocket();

    const gen = ++this.wsGen;
    this.updateStageDimensions();
    this.setConnectionBadge("Connecting", "status-connecting");

    const client = new WasmClient(this.wasmExports, {
      force,
      av1_supported: this.caps.webcodecsAv1,
      parallel_workers: this.workerPool !== null,
      viewport_width: this.stageWidth,
      viewport_height: this.stageHeight,
      scale_factor: this.dpr,
    });
    this.wasmClient = client;

    const ws = new WebSocket(buildWebSocketUrl("/ws"));
    ws.binaryType = "arraybuffer";
    this.ws = ws;
    this.wsQueue = Promise.resolve();

    ws.addEventListener("open", () => {
      if (this.wsGen !== gen || !this.wasmClient) {
        return;
      }
      this.disconnectView.classList.add("hidden");
      this.wasmClient.startHandshake();
      this.flushOutbound();
      this.startHeartbeat();
    });

    ws.addEventListener("message", (ev: MessageEvent) => {
      if (this.wsGen !== gen || !(ev.data instanceof ArrayBuffer)) {
        return;
      }
      const bytes = new Uint8Array(ev.data);
      this.wsQueue = this.wsQueue
        .then(() => this.processInboundBytes(gen, bytes))
        .catch((err) => {
          if (this.wsGen !== gen) {
            return;
          }
          this.setConnectionBadge("Error", "status-error");
          this.showDisconnect(
            "Protocol Error",
            err instanceof Error ? err.message : String(err),
            false,
          );
          this.teardownDisplaySocket();
        });
    });

    ws.addEventListener("close", (ev: CloseEvent) => {
      if (this.wsGen !== gen || this.loggedOut) {
        return;
      }
      this.stopHeartbeat();
      this.setConnectionBadge("Disconnected", "status-error");
      if (this.disconnectView.classList.contains("hidden")) {
        const reason = ev.reason || `Connection closed (code ${ev.code}).`;
        this.showDisconnect("Session Disconnected", reason, false);
      }
    });
  }

  private async processInboundBytes(gen: number, bytes: Uint8Array): Promise<void> {
    if (this.wsGen !== gen || !this.wasmClient) {
      return;
    }
    this.wasmClient.feedBytes(bytes);
    await this.drainActions(gen);
    this.flushOutbound();
  }

  private async drainActions(gen: number): Promise<void> {
    while (this.wsGen === gen && this.wasmClient) {
      const action = this.wasmClient.pollAction();
      if (!action) {
        break;
      }
      await this.handleAction(gen, action);
    }
  }

  private async handleAction(gen: number, action: ClientAction): Promise<void> {
    if (this.wsGen !== gen || !this.wasmClient) {
      return;
    }
    switch (action.type) {
      case "handshake_accepted":
        this.setConnectionBadge("Connected", "status-connected");
        break;
      case "handshake_rejected": {
        this.setConnectionBadge("Rejected", "status-error");
        const canForce = action.status === "already_connected";
        const msg = canForce
          ? "Another client is currently connected to this session."
          : `Handshake rejected (${action.status}): server ${action.server_version}, client ${action.client_version}.`;
        this.showDisconnect("Connection Rejected", msg, canForce);
        this.teardownDisplaySocket();
        break;
      }
      case "capabilities":
        break;
      case "initial_sync_complete":
        if (
          action.toplevel_count === 0 &&
          !this.sessionInfo?.auto_start_desktop
        ) {
          this.landingView.classList.remove("hidden");
        } else if (action.toplevel_count > 0) {
          this.landingView.classList.add("hidden");
        }
        break;
      case "displaced":
        this.setConnectionBadge("Displaced", "status-error");
        this.showDisconnect(
          "Session Displaced",
          "Another client took over this wprs session.",
          true,
        );
        this.teardownDisplaySocket();
        break;
      case "heartbeat_ack":
        break;
      case "scene_changed":
        this.currentToplevels = action.toplevels;
        this.currentLayers = action.layers;
        this.renderToplevelTabs();
        if (action.toplevels.length > 0) {
          this.landingView.classList.add("hidden");
        } else if (!this.sessionInfo?.auto_start_desktop) {
          this.landingView.classList.remove("hidden");
        }
        this.scheduleRender();
        break;
      case "decode_tiles_parallel": {
        const jobs = this.wasmClient.parallelJobsCopy();
        if (!jobs || !this.workerPool) {
          throw new Error("Parallel tile batch requested without active worker pool.");
        }
        const decodedBatch = await this.workerPool.decodeBatch(jobs);
        if (this.wsGen !== gen || !this.wasmClient) {
          return;
        }
        this.wasmClient.finishParallelFrame(action.job_id, decodedBatch);
        break;
      }
      case "surface_frame_ready": {
        const pixels = this.wasmClient.surfacePixelsView(
          action.client_id,
          action.surface_id,
        );
        if (pixels && this.renderer) {
          this.renderer.uploadSurfaceFrame({
            clientId: action.client_id,
            surfaceId: action.surface_id,
            width: action.width,
            height: action.height,
            stride: action.stride,
            incremental: action.incremental,
            copyRects: action.copy_rects,
            dirtyRects: action.dirty_rects,
            pixels,
          });
          this.scheduleRender();
        }
        break;
      }
      case "surface_removed":
        this.renderer?.removeSurface(action.client_id, action.surface_id);
        this.videoManager?.removeSurface(action.client_id, action.surface_id);
        this.scheduleRender();
        break;
      case "video_frame_ready": {
        const payload = this.wasmClient.takeVideoPayload(action.payload_id);
        if (payload && this.videoManager) {
          this.videoManager.decodeFrame(action, payload);
        } else {
          this.sendInput({ type: "frame_ack", seq: action.frame_seq });
        }
        break;
      }
      case "cursor_changed": {
        const cursorPixels =
          action.cursor.kind === "surface"
            ? this.wasmClient.cursorPixelsView()
            : null;
        this.canvas.style.cursor = cursorActionToCss(action.cursor, cursorPixels);
        break;
      }
      case "clipboard_received": {
        const data = this.wasmClient.clipboardDataCopy();
        void this.clipboardBridge.applyRemoteClipboard(action.mime_type, data);
        break;
      }
      case "system_bell":
        this.showToast("Bell");
        break;
    }
  }

  private renderToplevelTabs(): void {
    this.toplevelTabs.replaceChildren();
    for (const tl of this.currentToplevels) {
      const btn = document.createElement("div");
      btn.className = tl.active ? "tab-btn active" : "tab-btn";
      btn.setAttribute("role", "tab");
      btn.tabIndex = 0;
      btn.title = tl.title || tl.app_id || "Window";
      btn.addEventListener("click", () => {
        this.sendInput({
          type: "activate_toplevel",
          client_id: tl.client_id,
          surface_id: tl.surface_id,
        });
        this.canvas.focus({ preventScroll: true });
      });

      const label = document.createElement("span");
      label.className = "tab-label";
      label.textContent = tl.title || tl.app_id || "Window";
      btn.appendChild(label);

      const close = document.createElement("button");
      close.type = "button";
      close.className = "tab-close";
      close.textContent = "\u00d7";
      close.title = "Close window";
      close.addEventListener("click", (ev) => {
        ev.stopPropagation();
        this.sendInput({
          type: "close_toplevel",
          client_id: tl.client_id,
          surface_id: tl.surface_id,
        });
      });
      btn.appendChild(close);
      this.toplevelTabs.appendChild(btn);
    }
  }

  private updateStageDimensions(): void {
    const rect = this.stage.getBoundingClientRect();
    this.stageWidth = Math.max(1, Math.round(rect.width || window.innerWidth || 1280));
    this.stageHeight = Math.max(1, Math.round(rect.height || window.innerHeight || 720));
    this.dpr = Math.max(1, window.devicePixelRatio || 1);
  }

  private scheduleViewportResize(immediate: boolean): void {
    if (this.resizeTimer !== null) {
      window.clearTimeout(this.resizeTimer);
      this.resizeTimer = null;
    }
    const apply = (): void => {
      this.updateStageDimensions();
      this.sendInput({
        type: "viewport_resize",
        width: this.stageWidth,
        height: this.stageHeight,
        scale_factor: this.dpr,
      });
      this.scheduleRender();
    };
    if (immediate) {
      apply();
    } else {
      this.resizeTimer = window.setTimeout(apply, 100);
    }
  }

  private scheduleRender(): void {
    if (this.renderPending) {
      return;
    }
    this.renderPending = true;
    window.requestAnimationFrame(() => {
      this.renderPending = false;
      this.renderer?.renderScene(
        this.currentLayers,
        this.stageWidth,
        this.stageHeight,
        this.dpr,
      );
    });
  }

  private sendInput(input: ClientInput): void {
    if (!this.wasmClient) {
      return;
    }
    try {
      this.wasmClient.pushInput(input);
      this.flushOutbound();
    } catch {
      // Ignore transient input errors while reconnecting.
    }
  }

  private flushOutbound(): void {
    if (!this.wasmClient || !this.ws || this.ws.readyState !== WebSocket.OPEN) {
      return;
    }
    const bytes = this.wasmClient.takeOutbound();
    if (bytes && bytes.byteLength > 0) {
      this.ws.send(bytes);
    }
  }

  private startHeartbeat(): void {
    this.stopHeartbeat();
    this.heartbeatTimer = window.setInterval(() => {
      if (!this.ws || this.ws.readyState !== WebSocket.OPEN) {
        return;
      }
      const seq = (this.heartbeatSeq++).toString();
      this.sendInput({ type: "heartbeat", seq });
    }, 5000);
  }

  private stopHeartbeat(): void {
    if (this.heartbeatTimer !== null) {
      window.clearInterval(this.heartbeatTimer);
      this.heartbeatTimer = null;
    }
  }

  private async toggleFullscreen(): Promise<void> {
    if (document.fullscreenElement) {
      await document.exitFullscreen();
      return;
    }
    try {
      await this.appShell.requestFullscreen();
      if (typeof navigator.keyboard?.lock === "function") {
        try {
          await navigator.keyboard.lock();
          this.keyboardLocked = true;
          this.showToast(
            "Fullscreen + Keyboard Lock active — hold Escape to exit, move to top edge for bar.",
          );
          return;
        } catch {
          // Graceful no-op on browsers that deny or lack Keyboard Lock.
        }
      }
      this.showToast("Fullscreen active — move cursor to top edge for controls.");
    } catch {
      this.showToast("Fullscreen request was blocked by the browser.");
    }
  }

  private async handleLogout(): Promise<void> {
    this.loggedOut = true;
    this.teardownDisplaySocket();
    this.audioPlayer?.dispose();
    this.audioPlayer = null;
    this.launcherDrawer.classList.add("hidden");
    try {
      await logoutSession();
    } catch {
      // Best-effort cookie clear.
    }
    this.showLoginView(this.authMode, null);
  }

  private teardownDisplaySocket(): void {
    this.wsGen += 1;
    this.stopHeartbeat();
    this.releaseAllKeys();
    if (this.ws) {
      const old = this.ws;
      this.ws = null;
      try {
        old.close();
      } catch {
        // Ignore already-closed sockets.
      }
    }
    this.wasmClient?.dispose();
    this.wasmClient = null;
    this.videoManager?.reset();
    this.renderer?.clearSurfaces();
    this.currentToplevels = [];
    this.currentLayers = [];
    this.renderToplevelTabs();
    this.scheduleRender();
  }

  private setConnectionBadge(label: string, cssClass: string): void {
    this.connBadge.textContent = label;
    this.connBadge.className = `status-pill ${cssClass}`;
  }

  private showDisconnect(title: string, message: string, canForce: boolean): void {
    this.disconnectTitle.textContent = title;
    this.disconnectMessage.textContent = message;
    this.btnForceReconnect.classList.toggle("hidden", !canForce);
    this.disconnectView.classList.remove("hidden");
  }

  private showToast(message: string): void {
    this.toastEl.textContent = message;
    this.toastEl.classList.remove("hidden");
    if (this.toastTimer !== null) {
      window.clearTimeout(this.toastTimer);
    }
    this.toastTimer = window.setTimeout(() => {
      this.toastEl.classList.add("hidden");
      this.toastTimer = null;
    }, 3500);
  }
}

const app = new WprsWebApp();
void app.boot();

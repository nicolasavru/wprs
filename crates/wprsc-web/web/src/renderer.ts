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

import { surfaceKeyStr } from "./types.js";
import type { CompositeLayer, DirtyRect } from "./types.js";
import {
  CMD_COPY_FROM_L1,
  CMD_COPY_RECT,
  CMD_PROMOTE_TO_L1,
  CMD_UPLOAD_CPU_TILE,
  CMD_WGSL_BAND_REPROW,
  CMD_WGSL_PALETTE,
  CMD_WGSL_SOLID,
  VRAM_L1_ARRAYS,
  VRAM_L1_LAYERS_PER_ARRAY,
  WgslTileDecoder,
  parseVramCommandStream,
} from "./wgsl_decode.js";

export type RendererBackendName = "webgpu" | "webgl2";
export type CanvasColorSpace = "srgb" | "display-p3";

/**
 * Selects the presentation canvas color space (`"display-p3"` when supported
 * and at least one visible layer is tagged Display-P3, else `"srgb"`).
 */
export function selectCanvasColorSpace(
  layers: readonly CompositeLayer[],
  displayP3Supported: boolean,
): CanvasColorSpace {
  if (!displayP3Supported) {
    return "srgb";
  }
  for (const layer of layers) {
    if (layer.color_space === "display-p3") {
      return "display-p3";
    }
  }
  return "srgb";
}

export interface VideoUploadRect {
  bufWidth: number;
  bufHeight: number;
  dstX: number;
  dstY: number;
  dstWidth: number;
  dstHeight: number;
  /** Visible encoded dimensions prior to macroblock/CTU padding (`SM1`). */
  encodedWidth?: number;
  encodedHeight?: number;
}

export interface DisplayRenderer {
  readonly backend: RendererBackendName;
  readonly supportsVramL1: boolean;
  readonly supportsWgslDirectWrite: boolean;
  resize(logicalW: number, logicalH: number, dpr: number, physW?: number, physH?: number): void;
  uploadSurfaceBgra(
    surfaceKey: string,
    width: number,
    height: number,
    pixels: Uint8Array,
    fullUpload: boolean,
    dirtyRects: readonly DirtyRect[],
  ): void;
  executeVramCommands(
    surfaceKey: string,
    width: number,
    height: number,
    cmdBytes: Uint8Array,
  ): void;
  uploadVideoFrame(surfaceKey: string, frame: VideoFrame, rect: VideoUploadRect): void;
  render(layers: readonly CompositeLayer[]): void;
  deleteSurface(surfaceKey: string): void;
  clearSurfaces(): void;
  dispose(): void;
}

/**
 * Pure helper computing whether dirty rects cover > 50% of surface area (in
 * which case a single full-surface upload is cheaper than packing each rect),
 * and computing tightly packed 256-byte-aligned row stride for WebGPU (`W1`).
 */
export function shouldCollapseDirtyUpload(
  width: number,
  height: number,
  dirtyRects: readonly DirtyRect[],
): boolean {
  if (dirtyRects.length === 0) {
    return true;
  }
  const totalPx = width * height;
  if (totalPx <= 0) {
    return true;
  }
  let dirtyPx = 0;
  for (const r of dirtyRects) {
    dirtyPx += r.w * r.h;
  }
  return dirtyPx * 2 >= totalPx;
}

/**
 * Packs a dirty rectangle `(x, y, w, h)` from a tight `srcWidth * 4` BGRA
 * buffer into `scratch` with `bytesPerRow` aligned to 256 bytes (`W1`).
 */
export function packDirtyRectBgra256(
  src: Uint8Array,
  srcWidth: number,
  x: number,
  y: number,
  w: number,
  h: number,
  scratch: Uint8Array<ArrayBuffer>,
): { bytesPerRow: number; byteLength: number; buffer: Uint8Array<ArrayBuffer> } {
  const rowBytes = w * 4;
  const bytesPerRow = (rowBytes + 255) & ~255;
  const needed = bytesPerRow * h;
  const out: Uint8Array<ArrayBuffer> =
    scratch.byteLength >= needed ? scratch : new Uint8Array(needed);
  const srcStride = srcWidth * 4;
  for (let row = 0; row < h; row++) {
    const srcOff = (y + row) * srcStride + x * 4;
    out.set(src.subarray(srcOff, srcOff + rowBytes), row * bytesPerRow);
  }
  return { bytesPerRow, byteLength: needed, buffer: out };
}

/**
 * Computes clipped destination rect and normalized source UV rect for a
 * `VideoFrame` placed into `(dstX, dstY, dstWidth, dstHeight)` of a
 * `bufWidth x bufHeight` surface (`B14`), handling both surface clipping and
 * coded-size macroblock padding cleanly.
 */
export function computeVideoSubRectUvs(
  rect: VideoUploadRect,
  frameDisplayW: number,
  frameDisplayH: number,
): {
  dstX: number;
  dstY: number;
  dstW: number;
  dstH: number;
  u0: number;
  v0: number;
  u1: number;
  v1: number;
} | null {
  const clampedW = Math.min(rect.dstWidth, Math.max(0, rect.bufWidth - rect.dstX));
  const clampedH = Math.min(rect.dstHeight, Math.max(0, rect.bufHeight - rect.dstY));
  if (clampedW <= 0 || clampedH <= 0 || rect.dstWidth <= 0 || rect.dstHeight <= 0) {
    return null;
  }
  let u1 = Math.min(1.0, clampedW / rect.dstWidth);
  let v1 = Math.min(1.0, clampedH / rect.dstHeight);
  // Crop macroblock/CTU padding whenever the decoded `VideoFrame` exposes
  // coded dimensions larger than `encodedWidth x encodedHeight` (`SM1`).
  if (
    rect.encodedWidth !== undefined &&
    rect.encodedWidth > 0 &&
    frameDisplayW > rect.encodedWidth
  ) {
    u1 *= rect.encodedWidth / frameDisplayW;
  }
  if (
    rect.encodedHeight !== undefined &&
    rect.encodedHeight > 0 &&
    frameDisplayH > rect.encodedHeight
  ) {
    v1 *= rect.encodedHeight / frameDisplayH;
  }
  return {
    dstX: rect.dstX,
    dstY: rect.dstY,
    dstW: clampedW,
    dstH: clampedH,
    u0: 0,
    v0: 0,
    u1,
    v1,
  };
}

// ============================================================================
// WebGPU Renderer (Primary: tight dirty pack, 1-pass importExternalTexture,
// UV crop + transform, device.lost recovery)
// ============================================================================

const WEBGPU_COMPOSITE_WGSL = /* wgsl */ `
struct LayerUniforms {
  rect: vec4<f32>,      // x, y, w, h in stage logical px
  stage: vec4<f32>,     // stageW, stageH, alphaMul, opaqueFlag (1.0 = force alpha 1)
  uvRect: vec4<f32>,    // u0, v0, u1, v1
  xform: vec4<f32>,     // transform (0..7), convertSrgbToP3 (0 or 1), 0, 0
};

@group(0) @binding(0) var<uniform> u: LayerUniforms;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var tex: texture_2d<f32>;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

fn srgbToLinear(c: vec3<f32>) -> vec3<f32> {
  let lo = c / 12.92;
  let hi = pow(max((c + vec3<f32>(0.055)) / 1.055, vec3<f32>(0.0)), vec3<f32>(2.4));
  return select(hi, lo, c <= vec3<f32>(0.04045));
}

fn linearToSrgb(c: vec3<f32>) -> vec3<f32> {
  let clamped = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
  let lo = clamped * 12.92;
  let hi = 1.055 * pow(clamped, vec3<f32>(1.0 / 2.4)) - vec3<f32>(0.055);
  return select(hi, lo, clamped <= vec3<f32>(0.0031308));
}

fn convertSrgbLayerToDisplayP3(rgb: vec3<f32>, srcAlpha: f32) -> vec3<f32> {
  if (srcAlpha <= 1e-6) {
    return rgb;
  }
  let straight = clamp(rgb / srcAlpha, vec3<f32>(0.0), vec3<f32>(1.0));
  let lin = srgbToLinear(straight);
  let p3Lin = vec3<f32>(
    0.822462 * lin.r + 0.177538 * lin.g,
    0.033194 * lin.r + 0.966806 * lin.g,
    0.017083 * lin.r + 0.072397 * lin.g + 0.910520 * lin.b,
  );
  return linearToSrgb(p3Lin) * srcAlpha;
}

fn applyTransform(uv: vec2<f32>, t: u32) -> vec2<f32> {
  switch (t) {
    case 1u: { return vec2<f32>(uv.y, 1.0 - uv.x); }          // 90
    case 2u: { return vec2<f32>(1.0 - uv.x, 1.0 - uv.y); }    // 180
    case 3u: { return vec2<f32>(1.0 - uv.y, uv.x); }          // 270
    case 4u: { return vec2<f32>(1.0 - uv.x, uv.y); }          // Flipped
    case 5u: { return vec2<f32>(1.0 - uv.y, 1.0 - uv.x); }    // Flipped90
    case 6u: { return vec2<f32>(uv.x, 1.0 - uv.y); }          // Flipped180
    case 7u: { return vec2<f32>(uv.y, uv.x); }                // Flipped270
    default: { return uv; }
  }
}

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
  var corners = array<vec2<f32>, 6>(
    vec2<f32>(0.0, 0.0),
    vec2<f32>(1.0, 0.0),
    vec2<f32>(0.0, 1.0),
    vec2<f32>(0.0, 1.0),
    vec2<f32>(1.0, 0.0),
    vec2<f32>(1.0, 1.0),
  );
  let c = corners[vid];
  let px = u.rect.xy + c * u.rect.zw;
  let ndc = vec2<f32>(
    (px.x / u.stage.x) * 2.0 - 1.0,
    1.0 - (px.y / u.stage.y) * 2.0,
  );
  let tc = applyTransform(c, u32(u.xform.x));
  let uv = vec2<f32>(
    mix(u.uvRect.x, u.uvRect.z, tc.x),
    mix(u.uvRect.y, u.uvRect.w, tc.y),
  );
  var out: VsOut;
  out.pos = vec4<f32>(ndc, 0.0, 1.0);
  out.uv = uv;
  return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  let sample = textureSample(tex, samp, in.uv);
  let srcA = select(sample.a, 1.0, u.stage.w > 0.5);
  var rgb = sample.rgb;
  if (u.xform.y > 0.5) {
    rgb = convertSrgbLayerToDisplayP3(rgb, srcA);
  }
  return vec4<f32>(rgb * u.stage.z, srcA * u.stage.z);
}
`;

// 1-pass WebCodecs VideoFrame overlay shader using `texture_external` (`W1`).
const WEBGPU_EXTERNAL_VIDEO_WGSL = /* wgsl */ `
struct LayerUniforms {
  rect: vec4<f32>,
  stage: vec4<f32>,
  uvRect: vec4<f32>,
  xform: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: LayerUniforms;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var extTex: texture_external;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
  var corners = array<vec2<f32>, 6>(
    vec2<f32>(0.0, 0.0),
    vec2<f32>(1.0, 0.0),
    vec2<f32>(0.0, 1.0),
    vec2<f32>(0.0, 1.0),
    vec2<f32>(1.0, 0.0),
    vec2<f32>(1.0, 1.0),
  );
  let c = corners[vid];
  let px = u.rect.xy + c * u.rect.zw;
  let ndc = vec2<f32>(
    (px.x / u.stage.x) * 2.0 - 1.0,
    1.0 - (px.y / u.stage.y) * 2.0,
  );
  let uv = vec2<f32>(
    mix(u.uvRect.x, u.uvRect.z, c.x),
    mix(u.uvRect.y, u.uvRect.w, c.y),
  );
  var out: VsOut;
  out.pos = vec4<f32>(ndc, 0.0, 1.0);
  out.uv = uv;
  return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  let sample = textureSampleBaseClampToEdge(extTex, samp, in.uv);
  let a = select(sample.a, 1.0, u.stage.w > 0.5) * u.stage.z;
  return vec4<f32>(sample.rgb * u.stage.z, a);
}
`;

interface WebGpuSurfaceEntry {
  texture: GPUTexture;
  view: GPUTextureView;
  width: number;
  height: number;
  uniformBuffer: GPUBuffer;
  bindGroup: GPUBindGroup;
}

interface WebGpuExternalVideoEntry {
  frame: VideoFrame;
  rect: VideoUploadRect;
  uniformBuffer: GPUBuffer;
}

class WebGpuRenderer implements DisplayRenderer {
  readonly backend: RendererBackendName = "webgpu";
  readonly supportsVramL1 = true;
  readonly supportsWgslDirectWrite: boolean;
  private readonly canvas: HTMLCanvasElement;
  private readonly device: GPUDevice;
  private readonly ctx: GPUCanvasContext;
  private readonly format: string;
  private readonly pipeline: GPURenderPipeline;
  private readonly externalVideoPipeline: GPURenderPipeline;
  private readonly sampler: GPUSampler;
  private readonly wgslDecoder: WgslTileDecoder | null;
  private readonly l1AtlasArrays: Array<GPUTexture | null> = Array.from(
    { length: VRAM_L1_ARRAYS },
    () => null,
  );
  private scrollScratch: GPUTexture | null = null;
  private scrollScratchW = 0;
  private scrollScratchH = 0;
  private readonly surfaces = new Map<string, WebGpuSurfaceEntry>();
  private readonly externalVideos = new Map<string, WebGpuExternalVideoEntry>();
  private readonly uniformData = new Float32Array(16);
  private uploadScratch = new Uint8Array(0);
  private logicalW = 1280;
  private logicalH = 720;
  private displayP3Supported: boolean;
  private canvasColorSpace: CanvasColorSpace = "srgb";
  private disposed = false;

  private constructor(
    canvas: HTMLCanvasElement,
    device: GPUDevice,
    ctx: GPUCanvasContext,
    format: string,
    displayP3Supported: boolean,
    onContextLost: () => void,
  ) {
    this.canvas = canvas;
    this.device = device;
    this.ctx = ctx;
    this.format = format;
    this.displayP3Supported = displayP3Supported;
    this.wgslDecoder = WgslTileDecoder.tryCreate(device);
    this.supportsWgslDirectWrite = this.wgslDecoder !== null;

    this.sampler = device.createSampler({
      magFilter: "linear",
      minFilter: "linear",
      addressModeU: "clamp-to-edge",
      addressModeV: "clamp-to-edge",
    });

    const blendState = {
      color: {
        srcFactor: "one",
        dstFactor: "one-minus-src-alpha",
        operation: "add",
      },
      alpha: {
        srcFactor: "one",
        dstFactor: "one-minus-src-alpha",
        operation: "add",
      },
    };

    const compositeModule = device.createShaderModule({ code: WEBGPU_COMPOSITE_WGSL });
    this.pipeline = device.createRenderPipeline({
      layout: "auto",
      vertex: { module: compositeModule, entryPoint: "vs_main" },
      fragment: {
        module: compositeModule,
        entryPoint: "fs_main",
        targets: [{ format: this.format, blend: blendState }],
      },
      primitive: { topology: "triangle-list" },
    });

    const extVideoModule = device.createShaderModule({ code: WEBGPU_EXTERNAL_VIDEO_WGSL });
    this.externalVideoPipeline = device.createRenderPipeline({
      layout: "auto",
      vertex: { module: extVideoModule, entryPoint: "vs_main" },
      fragment: {
        module: extVideoModule,
        entryPoint: "fs_main",
        targets: [{ format: this.format, blend: blendState }],
      },
      primitive: { topology: "triangle-list" },
    });

    void device.lost.then((info) => {
      if (!this.disposed && info.reason !== "destroyed") {
        onContextLost();
      }
    });
  }

  static async create(
    canvas: HTMLCanvasElement,
    displayP3Supported: boolean,
    onContextLost: () => void,
  ): Promise<WebGpuRenderer | null> {
    if (!navigator.gpu) {
      return null;
    }
    try {
      const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
      if (!adapter) {
        return null;
      }
      const requiredFeatures: string[] = [];
      if (adapter.features?.has("bgra8unorm-storage")) {
        requiredFeatures.push("bgra8unorm-storage");
      }
      let device: GPUDevice;
      try {
        device = await adapter.requestDevice(
          requiredFeatures.length > 0 ? { requiredFeatures } : undefined,
        );
      } catch {
        device = await adapter.requestDevice();
      }
      const ctx = canvas.getContext("webgpu") as GPUCanvasContext | null;
      if (!ctx) {
        device.destroy();
        return null;
      }
      const format = navigator.gpu.getPreferredCanvasFormat();
      ctx.configure({ device, format, alphaMode: "opaque", colorSpace: "srgb" });
      return new WebGpuRenderer(canvas, device, ctx, format, displayP3Supported, onContextLost);
    } catch {
      return null;
    }
  }

  resize(logicalW: number, logicalH: number, dpr: number, physW?: number, physH?: number): void {
    this.logicalW = Math.max(1, logicalW);
    this.logicalH = Math.max(1, logicalH);
    const pw = physW && physW > 0 ? physW : Math.max(1, Math.round(this.logicalW * dpr));
    const ph = physH && physH > 0 ? physH : Math.max(1, Math.round(this.logicalH * dpr));
    if (this.canvas.width !== pw || this.canvas.height !== ph) {
      this.canvas.width = pw;
      this.canvas.height = ph;
    }
  }

  private ensureSurface(surfaceKey: string, width: number, height: number): WebGpuSurfaceEntry {
    const existing = this.surfaces.get(surfaceKey);
    if (existing && existing.width === width && existing.height === height) {
      return existing;
    }
    if (existing) {
      existing.texture.destroy();
      existing.uniformBuffer.destroy();
    }
    const texture = this.device.createTexture({
      size: { width, height },
      format: "bgra8unorm",
      usage:
        GPUTextureUsage.TEXTURE_BINDING |
        GPUTextureUsage.COPY_SRC |
        GPUTextureUsage.COPY_DST |
        GPUTextureUsage.RENDER_ATTACHMENT |
        (this.wgslDecoder ? GPUTextureUsage.STORAGE_BINDING : 0),
    });
    const view = texture.createView();
    const uniformBuffer = this.device.createBuffer({
      size: 64,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    const bindGroup = this.device.createBindGroup({
      layout: this.pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uniformBuffer } },
        { binding: 1, resource: this.sampler },
        { binding: 2, resource: view },
      ],
    });
    const entry: WebGpuSurfaceEntry = {
      texture,
      view,
      width,
      height,
      uniformBuffer,
      bindGroup,
    };
    this.surfaces.set(surfaceKey, entry);
    return entry;
  }

  uploadSurfaceBgra(
    surfaceKey: string,
    width: number,
    height: number,
    pixels: Uint8Array,
    fullUpload: boolean,
    dirtyRects: readonly DirtyRect[],
  ): void {
    if (width <= 0 || height <= 0 || this.disposed) {
      return;
    }
    // Release any previous zero-copy external VideoFrame when speshka repaints.
    this.releaseExternalVideo(surfaceKey);

    const entry = this.ensureSurface(surfaceKey, width, height);
    const stride = width * 4;
    if (fullUpload || shouldCollapseDirtyUpload(width, height, dirtyRects)) {
      this.device.queue.writeTexture(
        { texture: entry.texture },
        pixels,
        { offset: 0, bytesPerRow: stride, rowsPerImage: height },
        { width, height },
      );
      return;
    }
    for (const r of dirtyRects) {
      if (r.w === 0 || r.h === 0 || r.x + r.w > width || r.y + r.h > height) {
        continue;
      }
      // Pack each dirty rect tightly into 256-byte-aligned scratch (`W1`).
      const packed = packDirtyRectBgra256(
        pixels,
        width,
        r.x,
        r.y,
        r.w,
        r.h,
        this.uploadScratch,
      );
      this.uploadScratch = packed.buffer;
      this.device.queue.writeTexture(
        { texture: entry.texture, origin: { x: r.x, y: r.y } },
        packed.buffer.subarray(0, packed.byteLength),
        { offset: 0, bytesPerRow: packed.bytesPerRow, rowsPerImage: r.h },
        { width: r.w, height: r.h },
      );
    }
  }

  private ensureL1AtlasArray(arrayIdx: number): GPUTexture {
    const existing = this.l1AtlasArrays[arrayIdx];
    if (existing) {
      return existing;
    }
    const tex = this.device.createTexture({
      size: { width: 256, height: 256, depthOrArrayLayers: VRAM_L1_LAYERS_PER_ARRAY },
      format: "bgra8unorm",
      usage: GPUTextureUsage.COPY_SRC | GPUTextureUsage.COPY_DST,
      dimension: "2d",
    });
    this.l1AtlasArrays[arrayIdx] = tex;
    return tex;
  }

  private ensureScrollScratch(w: number, h: number): GPUTexture {
    if (this.scrollScratch && this.scrollScratchW >= w && this.scrollScratchH >= h) {
      return this.scrollScratch;
    }
    this.scrollScratch?.destroy();
    const nextW = Math.max(w, this.scrollScratchW);
    const nextH = Math.max(h, this.scrollScratchH);
    this.scrollScratch = this.device.createTexture({
      size: { width: nextW, height: nextH },
      format: "bgra8unorm",
      usage: GPUTextureUsage.COPY_SRC | GPUTextureUsage.COPY_DST,
    });
    this.scrollScratchW = nextW;
    this.scrollScratchH = nextH;
    return this.scrollScratch;
  }

  executeVramCommands(
    surfaceKey: string,
    width: number,
    height: number,
    cmdBytes: Uint8Array,
  ): void {
    if (width <= 0 || height <= 0 || this.disposed) {
      return;
    }
    this.releaseExternalVideo(surfaceKey);
    const entry = this.ensureSurface(surfaceKey, width, height);
    const cmds = parseVramCommandStream(cmdBytes);
    if (cmds.length === 0) {
      return;
    }

    const wgsl = this.wgslDecoder;
    wgsl?.beginBatch();

    let encoder: GPUCommandEncoder | null = null;
    const ensureEncoder = (): GPUCommandEncoder => {
      if (!encoder) {
        encoder = this.device.createCommandEncoder();
      }
      return encoder;
    };
    const flushWgsl = (): void => {
      if (wgsl && wgsl.hasStaged()) {
        wgsl.flushIntoEncoder(ensureEncoder(), entry.view);
      }
    };
    const flushEncoder = (): void => {
      flushWgsl();
      if (encoder) {
        this.device.queue.submit([encoder.finish()]);
        encoder = null;
      }
    };

    for (const cmd of cmds) {
      switch (cmd.op) {
        case CMD_COPY_RECT: {
          if (cmd.w === 0 || cmd.h === 0) break;
          flushWgsl();
          const enc = ensureEncoder();
          const scratch = this.ensureScrollScratch(cmd.w, cmd.h);
          enc.copyTextureToTexture(
            { texture: entry.texture, origin: { x: cmd.srcX, y: cmd.srcY } },
            { texture: scratch, origin: { x: 0, y: 0 } },
            { width: cmd.w, height: cmd.h },
          );
          enc.copyTextureToTexture(
            { texture: scratch, origin: { x: 0, y: 0 } },
            { texture: entry.texture, origin: { x: cmd.dstX, y: cmd.dstY } },
            { width: cmd.w, height: cmd.h },
          );
          break;
        }
        case CMD_COPY_FROM_L1: {
          if (cmd.w === 0 || cmd.h === 0) break;
          flushWgsl();
          const arrayIdx = cmd.atlasSlot >>> 8;
          const layerIdx = cmd.atlasSlot & 0xff;
          const atlasTex = this.ensureL1AtlasArray(arrayIdx);
          ensureEncoder().copyTextureToTexture(
            { texture: atlasTex, origin: { x: cmd.srcX, y: cmd.srcY, z: layerIdx } },
            { texture: entry.texture, origin: { x: cmd.dstX, y: cmd.dstY } },
            { width: cmd.w, height: cmd.h, depthOrArrayLayers: 1 },
          );
          break;
        }
        case CMD_UPLOAD_CPU_TILE: {
          if (cmd.w === 0 || cmd.h === 0) break;
          if (encoder) {
            flushEncoder();
          }
          this.device.queue.writeTexture(
            { texture: entry.texture, origin: { x: cmd.dstX, y: cmd.dstY } },
            cmd.pixels,
            { offset: 0, bytesPerRow: cmd.w * 4, rowsPerImage: cmd.h },
            { width: cmd.w, height: cmd.h },
          );
          break;
        }
        case CMD_PROMOTE_TO_L1: {
          if (cmd.w === 0 || cmd.h === 0) break;
          flushWgsl();
          const arrayIdx = cmd.atlasSlot >>> 8;
          const layerIdx = cmd.atlasSlot & 0xff;
          const atlasTex = this.ensureL1AtlasArray(arrayIdx);
          ensureEncoder().copyTextureToTexture(
            { texture: entry.texture, origin: { x: cmd.srcX, y: cmd.srcY } },
            { texture: atlasTex, origin: { x: 0, y: 0, z: layerIdx } },
            { width: cmd.w, height: cmd.h, depthOrArrayLayers: 1 },
          );
          break;
        }
        case CMD_WGSL_SOLID:
          if (wgsl && cmd.w > 0 && cmd.h > 0) {
            wgsl.stageSolid(cmd);
          }
          break;
        case CMD_WGSL_PALETTE:
          if (wgsl && cmd.w > 0 && cmd.h > 0) {
            wgsl.stagePalette(cmd);
          }
          break;
        case CMD_WGSL_BAND_REPROW:
          if (wgsl && cmd.w > 0 && cmd.h > 0) {
            wgsl.stageBandRepRow(cmd);
          }
          break;
      }
    }

    flushEncoder();
  }

  uploadVideoFrame(surfaceKey: string, frame: VideoFrame, rect: VideoUploadRect): void {
    if (this.disposed) {
      frame.close();
      return;
    }
    // Retain latest decoded VideoFrame for 1-pass `importExternalTexture`
    // compositing inside `render()`, eliminating intermediate RGBA scratch
    // texture allocation and the 2-pass blit (`W1`).
    const prev = this.externalVideos.get(surfaceKey);
    if (prev) {
      prev.frame.close();
      prev.frame = frame;
      prev.rect = rect;
      return;
    }
    const uniformBuffer = this.device.createBuffer({
      size: 64,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.externalVideos.set(surfaceKey, { frame, rect, uniformBuffer });
  }

  render(layers: readonly CompositeLayer[]): void {
    if (this.disposed || this.canvas.width === 0 || this.canvas.height === 0) {
      return;
    }
    const desiredColorSpace = selectCanvasColorSpace(layers, this.displayP3Supported);
    if (desiredColorSpace !== this.canvasColorSpace) {
      try {
        this.ctx.configure({
          device: this.device,
          format: this.format,
          alphaMode: "opaque",
          colorSpace: desiredColorSpace,
        });
        this.canvasColorSpace = desiredColorSpace;
      } catch {
        this.displayP3Supported = false;
        this.canvasColorSpace = "srgb";
      }
    }
    let currentTexture: GPUTexture;
    try {
      currentTexture = this.ctx.getCurrentTexture();
    } catch {
      return;
    }
    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: currentTexture.createView(),
          clearValue: { r: 0.055, g: 0.067, b: 0.086, a: 1.0 },
          loadOp: "clear",
          storeOp: "store",
        },
      ],
    });

    for (const layer of layers) {
      const key = surfaceKeyStr(layer.client_id, layer.surface_id);
      const entry = this.surfaces.get(key);
      const extVideo = this.externalVideos.get(key);
      const convertSrgbToP3 =
        this.canvasColorSpace === "display-p3" && layer.color_space !== "display-p3" ? 1.0 : 0.0;

      if (entry) {
        this.uniformData[0] = layer.x;
        this.uniformData[1] = layer.y;
        this.uniformData[2] = layer.width;
        this.uniformData[3] = layer.height;
        this.uniformData[4] = this.logicalW;
        this.uniformData[5] = this.logicalH;
        this.uniformData[6] = layer.alpha_multiplier;
        this.uniformData[7] = layer.opaque ? 1.0 : 0.0;
        this.uniformData[8] = layer.u0;
        this.uniformData[9] = layer.v0;
        this.uniformData[10] = layer.u1;
        this.uniformData[11] = layer.v1;
        this.uniformData[12] = layer.transform;
        this.uniformData[13] = convertSrgbToP3;
        this.uniformData[14] = 0;
        this.uniformData[15] = 0;
        this.device.queue.writeBuffer(entry.uniformBuffer, 0, this.uniformData);
        pass.setPipeline(this.pipeline);
        pass.setBindGroup(0, entry.bindGroup);
        pass.draw(6);
      }

      if (extVideo) {
        const sub = computeVideoSubRectUvs(
          extVideo.rect,
          extVideo.frame.displayWidth,
          extVideo.frame.displayHeight,
        );
        if (sub && extVideo.rect.bufWidth > 0 && extVideo.rect.bufHeight > 0) {
          const sx = layer.width / extVideo.rect.bufWidth;
          const sy = layer.height / extVideo.rect.bufHeight;
          this.uniformData[0] = layer.x + sub.dstX * sx;
          this.uniformData[1] = layer.y + sub.dstY * sy;
          this.uniformData[2] = sub.dstW * sx;
          this.uniformData[3] = sub.dstH * sy;
          this.uniformData[4] = this.logicalW;
          this.uniformData[5] = this.logicalH;
          this.uniformData[6] = layer.alpha_multiplier;
          this.uniformData[7] = 1.0;
          this.uniformData[8] = sub.u0;
          this.uniformData[9] = sub.v0;
          this.uniformData[10] = sub.u1;
          this.uniformData[11] = sub.v1;
          this.uniformData[12] = 0;
          this.uniformData[13] = 0;
          this.uniformData[14] = 0;
          this.uniformData[15] = 0;
          this.device.queue.writeBuffer(extVideo.uniformBuffer, 0, this.uniformData);
          try {
            const extTex = this.device.importExternalTexture({
              source: extVideo.frame,
              colorSpace: this.canvasColorSpace,
            });
            const bg = this.device.createBindGroup({
              layout: this.externalVideoPipeline.getBindGroupLayout(0),
              entries: [
                { binding: 0, resource: { buffer: extVideo.uniformBuffer } },
                { binding: 1, resource: this.sampler },
                { binding: 2, resource: extTex },
              ],
            });
            pass.setPipeline(this.externalVideoPipeline);
            pass.setBindGroup(0, bg);
            pass.draw(6);
          } catch {
            // Frame may have been closed concurrently; skip safely.
          }
        }
      }
    }

    pass.end();
    this.device.queue.submit([encoder.finish()]);
  }

  private releaseExternalVideo(surfaceKey: string): void {
    const ext = this.externalVideos.get(surfaceKey);
    if (ext) {
      ext.frame.close();
      ext.uniformBuffer.destroy();
      this.externalVideos.delete(surfaceKey);
    }
  }

  deleteSurface(surfaceKey: string): void {
    this.releaseExternalVideo(surfaceKey);
    const existing = this.surfaces.get(surfaceKey);
    if (existing) {
      existing.texture.destroy();
      existing.uniformBuffer.destroy();
      this.surfaces.delete(surfaceKey);
    }
  }

  clearSurfaces(): void {
    for (const ext of this.externalVideos.values()) {
      ext.frame.close();
      ext.uniformBuffer.destroy();
    }
    this.externalVideos.clear();
    for (const s of this.surfaces.values()) {
      s.texture.destroy();
      s.uniformBuffer.destroy();
    }
    this.surfaces.clear();
    this.uploadScratch = new Uint8Array(0);
  }

  dispose(): void {
    this.disposed = true;
    this.clearSurfaces();
    this.wgslDecoder?.dispose();
    for (let i = 0; i < this.l1AtlasArrays.length; i++) {
      this.l1AtlasArrays[i]?.destroy();
      this.l1AtlasArrays[i] = null;
    }
    if (this.scrollScratch) {
      this.scrollScratch.destroy();
      this.scrollScratch = null;
      this.scrollScratchW = 0;
      this.scrollScratchH = 0;
    }
    try {
      this.ctx.unconfigure();
      this.device.destroy();
    } catch {
      // Ignore already-destroyed device.
    }
  }
}

// ============================================================================
// WebGL2 Fallback Renderer (context-loss recovery, FBO detach, texSubImage2D,
// UV crop + transform)
// ============================================================================

const WEBGL_VS_SRC = `#version 300 es
precision highp float;
uniform vec4 u_rect;
uniform vec2 u_stage;
uniform vec4 u_uv_rect;
uniform int u_transform;
out vec2 v_uv;

vec2 applyTransform(vec2 uv, int t) {
  if (t == 1) return vec2(uv.y, 1.0 - uv.x);
  if (t == 2) return vec2(1.0 - uv.x, 1.0 - uv.y);
  if (t == 3) return vec2(1.0 - uv.y, uv.x);
  if (t == 4) return vec2(1.0 - uv.x, uv.y);
  if (t == 5) return vec2(1.0 - uv.y, 1.0 - uv.x);
  if (t == 6) return vec2(uv.x, 1.0 - uv.y);
  if (t == 7) return vec2(uv.y, uv.x);
  return uv;
}

void main() {
  vec2 corners[6] = vec2[6](
    vec2(0.0, 0.0), vec2(1.0, 0.0), vec2(0.0, 1.0),
    vec2(0.0, 1.0), vec2(1.0, 0.0), vec2(1.0, 1.0)
  );
  vec2 c = corners[gl_VertexID];
  vec2 px = u_rect.xy + c * u_rect.zw;
  vec2 ndc = vec2((px.x / u_stage.x) * 2.0 - 1.0, 1.0 - (px.y / u_stage.y) * 2.0);
  gl_Position = vec4(ndc, 0.0, 1.0);
  vec2 tc = applyTransform(c, u_transform);
  v_uv = vec2(mix(u_uv_rect.x, u_uv_rect.z, tc.x), mix(u_uv_rect.y, u_uv_rect.w, tc.y));
}
`;

const WEBGL_FS_SRC = `#version 300 es
precision highp float;
uniform sampler2D u_tex;
uniform float u_alpha_mul;
uniform float u_opaque;
uniform float u_swap_rb;
uniform float u_srgb_to_p3;
in vec2 v_uv;
out vec4 outColor;

vec3 srgbToLinear(vec3 c) {
  vec3 lo = c / 12.92;
  vec3 hi = pow(max((c + vec3(0.055)) / 1.055, vec3(0.0)), vec3(2.4));
  return mix(hi, lo, lessThanEqual(c, vec3(0.04045)));
}

vec3 linearToSrgb(vec3 c) {
  vec3 cl = clamp(c, vec3(0.0), vec3(1.0));
  vec3 lo = cl * 12.92;
  vec3 hi = 1.055 * pow(cl, vec3(1.0 / 2.4)) - vec3(0.055);
  return mix(hi, lo, lessThanEqual(cl, vec3(0.0031308)));
}

void main() {
  vec4 s = texture(u_tex, v_uv);
  vec3 rgb = u_swap_rb > 0.5 ? s.bgr : s.rgb;
  float srcA = u_opaque > 0.5 ? 1.0 : s.a;
  if (u_srgb_to_p3 > 0.5 && srcA > 1e-6) {
    vec3 straight = clamp(rgb / srcA, vec3(0.0), vec3(1.0));
    vec3 lin = srgbToLinear(straight);
    vec3 p3Lin = vec3(
      0.822462 * lin.r + 0.177538 * lin.g,
      0.033194 * lin.r + 0.966806 * lin.g,
      0.017083 * lin.r + 0.072397 * lin.g + 0.910520 * lin.b
    );
    rgb = linearToSrgb(p3Lin) * srcA;
  }
  outColor = vec4(rgb * u_alpha_mul, srcA * u_alpha_mul);
}
`;

interface WebGlSurfaceEntry {
  tex: WebGLTexture;
  width: number;
  height: number;
  isRgba: boolean;
}

class WebGl2Renderer implements DisplayRenderer {
  readonly backend: RendererBackendName = "webgl2";
  readonly supportsVramL1 = false;
  readonly supportsWgslDirectWrite = false;
  private readonly canvas: HTMLCanvasElement;
  private readonly gl: WebGL2RenderingContext;
  private readonly program: WebGLProgram;
  private readonly vao: WebGLVertexArrayObject;
  private readonly locRect: WebGLUniformLocation | null;
  private readonly locStage: WebGLUniformLocation | null;
  private readonly locUvRect: WebGLUniformLocation | null;
  private readonly locTransform: WebGLUniformLocation | null;
  private readonly locAlphaMul: WebGLUniformLocation | null;
  private readonly locOpaque: WebGLUniformLocation | null;
  private readonly locSwapRb: WebGLUniformLocation | null;
  private readonly locSrgbToP3: WebGLUniformLocation | null;
  private readonly locTex: WebGLUniformLocation | null;
  private readonly surfaces = new Map<string, WebGlSurfaceEntry>();
  private videoScratchTex: WebGLTexture | null = null;
  private videoScratchW = 0;
  private videoScratchH = 0;
  private readonly readFbo: WebGLFramebuffer;
  private readonly drawFbo: WebGLFramebuffer;
  private readonly onLostListener: (ev: Event) => void;
  private readonly onRestoredListener: () => void;
  private contextLost = false;
  private displayP3Supported: boolean;
  private canvasColorSpace: CanvasColorSpace = "srgb";
  private logicalW = 1280;
  private logicalH = 720;

  private constructor(
    canvas: HTMLCanvasElement,
    gl: WebGL2RenderingContext,
    displayP3Supported: boolean,
    onContextLost: () => void,
  ) {
    this.canvas = canvas;
    this.gl = gl;
    this.displayP3Supported = displayP3Supported;

    const vs = WebGl2Renderer.compileShader(gl, gl.VERTEX_SHADER, WEBGL_VS_SRC);
    const fs = WebGl2Renderer.compileShader(gl, gl.FRAGMENT_SHADER, WEBGL_FS_SRC);
    const prog = gl.createProgram();
    if (!prog) {
      throw new Error("WebGL2 createProgram failed");
    }
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      const log = gl.getProgramInfoLog(prog) ?? "link error";
      gl.deleteProgram(prog);
      throw new Error(`WebGL2 program link failed: ${log}`);
    }
    this.program = prog;
    const vao = gl.createVertexArray();
    if (!vao) {
      throw new Error("WebGL2 createVertexArray failed");
    }
    this.vao = vao;
    const readFbo = gl.createFramebuffer();
    const drawFbo = gl.createFramebuffer();
    if (!readFbo || !drawFbo) {
      throw new Error("WebGL2 createFramebuffer failed");
    }
    this.readFbo = readFbo;
    this.drawFbo = drawFbo;

    this.locRect = gl.getUniformLocation(prog, "u_rect");
    this.locStage = gl.getUniformLocation(prog, "u_stage");
    this.locUvRect = gl.getUniformLocation(prog, "u_uv_rect");
    this.locTransform = gl.getUniformLocation(prog, "u_transform");
    this.locAlphaMul = gl.getUniformLocation(prog, "u_alpha_mul");
    this.locOpaque = gl.getUniformLocation(prog, "u_opaque");
    this.locSwapRb = gl.getUniformLocation(prog, "u_swap_rb");
    this.locSrgbToP3 = gl.getUniformLocation(prog, "u_srgb_to_p3");
    this.locTex = gl.getUniformLocation(prog, "u_tex");

    this.onLostListener = (ev: Event) => {
      ev.preventDefault();
      this.contextLost = true;
      onContextLost();
    };
    this.onRestoredListener = () => {
      this.contextLost = false;
      onContextLost();
    };
    canvas.addEventListener("webglcontextlost", this.onLostListener);
    canvas.addEventListener("webglcontextrestored", this.onRestoredListener);
  }

  private static compileShader(
    gl: WebGL2RenderingContext,
    type: number,
    src: string,
  ): WebGLShader {
    const sh = gl.createShader(type);
    if (!sh) {
      throw new Error("WebGL2 createShader failed");
    }
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
      const log = gl.getShaderInfoLog(sh) ?? "compile error";
      gl.deleteShader(sh);
      throw new Error(`WebGL2 shader compile failed: ${log}`);
    }
    return sh;
  }

  static create(
    canvas: HTMLCanvasElement,
    displayP3Supported: boolean,
    onContextLost: () => void,
  ): WebGl2Renderer {
    const gl = canvas.getContext("webgl2", {
      alpha: false,
      antialias: false,
      depth: false,
      stencil: false,
      preserveDrawingBuffer: false,
      powerPreference: "high-performance",
    });
    if (!gl) {
      throw new Error("Neither WebGPU nor WebGL2 is available in this browser.");
    }
    return new WebGl2Renderer(canvas, gl, displayP3Supported, onContextLost);
  }

  resize(logicalW: number, logicalH: number, dpr: number, physW?: number, physH?: number): void {
    this.logicalW = Math.max(1, logicalW);
    this.logicalH = Math.max(1, logicalH);
    const pw = physW && physW > 0 ? physW : Math.max(1, Math.round(this.logicalW * dpr));
    const ph = physH && physH > 0 ? physH : Math.max(1, Math.round(this.logicalH * dpr));
    if (this.canvas.width !== pw || this.canvas.height !== ph) {
      this.canvas.width = pw;
      this.canvas.height = ph;
    }
    if (!this.contextLost) {
      this.gl.viewport(0, 0, pw, ph);
    }
  }

  private ensureSurface(
    surfaceKey: string,
    width: number,
    height: number,
    isRgba: boolean,
  ): WebGlSurfaceEntry {
    const gl = this.gl;
    const existing = this.surfaces.get(surfaceKey);
    if (existing && existing.width === width && existing.height === height) {
      existing.isRgba = isRgba;
      return existing;
    }
    if (existing) {
      gl.deleteTexture(existing.tex);
    }
    const tex = gl.createTexture();
    if (!tex) {
      throw new Error("WebGL2 createTexture failed");
    }
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA8, width, height);
    gl.bindTexture(gl.TEXTURE_2D, null);
    const entry: WebGlSurfaceEntry = { tex, width, height, isRgba };
    this.surfaces.set(surfaceKey, entry);
    return entry;
  }

  uploadSurfaceBgra(
    surfaceKey: string,
    width: number,
    height: number,
    pixels: Uint8Array,
    fullUpload: boolean,
    dirtyRects: readonly DirtyRect[],
  ): void {
    if (width <= 0 || height <= 0 || this.contextLost) {
      return;
    }
    const gl = this.gl;
    const entry = this.ensureSurface(surfaceKey, width, height, false);
    gl.bindTexture(gl.TEXTURE_2D, entry.tex);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
    if (fullUpload || shouldCollapseDirtyUpload(width, height, dirtyRects)) {
      gl.pixelStorei(gl.UNPACK_ROW_LENGTH, 0);
      gl.pixelStorei(gl.UNPACK_SKIP_PIXELS, 0);
      gl.pixelStorei(gl.UNPACK_SKIP_ROWS, 0);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, width, height, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
    } else {
      gl.pixelStorei(gl.UNPACK_ROW_LENGTH, width);
      for (const r of dirtyRects) {
        if (r.w === 0 || r.h === 0 || r.x + r.w > width || r.y + r.h > height) {
          continue;
        }
        gl.pixelStorei(gl.UNPACK_SKIP_PIXELS, r.x);
        gl.pixelStorei(gl.UNPACK_SKIP_ROWS, r.y);
        gl.texSubImage2D(
          gl.TEXTURE_2D,
          0,
          r.x,
          r.y,
          r.w,
          r.h,
          gl.RGBA,
          gl.UNSIGNED_BYTE,
          pixels,
        );
      }
      gl.pixelStorei(gl.UNPACK_ROW_LENGTH, 0);
      gl.pixelStorei(gl.UNPACK_SKIP_PIXELS, 0);
      gl.pixelStorei(gl.UNPACK_SKIP_ROWS, 0);
    }
    gl.bindTexture(gl.TEXTURE_2D, null);
  }

  uploadVideoFrame(surfaceKey: string, frame: VideoFrame, rect: VideoUploadRect): void {
    if (this.contextLost) {
      frame.close();
      return;
    }
    const gl = this.gl;
    try {
      const hasMacroblockPadding =
        (rect.encodedWidth !== undefined &&
          rect.encodedWidth > 0 &&
          frame.displayWidth > rect.encodedWidth) ||
        (rect.encodedHeight !== undefined &&
          rect.encodedHeight > 0 &&
          frame.displayHeight > rect.encodedHeight);
      const fullSurface =
        !hasMacroblockPadding &&
        rect.dstX === 0 &&
        rect.dstY === 0 &&
        rect.dstWidth === rect.bufWidth &&
        rect.dstHeight === rect.bufHeight &&
        frame.displayWidth === rect.bufWidth &&
        frame.displayHeight === rect.bufHeight;
      if (fullSurface) {
        const entry = this.ensureSurface(surfaceKey, rect.bufWidth, rect.bufHeight, true);
        gl.bindTexture(gl.TEXTURE_2D, entry.tex);
        gl.texSubImage2D(
          gl.TEXTURE_2D,
          0,
          0,
          0,
          gl.RGBA,
          gl.UNSIGNED_BYTE,
          frame as unknown as TexImageSource,
        );
        gl.bindTexture(gl.TEXTURE_2D, null);
        return;
      }

      // Sub-rect or scaled VideoFrame: upload into reusable scratch texture
      // using `texSubImage2D` when dimensions match (`W1`), then blit into the
      // surface texture and detach FBO attachments (`B13`).
      const dst = this.ensureSurface(surfaceKey, rect.bufWidth, rect.bufHeight, false);
      const sub = computeVideoSubRectUvs(rect, frame.displayWidth, frame.displayHeight);
      if (!sub) {
        return;
      }
      if (!this.videoScratchTex) {
        this.videoScratchTex = gl.createTexture();
        this.videoScratchW = 0;
        this.videoScratchH = 0;
      }
      const scratch = this.videoScratchTex;
      if (!scratch) {
        return;
      }
      const srcW = Math.max(1, frame.displayWidth);
      const srcH = Math.max(1, frame.displayHeight);
      gl.bindTexture(gl.TEXTURE_2D, scratch);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      if (this.videoScratchW === srcW && this.videoScratchH === srcH) {
        gl.texSubImage2D(
          gl.TEXTURE_2D,
          0,
          0,
          0,
          gl.RGBA,
          gl.UNSIGNED_BYTE,
          frame as unknown as TexImageSource,
        );
      } else {
        gl.texImage2D(
          gl.TEXTURE_2D,
          0,
          gl.RGBA,
          gl.RGBA,
          gl.UNSIGNED_BYTE,
          frame as unknown as TexImageSource,
        );
        this.videoScratchW = srcW;
        this.videoScratchH = srcH;
      }
      gl.bindTexture(gl.TEXTURE_2D, null);

      const cropSrcW = Math.max(1, Math.round(srcW * sub.u1));
      const cropSrcH = Math.max(1, Math.round(srcH * sub.v1));

      gl.bindFramebuffer(gl.READ_FRAMEBUFFER, this.readFbo);
      gl.framebufferTexture2D(gl.READ_FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, scratch, 0);
      gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, this.drawFbo);
      gl.framebufferTexture2D(gl.DRAW_FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, dst.tex, 0);
      gl.blitFramebuffer(
        0,
        0,
        cropSrcW,
        cropSrcH,
        sub.dstX,
        sub.dstY,
        sub.dstX + sub.dstW,
        sub.dstY + sub.dstH,
        gl.COLOR_BUFFER_BIT,
        gl.LINEAR,
      );
      // Detach FBO textures before unbinding so deleted surfaces are not pinned (`B13`).
      gl.framebufferTexture2D(gl.READ_FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, null, 0);
      gl.framebufferTexture2D(gl.DRAW_FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, null, 0);
      gl.bindFramebuffer(gl.READ_FRAMEBUFFER, null);
      gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, null);
    } finally {
      frame.close();
    }
  }

  render(layers: readonly CompositeLayer[]): void {
    if (this.contextLost) {
      return;
    }
    const gl = this.gl;
    const desiredColorSpace = selectCanvasColorSpace(layers, this.displayP3Supported);
    if (desiredColorSpace !== this.canvasColorSpace) {
      const colorGl = gl as WebGL2RenderingContext & { drawingBufferColorSpace?: string };
      if ("drawingBufferColorSpace" in colorGl) {
        try {
          colorGl.drawingBufferColorSpace = desiredColorSpace;
          this.canvasColorSpace =
            colorGl.drawingBufferColorSpace === "display-p3" ? "display-p3" : "srgb";
        } catch {
          this.displayP3Supported = false;
          this.canvasColorSpace = "srgb";
        }
      } else {
        this.displayP3Supported = false;
        this.canvasColorSpace = "srgb";
      }
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    gl.clearColor(0.055, 0.067, 0.086, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.useProgram(this.program);
    gl.bindVertexArray(this.vao);
    gl.uniform2f(this.locStage, this.logicalW, this.logicalH);
    gl.uniform1i(this.locTex, 0);
    gl.activeTexture(gl.TEXTURE0);

    for (const layer of layers) {
      const key = surfaceKeyStr(layer.client_id, layer.surface_id);
      const entry = this.surfaces.get(key);
      if (!entry) {
        continue;
      }
      const convertSrgbToP3 =
        this.canvasColorSpace === "display-p3" && layer.color_space !== "display-p3" ? 1.0 : 0.0;
      gl.bindTexture(gl.TEXTURE_2D, entry.tex);
      gl.uniform4f(this.locRect, layer.x, layer.y, layer.width, layer.height);
      gl.uniform4f(this.locUvRect, layer.u0, layer.v0, layer.u1, layer.v1);
      gl.uniform1i(this.locTransform, layer.transform);
      gl.uniform1f(this.locAlphaMul, layer.alpha_multiplier);
      gl.uniform1f(this.locOpaque, layer.opaque ? 1.0 : 0.0);
      gl.uniform1f(this.locSwapRb, entry.isRgba ? 0.0 : 1.0);
      gl.uniform1f(this.locSrgbToP3, convertSrgbToP3);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
    }
    gl.bindTexture(gl.TEXTURE_2D, null);
    gl.bindVertexArray(null);
  }

  deleteSurface(surfaceKey: string): void {
    const existing = this.surfaces.get(surfaceKey);
    if (existing) {
      this.gl.deleteTexture(existing.tex);
      this.surfaces.delete(surfaceKey);
    }
  }

  executeVramCommands(
    _surfaceKey: string,
    _width: number,
    _height: number,
    _cmdBytes: Uint8Array,
  ): void {
    // WebGL2 uses CPU pixel upload (`uploadSurfaceBgra`); VRAM L1 is WebGPU-only.
  }

  clearSurfaces(): void {
    for (const entry of this.surfaces.values()) {
      this.gl.deleteTexture(entry.tex);
    }
    this.surfaces.clear();
    if (this.videoScratchTex) {
      this.gl.deleteTexture(this.videoScratchTex);
      this.videoScratchTex = null;
      this.videoScratchW = 0;
      this.videoScratchH = 0;
    }
  }

  dispose(): void {
    this.canvas.removeEventListener("webglcontextlost", this.onLostListener);
    this.canvas.removeEventListener("webglcontextrestored", this.onRestoredListener);
    this.clearSurfaces();
    this.gl.deleteFramebuffer(this.readFbo);
    this.gl.deleteFramebuffer(this.drawFbo);
    this.gl.deleteVertexArray(this.vao);
    this.gl.deleteProgram(this.program);
  }
}

export async function createDisplayRenderer(
  canvas: HTMLCanvasElement,
  preferWebGpu: boolean,
  onContextLost: () => void,
  displayP3Supported = false,
): Promise<DisplayRenderer> {
  if (preferWebGpu) {
    const gpu = await WebGpuRenderer.create(canvas, displayP3Supported, onContextLost);
    if (gpu) {
      return gpu;
    }
  }
  return WebGl2Renderer.create(canvas, displayP3Supported, onContextLost);
}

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

import type {
  ActionCopyRect,
  ActionTileRect,
  CompositeLayer,
} from "./types.js";

export type RendererBackend = "webgpu" | "webgl2";

export interface SurfaceUploadParams {
  clientId: string;
  surfaceId: string;
  width: number;
  height: number;
  stride: number;
  incremental: boolean;
  copyRects: readonly ActionCopyRect[];
  dirtyRects: readonly ActionTileRect[];
  pixels: Uint8Array;
}

export interface VideoFrameUploadParams {
  clientId: string;
  surfaceId: string;
  surfaceWidth: number;
  surfaceHeight: number;
  dstX: number;
  dstY: number;
  dstWidth: number;
  dstHeight: number;
  frame: VideoFrame;
}

export interface DisplayRenderer {
  readonly backend: RendererBackend;
  uploadSurfaceFrame(params: SurfaceUploadParams): void;
  uploadVideoFrame(params: VideoFrameUploadParams): void;
  removeSurface(clientId: string, surfaceId: string): void;
  clearSurfaces(): void;
  renderScene(
    layers: readonly CompositeLayer[],
    cssWidth: number,
    cssHeight: number,
    dpr: number,
  ): void;
  dispose(): void;
}

function surfaceKey(clientId: string, surfaceId: string): string {
  return `${clientId}:${surfaceId}`;
}

function clampRect(
  x: number,
  y: number,
  w: number,
  h: number,
  maxW: number,
  maxH: number,
): ActionTileRect | null {
  const rx = Math.max(0, Math.min(x, maxW));
  const ry = Math.max(0, Math.min(y, maxH));
  const rw = Math.min(w, maxW - rx);
  const rh = Math.min(h, maxH - ry);
  if (rw <= 0 || rh <= 0) {
    return null;
  }
  return { x: rx, y: ry, w: rw, h: rh };
}

// ============================================================================
// WebGPU renderer (`bgra8unorm` native uploads, GPU CopyRects, VideoFrame blit)
// ============================================================================

const WEBGPU_COMPOSITE_WGSL = `
struct VertexOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
  @location(1) alpha: f32,
  @location(2) opaque: f32,
};

@vertex
fn vs_main(
  @location(0) pos: vec2<f32>,
  @location(1) uv: vec2<f32>,
  @location(2) params: vec2<f32>,
) -> VertexOut {
  var out: VertexOut;
  out.pos = vec4<f32>(pos, 0.0, 1.0);
  out.uv = uv;
  out.alpha = params.x;
  out.opaque = params.y;
  return out;
}

@group(0) @binding(0) var samp: sampler;
@group(0) @binding(1) var tex: texture_2d<f32>;

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
  let c = textureSample(tex, samp, in.uv);
  let a = select(c.a, 1.0, in.opaque > 0.5);
  return vec4<f32>(c.rgb * in.alpha, a * in.alpha);
}
`;

const WEBGPU_BLIT_WGSL = `
struct BlitOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vs_blit(@builtin(vertex_index) idx: u32) -> BlitOut {
  var pos = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>(3.0, -1.0),
    vec2<f32>(-1.0, 3.0),
  );
  var uv = array<vec2<f32>, 3>(
    vec2<f32>(0.0, 1.0),
    vec2<f32>(2.0, 1.0),
    vec2<f32>(0.0, -1.0),
  );
  var out: BlitOut;
  out.pos = vec4<f32>(pos[idx], 0.0, 1.0);
  out.uv = uv[idx];
  return out;
}

@group(0) @binding(0) var samp: sampler;
@group(0) @binding(1) var tex: texture_2d<f32>;

@fragment
fn fs_blit(in: BlitOut) -> @location(0) vec4<f32> {
  return textureSample(tex, samp, in.uv);
}
`;

interface GpuSurfaceEntry {
  texture: GPUTexture;
  bindGroup: GPUBindGroup;
  width: number;
  height: number;
}

const FLOATS_PER_VERTEX = 6; // ndcX, ndcY, u, v, alpha, opaque
const VERTS_PER_QUAD = 6;

class WebGpuRenderer implements DisplayRenderer {
  readonly backend: RendererBackend = "webgpu";

  private readonly canvas: HTMLCanvasElement;
  private readonly context: GPUCanvasContext;
  private readonly device: GPUDevice;
  private readonly canvasFormat: GPUTextureFormat;
  private readonly sampler: GPUSampler;
  private readonly bindGroupLayout: GPUBindGroupLayout;
  private readonly compositePipeline: GPURenderPipeline;
  private readonly blitPipeline: GPURenderPipeline;
  private readonly surfaces = new Map<string, GpuSurfaceEntry>();

  private scratchTexture: GPUTexture | null = null;
  private scratchWidth = 0;
  private scratchHeight = 0;

  private videoScratchTexture: GPUTexture | null = null;
  private videoScratchBindGroup: GPUBindGroup | null = null;
  private videoScratchWidth = 0;
  private videoScratchHeight = 0;

  private vertexBuffer: GPUBuffer | null = null;
  private vertexBufferCapacityBytes = 0;
  private configuredWidth = 0;
  private configuredHeight = 0;

  private constructor(
    canvas: HTMLCanvasElement,
    context: GPUCanvasContext,
    device: GPUDevice,
    canvasFormat: GPUTextureFormat,
  ) {
    this.canvas = canvas;
    this.context = context;
    this.device = device;
    this.canvasFormat = canvasFormat;

    this.sampler = device.createSampler({
      magFilter: "linear",
      minFilter: "linear",
    });

    this.bindGroupLayout = device.createBindGroupLayout({
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.FRAGMENT,
          sampler: { type: "filtering" },
        },
        {
          binding: 1,
          visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: "float" },
        },
      ],
    });
    const pipelineLayout = device.createPipelineLayout({
      bindGroupLayouts: [this.bindGroupLayout],
    });

    const compositeModule = device.createShaderModule({
      code: WEBGPU_COMPOSITE_WGSL,
    });
    this.compositePipeline = device.createRenderPipeline({
      layout: pipelineLayout,
      vertex: {
        module: compositeModule,
        entryPoint: "vs_main",
        buffers: [
          {
            arrayStride: FLOATS_PER_VERTEX * 4,
            attributes: [
              { shaderLocation: 0, offset: 0, format: "float32x2" },
              { shaderLocation: 1, offset: 8, format: "float32x2" },
              { shaderLocation: 2, offset: 16, format: "float32x2" },
            ],
          },
        ],
      },
      fragment: {
        module: compositeModule,
        entryPoint: "fs_main",
        targets: [
          {
            format: canvasFormat,
            blend: {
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
            },
          },
        ],
      },
      primitive: { topology: "triangle-list" },
    });

    const blitModule = device.createShaderModule({ code: WEBGPU_BLIT_WGSL });
    this.blitPipeline = device.createRenderPipeline({
      layout: pipelineLayout,
      vertex: {
        module: blitModule,
        entryPoint: "vs_blit",
      },
      fragment: {
        module: blitModule,
        entryPoint: "fs_blit",
        targets: [{ format: "bgra8unorm" }],
      },
      primitive: { topology: "triangle-list" },
    });
  }

  static async tryCreate(
    canvas: HTMLCanvasElement,
  ): Promise<WebGpuRenderer | null> {
    if (typeof navigator === "undefined" || !navigator.gpu) {
      return null;
    }
    try {
      const adapter = await navigator.gpu.requestAdapter({
        powerPreference: "high-performance",
      });
      if (!adapter) {
        return null;
      }
      const device = await adapter.requestDevice();
      const context = canvas.getContext("webgpu");
      if (!context) {
        device.destroy();
        return null;
      }
      const canvasFormat = navigator.gpu.getPreferredCanvasFormat();
      context.configure({
        device,
        format: canvasFormat,
        alphaMode: "opaque",
      });
      return new WebGpuRenderer(canvas, context, device, canvasFormat);
    } catch {
      return null;
    }
  }

  private ensureSurfaceTexture(
    key: string,
    width: number,
    height: number,
  ): { entry: GpuSurfaceEntry; recreated: boolean } {
    const existing = this.surfaces.get(key);
    if (existing && existing.width === width && existing.height === height) {
      return { entry: existing, recreated: false };
    }
    if (existing) {
      existing.texture.destroy();
    }
    const texture = this.device.createTexture({
      size: { width, height, depthOrArrayLayers: 1 },
      format: "bgra8unorm",
      usage:
        GPUTextureUsage.TEXTURE_BINDING |
        GPUTextureUsage.COPY_DST |
        GPUTextureUsage.COPY_SRC |
        GPUTextureUsage.RENDER_ATTACHMENT,
    });
    const bindGroup = this.device.createBindGroup({
      layout: this.bindGroupLayout,
      entries: [
        { binding: 0, resource: this.sampler },
        { binding: 1, resource: texture.createView() },
      ],
    });
    const entry: GpuSurfaceEntry = { texture, bindGroup, width, height };
    this.surfaces.set(key, entry);
    return { entry, recreated: true };
  }

  private ensureScratchTexture(width: number, height: number): GPUTexture {
    if (
      this.scratchTexture &&
      this.scratchWidth >= width &&
      this.scratchHeight >= height
    ) {
      return this.scratchTexture;
    }
    if (this.scratchTexture) {
      this.scratchTexture.destroy();
    }
    this.scratchWidth = Math.max(width, this.scratchWidth);
    this.scratchHeight = Math.max(height, this.scratchHeight);
    this.scratchTexture = this.device.createTexture({
      size: {
        width: this.scratchWidth,
        height: this.scratchHeight,
        depthOrArrayLayers: 1,
      },
      format: "bgra8unorm",
      usage: GPUTextureUsage.COPY_DST | GPUTextureUsage.COPY_SRC,
    });
    return this.scratchTexture;
  }

  private ensureVideoScratch(
    width: number,
    height: number,
  ): { texture: GPUTexture; bindGroup: GPUBindGroup } {
    if (
      this.videoScratchTexture &&
      this.videoScratchBindGroup &&
      this.videoScratchWidth === width &&
      this.videoScratchHeight === height
    ) {
      return {
        texture: this.videoScratchTexture,
        bindGroup: this.videoScratchBindGroup,
      };
    }
    if (this.videoScratchTexture) {
      this.videoScratchTexture.destroy();
    }
    this.videoScratchWidth = width;
    this.videoScratchHeight = height;
    const texture = this.device.createTexture({
      size: { width, height, depthOrArrayLayers: 1 },
      format: "bgra8unorm",
      usage:
        GPUTextureUsage.TEXTURE_BINDING |
        GPUTextureUsage.COPY_DST |
        GPUTextureUsage.RENDER_ATTACHMENT,
    });
    const bindGroup = this.device.createBindGroup({
      layout: this.bindGroupLayout,
      entries: [
        { binding: 0, resource: this.sampler },
        { binding: 1, resource: texture.createView() },
      ],
    });
    this.videoScratchTexture = texture;
    this.videoScratchBindGroup = bindGroup;
    return { texture, bindGroup };
  }

  uploadSurfaceFrame(params: SurfaceUploadParams): void {
    const { width, height, stride, pixels } = params;
    if (width <= 0 || height <= 0 || pixels.byteLength < height * stride) {
      return;
    }
    const key = surfaceKey(params.clientId, params.surfaceId);
    const { entry, recreated } = this.ensureSurfaceTexture(key, width, height);

    if (!recreated && params.incremental && params.copyRects.length > 0) {
      let maxCopyW = 0;
      let maxCopyH = 0;
      for (const cr of params.copyRects) {
        if (cr.w > maxCopyW) maxCopyW = cr.w;
        if (cr.h > maxCopyH) maxCopyH = cr.h;
      }
      if (maxCopyW > 0 && maxCopyH > 0) {
        const scratch = this.ensureScratchTexture(maxCopyW, maxCopyH);
        const encoder = this.device.createCommandEncoder();
        for (const cr of params.copyRects) {
          if (
            cr.w <= 0 ||
            cr.h <= 0 ||
            cr.src_x + cr.w > width ||
            cr.src_y + cr.h > height ||
            cr.dst_x + cr.w > width ||
            cr.dst_y + cr.h > height
          ) {
            continue;
          }
          encoder.copyTextureToTexture(
            { texture: entry.texture, origin: { x: cr.src_x, y: cr.src_y, z: 0 } },
            { texture: scratch, origin: { x: 0, y: 0, z: 0 } },
            { width: cr.w, height: cr.h, depthOrArrayLayers: 1 },
          );
          encoder.copyTextureToTexture(
            { texture: scratch, origin: { x: 0, y: 0, z: 0 } },
            { texture: entry.texture, origin: { x: cr.dst_x, y: cr.dst_y, z: 0 } },
            { width: cr.w, height: cr.h, depthOrArrayLayers: 1 },
          );
        }
        this.device.queue.submit([encoder.finish()]);
      }
    }

    const rects: readonly ActionTileRect[] =
      !recreated && params.incremental
        ? params.dirtyRects
        : [{ x: 0, y: 0, w: width, h: height }];

    for (const rawRect of rects) {
      const rect = clampRect(rawRect.x, rawRect.y, rawRect.w, rawRect.h, width, height);
      if (!rect) {
        continue;
      }
      const byteOffset = rect.y * stride + rect.x * 4;
      this.device.queue.writeTexture(
        {
          texture: entry.texture,
          origin: { x: rect.x, y: rect.y, z: 0 },
        },
        pixels,
        {
          offset: byteOffset,
          bytesPerRow: stride,
          rowsPerImage: height,
        },
        {
          width: rect.w,
          height: rect.h,
          depthOrArrayLayers: 1,
        },
      );
    }
  }

  uploadVideoFrame(params: VideoFrameUploadParams): void {
    const {
      clientId,
      surfaceId,
      surfaceWidth,
      surfaceHeight,
      dstX,
      dstY,
      dstWidth,
      dstHeight,
      frame,
    } = params;
    if (surfaceWidth <= 0 || surfaceHeight <= 0 || dstWidth <= 0 || dstHeight <= 0) {
      return;
    }
    const clamped = clampRect(dstX, dstY, dstWidth, dstHeight, surfaceWidth, surfaceHeight);
    if (!clamped) {
      return;
    }
    const key = surfaceKey(clientId, surfaceId);
    const { entry } = this.ensureSurfaceTexture(key, surfaceWidth, surfaceHeight);

    const frameW = frame.displayWidth || frame.codedWidth;
    const frameH = frame.displayHeight || frame.codedHeight;
    if (frameW <= 0 || frameH <= 0) {
      return;
    }

    if (frameW === clamped.w && frameH === clamped.h) {
      this.device.queue.copyExternalImageToTexture(
        { source: frame },
        { texture: entry.texture, origin: { x: clamped.x, y: clamped.y, z: 0 } },
        { width: clamped.w, height: clamped.h, depthOrArrayLayers: 1 },
      );
      return;
    }

    // Scaled or padded sub-rect: stage into a bgra8unorm scratch texture and
    // render-pass blit onto the exact destination sub-rect.
    const scratch = this.ensureVideoScratch(frameW, frameH);
    this.device.queue.copyExternalImageToTexture(
      { source: frame },
      { texture: scratch.texture, origin: { x: 0, y: 0, z: 0 } },
      { width: frameW, height: frameH, depthOrArrayLayers: 1 },
    );
    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: entry.texture.createView(),
          loadOp: "load",
          storeOp: "store",
        },
      ],
    });
    pass.setPipeline(this.blitPipeline);
    pass.setBindGroup(0, scratch.bindGroup);
    pass.setViewport(clamped.x, clamped.y, clamped.w, clamped.h, 0, 1);
    pass.setScissorRect(clamped.x, clamped.y, clamped.w, clamped.h);
    pass.draw(3);
    pass.end();
    this.device.queue.submit([encoder.finish()]);
  }

  removeSurface(clientId: string, surfaceId: string): void {
    const key = surfaceKey(clientId, surfaceId);
    const entry = this.surfaces.get(key);
    if (entry) {
      entry.texture.destroy();
      this.surfaces.delete(key);
    }
  }

  clearSurfaces(): void {
    for (const entry of this.surfaces.values()) {
      entry.texture.destroy();
    }
    this.surfaces.clear();
  }

  private ensureVertexBuffer(byteLength: number): GPUBuffer {
    if (this.vertexBuffer && this.vertexBufferCapacityBytes >= byteLength) {
      return this.vertexBuffer;
    }
    if (this.vertexBuffer) {
      this.vertexBuffer.destroy();
    }
    const alloc = Math.max(byteLength, 4096);
    this.vertexBuffer = this.device.createBuffer({
      size: alloc,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    this.vertexBufferCapacityBytes = alloc;
    return this.vertexBuffer;
  }

  renderScene(
    layers: readonly CompositeLayer[],
    cssWidth: number,
    cssHeight: number,
    dpr: number,
  ): void {
    const physW = Math.max(1, Math.round(cssWidth * dpr));
    const physH = Math.max(1, Math.round(cssHeight * dpr));
    if (this.configuredWidth !== physW || this.configuredHeight !== physH) {
      this.canvas.width = physW;
      this.canvas.height = physH;
      this.context.configure({
        device: this.device,
        format: this.canvasFormat,
        alphaMode: "opaque",
      });
      this.configuredWidth = physW;
      this.configuredHeight = physH;
    }

    const drawable: { layer: CompositeLayer; entry: GpuSurfaceEntry }[] = [];
    for (const layer of layers) {
      const entry = this.surfaces.get(
        surfaceKey(layer.client_id, layer.surface_id),
      );
      if (entry && layer.width > 0 && layer.height > 0) {
        drawable.push({ layer, entry });
      }
    }

    const safeW = Math.max(1, cssWidth);
    const safeH = Math.max(1, cssHeight);
    let vertexBuf: GPUBuffer | null = null;
    if (drawable.length > 0) {
      const verts = new Float32Array(
        drawable.length * VERTS_PER_QUAD * FLOATS_PER_VERTEX,
      );
      for (let i = 0; i < drawable.length; i++) {
        const item = drawable[i];
        if (!item) continue;
        const { layer } = item;
        const x0 = (layer.x / safeW) * 2 - 1;
        const x1 = ((layer.x + layer.width) / safeW) * 2 - 1;
        const y0 = 1 - (layer.y / safeH) * 2;
        const y1 = 1 - ((layer.y + layer.height) / safeH) * 2;
        const alpha = layer.alpha;
        const opaque = layer.opaque ? 1.0 : 0.0;
        const base = i * VERTS_PER_QUAD * FLOATS_PER_VERTEX;
        // Triangle 1: (x0, y0), (x1, y0), (x0, y1)
        verts.set(
          [
            x0, y0, 0, 0, alpha, opaque,
            x1, y0, 1, 0, alpha, opaque,
            x0, y1, 0, 1, alpha, opaque,
            // Triangle 2: (x1, y0), (x1, y1), (x0, y1)
            x1, y0, 1, 0, alpha, opaque,
            x1, y1, 1, 1, alpha, opaque,
            x0, y1, 0, 1, alpha, opaque,
          ],
          base,
        );
      }
      vertexBuf = this.ensureVertexBuffer(verts.byteLength);
      this.device.queue.writeBuffer(vertexBuf, 0, verts);
    }

    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: this.context.getCurrentTexture().createView(),
          clearValue: { r: 0.055, g: 0.065, b: 0.085, a: 1.0 },
          loadOp: "clear",
          storeOp: "store",
        },
      ],
    });
    if (vertexBuf && drawable.length > 0) {
      pass.setPipeline(this.compositePipeline);
      pass.setVertexBuffer(0, vertexBuf);
      for (let i = 0; i < drawable.length; i++) {
        const item = drawable[i];
        if (!item) continue;
        pass.setBindGroup(0, item.entry.bindGroup);
        pass.draw(VERTS_PER_QUAD, 1, i * VERTS_PER_QUAD, 0);
      }
    }
    pass.end();
    this.device.queue.submit([encoder.finish()]);
  }

  dispose(): void {
    for (const entry of this.surfaces.values()) {
      entry.texture.destroy();
    }
    this.surfaces.clear();
    this.scratchTexture?.destroy();
    this.scratchTexture = null;
    this.videoScratchTexture?.destroy();
    this.videoScratchTexture = null;
    this.vertexBuffer?.destroy();
    this.vertexBuffer = null;
    this.context.unconfigure();
    this.device.destroy();
  }
}

// ============================================================================
// WebGL2 fallback renderer (`RGBA8` storage + `.bgra` fragment shader swizzle)
// ============================================================================

const WEBGL2_COMPOSITE_VS = `#version 300 es
precision highp float;
uniform vec4 u_rect; // (x0, y0, x1, y1) in NDC
out vec2 v_uv;
void main() {
  const vec2 corners[4] = vec2[4](
    vec2(0.0, 0.0),
    vec2(1.0, 0.0),
    vec2(0.0, 1.0),
    vec2(1.0, 1.0)
  );
  vec2 c = corners[gl_VertexID];
  v_uv = c;
  gl_Position = vec4(
    mix(u_rect.x, u_rect.z, c.x),
    mix(u_rect.y, u_rect.w, c.y),
    0.0,
    1.0
  );
}
`;

const WEBGL2_COMPOSITE_FS = `#version 300 es
precision highp float;
uniform sampler2D u_tex;
uniform float u_alpha;
uniform float u_opaque;
in vec2 v_uv;
out vec4 outColor;
void main() {
  vec4 c = texture(u_tex, v_uv).bgra;
  float a = u_opaque > 0.5 ? 1.0 : c.a;
  outColor = vec4(c.rgb * u_alpha, a * u_alpha);
}
`;

const WEBGL2_VIDEO_SWIZZLE_VS = `#version 300 es
precision highp float;
out vec2 v_uv;
void main() {
  const vec2 pos[4] = vec2[4](
    vec2(-1.0, -1.0),
    vec2( 1.0, -1.0),
    vec2(-1.0,  1.0),
    vec2( 1.0,  1.0)
  );
  const vec2 uv[4] = vec2[4](
    vec2(0.0, 0.0),
    vec2(1.0, 0.0),
    vec2(0.0, 1.0),
    vec2(1.0, 1.0)
  );
  v_uv = uv[gl_VertexID];
  gl_Position = vec4(pos[gl_VertexID], 0.0, 1.0);
}
`;

// Converts RGBA WebCodecs VideoFrame pixels into BGRA storage so hybrid
// surfaces sharing speshka BGRA tiles + AV1 sub-rects render identically via
// the composite shader's `.bgra` swizzle.
const WEBGL2_VIDEO_SWIZZLE_FS = `#version 300 es
precision highp float;
uniform sampler2D u_src;
in vec2 v_uv;
out vec4 outColor;
void main() {
  outColor = texture(u_src, v_uv).bgra;
}
`;

interface GlSurfaceEntry {
  texture: WebGLTexture;
  width: number;
  height: number;
}

function compileGlShader(
  gl: WebGL2RenderingContext,
  type: number,
  source: string,
): WebGLShader {
  const shader = gl.createShader(type);
  if (!shader) {
    throw new Error("WebGL2 createShader returned null.");
  }
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    const log = gl.getShaderInfoLog(shader) ?? "unknown error";
    gl.deleteShader(shader);
    throw new Error(`WebGL2 shader compile failed: ${log}`);
  }
  return shader;
}

function linkGlProgram(
  gl: WebGL2RenderingContext,
  vsSource: string,
  fsSource: string,
): WebGLProgram {
  const vs = compileGlShader(gl, gl.VERTEX_SHADER, vsSource);
  const fs = compileGlShader(gl, gl.FRAGMENT_SHADER, fsSource);
  const program = gl.createProgram();
  if (!program) {
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    throw new Error("WebGL2 createProgram returned null.");
  }
  gl.attachShader(program, vs);
  gl.attachShader(program, fs);
  gl.linkProgram(program);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    const log = gl.getProgramInfoLog(program) ?? "unknown error";
    gl.deleteProgram(program);
    throw new Error(`WebGL2 program link failed: ${log}`);
  }
  return program;
}

class WebGl2Renderer implements DisplayRenderer {
  readonly backend: RendererBackend = "webgl2";

  private readonly canvas: HTMLCanvasElement;
  private readonly gl: WebGL2RenderingContext;
  private readonly vao: WebGLVertexArrayObject;
  private readonly compositeProgram: WebGLProgram;
  private readonly rectLoc: WebGLUniformLocation | null;
  private readonly texLoc: WebGLUniformLocation | null;
  private readonly alphaLoc: WebGLUniformLocation | null;
  private readonly opaqueLoc: WebGLUniformLocation | null;

  private readonly videoProgram: WebGLProgram;
  private readonly videoSrcLoc: WebGLUniformLocation | null;
  private readonly videoUploadTex: WebGLTexture;

  private readonly readFbo: WebGLFramebuffer;
  private readonly drawFbo: WebGLFramebuffer;
  private scratchTex: WebGLTexture | null = null;
  private scratchW = 0;
  private scratchH = 0;

  private readonly surfaces = new Map<string, GlSurfaceEntry>();

  private constructor(canvas: HTMLCanvasElement, gl: WebGL2RenderingContext) {
    this.canvas = canvas;
    this.gl = gl;

    const vao = gl.createVertexArray();
    const readFbo = gl.createFramebuffer();
    const drawFbo = gl.createFramebuffer();
    const videoUploadTex = gl.createTexture();
    if (!vao || !readFbo || !drawFbo || !videoUploadTex) {
      throw new Error("Failed to allocate WebGL2 core resources.");
    }
    this.vao = vao;
    this.readFbo = readFbo;
    this.drawFbo = drawFbo;
    this.videoUploadTex = videoUploadTex;

    gl.bindTexture(gl.TEXTURE_2D, this.videoUploadTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.bindTexture(gl.TEXTURE_2D, null);

    this.compositeProgram = linkGlProgram(
      gl,
      WEBGL2_COMPOSITE_VS,
      WEBGL2_COMPOSITE_FS,
    );
    this.rectLoc = gl.getUniformLocation(this.compositeProgram, "u_rect");
    this.texLoc = gl.getUniformLocation(this.compositeProgram, "u_tex");
    this.alphaLoc = gl.getUniformLocation(this.compositeProgram, "u_alpha");
    this.opaqueLoc = gl.getUniformLocation(this.compositeProgram, "u_opaque");

    this.videoProgram = linkGlProgram(
      gl,
      WEBGL2_VIDEO_SWIZZLE_VS,
      WEBGL2_VIDEO_SWIZZLE_FS,
    );
    this.videoSrcLoc = gl.getUniformLocation(this.videoProgram, "u_src");
  }

  static tryCreate(canvas: HTMLCanvasElement): WebGl2Renderer | null {
    const gl = canvas.getContext("webgl2", {
      alpha: false,
      antialias: false,
      depth: false,
      stencil: false,
      desynchronized: true,
      powerPreference: "high-performance",
    });
    if (!gl) {
      return null;
    }
    try {
      return new WebGl2Renderer(canvas, gl);
    } catch {
      return null;
    }
  }

  private ensureSurfaceTexture(
    key: string,
    width: number,
    height: number,
  ): { entry: GlSurfaceEntry; recreated: boolean } {
    const existing = this.surfaces.get(key);
    if (existing && existing.width === width && existing.height === height) {
      return { entry: existing, recreated: false };
    }
    const gl = this.gl;
    if (existing) {
      gl.deleteTexture(existing.texture);
    }
    const texture = gl.createTexture();
    if (!texture) {
      throw new Error("WebGL2 createTexture returned null.");
    }
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA8, width, height);
    gl.bindTexture(gl.TEXTURE_2D, null);

    const entry: GlSurfaceEntry = { texture, width, height };
    this.surfaces.set(key, entry);
    return { entry, recreated: true };
  }

  private ensureScratchTexture(width: number, height: number): WebGLTexture {
    const gl = this.gl;
    if (this.scratchTex && this.scratchW >= width && this.scratchH >= height) {
      return this.scratchTex;
    }
    if (this.scratchTex) {
      gl.deleteTexture(this.scratchTex);
    }
    this.scratchW = Math.max(width, this.scratchW);
    this.scratchH = Math.max(height, this.scratchH);
    const tex = gl.createTexture();
    if (!tex) {
      throw new Error("WebGL2 createTexture for scratch returned null.");
    }
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA8, this.scratchW, this.scratchH);
    gl.bindTexture(gl.TEXTURE_2D, null);
    this.scratchTex = tex;
    return tex;
  }

  uploadSurfaceFrame(params: SurfaceUploadParams): void {
    const { width, height, stride, pixels } = params;
    if (width <= 0 || height <= 0 || pixels.byteLength < height * stride) {
      return;
    }
    const gl = this.gl;
    const key = surfaceKey(params.clientId, params.surfaceId);
    const { entry, recreated } = this.ensureSurfaceTexture(key, width, height);

    if (!recreated && params.incremental && params.copyRects.length > 0) {
      let maxW = 0;
      let maxH = 0;
      for (const cr of params.copyRects) {
        if (cr.w > maxW) maxW = cr.w;
        if (cr.h > maxH) maxH = cr.h;
      }
      if (maxW > 0 && maxH > 0) {
        const scratch = this.ensureScratchTexture(maxW, maxH);
        for (const cr of params.copyRects) {
          if (
            cr.w <= 0 ||
            cr.h <= 0 ||
            cr.src_x + cr.w > width ||
            cr.src_y + cr.h > height ||
            cr.dst_x + cr.w > width ||
            cr.dst_y + cr.h > height
          ) {
            continue;
          }
          // Stage surface -> scratch, then scratch -> surface to handle
          // overlapping source/destination rects cleanly.
          gl.bindFramebuffer(gl.READ_FRAMEBUFFER, this.readFbo);
          gl.framebufferTexture2D(
            gl.READ_FRAMEBUFFER,
            gl.COLOR_ATTACHMENT0,
            gl.TEXTURE_2D,
            entry.texture,
            0,
          );
          gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, this.drawFbo);
          gl.framebufferTexture2D(
            gl.DRAW_FRAMEBUFFER,
            gl.COLOR_ATTACHMENT0,
            gl.TEXTURE_2D,
            scratch,
            0,
          );
          gl.blitFramebuffer(
            cr.src_x,
            cr.src_y,
            cr.src_x + cr.w,
            cr.src_y + cr.h,
            0,
            0,
            cr.w,
            cr.h,
            gl.COLOR_BUFFER_BIT,
            gl.NEAREST,
          );

          gl.framebufferTexture2D(
            gl.READ_FRAMEBUFFER,
            gl.COLOR_ATTACHMENT0,
            gl.TEXTURE_2D,
            scratch,
            0,
          );
          gl.framebufferTexture2D(
            gl.DRAW_FRAMEBUFFER,
            gl.COLOR_ATTACHMENT0,
            gl.TEXTURE_2D,
            entry.texture,
            0,
          );
          gl.blitFramebuffer(
            0,
            0,
            cr.w,
            cr.h,
            cr.dst_x,
            cr.dst_y,
            cr.dst_x + cr.w,
            cr.dst_y + cr.h,
            gl.COLOR_BUFFER_BIT,
            gl.NEAREST,
          );
        }
        gl.bindFramebuffer(gl.READ_FRAMEBUFFER, null);
        gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, null);
      }
    }

    const rects: readonly ActionTileRect[] =
      !recreated && params.incremental
        ? params.dirtyRects
        : [{ x: 0, y: 0, w: width, h: height }];

    gl.bindTexture(gl.TEXTURE_2D, entry.texture);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
    gl.pixelStorei(gl.UNPACK_ROW_LENGTH, stride >>> 2);
    for (const rawRect of rects) {
      const rect = clampRect(rawRect.x, rawRect.y, rawRect.w, rawRect.h, width, height);
      if (!rect) continue;
      gl.pixelStorei(gl.UNPACK_SKIP_PIXELS, rect.x);
      gl.pixelStorei(gl.UNPACK_SKIP_ROWS, rect.y);
      gl.texSubImage2D(
        gl.TEXTURE_2D,
        0,
        rect.x,
        rect.y,
        rect.w,
        rect.h,
        gl.RGBA,
        gl.UNSIGNED_BYTE,
        pixels,
      );
    }
    gl.pixelStorei(gl.UNPACK_ROW_LENGTH, 0);
    gl.pixelStorei(gl.UNPACK_SKIP_PIXELS, 0);
    gl.pixelStorei(gl.UNPACK_SKIP_ROWS, 0);
    gl.bindTexture(gl.TEXTURE_2D, null);
  }

  uploadVideoFrame(params: VideoFrameUploadParams): void {
    const {
      clientId,
      surfaceId,
      surfaceWidth,
      surfaceHeight,
      dstX,
      dstY,
      dstWidth,
      dstHeight,
      frame,
    } = params;
    if (surfaceWidth <= 0 || surfaceHeight <= 0 || dstWidth <= 0 || dstHeight <= 0) {
      return;
    }
    const clamped = clampRect(dstX, dstY, dstWidth, dstHeight, surfaceWidth, surfaceHeight);
    if (!clamped) {
      return;
    }
    const gl = this.gl;
    const key = surfaceKey(clientId, surfaceId);
    const { entry } = this.ensureSurfaceTexture(key, surfaceWidth, surfaceHeight);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.videoUploadTex);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, 0);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, frame);

    gl.bindFramebuffer(gl.FRAMEBUFFER, this.drawFbo);
    gl.framebufferTexture2D(
      gl.FRAMEBUFFER,
      gl.COLOR_ATTACHMENT0,
      gl.TEXTURE_2D,
      entry.texture,
      0,
    );
    gl.disable(gl.BLEND);
    gl.viewport(clamped.x, clamped.y, clamped.w, clamped.h);
    gl.useProgram(this.videoProgram);
    gl.uniform1i(this.videoSrcLoc, 0);
    gl.bindVertexArray(this.vao);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    gl.bindVertexArray(null);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.bindTexture(gl.TEXTURE_2D, null);
  }

  removeSurface(clientId: string, surfaceId: string): void {
    const key = surfaceKey(clientId, surfaceId);
    const entry = this.surfaces.get(key);
    if (entry) {
      this.gl.deleteTexture(entry.texture);
      this.surfaces.delete(key);
    }
  }

  clearSurfaces(): void {
    for (const entry of this.surfaces.values()) {
      this.gl.deleteTexture(entry.texture);
    }
    this.surfaces.clear();
  }

  renderScene(
    layers: readonly CompositeLayer[],
    cssWidth: number,
    cssHeight: number,
    dpr: number,
  ): void {
    const gl = this.gl;
    const physW = Math.max(1, Math.round(cssWidth * dpr));
    const physH = Math.max(1, Math.round(cssHeight * dpr));
    if (this.canvas.width !== physW || this.canvas.height !== physH) {
      this.canvas.width = physW;
      this.canvas.height = physH;
    }

    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, physW, physH);
    gl.clearColor(0.055, 0.065, 0.085, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT);

    if (layers.length === 0) {
      return;
    }

    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.useProgram(this.compositeProgram);
    gl.activeTexture(gl.TEXTURE0);
    gl.uniform1i(this.texLoc, 0);
    gl.bindVertexArray(this.vao);

    const safeW = Math.max(1, cssWidth);
    const safeH = Math.max(1, cssHeight);
    for (const layer of layers) {
      const entry = this.surfaces.get(
        surfaceKey(layer.client_id, layer.surface_id),
      );
      if (!entry || layer.width <= 0 || layer.height <= 0) {
        continue;
      }
      const x0 = (layer.x / safeW) * 2 - 1;
      const x1 = ((layer.x + layer.width) / safeW) * 2 - 1;
      const y0 = 1 - (layer.y / safeH) * 2;
      const y1 = 1 - ((layer.y + layer.height) / safeH) * 2;

      gl.bindTexture(gl.TEXTURE_2D, entry.texture);
      gl.uniform4f(this.rectLoc, x0, y0, x1, y1);
      gl.uniform1f(this.alphaLoc, layer.alpha);
      gl.uniform1f(this.opaqueLoc, layer.opaque ? 1.0 : 0.0);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    }

    gl.bindVertexArray(null);
    gl.bindTexture(gl.TEXTURE_2D, null);
    gl.disable(gl.BLEND);
  }

  dispose(): void {
    const gl = this.gl;
    for (const entry of this.surfaces.values()) {
      gl.deleteTexture(entry.texture);
    }
    this.surfaces.clear();
    if (this.scratchTex) {
      gl.deleteTexture(this.scratchTex);
      this.scratchTex = null;
    }
    gl.deleteTexture(this.videoUploadTex);
    gl.deleteFramebuffer(this.readFbo);
    gl.deleteFramebuffer(this.drawFbo);
    gl.deleteProgram(this.compositeProgram);
    gl.deleteProgram(this.videoProgram);
    gl.deleteVertexArray(this.vao);
  }
}

/**
 * Creates a [`DisplayRenderer`], preferring WebGPU (`bgra8unorm`) when
 * available and falling back cleanly to WebGL2 (`.bgra` shader swizzle).
 */
export async function createDisplayRenderer(
  canvas: HTMLCanvasElement,
  preferWebGpu: boolean,
): Promise<DisplayRenderer> {
  if (preferWebGpu) {
    const gpu = await WebGpuRenderer.tryCreate(canvas);
    if (gpu) {
      return gpu;
    }
  }
  const gl2 = WebGl2Renderer.tryCreate(canvas);
  if (gl2) {
    return gl2;
  }
  throw new Error("Neither WebGPU nor WebGL2 is available in this browser.");
}

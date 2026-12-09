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

// Minimal ambient type definitions for WebGPU and the Chromium Keyboard Lock
// API so strict TypeScript compilation requires zero external npm packages.

interface KeyboardLockApi {
  lock(keyCodes?: readonly string[]): Promise<void>;
  unlock(): void;
}

interface Navigator {
  readonly gpu?: GPU;
  readonly keyboard?: KeyboardLockApi;
}

type GPUTextureFormat = "bgra8unorm" | "rgba8unorm" | string;

interface GPU {
  requestAdapter(options?: { powerPreference?: "low-power" | "high-performance" }): Promise<GPUAdapter | null>;
  getPreferredCanvasFormat(): GPUTextureFormat;
}

interface GPUAdapter {
  requestDevice(): Promise<GPUDevice>;
}

interface GPUExtent3DDict {
  width: number;
  height?: number;
  depthOrArrayLayers?: number;
}

interface GPUOrigin3DDict {
  x?: number;
  y?: number;
  z?: number;
}

interface GPUOrigin2DDict {
  x?: number;
  y?: number;
}

interface GPUTexture {
  readonly width: number;
  readonly height: number;
  createView(): GPUTextureView;
  destroy(): void;
}

interface GPUTextureView {}
interface GPUSampler {}
interface GPUShaderModule {}
interface GPURenderPipeline {}
interface GPUBindGroupLayout {}
interface GPUBindGroup {}
interface GPUCommandBuffer {}

interface GPUBuffer {
  destroy(): void;
}

interface GPUQueue {
  submit(commandBuffers: readonly GPUCommandBuffer[]): void;
  writeBuffer(
    buffer: GPUBuffer,
    bufferOffset: number,
    data: AllowSharedBufferSource,
    dataOffset?: number,
    size?: number,
  ): void;
  writeTexture(
    destination: {
      texture: GPUTexture;
      mipLevel?: number;
      origin?: GPUOrigin3DDict;
    },
    data: AllowSharedBufferSource,
    dataLayout: {
      offset?: number;
      bytesPerRow?: number;
      rowsPerImage?: number;
    },
    size: GPUExtent3DDict,
  ): void;
  copyExternalImageToTexture(
    source: {
      source: ImageBitmap | HTMLCanvasElement | OffscreenCanvas | VideoFrame;
      origin?: GPUOrigin2DDict;
      flipY?: boolean;
    },
    destination: {
      texture: GPUTexture;
      mipLevel?: number;
      origin?: GPUOrigin3DDict;
      premultipliedAlpha?: boolean;
    },
    copySize: GPUExtent3DDict,
  ): void;
}

interface GPURenderPassEncoder {
  setPipeline(pipeline: GPURenderPipeline): void;
  setBindGroup(index: number, bindGroup: GPUBindGroup): void;
  setVertexBuffer(slot: number, buffer: GPUBuffer, offset?: number, size?: number): void;
  setViewport(
    x: number,
    y: number,
    width: number,
    height: number,
    minDepth: number,
    maxDepth: number,
  ): void;
  setScissorRect(x: number, y: number, width: number, height: number): void;
  draw(vertexCount: number, instanceCount?: number, firstVertex?: number, firstInstance?: number): void;
  end(): void;
}

interface GPUCommandEncoder {
  copyTextureToTexture(
    source: { texture: GPUTexture; mipLevel?: number; origin?: GPUOrigin3DDict },
    destination: { texture: GPUTexture; mipLevel?: number; origin?: GPUOrigin3DDict },
    copySize: GPUExtent3DDict,
  ): void;
  beginRenderPass(descriptor: {
    colorAttachments: readonly {
      view: GPUTextureView;
      clearValue?: { r: number; g: number; b: number; a: number };
      loadOp: "clear" | "load";
      storeOp: "store" | "discard";
    }[];
  }): GPURenderPassEncoder;
  finish(): GPUCommandBuffer;
}

interface GPUDevice {
  readonly queue: GPUQueue;
  readonly lost: Promise<{ reason: string; message: string }>;
  createTexture(descriptor: {
    size: GPUExtent3DDict;
    format: GPUTextureFormat;
    usage: number;
  }): GPUTexture;
  createBuffer(descriptor: {
    size: number;
    usage: number;
  }): GPUBuffer;
  createSampler(descriptor?: {
    magFilter?: "nearest" | "linear";
    minFilter?: "nearest" | "linear";
  }): GPUSampler;
  createShaderModule(descriptor: { code: string }): GPUShaderModule;
  createBindGroupLayout(descriptor: {
    entries: readonly {
      binding: number;
      visibility: number;
      sampler?: { type?: "filtering" | "non-filtering" | "comparison" };
      texture?: { sampleType?: "float" | "unfilterable-float" };
      buffer?: { type?: "uniform" | "storage" | "read-only-storage" };
    }[];
  }): GPUBindGroupLayout;
  createPipelineLayout(descriptor: {
    bindGroupLayouts: readonly GPUBindGroupLayout[];
  }): object;
  createRenderPipeline(descriptor: {
    layout: "auto" | object;
    vertex: {
      module: GPUShaderModule;
      entryPoint: string;
      buffers?: readonly {
        arrayStride: number;
        stepMode?: "vertex" | "instance";
        attributes: readonly {
          format: string;
          offset: number;
          shaderLocation: number;
        }[];
      }[];
    };
    fragment: {
      module: GPUShaderModule;
      entryPoint: string;
      targets: readonly {
        format: GPUTextureFormat;
        blend?: {
          color: { srcFactor: string; dstFactor: string; operation?: string };
          alpha: { srcFactor: string; dstFactor: string; operation?: string };
        };
      }[];
    };
    primitive?: {
      topology?: "triangle-list" | "triangle-strip";
    };
  }): GPURenderPipeline;
  createBindGroup(descriptor: {
    layout: GPUBindGroupLayout;
    entries: readonly {
      binding: number;
      resource: GPUSampler | GPUTextureView | { buffer: GPUBuffer };
    }[];
  }): GPUBindGroup;
  createCommandEncoder(): GPUCommandEncoder;
  destroy(): void;
}

interface GPUCanvasContext {
  configure(configuration: {
    device: GPUDevice;
    format: GPUTextureFormat;
    alphaMode?: "opaque" | "premultiplied";
    usage?: number;
  }): void;
  getCurrentTexture(): GPUTexture;
  unconfigure(): void;
}

declare const GPUTextureUsage: {
  readonly COPY_SRC: number;
  readonly COPY_DST: number;
  readonly TEXTURE_BINDING: number;
  readonly STORAGE_BINDING: number;
  readonly RENDER_ATTACHMENT: number;
};

declare const GPUBufferUsage: {
  readonly VERTEX: number;
  readonly UNIFORM: number;
  readonly COPY_DST: number;
};

declare const GPUShaderStage: {
  readonly VERTEX: number;
  readonly FRAGMENT: number;
};

interface HTMLCanvasElement {
  getContext(contextId: "webgpu"): GPUCanvasContext | null;
}

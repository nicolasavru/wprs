// Minimal ambient TypeScript declarations for WebGPU, WebCodecs, and modern
// DOM APIs used by wprsc-web so strict `tsc` compiles with zero third-party
// `@types/*` npm packages.

interface GPUAdapter {
  readonly features?: ReadonlySet<string>;
  readonly limits?: Record<string, number>;
  requestDevice(descriptor?: {
    requiredFeatures?: string[];
  }): Promise<GPUDevice>;
}

interface GPUDevice {
  readonly queue: GPUQueue;
  readonly lost: Promise<{ reason?: string; message: string }>;
  readonly features?: ReadonlySet<string>;
  createShaderModule(desc: { code: string }): GPUShaderModule;
  createRenderPipeline(desc: unknown): GPURenderPipeline;
  createComputePipeline?(desc: unknown): GPUComputePipeline;
  createSampler(desc?: unknown): GPUSampler;
  createTexture(desc: GPUTextureDescriptor): GPUTexture;
  createBuffer(desc: {
    size: number;
    usage: number;
    mappedAtCreation?: boolean;
  }): GPUBuffer;
  createBindGroup(desc: unknown): GPUBindGroup;
  createCommandEncoder(): GPUCommandEncoder;
  importExternalTexture(desc: { source: VideoFrame; colorSpace?: "srgb" | "display-p3" }): GPUExternalTexture;
  destroy(): void;
}

interface GPUQueue {
  writeTexture(
    destination: {
      texture: GPUTexture;
      origin?: { x?: number; y?: number; z?: number };
    },
    data: ArrayBufferView | ArrayBuffer,
    dataLayout: {
      offset?: number;
      bytesPerRow?: number;
      rowsPerImage?: number;
    },
    size: {
      width: number;
      height: number;
      depthOrArrayLayers?: number;
    },
  ): void;
  writeBuffer(
    buffer: GPUBuffer,
    bufferOffset: number,
    data: ArrayBufferView | ArrayBuffer,
    dataOffset?: number,
    size?: number,
  ): void;
  copyExternalImageToTexture(
    source: { source: VideoFrame | HTMLCanvasElement; origin?: { x?: number; y?: number } },
    destination: { texture: GPUTexture; origin?: { x?: number; y?: number; z?: number } },
    copySize: { width: number; height: number; depthOrArrayLayers?: number },
  ): void;
  submit(commandBuffers: GPUCommandBuffer[]): void;
}

interface GPUTextureDescriptor {
  size: { width: number; height: number; depthOrArrayLayers?: number };
  format: string;
  usage: number;
  dimension?: "2d";
}

interface GPUTexture {
  createView(desc?: unknown): GPUTextureView;
  destroy(): void;
}

interface GPUTextureView {}
interface GPUExternalTexture {}
interface GPUSampler {}
interface GPUShaderModule {}
interface GPURenderPipeline {
  getBindGroupLayout(index: number): unknown;
}
interface GPUComputePipeline {
  getBindGroupLayout(index: number): unknown;
}
interface GPUBuffer {
  destroy(): void;
}
interface GPUBindGroup {}
interface GPUCommandBuffer {}

interface GPUCommandEncoder {
  beginRenderPass(desc: unknown): GPURenderPassEncoder;
  beginComputePass?(): GPUComputePassEncoder;
  copyTextureToTexture(
    source: { texture: GPUTexture; origin?: { x?: number; y?: number; z?: number } },
    destination: { texture: GPUTexture; origin?: { x?: number; y?: number; z?: number } },
    copySize: { width: number; height: number; depthOrArrayLayers?: number },
  ): void;
  finish(): GPUCommandBuffer;
}

interface GPURenderPassEncoder {
  setPipeline(pipeline: GPURenderPipeline): void;
  setBindGroup(index: number, bindGroup: GPUBindGroup): void;
  draw(vertexCount: number, instanceCount?: number, firstVertex?: number, firstInstance?: number): void;
  end(): void;
}

interface GPUComputePassEncoder {
  setPipeline(pipeline: GPUComputePipeline): void;
  setBindGroup(index: number, bindGroup: GPUBindGroup): void;
  dispatchWorkgroups(x: number, y?: number, z?: number): void;
  end(): void;
}

interface GPUCanvasContext {
  configure(config: {
    device: GPUDevice;
    format: string;
    alphaMode?: "opaque" | "premultiplied";
    colorSpace?: "srgb" | "display-p3";
  }): void;
  getCurrentTexture(): GPUTexture;
  unconfigure(): void;
}

interface GPU {
  requestAdapter(options?: { powerPreference?: "low-power" | "high-performance" }): Promise<GPUAdapter | null>;
  getPreferredCanvasFormat(): string;
}

declare var GPUTextureUsage: {
  readonly COPY_SRC: number;
  readonly COPY_DST: number;
  readonly TEXTURE_BINDING: number;
  readonly STORAGE_BINDING: number;
  readonly RENDER_ATTACHMENT: number;
};

declare var GPUBufferUsage: {
  readonly COPY_DST: number;
  readonly UNIFORM: number;
  readonly STORAGE: number;
};

interface Navigator {
  readonly gpu?: GPU;
}

interface Element {
  requestPointerLock(options?: { unadjustedMovement?: boolean }): Promise<void> | void;
}

interface VideoDecoderConfig {
  avc?: { format: "annexb" | "avc" };
  hevc?: { format: "annexb" | "hevc" };
}

declare class AudioWorkletProcessor {
  readonly port: MessagePort;
  constructor(options?: unknown);
  process(
    inputs: Float32Array[][],
    outputs: Float32Array[][],
    parameters: Record<string, Float32Array>,
  ): boolean;
}

declare function registerProcessor(
  name: string,
  processorCtor: new (options?: unknown) => AudioWorkletProcessor,
): void;

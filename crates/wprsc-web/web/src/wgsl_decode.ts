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

/**
 * WebGPU VRAM L1 binary command stream parser (`62.3.3` Stage 1) and
 * `bgra8unorm-storage` WGSL direct-write compute pipelines (`62.3.3` Stage 2)
 * for `Solid`, `Palette` (`1/2/4/8` bpp), and opaque non-split `BandRepRow`.
 */

export const VRAM_L1_ARRAYS = 4;
export const VRAM_L1_LAYERS_PER_ARRAY = 256;
export const VRAM_L1_SLOTS = VRAM_L1_ARRAYS * VRAM_L1_LAYERS_PER_ARRAY;

export const VRAM_CMD_MAGIC = 0x4d415256; // "VRAM" little-endian

export const CMD_COPY_RECT = 1;
export const CMD_COPY_FROM_L1 = 2;
export const CMD_UPLOAD_CPU_TILE = 3;
export const CMD_PROMOTE_TO_L1 = 4;
export const CMD_WGSL_SOLID = 5;
export const CMD_WGSL_PALETTE = 6;
export const CMD_WGSL_BAND_REPROW = 7;

const GPU_OFFSET_ALIGN = 256;

export type VramCommand =
  | {
      op: typeof CMD_COPY_RECT;
      srcX: number;
      srcY: number;
      dstX: number;
      dstY: number;
      w: number;
      h: number;
    }
  | {
      op: typeof CMD_COPY_FROM_L1;
      atlasSlot: number;
      srcX: number;
      srcY: number;
      dstX: number;
      dstY: number;
      w: number;
      h: number;
    }
  | {
      op: typeof CMD_UPLOAD_CPU_TILE;
      dstX: number;
      dstY: number;
      w: number;
      h: number;
      pixels: Uint8Array;
    }
  | {
      op: typeof CMD_PROMOTE_TO_L1;
      atlasSlot: number;
      srcX: number;
      srcY: number;
      w: number;
      h: number;
    }
  | {
      op: typeof CMD_WGSL_SOLID;
      bgra: readonly [number, number, number, number];
      dstX: number;
      dstY: number;
      w: number;
      h: number;
    }
  | {
      op: typeof CMD_WGSL_PALETTE;
      bpp: 1 | 2 | 4 | 8;
      dstX: number;
      dstY: number;
      w: number;
      h: number;
      palCount: number;
      paletteBgra: Uint8Array;
      packedIndices: Uint8Array;
    }
  | {
      op: typeof CMD_WGSL_BAND_REPROW;
      subBg: boolean;
      solidRgb: readonly [number, number, number];
      dstX: number;
      dstY: number;
      w: number;
      h: number;
      nBands: number;
      rowDescBytes: Uint8Array;
      bandHeaderBytes: Uint8Array;
      colRankBytes: Uint8Array;
      streamBytes: Uint8Array;
    };

/**
 * Parses a binary VRAM command stream emitted by `wprsc_web::vram_l1::VramCmdEncoder`.
 */
export function parseVramCommandStream(bytes: Uint8Array): VramCommand[] {
  if (bytes.byteLength < 8) {
    throw new Error(`Truncated VRAM command stream header (${bytes.byteLength} bytes).`);
  }
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const magic = dv.getUint32(0, true);
  if (magic !== VRAM_CMD_MAGIC) {
    throw new Error(`Invalid VRAM command stream magic 0x${magic.toString(16)}.`);
  }
  const count = dv.getUint32(4, true);
  const out: VramCommand[] = [];
  let pos = 8;

  for (let i = 0; i < count; i++) {
    if (pos >= bytes.byteLength) {
      throw new Error(`Truncated VRAM command ${i}/${count}.`);
    }
    const op = bytes[pos]!;
    switch (op) {
      case CMD_COPY_RECT: {
        if (bytes.byteLength - pos < 16) {
          throw new Error("Truncated CMD_COPY_RECT.");
        }
        out.push({
          op: CMD_COPY_RECT,
          srcX: dv.getUint16(pos + 4, true),
          srcY: dv.getUint16(pos + 6, true),
          dstX: dv.getUint16(pos + 8, true),
          dstY: dv.getUint16(pos + 10, true),
          w: dv.getUint16(pos + 12, true),
          h: dv.getUint16(pos + 14, true),
        });
        pos += 16;
        break;
      }
      case CMD_COPY_FROM_L1: {
        if (bytes.byteLength - pos < 16) {
          throw new Error("Truncated CMD_COPY_FROM_L1.");
        }
        out.push({
          op: CMD_COPY_FROM_L1,
          atlasSlot: dv.getUint16(pos + 2, true),
          srcX: dv.getUint16(pos + 4, true),
          srcY: dv.getUint16(pos + 6, true),
          dstX: dv.getUint16(pos + 8, true),
          dstY: dv.getUint16(pos + 10, true),
          w: dv.getUint16(pos + 12, true),
          h: dv.getUint16(pos + 14, true),
        });
        pos += 16;
        break;
      }
      case CMD_UPLOAD_CPU_TILE: {
        if (bytes.byteLength - pos < 16) {
          throw new Error("Truncated CMD_UPLOAD_CPU_TILE header.");
        }
        const dstX = dv.getUint16(pos + 4, true);
        const dstY = dv.getUint16(pos + 6, true);
        const w = dv.getUint16(pos + 8, true);
        const h = dv.getUint16(pos + 10, true);
        const byteLen = dv.getUint32(pos + 12, true);
        pos += 16;
        if (bytes.byteLength - pos < byteLen) {
          throw new Error("Truncated CMD_UPLOAD_CPU_TILE pixel payload.");
        }
        out.push({
          op: CMD_UPLOAD_CPU_TILE,
          dstX,
          dstY,
          w,
          h,
          pixels: bytes.subarray(pos, pos + byteLen),
        });
        pos += byteLen;
        break;
      }
      case CMD_PROMOTE_TO_L1: {
        if (bytes.byteLength - pos < 12) {
          throw new Error("Truncated CMD_PROMOTE_TO_L1.");
        }
        out.push({
          op: CMD_PROMOTE_TO_L1,
          atlasSlot: dv.getUint16(pos + 2, true),
          srcX: dv.getUint16(pos + 4, true),
          srcY: dv.getUint16(pos + 6, true),
          w: dv.getUint16(pos + 8, true),
          h: dv.getUint16(pos + 10, true),
        });
        pos += 12;
        break;
      }
      case CMD_WGSL_SOLID: {
        if (bytes.byteLength - pos < 16) {
          throw new Error("Truncated CMD_WGSL_SOLID.");
        }
        out.push({
          op: CMD_WGSL_SOLID,
          bgra: [bytes[pos + 4]!, bytes[pos + 5]!, bytes[pos + 6]!, bytes[pos + 7]!],
          dstX: dv.getUint16(pos + 8, true),
          dstY: dv.getUint16(pos + 10, true),
          w: dv.getUint16(pos + 12, true),
          h: dv.getUint16(pos + 14, true),
        });
        pos += 16;
        break;
      }
      case CMD_WGSL_PALETTE: {
        if (bytes.byteLength - pos < 20) {
          throw new Error("Truncated CMD_WGSL_PALETTE header.");
        }
        const bpp = bytes[pos + 1]!;
        if (bpp !== 1 && bpp !== 2 && bpp !== 4 && bpp !== 8) {
          throw new Error(`Invalid CMD_WGSL_PALETTE bpp ${bpp}.`);
        }
        const dstX = dv.getUint16(pos + 4, true);
        const dstY = dv.getUint16(pos + 6, true);
        const w = dv.getUint16(pos + 8, true);
        const h = dv.getUint16(pos + 10, true);
        const palCount = dv.getUint16(pos + 12, true);
        const idxLen = dv.getUint32(pos + 16, true);
        pos += 20;
        const palBytesLen = palCount * 4;
        if (bytes.byteLength - pos < palBytesLen + idxLen) {
          throw new Error("Truncated CMD_WGSL_PALETTE payload.");
        }
        const paletteBgra = bytes.subarray(pos, pos + palBytesLen);
        pos += palBytesLen;
        const packedIndices = bytes.subarray(pos, pos + idxLen);
        pos += idxLen;
        out.push({
          op: CMD_WGSL_PALETTE,
          bpp,
          dstX,
          dstY,
          w,
          h,
          palCount,
          paletteBgra,
          packedIndices,
        });
        break;
      }
      case CMD_WGSL_BAND_REPROW: {
        if (bytes.byteLength - pos < 28) {
          throw new Error("Truncated CMD_WGSL_BAND_REPROW header.");
        }
        const subBg = bytes[pos + 1]! !== 0;
        const solidRgb: readonly [number, number, number] = [
          bytes[pos + 4]!,
          bytes[pos + 5]!,
          bytes[pos + 6]!,
        ];
        const dstX = dv.getUint16(pos + 8, true);
        const dstY = dv.getUint16(pos + 10, true);
        const w = dv.getUint16(pos + 12, true);
        const h = dv.getUint16(pos + 14, true);
        const nBands = dv.getUint16(pos + 16, true);
        const colRanksLen = dv.getUint32(pos + 20, true);
        const streamLen = dv.getUint32(pos + 24, true);
        pos += 28;

        const rowDescLen = h * 4;
        const bandHdrLen = nBands * 16;
        const colRankByteLen = colRanksLen * 2;
        if (bytes.byteLength - pos < rowDescLen + bandHdrLen + colRankByteLen + streamLen) {
          throw new Error("Truncated CMD_WGSL_BAND_REPROW payload.");
        }
        const rowDescBytes = bytes.subarray(pos, pos + rowDescLen);
        pos += rowDescLen;
        const bandHeaderBytes = bytes.subarray(pos, pos + bandHdrLen);
        pos += bandHdrLen;
        const colRankBytes = bytes.subarray(pos, pos + colRankByteLen);
        pos += colRankByteLen;
        const streamBytes = bytes.subarray(pos, pos + streamLen);
        pos += streamLen;
        out.push({
          op: CMD_WGSL_BAND_REPROW,
          subBg,
          solidRgb,
          dstX,
          dstY,
          w,
          h,
          nBands,
          rowDescBytes,
          bandHeaderBytes,
          colRankBytes,
          streamBytes,
        });
        break;
      }
      default:
        throw new Error(`Unknown VRAM command opcode ${op}.`);
    }
  }

  if (pos !== bytes.byteLength) {
    throw new Error(`Trailing ${bytes.byteLength - pos} bytes in VRAM command stream.`);
  }
  return out;
}

// ============================================================================
// WGSL Direct-Write Compute Shaders (`bgra8unorm-storage`, 62.3.3 Stage 2)
// ============================================================================

export const WGSL_SOLID_SHADER = /* wgsl */ `
struct SolidParams {
  rect: vec4<u32>,    // dstX, dstY, width, height
  color: vec4<f32>,   // r, g, b, a in [0, 1]
};

@group(0) @binding(0) var<uniform> params: SolidParams;
@group(0) @binding(1) var dstTex: texture_storage_2d<bgra8unorm, write>;

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.rect.z || gid.y >= params.rect.w) {
    return;
  }
  let coord = vec2<i32>(i32(params.rect.x + gid.x), i32(params.rect.y + gid.y));
  textureStore(dstTex, coord, params.color);
}
`;

export const WGSL_PALETTE_SHADER = /* wgsl */ `
struct PaletteParams {
  rect: vec4<u32>,    // dstX, dstY, width, height
  meta: vec4<u32>,    // bpp, palCount, 0, 0
};

@group(0) @binding(0) var<uniform> params: PaletteParams;
@group(0) @binding(1) var<storage, read> palette: array<u32>;
@group(0) @binding(2) var<storage, read> packedIdx: array<u32>;
@group(0) @binding(3) var dstTex: texture_storage_2d<bgra8unorm, write>;

fn readByte(byteOff: u32) -> u32 {
  return (packedIdx[byteOff >> 2u] >> ((byteOff & 3u) * 8u)) & 0xFFu;
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.rect.z || gid.y >= params.rect.w) {
    return;
  }
  let px = gid.y * params.rect.z + gid.x;
  let bpp = params.meta.x;
  var idx: u32 = 0u;
  if (bpp == 1u) {
    idx = (readByte(px >> 3u) >> (px & 7u)) & 1u;
  } else if (bpp == 2u) {
    idx = (readByte(px >> 2u) >> ((px & 3u) * 2u)) & 3u;
  } else if (bpp == 4u) {
    idx = (readByte(px >> 1u) >> ((px & 1u) * 4u)) & 15u;
  } else {
    idx = readByte(px);
  }
  let bgra = palette[idx];
  let b = f32(bgra & 0xFFu) / 255.0;
  let g = f32((bgra >> 8u) & 0xFFu) / 255.0;
  let r = f32((bgra >> 16u) & 0xFFu) / 255.0;
  let a = f32((bgra >> 24u) & 0xFFu) / 255.0;
  let coord = vec2<i32>(i32(params.rect.x + gid.x), i32(params.rect.y + gid.y));
  textureStore(dstTex, coord, vec4<f32>(r, g, b, a));
}
`;

export const WGSL_BAND_REPROW_SHADER = /* wgsl */ `
struct BandRepRowParams {
  rect: vec4<u32>,    // dstX, dstY, width, height
  bg: vec4<u32>,      // subBg (0/1), dictSg0, dictSg1, dictSg2
};

@group(0) @binding(0) var<uniform> params: BandRepRowParams;
@group(0) @binding(1) var<storage, read> rowDesc: array<u32>;
@group(0) @binding(2) var<storage, read> bandHeaders: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> colRanksPacked: array<u32>;
@group(0) @binding(4) var<storage, read> streamPacked: array<u32>;
@group(0) @binding(5) var dstTex: texture_storage_2d<bgra8unorm, write>;

fn readStreamByte(byteOff: u32) -> u32 {
  return (streamPacked[byteOff >> 2u] >> ((byteOff & 3u) * 8u)) & 0xFFu;
}

fn readStreamTriple(byteOff: u32) -> vec3<u32> {
  return vec3<u32>(
    readStreamByte(byteOff),
    readStreamByte(byteOff + 1u),
    readStreamByte(byteOff + 2u),
  );
}

fn readColRank(idx: u32) -> u32 {
  return (colRanksPacked[idx >> 1u] >> ((idx & 1u) * 16u)) & 0xFFFFu;
}

fn addMod256(a: vec3<u32>, b: vec3<u32>) -> vec3<u32> {
  return (a + b) & vec3<u32>(0xFFu);
}

fn subgreenInvToRgba(sg: vec3<u32>) -> vec4<f32> {
  let g = sg.y & 0xFFu;
  let b = (sg.x + g) & 0xFFu;
  let r = (sg.z + g) & 0xFFu;
  return vec4<f32>(f32(r) / 255.0, f32(g) / 255.0, f32(b) / 255.0, 1.0);
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.rect.z || gid.y >= params.rect.w) {
    return;
  }
  let subBg = params.bg.x != 0u;
  let dictSg = vec3<u32>(params.bg.y, params.bg.z, params.bg.w);
  let rd = rowDesc[gid.y];
  let mode = rd >> 30u;
  var outColor: vec4<f32>;

  if (mode == 0u || mode == 1u) {
    let off = (rd & 0x3FFFFFFFu) + gid.x * 3u;
    let t = readStreamTriple(off);
    let sg = select(t, addMod256(t, dictSg), subBg);
    outColor = subgreenInvToRgba(sg);
  } else {
    let bIdx = (rd >> 8u) & 0x003FFFFFu;
    let k = rd & 0xFFu;
    let hdr = bandHeaders[bIdx];
    let tmplOff = hdr.x;
    let colRankOff = hdr.y;
    let dataOff = hdr.z;
    let padH = hdr.w;

    var refSg = dictSg;
    if (tmplOff != 0xFFFFFFFFu) {
      let t = readStreamTriple(tmplOff + gid.x * 3u);
      refSg = select(t, addMod256(t, dictSg), subBg);
    }
    let rank = readColRank(colRankOff + gid.x);
    if (rank == 0xFFFFu) {
      outColor = subgreenInvToRgba(refSg);
    } else {
      let dOff = dataOff + (rank * padH + k) * 3u;
      let d = readStreamTriple(dOff);
      let addSg = select(refSg, dictSg, subBg);
      outColor = subgreenInvToRgba(addMod256(d, addSg));
    }
  }

  let coord = vec2<i32>(i32(params.rect.x + gid.x), i32(params.rect.y + gid.y));
  textureStore(dstTex, coord, outColor);
}
`;

// ============================================================================
// Pure CPU Reference Evaluators (for Node unit-testing bit-exact WGSL parity)
// ============================================================================

export function subgreenFwdRgb(b: number, g: number, r: number): readonly [number, number, number] {
  return [(b - g) & 0xff, g & 0xff, (r - g) & 0xff];
}

export function subgreenInvBgra(
  sg0: number,
  sg1: number,
  sg2: number,
): readonly [number, number, number, number] {
  const g = sg1 & 0xff;
  return [(sg0 + g) & 0xff, g, (sg2 + g) & 0xff, 0xff];
}

export function evalWgslSolidCpu(
  cmd: Extract<VramCommand, { op: typeof CMD_WGSL_SOLID }>,
  dstBgra: Uint8Array,
  surfaceW: number,
): void {
  const [b, g, r, a] = cmd.bgra;
  for (let ly = 0; ly < cmd.h; ly++) {
    for (let lx = 0; lx < cmd.w; lx++) {
      const off = ((cmd.dstY + ly) * surfaceW + (cmd.dstX + lx)) * 4;
      dstBgra[off] = b;
      dstBgra[off + 1] = g;
      dstBgra[off + 2] = r;
      dstBgra[off + 3] = a;
    }
  }
}

export function evalWgslPaletteCpu(
  cmd: Extract<VramCommand, { op: typeof CMD_WGSL_PALETTE }>,
  dstBgra: Uint8Array,
  surfaceW: number,
): void {
  const { bpp, w, h, dstX, dstY, paletteBgra, packedIndices } = cmd;
  for (let ly = 0; ly < h; ly++) {
    for (let lx = 0; lx < w; lx++) {
      const px = ly * w + lx;
      let idx = 0;
      if (bpp === 1) {
        idx = (packedIndices[px >> 3]! >> (px & 7)) & 1;
      } else if (bpp === 2) {
        idx = (packedIndices[px >> 2]! >> ((px & 3) * 2)) & 3;
      } else if (bpp === 4) {
        idx = (packedIndices[px >> 1]! >> ((px & 1) * 4)) & 15;
      } else {
        idx = packedIndices[px]!;
      }
      const pOff = idx * 4;
      const dOff = ((dstY + ly) * surfaceW + (dstX + lx)) * 4;
      dstBgra[dOff] = paletteBgra[pOff]!;
      dstBgra[dOff + 1] = paletteBgra[pOff + 1]!;
      dstBgra[dOff + 2] = paletteBgra[pOff + 2]!;
      dstBgra[dOff + 3] = paletteBgra[pOff + 3]!;
    }
  }
}

export function evalWgslBandRepRowCpu(
  cmd: Extract<VramCommand, { op: typeof CMD_WGSL_BAND_REPROW }>,
  dstBgra: Uint8Array,
  surfaceW: number,
): void {
  const rowDv = new DataView(
    cmd.rowDescBytes.buffer,
    cmd.rowDescBytes.byteOffset,
    cmd.rowDescBytes.byteLength,
  );
  const hdrDv = new DataView(
    cmd.bandHeaderBytes.buffer,
    cmd.bandHeaderBytes.byteOffset,
    cmd.bandHeaderBytes.byteLength,
  );
  const rankDv = new DataView(
    cmd.colRankBytes.buffer,
    cmd.colRankBytes.byteOffset,
    cmd.colRankBytes.byteLength,
  );
  const stream = cmd.streamBytes;
  const [dictSg0, dictSg1, dictSg2] = subgreenFwdRgb(
    cmd.solidRgb[0],
    cmd.solidRgb[1],
    cmd.solidRgb[2],
  );

  for (let ly = 0; ly < cmd.h; ly++) {
    const rd = rowDv.getUint32(ly * 4, true);
    const mode = rd >>> 30;
    for (let lx = 0; lx < cmd.w; lx++) {
      let bgra: readonly [number, number, number, number];
      if (mode === 0 || mode === 1) {
        const off = (rd & 0x3fffffff) + lx * 3;
        const t0 = stream[off]!;
        const t1 = stream[off + 1]!;
        const t2 = stream[off + 2]!;
        if (cmd.subBg) {
          bgra = subgreenInvBgra(
            (t0 + dictSg0) & 0xff,
            (t1 + dictSg1) & 0xff,
            (t2 + dictSg2) & 0xff,
          );
        } else {
          bgra = subgreenInvBgra(t0, t1, t2);
        }
      } else {
        const bIdx = (rd >>> 8) & 0x003fffff;
        const k = rd & 0xff;
        const tmplOff = hdrDv.getUint32(bIdx * 16, true);
        const colRankOff = hdrDv.getUint32(bIdx * 16 + 4, true);
        const dataOff = hdrDv.getUint32(bIdx * 16 + 8, true);
        const padH = hdrDv.getUint32(bIdx * 16 + 12, true);

        let ref0 = dictSg0;
        let ref1 = dictSg1;
        let ref2 = dictSg2;
        if (tmplOff !== 0xffffffff) {
          const o = tmplOff + lx * 3;
          const t0 = stream[o]!;
          const t1 = stream[o + 1]!;
          const t2 = stream[o + 2]!;
          if (cmd.subBg) {
            ref0 = (t0 + dictSg0) & 0xff;
            ref1 = (t1 + dictSg1) & 0xff;
            ref2 = (t2 + dictSg2) & 0xff;
          } else {
            ref0 = t0;
            ref1 = t1;
            ref2 = t2;
          }
        }
        const rank = rankDv.getUint16((colRankOff + lx) * 2, true);
        if (rank === 0xffff) {
          bgra = subgreenInvBgra(ref0, ref1, ref2);
        } else {
          const dOff = dataOff + (rank * padH + k) * 3;
          const d0 = stream[dOff]!;
          const d1 = stream[dOff + 1]!;
          const d2 = stream[dOff + 2]!;
          const a0 = cmd.subBg ? dictSg0 : ref0;
          const a1 = cmd.subBg ? dictSg1 : ref1;
          const a2 = cmd.subBg ? dictSg2 : ref2;
          bgra = subgreenInvBgra((d0 + a0) & 0xff, (d1 + a1) & 0xff, (d2 + a2) & 0xff);
        }
      }
      const dOff = ((cmd.dstY + ly) * surfaceW + (cmd.dstX + lx)) * 4;
      dstBgra[dOff] = bgra[0];
      dstBgra[dOff + 1] = bgra[1];
      dstBgra[dOff + 2] = bgra[2];
      dstBgra[dOff + 3] = bgra[3];
    }
  }
}

// ============================================================================
// WebGPU Compute Pipeline & Per-Frame Arena Manager
// ============================================================================

function alignUp(n: number, align: number): number {
  return (n + align - 1) & ~(align - 1);
}

class FrameBufferArena {
  private readonly device: GPUDevice;
  private readonly usage: number;
  private cpu = new Uint8Array(4096);
  private offset = 0;
  private gpu: GPUBuffer | null = null;
  private gpuCapacity = 0;

  constructor(device: GPUDevice, usage: number) {
    this.device = device;
    this.usage = usage;
  }

  reset(): void {
    this.offset = 0;
  }

  append(bytes: Uint8Array, minSize = 4): { offset: number; size: number } {
    const start = alignUp(this.offset, GPU_OFFSET_ALIGN);
    const paddedSize = Math.max(minSize, alignUp(bytes.byteLength, 4));
    const end = start + paddedSize;
    if (end > this.cpu.byteLength) {
      let nextCap = Math.max(4096, this.cpu.byteLength);
      while (nextCap < end) {
        nextCap *= 2;
      }
      const grown = new Uint8Array(nextCap);
      grown.set(this.cpu.subarray(0, this.offset));
      this.cpu = grown;
    }
    this.cpu.fill(0, start, end);
    this.cpu.set(bytes, start);
    this.offset = end;
    return { offset: start, size: paddedSize };
  }

  appendU32s(words: readonly number[]): { offset: number; size: number } {
    const bytes = new Uint8Array(words.length * 4);
    const dv = new DataView(bytes.buffer);
    for (let i = 0; i < words.length; i++) {
      dv.setUint32(i * 4, words[i]! >>> 0, true);
    }
    return this.append(bytes, bytes.byteLength);
  }

  /**
   * Ensures GPU backing buffer capacity and uploads staged bytes once before
   * `queue.submit`. Must be called before `createBindGroup` references the
   * buffer.
   */
  uploadAndGetBuffer(): GPUBuffer | null {
    if (this.offset === 0) {
      return this.gpu;
    }
    const need = alignUp(this.offset, GPU_OFFSET_ALIGN);
    if (!this.gpu || this.gpuCapacity < need) {
      this.gpu?.destroy();
      let nextCap = Math.max(4096, this.gpuCapacity || 4096);
      while (nextCap < need) {
        nextCap *= 2;
      }
      this.gpu = this.device.createBuffer({
        size: nextCap,
        usage: this.usage | GPUBufferUsage.COPY_DST,
      });
      this.gpuCapacity = nextCap;
    }
    this.device.queue.writeBuffer(this.gpu, 0, this.cpu.subarray(0, need));
    return this.gpu;
  }

  dispose(): void {
    this.gpu?.destroy();
    this.gpu = null;
    this.gpuCapacity = 0;
    this.offset = 0;
  }
}

interface StagedDispatch {
  kind: "solid" | "palette" | "band_reprow";
  wgX: number;
  wgY: number;
  uniformRange: { offset: number; size: number };
  storageRanges: ReadonlyArray<{ offset: number; size: number }>;
}

/**
 * Manages the three `bgra8unorm-storage` WGSL compute pipelines and stages all
 * per-frame WGSL tile dispatches into two reusable GPU arenas so multiple
 * compute dispatches execute safely within a single `GPUCommandEncoder`.
 */
export class WgslTileDecoder {
  private readonly device: GPUDevice;
  private readonly solidPipeline: GPUComputePipeline;
  private readonly palettePipeline: GPUComputePipeline;
  private readonly bandRepRowPipeline: GPUComputePipeline;
  private readonly uniformArena: FrameBufferArena;
  private readonly storageArena: FrameBufferArena;
  private readonly staged: StagedDispatch[] = [];

  private constructor(
    device: GPUDevice,
    solidPipeline: GPUComputePipeline,
    palettePipeline: GPUComputePipeline,
    bandRepRowPipeline: GPUComputePipeline,
  ) {
    this.device = device;
    this.solidPipeline = solidPipeline;
    this.palettePipeline = palettePipeline;
    this.bandRepRowPipeline = bandRepRowPipeline;
    this.uniformArena = new FrameBufferArena(device, GPUBufferUsage.UNIFORM);
    this.storageArena = new FrameBufferArena(device, GPUBufferUsage.STORAGE);
  }

  static tryCreate(device: GPUDevice): WgslTileDecoder | null {
    if (
      !device.features?.has("bgra8unorm-storage") ||
      typeof device.createComputePipeline !== "function"
    ) {
      return null;
    }
    try {
      const solidMod = device.createShaderModule({ code: WGSL_SOLID_SHADER });
      const solidPipeline = device.createComputePipeline({
        layout: "auto",
        compute: { module: solidMod, entryPoint: "main" },
      });
      const palMod = device.createShaderModule({ code: WGSL_PALETTE_SHADER });
      const palettePipeline = device.createComputePipeline({
        layout: "auto",
        compute: { module: palMod, entryPoint: "main" },
      });
      const bandMod = device.createShaderModule({ code: WGSL_BAND_REPROW_SHADER });
      const bandRepRowPipeline = device.createComputePipeline({
        layout: "auto",
        compute: { module: bandMod, entryPoint: "main" },
      });
      return new WgslTileDecoder(device, solidPipeline, palettePipeline, bandRepRowPipeline);
    } catch {
      return null;
    }
  }

  beginBatch(): void {
    this.uniformArena.reset();
    this.storageArena.reset();
    this.staged.length = 0;
  }

  stageSolid(cmd: Extract<VramCommand, { op: typeof CMD_WGSL_SOLID }>): void {
    const uBytes = new Uint8Array(32);
    const dv = new DataView(uBytes.buffer);
    dv.setUint32(0, cmd.dstX, true);
    dv.setUint32(4, cmd.dstY, true);
    dv.setUint32(8, cmd.w, true);
    dv.setUint32(12, cmd.h, true);
    dv.setFloat32(16, cmd.bgra[2] / 255, true);
    dv.setFloat32(20, cmd.bgra[1] / 255, true);
    dv.setFloat32(24, cmd.bgra[0] / 255, true);
    dv.setFloat32(28, cmd.bgra[3] / 255, true);
    const uniformRange = this.uniformArena.append(uBytes, 32);
    this.staged.push({
      kind: "solid",
      wgX: Math.ceil(cmd.w / 16),
      wgY: Math.ceil(cmd.h / 16),
      uniformRange,
      storageRanges: [],
    });
  }

  stagePalette(cmd: Extract<VramCommand, { op: typeof CMD_WGSL_PALETTE }>): void {
    const uniformRange = this.uniformArena.appendU32s([
      cmd.dstX,
      cmd.dstY,
      cmd.w,
      cmd.h,
      cmd.bpp,
      cmd.palCount,
      0,
      0,
    ]);
    const palRange = this.storageArena.append(cmd.paletteBgra, 4);
    const idxRange = this.storageArena.append(cmd.packedIndices, 4);
    this.staged.push({
      kind: "palette",
      wgX: Math.ceil(cmd.w / 16),
      wgY: Math.ceil(cmd.h / 16),
      uniformRange,
      storageRanges: [palRange, idxRange],
    });
  }

  stageBandRepRow(cmd: Extract<VramCommand, { op: typeof CMD_WGSL_BAND_REPROW }>): void {
    const [sg0, sg1, sg2] = subgreenFwdRgb(cmd.solidRgb[0], cmd.solidRgb[1], cmd.solidRgb[2]);
    const uniformRange = this.uniformArena.appendU32s([
      cmd.dstX,
      cmd.dstY,
      cmd.w,
      cmd.h,
      cmd.subBg ? 1 : 0,
      sg0,
      sg1,
      sg2,
    ]);
    const rowDescRange = this.storageArena.append(cmd.rowDescBytes, 4);
    const bandHdrRange = this.storageArena.append(cmd.bandHeaderBytes, 16);
    const colRankRange = this.storageArena.append(cmd.colRankBytes, 4);
    const streamRange = this.storageArena.append(cmd.streamBytes, 4);
    this.staged.push({
      kind: "band_reprow",
      wgX: Math.ceil(cmd.w / 16),
      wgY: Math.ceil(cmd.h / 16),
      uniformRange,
      storageRanges: [rowDescRange, bandHdrRange, colRankRange, streamRange],
    });
  }

  hasStaged(): boolean {
    return this.staged.length > 0;
  }

  /**
   * Uploads staged uniform/storage arenas and records all staged compute
   * dispatches targeting `dstStorageView` into `encoder`.
   */
  flushIntoEncoder(encoder: GPUCommandEncoder, dstStorageView: GPUTextureView): void {
    if (this.staged.length === 0 || typeof encoder.beginComputePass !== "function") {
      return;
    }
    const uBuf = this.uniformArena.uploadAndGetBuffer();
    const sBuf = this.storageArena.uploadAndGetBuffer();
    if (!uBuf) {
      return;
    }
    const pass = encoder.beginComputePass();
    for (const d of this.staged) {
      if (d.kind === "solid") {
        const bg = this.device.createBindGroup({
          layout: this.solidPipeline.getBindGroupLayout(0),
          entries: [
            {
              binding: 0,
              resource: {
                buffer: uBuf,
                offset: d.uniformRange.offset,
                size: d.uniformRange.size,
              },
            },
            { binding: 1, resource: dstStorageView },
          ],
        });
        pass.setPipeline(this.solidPipeline);
        pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(d.wgX, d.wgY);
      } else if (d.kind === "palette" && sBuf) {
        const bg = this.device.createBindGroup({
          layout: this.palettePipeline.getBindGroupLayout(0),
          entries: [
            {
              binding: 0,
              resource: {
                buffer: uBuf,
                offset: d.uniformRange.offset,
                size: d.uniformRange.size,
              },
            },
            {
              binding: 1,
              resource: {
                buffer: sBuf,
                offset: d.storageRanges[0]!.offset,
                size: d.storageRanges[0]!.size,
              },
            },
            {
              binding: 2,
              resource: {
                buffer: sBuf,
                offset: d.storageRanges[1]!.offset,
                size: d.storageRanges[1]!.size,
              },
            },
            { binding: 3, resource: dstStorageView },
          ],
        });
        pass.setPipeline(this.palettePipeline);
        pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(d.wgX, d.wgY);
      } else if (d.kind === "band_reprow" && sBuf) {
        const bg = this.device.createBindGroup({
          layout: this.bandRepRowPipeline.getBindGroupLayout(0),
          entries: [
            {
              binding: 0,
              resource: {
                buffer: uBuf,
                offset: d.uniformRange.offset,
                size: d.uniformRange.size,
              },
            },
            {
              binding: 1,
              resource: {
                buffer: sBuf,
                offset: d.storageRanges[0]!.offset,
                size: d.storageRanges[0]!.size,
              },
            },
            {
              binding: 2,
              resource: {
                buffer: sBuf,
                offset: d.storageRanges[1]!.offset,
                size: d.storageRanges[1]!.size,
              },
            },
            {
              binding: 3,
              resource: {
                buffer: sBuf,
                offset: d.storageRanges[2]!.offset,
                size: d.storageRanges[2]!.size,
              },
            },
            {
              binding: 4,
              resource: {
                buffer: sBuf,
                offset: d.storageRanges[3]!.offset,
                size: d.storageRanges[3]!.size,
              },
            },
            { binding: 5, resource: dstStorageView },
          ],
        });
        pass.setPipeline(this.bandRepRowPipeline);
        pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(d.wgX, d.wgY);
      }
    }
    pass.end();
    this.staged.length = 0;
  }

  dispose(): void {
    this.uniformArena.dispose();
    this.storageArena.dispose();
    this.staged.length = 0;
  }
}

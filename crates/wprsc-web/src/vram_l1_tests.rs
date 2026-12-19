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

use std::num::NonZeroUsize;

use speshka::filtering::ClientBandDictTable;
use speshka::filtering::unfilter_single_tile_with_stride;
use speshka::format::AlphaChannel;
use speshka::format::BandDictKind;
use speshka::format::BandDictMeta;
use speshka::format::BandDictOp;
use speshka::format::CopyRect;
use speshka::format::EncodedBytes;
use speshka::format::LeafPayload;
use speshka::format::SubTile;
use speshka::format::TilePayload;
use speshka::format::TileRect;
use speshka::sharding_compression::ShardingDecompressor;

use super::CMD_COPY_FROM_L1;
use super::CMD_COPY_RECT;
use super::CMD_PROMOTE_TO_L1;
use super::CMD_UPLOAD_CPU_TILE;
use super::CMD_WGSL_BAND_REPROW;
use super::CMD_WGSL_PALETTE;
use super::CMD_WGSL_SOLID;
use super::VRAM_CMD_MAGIC;
use super::VRAM_L1_SLOTS;
use super::VramCmdEncoder;
use super::VramL1Atlas;
use super::try_encode_tile_wgsl;

#[inline]
const fn subgreen_fwd(b: u8, g: u8, r: u8) -> [u8; 3] {
    [b.wrapping_sub(g), g, r.wrapping_sub(g)]
}

#[inline]
const fn subgreen_inv(sg: [u8; 3]) -> [u8; 4] {
    let g = sg[1];
    [sg[0].wrapping_add(g), g, sg[2].wrapping_add(g), 0xFF]
}

fn read_u16_le(bytes: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([bytes[off], bytes[off + 1]])
}

fn read_u32_le(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

/// CPU mirror of the browser WebGPU WGSL command stream executor used to prove
/// bit-exact BGRA pixel parity against `speshka` CPU unfiltering.
fn execute_vram_cmds_cpu_reference(cmds: &[u8], width: usize, height: usize) -> (Vec<u8>, Vec<u8>) {
    assert!(cmds.len() >= 8);
    assert_eq!(read_u32_le(cmds, 0), VRAM_CMD_MAGIC);
    let count = read_u32_le(cmds, 4);
    let mut pos = 8usize;
    let mut surface = vec![0u8; width * height * 4];
    let mut l1_atlas: Vec<Option<(usize, usize, Vec<u8>)>> = vec![None; VRAM_L1_SLOTS];
    let mut opcodes = Vec::with_capacity(count as usize);

    for _ in 0..count {
        let op = cmds[pos];
        opcodes.push(op);
        match op {
            CMD_COPY_RECT => {
                let sx = usize::from(read_u16_le(cmds, pos + 4));
                let sy = usize::from(read_u16_le(cmds, pos + 6));
                let dx = usize::from(read_u16_le(cmds, pos + 8));
                let dy = usize::from(read_u16_le(cmds, pos + 10));
                let w = usize::from(read_u16_le(cmds, pos + 12));
                let h = usize::from(read_u16_le(cmds, pos + 14));
                pos += 16;
                let mut tmp = vec![0u8; w * h * 4];
                for y in 0..h {
                    let s = ((sy + y) * width + sx) * 4;
                    tmp[y * w * 4..(y + 1) * w * 4].copy_from_slice(&surface[s..s + w * 4]);
                }
                for y in 0..h {
                    let d = ((dy + y) * width + dx) * 4;
                    surface[d..d + w * 4].copy_from_slice(&tmp[y * w * 4..(y + 1) * w * 4]);
                }
            },
            CMD_COPY_FROM_L1 => {
                let slot = usize::from(read_u16_le(cmds, pos + 2));
                let sx = usize::from(read_u16_le(cmds, pos + 4));
                let sy = usize::from(read_u16_le(cmds, pos + 6));
                let dx = usize::from(read_u16_le(cmds, pos + 8));
                let dy = usize::from(read_u16_le(cmds, pos + 10));
                let w = usize::from(read_u16_le(cmds, pos + 12));
                let h = usize::from(read_u16_le(cmds, pos + 14));
                pos += 16;
                let (sw, _sh, src) = l1_atlas[slot].as_ref().expect("L1 slot must exist");
                for y in 0..h {
                    let s = ((sy + y) * sw + sx) * 4;
                    let d = ((dy + y) * width + dx) * 4;
                    surface[d..d + w * 4].copy_from_slice(&src[s..s + w * 4]);
                }
            },
            CMD_UPLOAD_CPU_TILE => {
                let dx = usize::from(read_u16_le(cmds, pos + 4));
                let dy = usize::from(read_u16_le(cmds, pos + 6));
                let w = usize::from(read_u16_le(cmds, pos + 8));
                let h = usize::from(read_u16_le(cmds, pos + 10));
                let byte_len = read_u32_le(cmds, pos + 12) as usize;
                pos += 16;
                let src = &cmds[pos..pos + byte_len];
                pos += byte_len;
                for y in 0..h {
                    let d = ((dy + y) * width + dx) * 4;
                    surface[d..d + w * 4].copy_from_slice(&src[y * w * 4..(y + 1) * w * 4]);
                }
            },
            CMD_PROMOTE_TO_L1 => {
                let slot = usize::from(read_u16_le(cmds, pos + 2));
                let sx = usize::from(read_u16_le(cmds, pos + 4));
                let sy = usize::from(read_u16_le(cmds, pos + 6));
                let w = usize::from(read_u16_le(cmds, pos + 8));
                let h = usize::from(read_u16_le(cmds, pos + 10));
                pos += 12;
                let mut tile = vec![0u8; w * h * 4];
                for y in 0..h {
                    let s = ((sy + y) * width + sx) * 4;
                    tile[y * w * 4..(y + 1) * w * 4].copy_from_slice(&surface[s..s + w * 4]);
                }
                l1_atlas[slot] = Some((w, h, tile));
            },
            CMD_WGSL_SOLID => {
                let bgra = [cmds[pos + 4], cmds[pos + 5], cmds[pos + 6], cmds[pos + 7]];
                let dx = usize::from(read_u16_le(cmds, pos + 8));
                let dy = usize::from(read_u16_le(cmds, pos + 10));
                let w = usize::from(read_u16_le(cmds, pos + 12));
                let h = usize::from(read_u16_le(cmds, pos + 14));
                pos += 16;
                for y in 0..h {
                    for x in 0..w {
                        let d = ((dy + y) * width + (dx + x)) * 4;
                        surface[d..d + 4].copy_from_slice(&bgra);
                    }
                }
            },
            CMD_WGSL_PALETTE => {
                let bpp = cmds[pos + 1];
                let dx = usize::from(read_u16_le(cmds, pos + 4));
                let dy = usize::from(read_u16_le(cmds, pos + 6));
                let w = usize::from(read_u16_le(cmds, pos + 8));
                let h = usize::from(read_u16_le(cmds, pos + 10));
                let pal_count = usize::from(read_u16_le(cmds, pos + 12));
                let idx_len = read_u32_le(cmds, pos + 16) as usize;
                pos += 20;
                let pal_bytes = &cmds[pos..pos + pal_count * 4];
                pos += pal_count * 4;
                let idx_bytes = &cmds[pos..pos + idx_len];
                pos += idx_len;
                for y in 0..h {
                    for x in 0..w {
                        let px = y * w + x;
                        let pal_idx = match bpp {
                            1 => usize::from((idx_bytes[px >> 3] >> (px & 7)) & 1),
                            2 => usize::from((idx_bytes[px >> 2] >> ((px & 3) * 2)) & 3),
                            4 => usize::from((idx_bytes[px >> 1] >> ((px & 1) * 4)) & 15),
                            8 => usize::from(idx_bytes[px]),
                            other => panic!("unexpected palette bpp {other}"),
                        };
                        let d = ((dy + y) * width + (dx + x)) * 4;
                        surface[d..d + 4].copy_from_slice(&pal_bytes[pal_idx * 4..pal_idx * 4 + 4]);
                    }
                }
            },
            CMD_WGSL_BAND_REPROW => {
                let sub_bg = cmds[pos + 1] != 0;
                let solid_rgb = [cmds[pos + 4], cmds[pos + 5], cmds[pos + 6]];
                let dx = usize::from(read_u16_le(cmds, pos + 8));
                let dy = usize::from(read_u16_le(cmds, pos + 10));
                let w = usize::from(read_u16_le(cmds, pos + 12));
                let h = usize::from(read_u16_le(cmds, pos + 14));
                let n_bands = usize::from(read_u16_le(cmds, pos + 16));
                let col_ranks_len = read_u32_le(cmds, pos + 20) as usize;
                let stream_len = read_u32_le(cmds, pos + 24) as usize;
                pos += 28;
                let mut row_desc = Vec::with_capacity(h);
                for _ in 0..h {
                    row_desc.push(read_u32_le(cmds, pos));
                    pos += 4;
                }
                let mut band_headers = Vec::with_capacity(n_bands);
                for _ in 0..n_bands {
                    band_headers.push([
                        read_u32_le(cmds, pos),
                        read_u32_le(cmds, pos + 4),
                        read_u32_le(cmds, pos + 8),
                        read_u32_le(cmds, pos + 12),
                    ]);
                    pos += 16;
                }
                let mut col_ranks = Vec::with_capacity(col_ranks_len);
                for _ in 0..col_ranks_len {
                    col_ranks.push(read_u16_le(cmds, pos));
                    pos += 2;
                }
                let stream = &cmds[pos..pos + stream_len];
                pos += stream_len;

                let dict_sg = subgreen_fwd(solid_rgb[0], solid_rgb[1], solid_rgb[2]);
                for (y, &rd) in row_desc.iter().enumerate() {
                    let mode = rd >> 30;
                    for x in 0..w {
                        let bgra = if mode == 0 || mode == 1 {
                            let off = (rd & 0x3FFF_FFFF) as usize + x * 3;
                            let t = [stream[off], stream[off + 1], stream[off + 2]];
                            let sg = if sub_bg {
                                [
                                    t[0].wrapping_add(dict_sg[0]),
                                    t[1].wrapping_add(dict_sg[1]),
                                    t[2].wrapping_add(dict_sg[2]),
                                ]
                            } else {
                                t
                            };
                            subgreen_inv(sg)
                        } else {
                            let b_idx = ((rd >> 8) & 0x003F_FFFF) as usize;
                            let k = (rd & 0xFF) as usize;
                            let hdr = band_headers[b_idx];
                            let tmpl_off = hdr[0];
                            let col_rank_off = hdr[1] as usize;
                            let data_off = hdr[2] as usize;
                            let pad_h = hdr[3] as usize;
                            let ref_sg = if tmpl_off != u32::MAX {
                                let o = tmpl_off as usize + x * 3;
                                let t = [stream[o], stream[o + 1], stream[o + 2]];
                                if sub_bg {
                                    [
                                        t[0].wrapping_add(dict_sg[0]),
                                        t[1].wrapping_add(dict_sg[1]),
                                        t[2].wrapping_add(dict_sg[2]),
                                    ]
                                } else {
                                    t
                                }
                            } else {
                                dict_sg
                            };
                            let rank = col_ranks[col_rank_off + x];
                            if rank == u16::MAX {
                                subgreen_inv(ref_sg)
                            } else {
                                let d_off = data_off + (usize::from(rank) * pad_h + k) * 3;
                                let d = [stream[d_off], stream[d_off + 1], stream[d_off + 2]];
                                let add_sg = if sub_bg { dict_sg } else { ref_sg };
                                subgreen_inv([
                                    d[0].wrapping_add(add_sg[0]),
                                    d[1].wrapping_add(add_sg[1]),
                                    d[2].wrapping_add(add_sg[2]),
                                ])
                            }
                        };
                        let d = ((dy + y) * width + (dx + x)) * 4;
                        surface[d..d + 4].copy_from_slice(&bgra);
                    }
                }
            },
            other => panic!("unknown VRAM opcode {other}"),
        }
    }
    assert_eq!(pos, cmds.len());
    (surface, opcodes)
}

#[test]
fn vram_l1_atlas_lru_eviction_reuse_and_clear() {
    let mut atlas = VramL1Atlas::with_capacity(4);
    assert_eq!(atlas.capacity(), 4);
    assert_eq!(atlas.occupied_count(), 0);

    let s0 = atlas.put(10, 64, 64);
    let s1 = atlas.put(20, 64, 64);
    let s2 = atlas.put(30, 64, 64);
    let s3 = atlas.put(40, 64, 64);
    assert_eq!(atlas.occupied_count(), 4);
    assert_eq!([s0, s1, s2, s3], [0, 1, 2, 3]);

    // Promote l2 slot 10 to MRU so slot 20 becomes LRU victim.
    assert_eq!(atlas.get(10, 64, 64), Some(s0));
    let s4 = atlas.put(50, 128, 128);
    assert_eq!(s4, s1);
    assert_eq!(atlas.get(20, 64, 64), None);
    assert_eq!(atlas.get(50, 128, 128), Some(s1));

    // Dimension mismatch invalidates entry cleanly.
    assert_eq!(atlas.get(50, 64, 64), None);
    assert_eq!(atlas.occupied_count(), 3);

    // Updating an existing l2_slot reuses the same atlas slot.
    assert_eq!(atlas.put(30, 32, 32), s2);
    assert_eq!(atlas.get(30, 32, 32), Some(s2));

    atlas.invalidate(40);
    assert_eq!(atlas.get(40, 64, 64), None);
    assert_eq!(atlas.occupied_count(), 2);

    atlas.clear();
    assert_eq!(atlas.occupied_count(), 0);
    assert_eq!(atlas.get(10, 64, 64), None);
}

#[test]
fn vram_l1_atlas_full_1024_capacity_evicts_oldest() {
    let default_atlas = VramL1Atlas::new();
    assert_eq!(default_atlas.capacity(), VRAM_L1_SLOTS);
    let cap = if cfg!(miri) { 64 } else { VRAM_L1_SLOTS };
    let mut atlas = VramL1Atlas::with_capacity(cap);
    for l2 in 0..(cap as u32 + 16) {
        let slot = atlas.put(l2, 256, 256);
        assert!(usize::from(slot) < cap);
    }
    assert_eq!(atlas.occupied_count(), cap);
    for evicted in 0..16u32 {
        assert_eq!(atlas.get(evicted, 256, 256), None);
    }
    for live in 16..(cap as u32 + 16) {
        assert!(atlas.get(live, 256, 256).is_some());
    }
}

#[test]
fn vram_cmd_encoder_roundtrips_all_copy_upload_promote_solid_and_palette_opcodes() {
    let mut dec = ShardingDecompressor::new_pure_rust(NonZeroUsize::MIN).unwrap();
    let mut enc = VramCmdEncoder::new();

    // 1. Solid tile at (0, 0, 8x8).
    let solid_rect = TileRect {
        x: 0,
        y: 0,
        w: 8,
        h: 8,
    };
    let solid_payload = TilePayload::Leaf(LeafPayload::Solid([10, 20, 30, 0xFF]));
    assert!(
        try_encode_tile_wgsl(
            solid_rect,
            0,
            0,
            false,
            &solid_payload,
            None,
            &mut dec,
            &mut enc
        )
        .unwrap()
    );
    // Reject translucent Solid on Xrgb8888.
    let bad_solid = TilePayload::Leaf(LeafPayload::Solid([10, 20, 30, 128]));
    assert!(
        try_encode_tile_wgsl(
            solid_rect, 0, 0, false, &bad_solid, None, &mut dec, &mut enc
        )
        .is_err()
    );

    // 2. Promote (0, 0, 8x8) -> L1 slot 7, then CopyFromL1 -> (8, 0, 8x8).
    enc.push_promote_to_l1(7, solid_rect).unwrap();
    enc.push_copy_from_l1(7, 0, 0, 8, 0, 8, 8);

    // 3. CopyRect (0, 0, 8x8) -> (0, 8, 8x8).
    enc.push_copy_rect(CopyRect {
        src_x: 0,
        src_y: 0,
        dst_x: 0,
        dst_y: 8,
        w: 8,
        h: 8,
    })
    .unwrap();

    // 4. Upload CPU tile to (8, 8, 4x4) + Palette 2-bpp tile to (12, 8, 4x4).
    let cpu_px = vec![0xAAu8; 4 * 4 * 4];
    enc.push_upload_cpu_tile(
        TileRect {
            x: 8,
            y: 8,
            w: 4,
            h: 4,
        },
        &cpu_px,
    )
    .unwrap();

    let pal_rect = TileRect {
        x: 12,
        y: 8,
        w: 4,
        h: 4,
    };
    // 4-color opaque palette (2 bpp, 16 pixels = 4 bytes, LSB-first).
    let pal_colors = vec![
        1, 2, 3, // idx 0
        4, 5, 6, // idx 1
        7, 8, 9, // idx 2
        10, 11, 12, // idx 3
    ];
    let pal_indices = vec![0b11_10_01_00, 0b00_11_10_01, 0b01_00_11_10, 0b10_01_00_11];
    let pal_payload = TilePayload::Leaf(LeafPayload::Palette {
        has_alpha: false,
        palette: pal_colors,
        data: EncodedBytes::Uncompressed(pal_indices),
    });
    assert!(
        try_encode_tile_wgsl(
            pal_rect,
            12,
            8,
            false,
            &pal_payload,
            None,
            &mut dec,
            &mut enc
        )
        .unwrap()
    );

    let bytes = enc.finish();
    let (surf, ops) = execute_vram_cmds_cpu_reference(&bytes, 16, 16);
    assert_eq!(
        ops,
        vec![
            CMD_WGSL_SOLID,
            CMD_PROMOTE_TO_L1,
            CMD_COPY_FROM_L1,
            CMD_COPY_RECT,
            CMD_UPLOAD_CPU_TILE,
            CMD_WGSL_PALETTE,
        ]
    );

    // Compare palette sub-rect against speshka CPU decoder bit-for-bit.
    let mut cpu_ref = vec![0u8; 16 * 16 * 4];
    unfilter_single_tile_with_stride(
        pal_rect,
        12,
        8,
        false,
        &pal_payload,
        None,
        &mut dec,
        &mut cpu_ref,
        16 * 4,
    )
    .unwrap();
    for y in 8..12 {
        for x in 12..16 {
            let off = (y * 16 + x) * 4;
            assert_eq!(&surf[off..off + 4], &cpu_ref[off..off + 4]);
        }
    }
    // Check copied solid pixels at (8, 0) and (0, 8).
    assert_eq!(&surf[(8) * 4..(8) * 4 + 4], &[10, 20, 30, 0xFF]);
    assert_eq!(&surf[(8 * 16) * 4..(8 * 16) * 4 + 4], &[10, 20, 30, 0xFF]);
}

#[test]
fn wgsl_palette_all_bpps_and_split_tile_match_cpu_decoder_bit_for_bit() {
    let mut dec = ShardingDecompressor::new_pure_rust(NonZeroUsize::MIN).unwrap();
    // 1-bpp (2 colors), 2-bpp (3 colors), 4-bpp (10 colors), 8-bpp (20 colors, alpha).
    for (n_colors, has_alpha) in [(2usize, false), (3, false), (10, true), (20, true)] {
        let w = 6u32;
        let h = 5u32;
        let n_px = (w * h) as usize;
        let mut palette = Vec::new();
        for c in 0..n_colors {
            palette.push((c * 11) as u8);
            palette.push((c * 7 + 3) as u8);
            palette.push((c * 5 + 9) as u8);
            if has_alpha {
                palette.push(if c % 2 == 0 { 0xFF } else { 0x80 });
            }
        }
        let packed = if n_colors <= 2 {
            let mut out = vec![0u8; n_px.div_ceil(8)];
            for i in 0..n_px {
                let idx = (i % n_colors) as u8;
                out[i >> 3] |= idx << (i & 7);
            }
            out
        } else if n_colors <= 4 {
            let mut out = vec![0u8; n_px.div_ceil(4)];
            for i in 0..n_px {
                let idx = (i % n_colors) as u8;
                out[i >> 2] |= idx << ((i & 3) * 2);
            }
            out
        } else if n_colors <= 16 {
            let mut out = vec![0u8; n_px.div_ceil(2)];
            for i in 0..n_px {
                let idx = (i % n_colors) as u8;
                out[i >> 1] |= idx << ((i & 1) * 4);
            }
            out
        } else {
            (0..n_px).map(|i| (i % n_colors) as u8).collect()
        };

        let rect = TileRect { x: 0, y: 0, w, h };
        let payload = TilePayload::Leaf(LeafPayload::Palette {
            has_alpha,
            palette,
            data: EncodedBytes::Uncompressed(packed),
        });
        let mut cpu_out = vec![0u8; n_px * 4];
        unfilter_single_tile_with_stride(
            rect,
            0,
            0,
            has_alpha,
            &payload,
            None,
            &mut dec,
            &mut cpu_out,
            (w as usize) * 4,
        )
        .unwrap();

        let mut enc = VramCmdEncoder::new();
        assert!(
            try_encode_tile_wgsl(rect, 0, 0, has_alpha, &payload, None, &mut dec, &mut enc)
                .unwrap()
        );
        let (gpu_out, ops) = execute_vram_cmds_cpu_reference(&enc.finish(), w as usize, h as usize);
        assert_eq!(ops, vec![CMD_WGSL_PALETTE]);
        assert_eq!(gpu_out, cpu_out, "mismatch for {n_colors}-color palette");
    }

    // Verify Split tile at non-zero frame origin translates sub-tile coordinates cleanly.
    let parent = TileRect {
        x: 16,
        y: 8,
        w: 8,
        h: 8,
    };
    let split_payload = TilePayload::Split(vec![
        SubTile {
            rect: TileRect {
                x: 16,
                y: 8,
                w: 4,
                h: 8,
            },
            payload: LeafPayload::Solid([1, 2, 3, 0xFF]),
        },
        SubTile {
            rect: TileRect {
                x: 20,
                y: 8,
                w: 4,
                h: 8,
            },
            payload: LeafPayload::Solid([9, 8, 7, 0xFF]),
        },
    ]);
    let mut enc = VramCmdEncoder::new();
    assert!(
        try_encode_tile_wgsl(
            parent,
            16,
            8,
            false,
            &split_payload,
            None,
            &mut dec,
            &mut enc
        )
        .unwrap()
    );
    let (gpu_out, ops) = execute_vram_cmds_cpu_reference(&enc.finish(), 24, 16);
    assert_eq!(ops, vec![CMD_WGSL_SOLID, CMD_WGSL_SOLID]);
    assert_eq!(
        &gpu_out[(8 * 24 + 16) * 4..(8 * 24 + 16) * 4 + 4],
        &[1, 2, 3, 0xFF]
    );
    assert_eq!(
        &gpu_out[(8 * 24 + 20) * 4..(8 * 24 + 20) * 4 + 4],
        &[9, 8, 7, 0xFF]
    );
}

#[test]
fn wgsl_band_reprow_stateless_matches_cpu_decoder_bit_for_bit() {
    let mut dec = ShardingDecompressor::new_pure_rust(NonZeroUsize::MIN).unwrap();
    // 8x7 tile:
    // - row 0: template row (`rep[0]=0`, `rep[1]=1`)
    // - row 1: repeat of row 0
    // - rows 2..5: small 3-row _SC band (`rep[2..5]=0`, `rep[5]=0`) with 2 active cols (x=1, x=5)
    // - row 5: template row (`rep[5]=0`, `rep[6]=1`)
    // - row 6: repeat of row 5
    // Bitmask `is_rep` has bits 1 and 6 set => 0b0100_0010 = 0x42.
    let w = 8u32;
    let h = 7u32;
    let is_rep = vec![0b0100_0010u8];

    // Build stream: 2 template rows (8*3*2 = 48 B) + 1 mask byte + 2 active cols * 3 rows * 3 B = 18 B.
    let mut stream = Vec::new();
    // Template 0 (rows 0..2): distinct SubGreen pixels per column.
    for x in 0..8u8 {
        stream.extend_from_slice(&subgreen_fwd(20 + x * 10, 40 + x * 5, 60 + x * 3));
    }
    // Template 1 (row 5): different SubGreen pixels.
    for x in 0..8u8 {
        stream.extend_from_slice(&subgreen_fwd(200 - x * 7, 100 + x * 4, 30 + x * 9));
    }
    // Column mask: bit 1 = blank (matches template), bit 0 = active.
    // Active at x=1 and x=5 => mask = !( (1<<1) | (1<<5) ) = 0b1101_1101 = 0xDD.
    stream.push(0b1101_1101u8);
    // Active column x=1 (3 rows, SubGreen delta against template[1]):
    for k in 0..3u8 {
        stream.extend_from_slice(&[5 + k, 11 + k * 2, 17 + k * 3]);
    }
    // Active column x=5 (3 rows, SubGreen delta against template[5]):
    for k in 0..3u8 {
        stream.extend_from_slice(&[250u8.wrapping_sub(k), 3 + k * 4, 9 + k]);
    }

    let rect = TileRect { x: 0, y: 0, w, h };
    let payload = TilePayload::Leaf(LeafPayload::BandRepRow {
        dict_id: 0,
        is_rep,
        fallback_bg: None,
        color: EncodedBytes::Uncompressed(stream),
        alpha: AlphaChannel::Omitted,
    });

    let mut cpu_out = vec![0u8; (w * h * 4) as usize];
    unfilter_single_tile_with_stride(
        rect,
        0,
        0,
        false,
        &payload,
        None,
        &mut dec,
        &mut cpu_out,
        (w as usize) * 4,
    )
    .unwrap();

    let mut enc = VramCmdEncoder::new();
    assert!(try_encode_tile_wgsl(rect, 0, 0, false, &payload, None, &mut dec, &mut enc).unwrap());
    let (gpu_out, ops) = execute_vram_cmds_cpu_reference(&enc.finish(), w as usize, h as usize);
    assert_eq!(ops, vec![CMD_WGSL_BAND_REPROW]);
    assert_eq!(gpu_out, cpu_out);
}

#[test]
#[cfg_attr(miri, ignore)]
fn wgsl_band_reprow_dict_sub_bg_matches_cpu_decoder_bit_for_bit() {
    let mut dec = ShardingDecompressor::new_pure_rust(NonZeroUsize::MIN).unwrap();
    let mut dicts = ClientBandDictTable::new();
    let dict_bg = [30u8, 34, 42];
    let dict_pad_h = 0u8;
    let dict_id = 1u32;
    dicts
        .apply_ops(&[BandDictOp::Define {
            dict_id,
            kind: BandDictKind::RawContent,
            meta: BandDictMeta {
                dict_bg,
                dict_pad_h,
            },
            data: EncodedBytes::Uncompressed(vec![0u8; 256]),
        }])
        .unwrap();

    // 8x7 tile: rows 0..2 template+repeat, rows 2..5 small band (bh=3, pad_h=3),
    // rows 5..7 template+repeat. `is_rep` bits 1 and 6 set => 0b0100_0010.
    let w = 8u32;
    let h = 7u32;
    let is_rep = vec![0b0100_0010u8];
    let mut stream = Vec::new();
    // Template 0 (SubBg deltas relative to dict_bg).
    for x in 0..8u8 {
        stream.extend_from_slice(&[x * 3, x * 2, x]);
    }
    // Template 1 (rows 5..7).
    for x in 0..8u8 {
        stream.extend_from_slice(&[10 + x, 20 + x, 30 + x]);
    }
    // Column mask: active at x=2 and x=6 => mask = !( (1<<2) | (1<<6) ) = 0b1011_1011.
    stream.push(0b1011_1011u8);
    // 2 active columns * bh (3) * 3 bytes = 18 bytes.
    for col in 0..2u8 {
        for k in 0..3u8 {
            stream.extend_from_slice(&[col * 17 + k * 5, col * 9 + k * 3, col * 13 + k]);
        }
    }

    let rect = TileRect { x: 0, y: 0, w, h };
    let payload = TilePayload::Leaf(LeafPayload::BandRepRow {
        dict_id,
        is_rep,
        fallback_bg: None,
        color: EncodedBytes::Uncompressed(stream),
        alpha: AlphaChannel::Omitted,
    });

    let mut cpu_out = vec![0u8; (w * h * 4) as usize];
    unfilter_single_tile_with_stride(
        rect,
        0,
        0,
        false,
        &payload,
        Some(&dicts),
        &mut dec,
        &mut cpu_out,
        (w as usize) * 4,
    )
    .unwrap();

    let mut enc = VramCmdEncoder::new();
    assert!(
        try_encode_tile_wgsl(
            rect,
            0,
            0,
            false,
            &payload,
            Some(&dicts),
            &mut dec,
            &mut enc
        )
        .unwrap()
    );
    let (gpu_out, ops) = execute_vram_cmds_cpu_reference(&enc.finish(), w as usize, h as usize);
    assert_eq!(ops, vec![CMD_WGSL_BAND_REPROW]);
    assert_eq!(gpu_out, cpu_out);
}

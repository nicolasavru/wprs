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

use std::cell::RefCell;
use std::io::Cursor;
use std::num::NonZeroUsize;

use speshka::Decoder;
use speshka::filtering;
use speshka::filtering::ClientBandDictTable;
use speshka::format::AlphaChannel;
use speshka::format::BandDictOp;
use speshka::format::CopyRect;
use speshka::format::JpegQuality;
use speshka::format::LeafPayload;
use speshka::format::MAX_COPY_RECTS;
use speshka::format::TILE_H;
use speshka::format::TILE_W;
use speshka::format::TilePayload;
use speshka::format::TileRect;
use speshka::format::validate_copy_rects;
use speshka::sharding_compression::ShardingDecompressor;

const SENTINEL: u8 = 0xA5;

thread_local! {
    static NATIVE_DECOMPRESSOR: RefCell<ShardingDecompressor> = RefCell::new(
        ShardingDecompressor::new(NonZeroUsize::MIN).expect("ShardingDecompressor::new(1)")
    );
    static PURE_RUST_DECOMPRESSOR: RefCell<ShardingDecompressor> = RefCell::new(
        ShardingDecompressor::new_pure_rust(NonZeroUsize::MIN)
            .expect("ShardingDecompressor::new_pure_rust(1)")
    );
    static NATIVE_DECODER: RefCell<Decoder> = RefCell::new(
        Decoder::new(NonZeroUsize::MIN).expect("Decoder::new(1)")
    );
    static PURE_RUST_DECODER: RefCell<Decoder> = RefCell::new(
        Decoder::new_pure_rust(NonZeroUsize::MIN).expect("Decoder::new_pure_rust(1)")
    );
    static TILE_SCRATCH_A: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    static TILE_SCRATCH_B: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

fn check_opaque_alpha_and_sentinels(
    buf: &[u8],
    stride: usize,
    w: usize,
    h: usize,
    check_opaque_alpha: bool,
) {
    let row_bytes = w * 4;
    for y in 0..h {
        let row_start = y * stride;
        let row = &buf[row_start..row_start + row_bytes];
        if check_opaque_alpha {
            for px in row.as_chunks::<4>().0 {
                assert_eq!(px[3], 0xFF, "opaque decoded tile must set alpha=0xFF");
            }
        }
        assert!(
            buf[row_start + row_bytes..row_start + stride]
                .iter()
                .all(|&b| b == SENTINEL),
            "decoder overwrote row-padding sentinel bytes"
        );
    }
    assert!(
        buf[h * stride..].iter().all(|&b| b == SENTINEL),
        "decoder overwrote trailing guard-row sentinel bytes"
    );
}

fn fuzz_direct_jpeg(data: &[u8]) {
    if data.len() < 4 {
        return;
    }
    let w = (u32::from(data[0]) % (TILE_W as u32)) + 1;
    let h = (u32::from(data[1]) % (TILE_H as u32)) + 1;
    let q_val = (data[2] % 100) + 1;
    let flags = data[3];
    let has_alpha = (flags & 0x01) != 0;
    let pad_px = usize::from((flags >> 1) & 0x0F);
    let jpeg_bytes = &data[4..];

    let quality = JpegQuality::new(q_val).expect("1..=100 is valid");
    let rect = TileRect { x: 0, y: 0, w, h };
    let payload = TilePayload::Leaf(LeafPayload::Jpeg {
        quality,
        data: jpeg_bytes.to_vec(),
        alpha: if has_alpha {
            AlphaChannel::Constant(0x80)
        } else {
            AlphaChannel::Omitted
        },
    });
    let stride = (w as usize + pad_px) * 4;
    let total = (h as usize + 2) * stride;

    TILE_SCRATCH_A.with(|cell_a| {
        TILE_SCRATCH_B.with(|cell_b| {
            let mut buf_a = cell_a.borrow_mut();
            let mut buf_b = cell_b.borrow_mut();
            buf_a.clear();
            buf_a.resize(total, SENTINEL);
            buf_b.clear();
            buf_b.resize(total, SENTINEL);

            let native_res = NATIVE_DECOMPRESSOR.with(|decomp| {
                filtering::unfilter_single_tile_with_stride(
                    rect,
                    0,
                    0,
                    has_alpha,
                    &payload,
                    None,
                    &mut decomp.borrow_mut(),
                    &mut buf_a,
                    stride,
                )
            });
            if native_res.is_ok() {
                check_opaque_alpha_and_sentinels(
                    &buf_a, stride, w as usize, h as usize, !has_alpha,
                );
            }

            let pure_res = PURE_RUST_DECOMPRESSOR.with(|decomp| {
                filtering::unfilter_single_tile_with_stride(
                    rect,
                    0,
                    0,
                    has_alpha,
                    &payload,
                    None,
                    &mut decomp.borrow_mut(),
                    &mut buf_b,
                    stride,
                )
            });
            if pure_res.is_ok() {
                check_opaque_alpha_and_sentinels(
                    &buf_b, stride, w as usize, h as usize, !has_alpha,
                );
            }
        });
    });
}

fn fuzz_single_tile_payload(data: &[u8]) {
    if data.len() < 4 {
        return;
    }
    let w = (u32::from(data[0]) % (TILE_W as u32)) + 1;
    let h = (u32::from(data[1]) % (TILE_H as u32)) + 1;
    let flags = data[2];
    let n_dict_ops = usize::from(data[3] & 0x03);
    let has_alpha = (flags & 0x01) != 0;
    let pad_px = usize::from((flags >> 1) & 0x07);
    let use_pure_rust = (flags & 0x10) != 0;

    let mut cursor = Cursor::new(&data[4..]);
    let mut dict_table = ClientBandDictTable::new();
    let mut ops = Vec::with_capacity(n_dict_ops);
    for _ in 0..n_dict_ops {
        let Ok(op) = BandDictOp::read_framed(&mut cursor) else {
            break;
        };
        ops.push(op);
    }
    if !ops.is_empty() {
        drop(dict_table.apply_ops(&ops));
    }

    let rect = TileRect { x: 0, y: 0, w, h };
    let Ok(payload) = TilePayload::read_worker_framed(rect, has_alpha, &mut cursor) else {
        return;
    };

    let stride = (w as usize + pad_px) * 4;
    let total = (h as usize + 2) * stride;
    TILE_SCRATCH_A.with(|cell| {
        let mut buf = cell.borrow_mut();
        buf.clear();
        buf.resize(total, SENTINEL);

        let dicts = (dict_table.live_count() > 0).then_some(&dict_table);
        let mut run = |decomp: &mut ShardingDecompressor| {
            let res = filtering::unfilter_single_tile_with_stride(
                rect, 0, 0, has_alpha, &payload, dicts, decomp, &mut buf, stride,
            );
            if res.is_ok() {
                check_opaque_alpha_and_sentinels(&buf, stride, w as usize, h as usize, !has_alpha);
            }
            if let TilePayload::Leaf(leaf) = &payload {
                match leaf {
                    LeafPayload::Palette {
                        has_alpha: pal_has_alpha,
                        palette,
                        data: pal_data,
                    } => {
                        drop(filtering::prepare_palette_gpu_stream(
                            rect,
                            has_alpha,
                            *pal_has_alpha,
                            palette,
                            pal_data,
                            decomp,
                        ));
                    },
                    LeafPayload::BandRepRow {
                        dict_id,
                        is_rep,
                        fallback_bg,
                        color,
                        alpha,
                    } => {
                        drop(filtering::prepare_band_reprow_gpu_stream(
                            rect,
                            has_alpha,
                            *dict_id,
                            *fallback_bg,
                            is_rep,
                            color,
                            alpha,
                            dicts,
                            decomp,
                        ));
                    },
                    LeafPayload::Solid(_)
                    | LeafPayload::AosZstd { .. }
                    | LeafPayload::Jpeg { .. }
                    | LeafPayload::StripRans { .. } => {},
                }
            }
        };

        if use_pure_rust {
            PURE_RUST_DECOMPRESSOR.with(|decomp| run(&mut decomp.borrow_mut()));
        } else {
            NATIVE_DECOMPRESSOR.with(|decomp| run(&mut decomp.borrow_mut()));
        }
    });
}

fn fuzz_copy_rects(data: &[u8]) {
    if data.len() < 4 {
        return;
    }
    let width = u32::from(data[0]) + 1;
    let height = u32::from(data[1]) + 1;
    let pad_px = usize::from(data[2] & 0x0F);
    let n_rects = usize::from(data[3] & 0x0F).min(MAX_COPY_RECTS + 2);
    let mut rest = &data[4..];

    let mut rects = Vec::with_capacity(n_rects);
    for _ in 0..n_rects {
        let Some((chunk, tail)) = rest.split_at_checked(6) else {
            break;
        };
        rest = tail;
        rects.push(CopyRect {
            src_x: u32::from(chunk[0]),
            src_y: u32::from(chunk[1]),
            dst_x: u32::from(chunk[2]),
            dst_y: u32::from(chunk[3]),
            w: u32::from(chunk[4]),
            h: u32::from(chunk[5]),
        });
    }

    if validate_copy_rects(&rects, width, height).is_ok() {
        let stride = (width as usize + pad_px) * 4;
        let total = height as usize * stride;
        TILE_SCRATCH_A.with(|cell_a| {
            TILE_SCRATCH_B.with(|cell_b| {
                let mut buf_a = cell_a.borrow_mut();
                let mut buf_b = cell_b.borrow_mut();
                buf_a.clear();
                buf_a.resize(total, 0);
                for (idx, b) in buf_a.iter_mut().enumerate() {
                    *b = (idx.wrapping_mul(31) & 0xFF) as u8;
                }
                buf_b.clear();
                buf_b.extend_from_slice(&buf_a);

                filtering::apply_copy_rects_in_place(&mut buf_a, stride, &rects);
                NATIVE_DECOMPRESSOR.with(|decomp| {
                    filtering::apply_copy_rects_in_place_parallel(
                        &mut buf_b,
                        stride,
                        &rects,
                        &mut decomp.borrow_mut(),
                    );
                });
                assert_eq!(
                    buf_a.as_slice(),
                    buf_b.as_slice(),
                    "parallel CopyRect must match serial CopyRect bit-for-bit"
                );
            });
        });
    }
}

fn fuzz_codec_decoder(data: &[u8]) {
    if data.len() < 2 {
        return;
    }
    let flags = data[0];
    let stride_px = (usize::from(data[1]) + 1).min(TILE_W);
    let use_pure_rust = (flags & 0x01) != 0;
    let wire = &data[2..];
    let stride = stride_px * 4;
    let total = TILE_H * stride;

    TILE_SCRATCH_A.with(|cell| {
        let mut canvas = cell.borrow_mut();
        if canvas.len() < total {
            canvas.resize(total, SENTINEL);
        }
        let dst = &mut canvas[..total];
        if use_pure_rust {
            PURE_RUST_DECODER.with(|dec| {
                drop(dec.borrow_mut().decode_frame(wire, dst, stride));
            });
        } else {
            NATIVE_DECODER.with(|dec| {
                drop(dec.borrow_mut().decode_frame(wire, dst, stride));
            });
        }
    });
}

pub fn fuzz(data: &[u8]) {
    let Some((&selector, rest)) = data.split_first() else {
        return;
    };
    match selector % 4 {
        0 => fuzz_direct_jpeg(rest),
        1 => fuzz_single_tile_payload(rest),
        2 => fuzz_copy_rects(rest),
        _ => fuzz_codec_decoder(rest),
    }
}

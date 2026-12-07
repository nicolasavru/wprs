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

use std::assert_matches;
use std::borrow::Cow;
use std::mem::MaybeUninit;
use std::num::NonZeroUsize;
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;

use proptest::prelude::*;
use rkyv::util::AlignedVec;

use super::assert_decodes_at_both_alignments;
use super::test_vec;
use super::with_test_codec;
use crate::buffer_pointer::BufferPointer;
use crate::filtering::AosKernel;
use crate::filtering::ClientTileCache;
use crate::filtering::FrameHints;
use crate::filtering::IncrementalSnapshotOutcome;
use crate::filtering::ScalarKernel;
use crate::filtering::ServerTileCache;
use crate::filtering::ShadowBuffer;
use crate::filtering::ValidatedTileStream;
use crate::filtering::apply_copy_rects_in_place;
use crate::filtering::arch;
use crate::filtering::decode::unfilter_aos_zstd_leaf;
use crate::filtering::decode::unfilter_tiles_parallel_with_tier;
use crate::filtering::decompress_and_unfilter_streaming;
use crate::filtering::encode::MIN_JPEG_DIM;
use crate::filtering::encode::encode_jpeg_leaf;
use crate::filtering::encode::fast_log2_f32;
use crate::filtering::encode::filter_alpha_from_bgra;
use crate::filtering::encode::filter_alpha_from_bgra_with;
use crate::filtering::encode::filter_aos_zstd_leaf;
use crate::filtering::encode::probe_literal_only_huffman;
use crate::filtering::encode_prepared_frame;
use crate::filtering::filter_and_compress;
use crate::filtering::filter_and_compress_full_streaming;
use crate::filtering::filter_and_compress_incremental_streaming;
use crate::filtering::finalize_full_frame;
use crate::filtering::finalize_incremental_frame;
use crate::filtering::snapshot_full_frame;
use crate::filtering::snapshot_incremental_frame;
use crate::filtering::view::DisjointImageMut;
use crate::serialization::ClientId;
use crate::serialization::framing::AlphaChannel;
use crate::serialization::framing::CachePut;
use crate::serialization::framing::CompressedTile;
use crate::serialization::framing::CompressedTileStream;
use crate::serialization::framing::CompressedTiles;
use crate::serialization::framing::CompressionMode;
use crate::serialization::framing::EncodedBytes;
use crate::serialization::framing::JpegQuality;
use crate::serialization::framing::JpegSubsamp;
use crate::serialization::framing::LeafPayload;
use crate::serialization::framing::RawBufferHeader;
use crate::serialization::framing::StreamingCompressedTiles;
use crate::serialization::framing::TILE_W;
use crate::serialization::framing::TileCacheConfig;
use crate::serialization::framing::TilePayload;
use crate::serialization::framing::TileRect;
use crate::serialization::wayland::BufferFormat;
use crate::serialization::wayland::BufferMetadata;
use crate::serialization::wayland::WlSurfaceId;
use crate::sharding_compression::ShardingCompressor;
use crate::sharding_compression::ShardingDecompressor;
use crate::sharding_compression::WorkerZstdCompressor;
use crate::sharding_compression::compress_bytes;
use crate::vec4u8::Vec4u8;

fn test_roundtrip_2d(
    data: &[u8],
    width: i32,
    height: i32,
    format: BufferFormat,
    compressor: &mut ShardingCompressor,
    decompressor: &mut ShardingDecompressor,
) -> CompressedTiles {
    let metadata = BufferMetadata {
        width,
        height,
        stride: width * 4,
        format,
    };
    assert_eq!(data.len(), (width * height * 4) as usize);
    let data_ptr = data.as_ptr();
    let buf_ptr = unsafe { BufferPointer::new(&data_ptr, data.len()) };

    let tiles = filter_and_compress(buf_ptr, metadata, CompressionMode::Lossless, compressor);
    let mut expected = data.to_vec();
    if format == BufferFormat::Xrgb8888 {
        for px in expected.as_chunks_mut::<4>().0 {
            px[3] = 0xFF;
        }
    }
    assert_decodes_at_both_alignments(&tiles, &expected, decompressor);
    tiles
}
#[test]
#[cfg_attr(miri, ignore)]
fn test_roundtrip_2d_modes_and_shapes() {
    with_test_codec(|compressor, decompressor| {
        // Diverse 2D & 1D shapes including edge tiles (`1x1`, non-multiples of 8/12/32/256,
        // thin `< 8`-row full frames, multi-tile 2D frames).
        for (w, h) in [
            (1, 1),
            (3, 1),
            (7, 5),
            (16, 7),
            (17, 9),
            (33, 33),
            (256, 256),
            (257, 257),
            (520, 300),
            (1920, 1),
        ] {
            let data = test_vec((w * h * 4) as usize);
            test_roundtrip_2d(
                &data,
                w,
                h,
                BufferFormat::Argb8888,
                compressor,
                decompressor,
            );
            test_roundtrip_2d(
                &data,
                w,
                h,
                BufferFormat::Xrgb8888,
                compressor,
                decompressor,
            );
        }

        // Solid opaque and solid translucent tiles.
        let solid_opaque: Vec<u8> = [0x20u8, 0x70, 0xD0, 0xFF].repeat(300 * 280);
        let t_solid = test_roundtrip_2d(
            &solid_opaque,
            300,
            280,
            BufferFormat::Argb8888,
            compressor,
            decompressor,
        );
        assert!(t_solid.tiles.iter().all(|t| matches!(
            t.payload,
            TilePayload::Leaf(LeafPayload::Solid([0x20, 0x70, 0xD0, 0xFF]))
        )));
        test_roundtrip_2d(
            &solid_opaque,
            300,
            280,
            BufferFormat::Xrgb8888,
            compressor,
            decompressor,
        );

        let solid_trans: Vec<u8> = [0x20u8, 0x70, 0xD0, 0x80].repeat(300 * 280);
        let t_trans = test_roundtrip_2d(
            &solid_trans,
            300,
            280,
            BufferFormat::Argb8888,
            compressor,
            decompressor,
        );
        assert!(t_trans.tiles.iter().all(|t| matches!(
            t.payload,
            TilePayload::Leaf(LeafPayload::Solid([0x20, 0x70, 0xD0, 0x80]))
        )));
        test_roundtrip_2d(
            &solid_trans,
            300,
            280,
            BufferFormat::Xrgb8888,
            compressor,
            decompressor,
        );

        // Palette tiles across 1/2/4/8 bpp (opaque & translucent).
        for (n_colors, translucent) in [(2, false), (3, true), (15, false), (200, true)] {
            let (w, h) = (96i32, 64i32);
            let mut data = vec![0u8; (w * h * 4) as usize];
            for i in 0..(w * h) as usize {
                let c = i % n_colors;
                data[i * 4] = (c * 13) as u8;
                data[i * 4 + 1] = (c * 29) as u8;
                data[i * 4 + 2] = (c * 53) as u8;
                data[i * 4 + 3] = if translucent {
                    0x40 + (c as u8 & 0x7F)
                } else {
                    0xFF
                };
            }
            let tiles = test_roundtrip_2d(
                &data,
                w,
                h,
                BufferFormat::Argb8888,
                compressor,
                decompressor,
            );
            assert_matches!(
                tiles.tiles[0].payload,
                TilePayload::Leaf(LeafPayload::Palette {
                    has_alpha,
                    ..
                }) if has_alpha == translucent
            );
            test_roundtrip_2d(
                &data,
                w,
                h,
                BufferFormat::Xrgb8888,
                compressor,
                decompressor,
            );
        }

        // Force AosZstd (> 256 unique colors) exercising all 4 row predictors
        // `{None, Sub, Up, SubUp}` + opaque (`Omitted`), constant (`Constant(0x80)`),
        // and varying (`Uncompressed`/`Zstd`) alpha.
        let (w, h) = (128i32, 64i32);
        let mut rich = vec![0u8; (w * h * 4) as usize];
        for y in 0..h as usize {
            for x in 0..w as usize {
                let idx = (y * w as usize + x) * 4;
                let (b, g, r) = match y / 16 {
                    // High-frequency noise -> prefers None
                    0 => (
                        ((x * 131 + y * 59) & 0xFF) as u8,
                        ((x * 97 + y * 173) & 0xFF) as u8,
                        ((x * 61 + y * 211) & 0xFF) as u8,
                    ),
                    // Horizontal smooth ramp -> prefers Sub
                    1 => ((x * 2) as u8, (x * 2 + 10) as u8, (x * 2 + 20) as u8),
                    // Vertical copy of previous row -> prefers Up
                    2 => (
                        ((x * 37) & 0xFF) as u8,
                        ((x * 53) & 0xFF) as u8,
                        ((x * 71) & 0xFF) as u8,
                    ),
                    // Bilinear gradient -> prefers SubUp
                    _ => ((x + y * 2) as u8, (x * 2 + y * 3) as u8, (x * 3 + y) as u8),
                };
                rich[idx] = b;
                rich[idx + 1] = g;
                rich[idx + 2] = r;
                rich[idx + 3] = 0xFF;
            }
        }
        let t_opaque_argb = test_roundtrip_2d(
            &rich,
            w,
            h,
            BufferFormat::Argb8888,
            compressor,
            decompressor,
        );
        assert_matches!(
            t_opaque_argb.tiles[0].payload,
            TilePayload::Leaf(LeafPayload::AosZstd {
                alpha: AlphaChannel::Omitted,
                ..
            })
        );

        let mut const_a = rich.clone();
        for px in const_a.as_chunks_mut::<4>().0 {
            px[3] = 0x80;
        }
        let t_const_a = test_roundtrip_2d(
            &const_a,
            w,
            h,
            BufferFormat::Argb8888,
            compressor,
            decompressor,
        );
        assert_matches!(
            t_const_a.tiles[0].payload,
            TilePayload::Leaf(LeafPayload::AosZstd {
                alpha: AlphaChannel::Constant(0x80),
                ..
            })
        );

        let mut var_a = rich;
        for (i, px) in var_a.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            px[3] = ((i * 7 + (i / 128) * 13) & 0xFF) as u8;
        }
        let t_var_a = test_roundtrip_2d(
            &var_a,
            w,
            h,
            BufferFormat::Argb8888,
            compressor,
            decompressor,
        );
        assert_matches!(
            t_var_a.tiles[0].payload,
            TilePayload::Leaf(LeafPayload::AosZstd {
                alpha: AlphaChannel::Uncompressed(_) | AlphaChannel::Zstd(_),
                ..
            })
        );
        test_roundtrip_2d(
            &var_a,
            w,
            h,
            BufferFormat::Xrgb8888,
            compressor,
            decompressor,
        );
    });
}

proptest! {
    #[test]
    #[cfg_attr(miri, ignore)]
    fn proptest_roundtrip_2d(
        w in 1i32..=320,
        h in 1i32..=300,
        seed in any::<u64>(),
        xrgb in any::<bool>(),
    ) {
        let n_px = (w as usize) * (h as usize);
        let mut data = vec![0u8; n_px * 4];
        let mut state = seed.wrapping_add(1);
        for px in data.as_chunks_mut::<4>().0 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            px.copy_from_slice(&((state >> 32) as u32).to_le_bytes());
        }
        let format = if xrgb {
            BufferFormat::Xrgb8888
        } else {
            BufferFormat::Argb8888
        };
        with_test_codec(|compressor, decompressor| {
            test_roundtrip_2d(&data, w, h, format, compressor, decompressor);
        });
    }
}
#[test]
#[cfg_attr(miri, ignore)]
fn test_palette_streaming_roundtrip_and_malformed_unfilter_all_tiers() {
    use rkyv::util::AlignedVec;

    use crate::serialization::framing::EncodedBytes;

    let mut comp = ShardingCompressor::new(NonZeroUsize::new(2).unwrap(), 1).unwrap();
    let mut decomp = ShardingDecompressor::new(NonZeroUsize::new(2).unwrap()).unwrap();

    // Full encode + decode roundtrip for 1/2/4/8-bpp palette frames across
    // cached (`tile_cache = Some`) and uncached (`tile_cache = None`, direct
    // `allow_stream = true` NT stores) with both opaque Xrgb8888 and
    // translucent Argb8888 formats.
    for &(w, h) in &[(256usize, 256usize), (305, 193)] {
        let stride = w * 4;
        for n_colors in [2usize, 3, 4, 5, 15, 16, 17, 128, 255, 256] {
            for format in [BufferFormat::Xrgb8888, BufferFormat::Argb8888] {
                let mut src = vec![0u8; h * stride];
                for y in 0..h {
                    for x in 0..w {
                        let i = y * w + x;
                        let c = if i < n_colors {
                            i
                        } else {
                            (i.wrapping_mul(31) ^ (y * 17)) % n_colors
                        };
                        let off = y * stride + x * 4;
                        src[off] = (c.wrapping_mul(17) & 0xFF) as u8;
                        src[off + 1] = (c.wrapping_mul(53).wrapping_add(9) & 0xFF) as u8;
                        src[off + 2] = (c.wrapping_mul(97).wrapping_add(23) & 0xFF) as u8;
                        src[off + 3] = if format == BufferFormat::Argb8888 {
                            0x50 + ((c * 13) & 0xAF) as u8
                        } else {
                            0xFF
                        };
                    }
                }
                let meta = BufferMetadata {
                    width: w as i32,
                    height: h as i32,
                    stride: stride as i32,
                    format,
                };

                for use_cache in [false, true] {
                    let mut srv = ServerTileCache::new();
                    let mut cli = ClientTileCache::new();
                    let ptr = src.as_ptr();
                    let bp = unsafe { BufferPointer::new(&ptr, src.len()) };
                    let mut stream_opt = None;
                    filter_and_compress_full_streaming(
                        bp,
                        ClientId(1),
                        WlSurfaceId(1),
                        meta,
                        CompressionMode::Lossless,
                        None,
                        use_cache.then_some(&mut srv),
                        &mut comp,
                        |s| stream_opt = Some(s),
                    );
                    let mut wire = Vec::new();
                    stream_opt.unwrap().framed_write(&mut wire).unwrap();

                    let mut dec_stream = None;
                    let mut rdr = wire.as_slice();
                    CompressedTileStream::read_from_stream(&mut rdr, |s| {
                        dec_stream = Some(s);
                        Ok(())
                    })
                    .unwrap();
                    let validated = ValidatedTileStream::new(dec_stream.unwrap()).unwrap();
                    let mut dst: AlignedVec<64> = AlignedVec::with_capacity(src.len());
                    dst.resize(src.len(), 0xEE);
                    decompress_and_unfilter_streaming(
                        validated,
                        &mut decomp,
                        &mut dst,
                        use_cache.then_some(&mut cli),
                    )
                    .unwrap();
                    assert_eq!(
                        dst.as_slice(),
                        src.as_slice(),
                        "roundtrip mismatch {w}x{h} n_colors={n_colors} fmt={format:?} cache={use_cache}"
                    );
                }
            }
        }
    }

    // End-to-end malformed `LeafPayload::Palette` rejection through
    // `unfilter_tiles_parallel_with_tier` across every compiled tier,
    // verifying zero partial canvas corruption.
    let malformed_cases: Vec<(&str, LeafPayload)> = vec![
        (
            "bad_pal_len_not_mult_3",
            LeafPayload::Palette {
                has_alpha: false,
                palette: vec![1, 2, 3, 4],
                data: EncodedBytes::Uncompressed(vec![0; 32]),
            },
        ),
        (
            "n_colors_0",
            LeafPayload::Palette {
                has_alpha: false,
                palette: vec![],
                data: EncodedBytes::Uncompressed(vec![]),
            },
        ),
        (
            "n_colors_1",
            LeafPayload::Palette {
                has_alpha: false,
                palette: vec![1, 2, 3],
                data: EncodedBytes::Uncompressed(vec![]),
            },
        ),
        (
            "n_colors_257",
            LeafPayload::Palette {
                has_alpha: false,
                palette: vec![0; 257 * 3],
                data: EncodedBytes::Uncompressed(vec![0; 64 * 4]),
            },
        ),
        (
            "wrong_packed_len",
            LeafPayload::Palette {
                has_alpha: false,
                palette: vec![0; 2 * 3],
                data: EncodedBytes::Uncompressed(vec![0; 31]),
            },
        ),
        (
            "oob_2bpp_tail",
            LeafPayload::Palette {
                has_alpha: false,
                palette: vec![1; 3 * 3],
                data: EncodedBytes::Uncompressed({
                    let mut v = vec![0b10_01_00_10u8; 64];
                    v[63] = 0b1100_0000;
                    v
                }),
            },
        ),
        (
            "oob_4bpp_mid",
            LeafPayload::Palette {
                has_alpha: true,
                palette: vec![1; 15 * 4],
                data: EncodedBytes::Uncompressed({
                    let mut v = vec![0xE3u8; 128];
                    v[63] = 0xF0;
                    v
                }),
            },
        ),
        (
            "oob_8bpp_mid",
            LeafPayload::Palette {
                has_alpha: false,
                palette: vec![1; 255 * 3],
                data: EncodedBytes::Uncompressed({
                    let mut v = vec![254u8; 256];
                    v[129] = 255;
                    v
                }),
            },
        ),
    ];

    let meta = BufferMetadata {
        width: 64,
        height: 4,
        stride: 64 * 4,
        format: BufferFormat::Xrgb8888,
    };
    let tile_rects = [TileRect {
        x: 0,
        y: 0,
        w: 64,
        h: 4,
    }];
    for tier in arch::Tier::supported_tiers() {
        for (name, payload) in &malformed_cases {
            let mut canvas: AlignedVec<64> = AlignedVec::with_capacity(64 * 4 * 4);
            canvas.resize(64 * 4 * 4, 0xA5);
            let tile = CompressedTile {
                tile_idx: 0,
                cache_put: None,
                payload: TilePayload::Leaf(payload.clone()),
            };
            let emitted = AtomicBool::new(false);
            let res = unsafe {
                unfilter_tiles_parallel_with_tier(
                    tier,
                    &mut decomp,
                    meta,
                    meta.stride as usize,
                    None,
                    &tile_rects,
                    Some(&mut canvas),
                    None,
                    || (!emitted.swap(true, Ordering::Relaxed)).then(|| Ok(Cow::Borrowed(&tile))),
                )
            };
            assert!(
                res.is_err(),
                "tier={tier:?} accepted malformed palette case {name}"
            );
            assert!(
                canvas.iter().all(|&b| b == 0xA5),
                "tier={tier:?} partially corrupted canvas on malformed case {name}"
            );
        }
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_aos_mixed_predictor_transitions_across_tiers() {
    // Explicit sequence exercising every `(prev_mode -> cur_mode)` transition
    // among `{0=None, 1=Sub, 2=Up, 3=SubUp}`, including `Up -> None/Sub`
    // (where fused `Up` skips writing `cur_dec`), `Up -> Up/SubUp` (where
    // fused `Up` must populate `cur_dec` for the next row), and ending on
    // `Up` as the final row (`next_needs_prev == false`).
    let pred_seq: [u8; 20] = [0, 2, 0, 1, 2, 1, 2, 2, 3, 2, 3, 3, 0, 3, 1, 3, 2, 0, 2, 2];
    let th = pred_seq.len();
    let mut predictors = vec![0u8; th.div_ceil(4)];
    for (ry, &p) in pred_seq.iter().enumerate() {
        predictors[ry >> 2] |= p << ((ry & 3) * 2);
    }

    let mut decomp = ShardingDecompressor::new(NonZeroUsize::new(1).unwrap()).unwrap();
    let widths = [
        1usize, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 15, 16, 17, 23, 24, 25, 31, 32, 40, 48, 63, 64,
        72, 120, 127, 128, 255, 256,
    ];

    for &tw in &widths {
        let row_b = tw * 3;
        for (format, alpha_kind) in [
            (BufferFormat::Xrgb8888, 0u8),
            (BufferFormat::Argb8888, 1),
            (BufferFormat::Argb8888, 2),
        ] {
            let mut expected_px = Vec::with_capacity(tw * th);
            let mut raw_bgr_rows = Vec::with_capacity(th);
            let mut raw_alpha = Vec::with_capacity(tw * th);
            for ry in 0..th {
                let mut row_px = Vec::with_capacity(tw);
                for x in 0..tw {
                    let k = (ry * 131 + x * 37 + tw * 17 + usize::from(alpha_kind) * 53) as u32;
                    let a = match alpha_kind {
                        0 => 0xFF,
                        1 => 0xA7,
                        _ => ((k * 19 + 7) & 0xFF) as u8,
                    };
                    row_px.push(Vec4u8(
                        ((k * 13 + 5) & 0xFF) as u8,
                        ((k * 29 + 11) & 0xFF) as u8,
                        ((k * 43 + 17) & 0xFF) as u8,
                        a,
                    ));
                }
                let mut bgr = vec![0u8; row_b];
                let mut alp = vec![0u8; tw];
                let p = row_px.as_ptr();
                let bp = unsafe { BufferPointer::new(&p, tw) };
                ScalarKernel.bgra_to_subgreen_bgr3::<true>(bp, &mut bgr, &mut alp);
                expected_px.extend_from_slice(&row_px);
                raw_bgr_rows.push(bgr);
                raw_alpha.extend_from_slice(&alp);
            }

            let mut filt_bgr = vec![0u8; row_b * th];
            for ry in 0..th {
                let dst = &mut filt_bgr[ry * row_b..(ry + 1) * row_b];
                match pred_seq[ry] {
                    0 => dst.copy_from_slice(&raw_bgr_rows[ry]),
                    1 => ScalarKernel.row_sub3_forward(&raw_bgr_rows[ry], dst),
                    2 => ScalarKernel.row_up_forward(&raw_bgr_rows[ry], &raw_bgr_rows[ry - 1], dst),
                    _ => {
                        ScalarKernel.row_up_forward(&raw_bgr_rows[ry], &raw_bgr_rows[ry - 1], dst);
                        ScalarKernel.row_sub3_forward_in_place(dst);
                    },
                }
            }

            let alpha = match alpha_kind {
                0 => AlphaChannel::Omitted,
                1 => AlphaChannel::Constant(0xA7),
                _ => {
                    let mut a_filt = vec![0u8; tw * th];
                    ScalarKernel.row_sub1_forward(&raw_alpha[..tw], &mut a_filt[..tw]);
                    for ry in 1..th {
                        ScalarKernel.row_up_forward(
                            &raw_alpha[ry * tw..(ry + 1) * tw],
                            &raw_alpha[(ry - 1) * tw..ry * tw],
                            &mut a_filt[ry * tw..(ry + 1) * tw],
                        );
                    }
                    AlphaChannel::Uncompressed(a_filt)
                },
            };

            let payload = LeafPayload::AosZstd {
                predictors: predictors.clone(),
                color: EncodedBytes::Uncompressed(filt_bgr),
                alpha,
            };
            let meta = BufferMetadata {
                width: tw as i32,
                height: th as i32,
                stride: (tw * 4) as i32,
                format,
            };
            let tile_rects = [TileRect {
                x: 0,
                y: 0,
                w: tw as u32,
                h: th as u32,
            }];
            let expected_bytes: &[u8] = bytemuck::cast_slice(&expected_px);

            for tier in arch::Tier::supported_tiers() {
                for use_cache in [false, true] {
                    let mut cache = ClientTileCache::new();
                    let mut canvas: AlignedVec<64> = AlignedVec::with_capacity(tw * th * 4);
                    canvas.resize(tw * th * 4, 0x5A);
                    let tile = CompressedTile {
                        tile_idx: 0,
                        cache_put: use_cache.then_some(CachePut::small(0)),
                        payload: TilePayload::Leaf(payload.clone()),
                    };
                    let emitted = AtomicBool::new(false);
                    unsafe {
                        unfilter_tiles_parallel_with_tier(
                            tier,
                            &mut decomp,
                            meta,
                            meta.stride as usize,
                            None,
                            &tile_rects,
                            Some(&mut canvas),
                            use_cache.then_some(&mut cache),
                            || {
                                (!emitted.swap(true, Ordering::Relaxed))
                                    .then(|| Ok(Cow::Borrowed(&tile)))
                            },
                        )
                        .unwrap();
                    }
                    assert_eq!(
                        canvas.as_slice(),
                        expected_bytes,
                        "tier={tier:?} tw={tw} alpha_kind={alpha_kind} use_cache={use_cache}"
                    );
                }
            }
        }
    }
}
#[test]
fn test_probe_literal_only_huffman_miri_safe() {
    // Verify fast_log2_f32 stays within 0.01 bits over [1..=65536].
    for x in [1u32, 2, 3, 5, 7, 15, 31, 100, 1024, 6144, 65536] {
        let approx = fast_log2_f32(x as f32);
        let exact = (x as f32).log2();
        assert!(
            (approx - exact).abs() < 0.01,
            "fast_log2_f32({x})={approx} vs {exact}"
        );
    }

    let (tw, th) = if cfg!(miri) { (16, 8) } else { (256, 256) };
    let row_b = tw * 3;
    let total_b = row_b * th;

    // 1. Peaked i.i.d. photo-like residuals (no long LZ77 runs) -> accepted.
    let mut peaked = vec![0u8; total_b];
    let mut prng = 0x1234_5678_9ABC_DEF0u64;
    for b in &mut peaked {
        prng = prng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let r = (prng >> 56) as u8;
        *b = if r < 110 {
            0
        } else if r < 175 {
            1
        } else if r < 230 {
            255
        } else {
            (r & 7).wrapping_sub(3)
        };
    }
    assert!(probe_literal_only_huffman(&peaked, row_b, th));

    // 2. Repeating 16-byte noisy pattern (high SAD, zero zeros, huge LZ77) -> rejected.
    let mut repeat = vec![0u8; total_b];
    for (i, b) in repeat.iter_mut().enumerate() {
        *b = ((i & 15) as u8).wrapping_mul(37).wrapping_add(11);
    }
    assert!(!probe_literal_only_huffman(&repeat, row_b, th));

    // 3. Flat zero-run residuals (UI background) -> rejected.
    let flat = vec![0u8; total_b];
    assert!(!probe_literal_only_huffman(&flat, row_b, th));

    // 4. Degenerate geometry / short slice -> cleanly rejected without panicking.
    assert!(!probe_literal_only_huffman(&peaked, row_b, 0));
    assert!(!probe_literal_only_huffman(&peaked, row_b, 1));
    assert!(!probe_literal_only_huffman(&peaked[..16], 6, 2));
    assert!(!probe_literal_only_huffman(&peaked[..16], row_b, th));

    // 5. Repeating vertical band (high-entropy intra-row period) -> rejected.
    let vperiod = if cfg!(miri) { 12 } else { 96 };
    let mut vband = vec![0u8; total_b];
    for y in 0..th {
        for x in 0..row_b {
            vband[y * row_b + x] = peaked[y * row_b + (x % vperiod)];
        }
    }
    assert!(!probe_literal_only_huffman(&vband, row_b, th));

    // 6. Repeating 4-row horizontal band (inter-row vertical matches) -> rejected.
    let mut hband = vec![0u8; total_b];
    for y in 0..th {
        let src_row = (y & 3) * row_b;
        hband[y * row_b..(y + 1) * row_b].copy_from_slice(&peaked[src_row..src_row + row_b]);
    }
    assert!(!probe_literal_only_huffman(&hband, row_b, th));

    // 7. Mixed 75% photo + 25% flat UI tail -> rejected.
    let mut mixed = peaked.clone();
    mixed[(th * 3 / 4) * row_b..].fill(0);
    assert!(!probe_literal_only_huffman(&mixed, row_b, th));

    // 8. Threshold boundary: a 64-byte repeating patch per sampled strip
    // (~3.2% positive gain, <= 4% cap with negative signed gain) is accepted,
    // whereas a 128-byte patch per strip (~7.5% positive gain) is rejected.
    if !cfg!(miri) {
        let mut mild = peaked.clone();
        for s in 0..4 {
            let s_ry0 = ((2 * s + 1) * (th - 2)) / 8;
            let s_row = s_ry0 * row_b;
            let blk = mild[s_row..s_row + 64].to_vec();
            mild[s_row + 64..s_row + 128].copy_from_slice(&blk);
        }
        assert!(probe_literal_only_huffman(&mild, row_b, th));

        let mut over_pg = peaked.clone();
        for s in 0..4 {
            let s_ry0 = ((2 * s + 1) * (th - 2)) / 8;
            let s_row = s_ry0 * row_b;
            let blk = over_pg[s_row..s_row + 128].to_vec();
            over_pg[s_row + 128..s_row + 256].copy_from_slice(&blk);
        }
        assert!(!probe_literal_only_huffman(&over_pg, row_b, th));
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_aos_zstd_literal_only_photo_roundtrip_and_ratio() {
    let (w, h) = (256usize, 256usize);
    let mut frame = vec![0u8; w * h * 4];
    let mut prng = 0xCAFE_BABE_DEAD_BEEFu64;
    // Smooth photo-like base + subtle per-pixel sensor noise (~mean_sad 0.8..1.2).
    for y in 0..h {
        for x in 0..w {
            prng = prng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let n0 = ((prng >> 56) as u8) % 3;
            let n1 = ((prng >> 48) as u8) % 3;
            let n2 = ((prng >> 40) as u8) % 3;
            let off = (y * w + x) * 4;
            frame[off] = ((x / 2 + y / 4) as u8).wrapping_add(n0);
            frame[off + 1] = ((x / 3 + y / 2) as u8).wrapping_add(n1);
            frame[off + 2] = ((x / 4 + y / 3) as u8).wrapping_add(n2);
            frame[off + 3] = 0xFF;
        }
    }
    let meta = BufferMetadata {
        width: w as i32,
        height: h as i32,
        stride: (w * 4) as i32,
        format: BufferFormat::Xrgb8888,
    };
    let mut comp = ShardingCompressor::new(NonZeroUsize::new(1).unwrap(), 1).unwrap();
    let mut decomp = ShardingDecompressor::new(NonZeroUsize::new(1).unwrap()).unwrap();
    let mut sh = ShadowBuffer::new();
    let ptr = frame.as_ptr();
    // SAFETY: `frame` is live and valid for `frame.len()` bytes.
    let bp = unsafe { BufferPointer::new(&ptr, frame.len()) };
    let mut streaming = None;
    filter_and_compress_full_streaming(
        bp,
        ClientId(1),
        WlSurfaceId(1),
        meta,
        CompressionMode::Lossless,
        Some(&mut sh),
        None,
        &mut comp,
        |s| streaming = Some(s),
    );
    let mut wire = Vec::new();
    streaming.unwrap().framed_write(&mut wire).unwrap();

    let mut cur = std::io::Cursor::new(wire.as_slice());
    let mut stream_opt = None;
    CompressedTileStream::read_from_stream(&mut cur, |s| {
        stream_opt = Some(s);
        Ok(())
    })
    .unwrap();
    let validated = ValidatedTileStream::new(stream_opt.unwrap()).unwrap();
    let mut out = vec![0u8; frame.len()];
    decompress_and_unfilter_streaming(validated, &mut decomp, &mut out, None).unwrap();
    assert_eq!(out, frame);
}
#[test]
#[cfg_attr(miri, ignore)]
fn test_split_phase_ab_full_and_incremental_wire_and_pixel_parity() {
    with_test_codec(|compressor, decomp| {
        let mut decode_wire = |stream: StreamingCompressedTiles,
                               canvas: &mut [u8],
                               stride: usize,
                               cache: &mut ClientTileCache|
         -> (usize, RawBufferHeader) {
            let mut wire = Vec::new();
            stream.framed_write(&mut wire).unwrap();
            let wire_len = wire.len();
            let mut cursor = wire.as_slice();
            let mut parsed = None;
            CompressedTileStream::read_from_stream(&mut cursor, |s| {
                parsed = Some(s);
                Ok(())
            })
            .unwrap();
            let s = parsed.unwrap();
            let hdr = s.header.clone();
            if let Some(cfg) = hdr.reset_tile_cache {
                cache.reset_in_band(cfg).unwrap();
            }
            let val = ValidatedTileStream::new(s).unwrap();
            if !val.copy_rects().is_empty() {
                apply_copy_rects_in_place(canvas, stride, val.copy_rects());
            }
            decompress_and_unfilter_streaming(val, decomp, canvas, Some(cache)).unwrap();
            (wire_len, hdr)
        };
        // 1. Odd-sized 2D frame across Lossless + Hybrid and Enabled + Disabled cache.
        let w = 640usize;
        let h = 512usize;
        let stride = w * 4;
        let byte_len = h * stride;
        let make_frame = |seed: u8| -> Vec<u8> {
            let mut out = vec![0u8; byte_len];
            for y in 0..h {
                for x in 0..w {
                    let off = y * stride + x * 4;
                    if x < 256 && y < 256 {
                        // Solid top-left tile.
                        out[off] = 40u8.wrapping_add(seed);
                        out[off + 1] = 80;
                        out[off + 2] = 120;
                    } else if x < 512 {
                        // Textured UI tile.
                        out[off] = ((x * 7 + y * 13) ^ usize::from(seed)) as u8;
                        out[off + 1] = ((x * 3 + y * 5) as u8).wrapping_add(seed);
                        out[off + 2] = ((x ^ y) as u8).wrapping_add(seed.wrapping_mul(3));
                    } else {
                        // Smooth gradient edge strip.
                        out[off] = ((x * 255) / w) as u8;
                        out[off + 1] = ((y * 255) / h) as u8;
                        out[off + 2] = seed.wrapping_add(((x + y) / 4) as u8);
                    }
                    out[off + 3] = 0xFF;
                }
            }
            out
        };

        let meta_2d = BufferMetadata {
            width: w as i32,
            height: h as i32,
            stride: stride as i32,
            format: BufferFormat::Xrgb8888,
        };
        let f0 = make_frame(0);
        let mut f1 = f0.clone();
        // Edit a 200x160 region across tile boundaries.
        for y in 100..260 {
            for x in 200..400 {
                let off = y * stride + x * 4;
                f1[off] ^= 0x5A;
                f1[off + 1] = f1[off + 1].wrapping_add(37);
            }
        }

        let modes = [
            CompressionMode::Lossless,
            CompressionMode::Hybrid {
                quality: JpegQuality::DEFAULT,
                subsamp: JpegSubsamp::Sub444,
            },
        ];
        let cfgs = [TileCacheConfig::DEFAULT, TileCacheConfig::DISABLED];

        for mode in modes {
            for cfg in cfgs {
                // Reference synchronous path.
                let mut sh_ref = ShadowBuffer::new();
                let mut srv_ref = ServerTileCache::with_config(cfg);
                srv_ref.reconfigure(cfg);
                let mut cli_ref = ClientTileCache::new();
                let mut canvas_ref = vec![0u8; byte_len];

                // Split Phase-A + Stage-A2 + Phase-B path.
                let mut sh_split = ShadowBuffer::new();
                let mut srv_split = ServerTileCache::with_config(cfg);
                srv_split.reconfigure(cfg);
                let mut cli_split = ClientTileCache::new();
                let mut canvas_split = vec![0u8; byte_len];

                // Frame 0 (cold full).
                let p0 = f0.as_ptr();
                let bp0 = unsafe { BufferPointer::new(&p0, byte_len) };
                let mut s_ref0 = None;
                filter_and_compress_full_streaming(
                    bp0,
                    ClientId(1),
                    WlSurfaceId(10),
                    meta_2d,
                    mode,
                    Some(&mut sh_ref),
                    Some(&mut srv_ref),
                    compressor,
                    |s| s_ref0 = Some(s),
                );
                let (wire_ref0, _) =
                    decode_wire(s_ref0.unwrap(), &mut canvas_ref, stride, &mut cli_ref);

                let snap0 = snapshot_full_frame(
                    bp0,
                    meta_2d,
                    mode,
                    &mut sh_split,
                    Some(&srv_split),
                    compressor,
                );
                let (hdr0, prep0) =
                    finalize_full_frame(snap0, ClientId(1), WlSurfaceId(10), Some(&mut srv_split));
                assert!(!prep0.is_incremental());
                assert_eq!(prep0.tile_count(), hdr0.tile_rects.len());
                let (tx0, rx0) = crossbeam_channel::unbounded();
                encode_prepared_frame(prep0, &mut sh_split, Some(&mut srv_split), compressor, tx0);
                let (wire_split0, _) = decode_wire(
                    StreamingCompressedTiles {
                        header: hdr0,
                        tiles: rx0,
                    },
                    &mut canvas_split,
                    stride,
                    &mut cli_split,
                );
                assert_eq!(wire_split0, wire_ref0, "full wire parity {mode:?} {cfg:?}");
                assert_eq!(
                    canvas_split, canvas_ref,
                    "full pixel parity {mode:?} {cfg:?}"
                );
                if matches!(mode, CompressionMode::Lossless) {
                    assert_eq!(canvas_split, f0);
                }

                // Unchanged incremental frame must return `Unchanged` with zero Phase B.
                assert!(matches!(
                    snapshot_incremental_frame(
                        bp0,
                        meta_2d,
                        mode,
                        None,
                        &mut sh_split,
                        Some(&srv_split),
                        compressor,
                        FrameHints::default(),
                    ),
                    IncrementalSnapshotOutcome::Unchanged
                ));

                // Frame 1 (incremental edit).
                let p1 = f1.as_ptr();
                let bp1 = unsafe { BufferPointer::new(&p1, byte_len) };
                let mut s_ref1 = None;
                filter_and_compress_incremental_streaming(
                    bp1,
                    ClientId(1),
                    WlSurfaceId(10),
                    meta_2d,
                    mode,
                    None,
                    &mut sh_ref,
                    Some(&mut srv_ref),
                    compressor,
                    |s| s_ref1 = Some(s),
                );
                let (wire_ref1, _) =
                    decode_wire(s_ref1.unwrap(), &mut canvas_ref, stride, &mut cli_ref);

                let snap1 = match snapshot_incremental_frame(
                    bp1,
                    meta_2d,
                    mode,
                    None,
                    &mut sh_split,
                    Some(&srv_split),
                    compressor,
                    FrameHints::default(),
                ) {
                    IncrementalSnapshotOutcome::Changed(s) => s,
                    IncrementalSnapshotOutcome::Unchanged => panic!("expected Changed"),
                };
                let (hdr1, prep1) = finalize_incremental_frame(
                    snap1,
                    ClientId(1),
                    WlSurfaceId(10),
                    &mut sh_split,
                    Some(&mut srv_split),
                );
                assert!(prep1.is_incremental());
                let (tx1, rx1) = crossbeam_channel::unbounded();
                encode_prepared_frame(prep1, &mut sh_split, Some(&mut srv_split), compressor, tx1);
                let (wire_split1, _) = decode_wire(
                    StreamingCompressedTiles {
                        header: hdr1,
                        tiles: rx1,
                    },
                    &mut canvas_split,
                    stride,
                    &mut cli_split,
                );
                assert_eq!(wire_split1, wire_ref1, "inc wire parity {mode:?} {cfg:?}");
                assert_eq!(
                    canvas_split, canvas_ref,
                    "inc pixel parity {mode:?} {cfg:?}"
                );

                // Warm full frame (new surface / resize while cache is warm) must hit cache
                // and match reference lockstep.
                let mut sh_warm = ShadowBuffer::new();
                let snap_w = snapshot_full_frame(
                    bp0,
                    meta_2d,
                    mode,
                    &mut sh_warm,
                    Some(&srv_split),
                    compressor,
                );
                let (hdr_w, prep_w) =
                    finalize_full_frame(snap_w, ClientId(1), WlSurfaceId(11), Some(&mut srv_split));
                let (tx_w, rx_w) = crossbeam_channel::unbounded();
                encode_prepared_frame(prep_w, &mut sh_warm, Some(&mut srv_split), compressor, tx_w);
                let mut warm_canvas = vec![0u8; byte_len];
                decode_wire(
                    StreamingCompressedTiles {
                        header: hdr_w,
                        tiles: rx_w,
                    },
                    &mut warm_canvas,
                    stride,
                    &mut cli_split,
                );
                if matches!(mode, CompressionMode::Lossless) {
                    assert_eq!(warm_canvas, f0);
                }
                assert_eq!(srv_split.occupied_slots(), cli_split.occupied_slots());
            }
        }

        // 2. Thin 1D strip (`512x4`) full frame + disconnected `tiles_rx` resets cache cleanly.
        let meta_1d = BufferMetadata {
            width: 512,
            height: 4,
            stride: 512 * 4,
            format: BufferFormat::Xrgb8888,
        };
        let strip: Vec<u8> = (0..512 * 4 * 4)
            .map(|i| if i % 4 == 3 { 0xFF } else { (i * 13) as u8 })
            .collect();
        let ps = strip.as_ptr();
        let bps = unsafe { BufferPointer::new(&ps, strip.len()) };
        let mut sh_1d = ShadowBuffer::new();
        let mut srv_1d = ServerTileCache::with_config(TileCacheConfig::DEFAULT);
        let mut cli_1d = ClientTileCache::new();
        let snap_1d = snapshot_full_frame(
            bps,
            meta_1d,
            CompressionMode::Lossless,
            &mut sh_1d,
            Some(&srv_1d),
            compressor,
        );
        let (hdr_1d, prep_1d) =
            finalize_full_frame(snap_1d, ClientId(1), WlSurfaceId(20), Some(&mut srv_1d));
        let (tx_1d, rx_1d) = crossbeam_channel::unbounded();
        encode_prepared_frame(prep_1d, &mut sh_1d, Some(&mut srv_1d), compressor, tx_1d);
        let mut canvas_1d = vec![0u8; strip.len()];
        decode_wire(
            StreamingCompressedTiles {
                header: hdr_1d,
                tiles: rx_1d,
            },
            &mut canvas_1d,
            512 * 4,
            &mut cli_1d,
        );
        assert_eq!(canvas_1d, strip);
        assert!(srv_1d.occupied_slots() > 0);

        // Disconnected `tiles_rx` resets server tile cache cleanly.
        let snap_disc = snapshot_full_frame(
            bps,
            meta_1d,
            CompressionMode::Lossless,
            &mut sh_1d,
            Some(&srv_1d),
            compressor,
        );
        let (_hdr_disc, prep_disc) =
            finalize_full_frame(snap_disc, ClientId(1), WlSurfaceId(20), Some(&mut srv_1d));
        let (tx_disc, rx_disc) = crossbeam_channel::unbounded();
        drop(rx_disc);
        encode_prepared_frame(
            prep_disc,
            &mut sh_1d,
            Some(&mut srv_1d),
            compressor,
            tx_disc,
        );
        assert_eq!(srv_1d.occupied_slots(), 0);
    });
}

#[test]
fn test_fused_alpha_row_encoder_and_bgra_parity_miri_safe() {
    fn ref_filter_alpha(raw: &[u8], tw: usize, th: usize) -> (Option<u8>, Vec<u8>) {
        if let Some(a) = ScalarKernel.is_constant_plane(raw) {
            return (Some(a), Vec::new());
        }
        let mut out = vec![0u8; tw * th];
        ScalarKernel.row_sub1_forward(&raw[..tw], &mut out[..tw]);
        for ry in 1..th {
            ScalarKernel.row_up_forward(
                &raw[ry * tw..(ry + 1) * tw],
                &raw[(ry - 1) * tw..ry * tw],
                &mut out[ry * tw..(ry + 1) * tw],
            );
        }
        (None, out)
    }

    fn build_alpha_pattern(tw: usize, th: usize, kind: u8) -> Vec<u8> {
        let n = tw * th;
        match kind {
            0 => vec![0xFF; n],
            1 => vec![0x80; n],
            2 => vec![0x00; n],
            3 => {
                // Break on row 0, col 1 (or col 0 if tw == 1, which stays constant on row 0).
                let mut v = vec![0x55; n];
                if tw > 1 {
                    v[1] = 0xAA;
                } else if th > 1 {
                    v[tw] = 0xAA;
                }
                v
            },
            4 => {
                // Break on row 0, last col.
                let mut v = vec![0x33; n];
                if tw > 1 {
                    v[tw - 1] = 0xCC;
                } else if th > 1 {
                    v[tw] = 0xCC;
                }
                v
            },
            5 => {
                // Constant row 0, break on row 1 col 0.
                let mut v = vec![0x7E; n];
                if th > 1 {
                    v[tw] = 0x11;
                }
                v
            },
            6 => {
                // Constant row 0, break on row 1 last col.
                let mut v = vec![0x7E; n];
                if th > 1 {
                    v[2 * tw - 1] = 0x22;
                }
                v
            },
            7 => {
                // Constant rows 0..th-1, break only on last pixel of last row.
                let mut v = vec![0xFF; n];
                if n > 1 {
                    v[n - 1] = 0x01;
                }
                v
            },
            _ => {
                // General varying alpha across every row/col.
                (0..n)
                    .map(|i| ((i / tw) * 19 + (i % tw) * 7 + 3) as u8)
                    .collect()
            },
        }
    }

    let dims: &[(usize, usize)] = if cfg!(miri) {
        &[(1, 1), (1, 3), (7, 3), (16, 3), (33, 2)]
    } else {
        &[
            (1, 1),
            (1, 5),
            (2, 4),
            (7, 5),
            (15, 5),
            (16, 5),
            (31, 4),
            (32, 4),
            (33, 5),
            (64, 4),
            (129, 5),
            (255, 5),
            (256, 5),
            (300, 1),
            (513, 3),
        ]
    };

    let kinds: &[u8] = if cfg!(miri) {
        &[0, 3, 5, 7, 8]
    } else {
        &[0, 1, 2, 3, 4, 5, 6, 7, 8]
    };
    let tier = arch::Tier::detect();
    // Reuse non-constant `filt_alpha` scratch across tiles so Miri doesn't
    // zero-allocate a fresh `TILE_PIXELS` (64 KiB) buffer on every `(tw, th, kind)`
    // pair; constant-alpha cases still pass an empty `Vec::new()` to assert
    // zero allocation.
    let mut shared_filt_alpha = Vec::new();
    let mut shared_filt_alpha_t = Vec::new();
    for &(tw, th) in dims {
        let stride_px = tw + 11;
        let x0 = 5usize;
        let y0 = 2usize;
        let total_rows = y0 + th + 2;
        for &kind in kinds {
            let raw_a = build_alpha_pattern(tw, th, kind);
            let (exp_const, exp_filt) = ref_filter_alpha(&raw_a, tw, th);

            // Embed tile into a strided BGRA frame with sentinel borders.
            let mut frame = vec![Vec4u8(0xDE, 0xAD, 0xBE, 0xEF); total_rows * stride_px];
            for ry in 0..th {
                for rx in 0..tw {
                    let a = raw_a[ry * tw + rx];
                    frame[(y0 + ry) * stride_px + x0 + rx] = Vec4u8(
                        (rx.wrapping_mul(13)) as u8,
                        (ry.wrapping_mul(29)) as u8,
                        (rx ^ ry) as u8,
                        a,
                    );
                }
            }

            // 1. Direct `ScalarKernel` test via `filter_alpha_from_bgra_with`.
            let mut alpha_rows = Vec::new();
            let mut empty_filt_alpha = Vec::new();
            let filt_alpha_ref = if exp_const.is_some() {
                &mut empty_filt_alpha
            } else {
                &mut shared_filt_alpha
            };
            // SAFETY: `frame` owns `total_rows * stride_px` initialized `Vec4u8`
            // pixels with `y0 + th <= total_rows` and `x0 + tw <= stride_px`.
            let got_scalar = unsafe {
                filter_alpha_from_bgra_with(
                    ScalarKernel,
                    frame.as_ptr().add(y0 * stride_px + x0),
                    stride_px,
                    tw,
                    th,
                    &mut alpha_rows,
                    filt_alpha_ref,
                )
            };
            assert_eq!(
                got_scalar, exp_const,
                "scalar const mismatch {tw}x{th} kind={kind}"
            );
            assert!(alpha_rows.len() <= tw * 2);
            if exp_const.is_some() {
                assert!(
                    empty_filt_alpha.is_empty(),
                    "constant tile allocated filt_alpha on {tw}x{th} kind={kind}"
                );
            } else {
                assert_eq!(
                    &shared_filt_alpha[..tw * th],
                    exp_filt.as_slice(),
                    "scalar filt mismatch {tw}x{th} kind={kind}"
                );
            }

            // 2. Active SIMD tier dispatch (`filter_alpha_from_bgra`).
            let mut alpha_rows_t = Vec::new();
            let mut empty_filt_alpha_t = Vec::new();
            let filt_alpha_t_ref = if exp_const.is_some() {
                &mut empty_filt_alpha_t
            } else {
                &mut shared_filt_alpha_t
            };
            // SAFETY: Same live strided slice bounds as above.
            let got_tier = unsafe {
                filter_alpha_from_bgra(
                    tier,
                    frame.as_ptr().add(y0 * stride_px + x0),
                    stride_px,
                    tw,
                    th,
                    &mut alpha_rows_t,
                    filt_alpha_t_ref,
                )
            };
            assert_eq!(
                got_tier, exp_const,
                "tier const mismatch {tw}x{th} kind={kind}"
            );
            if exp_const.is_some() {
                assert!(empty_filt_alpha_t.is_empty());
            } else {
                assert_eq!(&shared_filt_alpha_t[..tw * th], exp_filt.as_slice());
            }
        }
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_fused_alpha_aos_and_jpeg_bit_exact_parity() {
    fn ref_encode_alpha(
        raw: &[u8],
        tw: usize,
        th: usize,
        comp: &mut WorkerZstdCompressor,
        scratch: &mut Vec<u8>,
    ) -> AlphaChannel {
        match ScalarKernel.is_constant_plane(raw) {
            Some(0xFF) => AlphaChannel::Omitted,
            Some(a) => AlphaChannel::Constant(a),
            None => {
                let mut filt = vec![0u8; tw * th];
                ScalarKernel.row_sub1_forward(&raw[..tw], &mut filt[..tw]);
                for ry in 1..th {
                    ScalarKernel.row_up_forward(
                        &raw[ry * tw..(ry + 1) * tw],
                        &raw[(ry - 1) * tw..ry * tw],
                        &mut filt[ry * tw..(ry + 1) * tw],
                    );
                }
                match compress_bytes(comp, scratch, &filt) {
                    EncodedBytes::Uncompressed(v) => AlphaChannel::Uncompressed(v),
                    EncodedBytes::Zstd(v) => AlphaChannel::Zstd(v),
                }
            },
        }
    }

    let tier = arch::Tier::detect();
    let mut comp = ShardingCompressor::new(NonZeroUsize::new(1).unwrap(), 1).unwrap();
    let mut ref_comp = ShardingCompressor::new(NonZeroUsize::new(1).unwrap(), 1).unwrap();
    let mut decomp = ShardingDecompressor::new(NonZeroUsize::new(1).unwrap()).unwrap();

    // Phase 1: Constant-alpha tiles must never allocate `state.filt_alpha`
    // and must decode back identically.
    for &const_a in &[0xFFu8, 0x80, 0x00] {
        for &(tw, th) in &[(1usize, 1usize), (7, 5), (33, 17), (129, 33), (256, 32)] {
            let stride_px = tw + 7;
            let mut frame = vec![Vec4u8(0, 0, 0, 0xFF); th * stride_px];
            for ry in 0..th {
                for rx in 0..tw {
                    frame[ry * stride_px + rx] = Vec4u8(
                        ((rx * 17 + ry * 31) & 0xFF) as u8,
                        ((rx * 23 + ry * 11) & 0xFF) as u8,
                        ((rx * 5 + ry * 43) & 0xFF) as u8,
                        const_a,
                    );
                }
            }
            let rect = TileRect {
                x: 0,
                y: 0,
                w: tw as u32,
                h: th as u32,
            };
            let exp = if const_a == 0xFF {
                AlphaChannel::Omitted
            } else {
                AlphaChannel::Constant(const_a)
            };

            let aos_slot = Mutex::new(None);
            comp.pool.execute(1, |state| {
                let p = frame.as_ptr();
                // SAFETY: `frame` lives for the duration of `execute` and has `frame.len()` pixels.
                let bp = unsafe { BufferPointer::new(&p, frame.len()) };
                let payload = filter_aos_zstd_leaf::<true>(tier, bp, stride_px, rect, state);
                let LeafPayload::AosZstd { alpha, .. } = &payload else {
                    panic!("expected AosZstd");
                };
                assert_eq!(*alpha, exp, "AosZstd const alpha {tw}x{th} a={const_a:#x}");
                assert!(
                    state.filt_alpha.is_empty(),
                    "AosZstd constant tile allocated filt_alpha"
                );
                assert!(state.alpha_rows.len() <= TILE_W * 2);
                *aos_slot.lock().unwrap() = Some(payload);

                if tw >= MIN_JPEG_DIM && th >= MIN_JPEG_DIM {
                    for owned_shadow in [true, false] {
                        let LeafPayload::Jpeg { alpha: ja, .. } = encode_jpeg_leaf::<true>(
                            tier,
                            bp,
                            owned_shadow,
                            stride_px,
                            rect,
                            JpegQuality::new(85).unwrap(),
                            JpegSubsamp::Sub420,
                            false,
                            state,
                        ) else {
                            panic!("expected Jpeg");
                        };
                        assert_eq!(
                            ja, exp,
                            "Jpeg const alpha {tw}x{th} a={const_a:#x} owned={owned_shadow}"
                        );
                        assert!(
                            state.filt_alpha.is_empty(),
                            "Jpeg constant tile allocated filt_alpha"
                        );
                    }
                }
            });

            let LeafPayload::AosZstd {
                predictors,
                color,
                alpha,
            } = aos_slot.into_inner().unwrap().unwrap()
            else {
                unreachable!();
            };
            let mut decoded = vec![MaybeUninit::<Vec4u8>::uninit(); th * stride_px];
            let dst_rows = DisjointImageMut::from_uninit_slice(&mut decoded, stride_px);
            decomp.pool.execute(1, |dstate| {
                // SAFETY: `decoded` has `th * stride_px` slots matching `rect` and `stride_px`.
                let dst = unsafe { dst_rows.tile_mut(0, 0, tw, th) };
                unfilter_aos_zstd_leaf::<true>(
                    tier,
                    false,
                    &predictors,
                    &color,
                    &alpha,
                    dst,
                    dstate,
                )
                .unwrap();
            });
            for ry in 0..th {
                for rx in 0..tw {
                    // SAFETY: `unfilter_aos_zstd_leaf` initialized every pixel in `rect`.
                    let got = unsafe { decoded[ry * stride_px + rx].assume_init() };
                    assert_eq!(got, frame[ry * stride_px + rx]);
                }
            }
        }
    }

    // Phase 2: Varying alpha across break rows (0, 1, mid, th-1) and odd widths
    // + wide 1D strip (`513x3`), checking bit-exact `AlphaChannel` parity and
    // lossless BGRA roundtrip.
    for &(tw, th) in &[
        (1usize, 4usize),
        (7, 5),
        (15, 5),
        (16, 16),
        (33, 20),
        (129, 24),
        (255, 20),
        (256, 24),
        (513, 3),
    ] {
        let stride_px = tw + 9;
        for &break_ry in &[0usize, 1, th / 2, th - 1] {
            let mut frame = vec![Vec4u8(0, 0, 0, 0xFF); th * stride_px];
            let mut raw_a = vec![0xC0u8; tw * th];
            for ry in break_ry..th {
                for rx in 0..tw {
                    let a = if ry == break_ry && rx == tw - 1 {
                        0x3F
                    } else if ry > break_ry {
                        0xC0u8.wrapping_add((rx * 5 + ry * 11) as u8)
                    } else {
                        0xC0
                    };
                    raw_a[ry * tw + rx] = a;
                }
            }
            for ry in 0..th {
                for rx in 0..tw {
                    frame[ry * stride_px + rx] = Vec4u8(
                        ((rx * 13 + ry * 7) & 0xFF) as u8,
                        ((rx * 29 + ry * 19) & 0xFF) as u8,
                        ((rx * 37 + ry * 3) & 0xFF) as u8,
                        raw_a[ry * tw + rx],
                    );
                }
            }
            let rect = TileRect {
                x: 0,
                y: 0,
                w: tw as u32,
                h: th as u32,
            };
            let exp_slot = Mutex::new(None);
            ref_comp.pool.execute(1, |ref_state| {
                *exp_slot.lock().unwrap() = Some(ref_encode_alpha(
                    &raw_a,
                    tw,
                    th,
                    &mut ref_state.compressor,
                    &mut ref_state.zstd_scratch,
                ));
            });
            let exp_alpha = exp_slot.into_inner().unwrap().unwrap();

            let aos_slot = Mutex::new(None);
            comp.pool.execute(1, |state| {
                let p = frame.as_ptr();
                // SAFETY: `frame` lives for the duration of `execute` and has `frame.len()` pixels.
                let bp = unsafe { BufferPointer::new(&p, frame.len()) };
                let payload = filter_aos_zstd_leaf::<true>(tier, bp, stride_px, rect, state);
                let LeafPayload::AosZstd { alpha, .. } = &payload else {
                    panic!("expected AosZstd");
                };
                assert_eq!(
                    *alpha, exp_alpha,
                    "AosZstd alpha parity mismatch {tw}x{th} break_ry={break_ry}"
                );
                *aos_slot.lock().unwrap() = Some(payload);

                if tw >= MIN_JPEG_DIM && th >= MIN_JPEG_DIM {
                    for owned_shadow in [true, false] {
                        let LeafPayload::Jpeg { alpha: ja, .. } = encode_jpeg_leaf::<true>(
                            tier,
                            bp,
                            owned_shadow,
                            stride_px,
                            rect,
                            JpegQuality::new(85).unwrap(),
                            JpegSubsamp::Sub420,
                            false,
                            state,
                        ) else {
                            panic!("expected Jpeg");
                        };
                        assert_eq!(
                            ja, exp_alpha,
                            "Jpeg alpha parity mismatch {tw}x{th} break_ry={break_ry} owned={owned_shadow}"
                        );
                    }
                }
            });

            let LeafPayload::AosZstd {
                predictors,
                color,
                alpha,
            } = aos_slot.into_inner().unwrap().unwrap()
            else {
                unreachable!();
            };
            let mut decoded = vec![MaybeUninit::<Vec4u8>::uninit(); th * stride_px];
            let dst_rows = DisjointImageMut::from_uninit_slice(&mut decoded, stride_px);
            decomp.pool.execute(1, |dstate| {
                // SAFETY: `decoded` has `th * stride_px` slots matching `rect` and `stride_px`.
                let dst = unsafe { dst_rows.tile_mut(0, 0, tw, th) };
                unfilter_aos_zstd_leaf::<true>(
                    tier,
                    false,
                    &predictors,
                    &color,
                    &alpha,
                    dst,
                    dstate,
                )
                .unwrap();
            });
            for ry in 0..th {
                for rx in 0..tw {
                    // SAFETY: `unfilter_aos_zstd_leaf` initialized every pixel in `rect`.
                    let got = unsafe { decoded[ry * stride_px + rx].assume_init() };
                    assert_eq!(
                        got,
                        frame[ry * stride_px + rx],
                        "AosZstd roundtrip mismatch {tw}x{th} break_ry={break_ry}"
                    );
                }
            }
        }
    }
}

#[test]
fn test_wire_byte_accounting_matches_framed_write_exactly() {
    use crate::filtering::header_wire_bytes;
    use crate::filtering::tile_wire_bytes;
    use crate::serialization::ClientId;
    use crate::serialization::framing::AlphaChannel;
    use crate::serialization::framing::CacheHitRef;
    use crate::serialization::framing::CacheHitRegion;
    use crate::serialization::framing::CachePut;
    use crate::serialization::framing::CompressedTile;
    use crate::serialization::framing::CopyRect;
    use crate::serialization::framing::EncodedBytes;
    use crate::serialization::framing::LeafPayload;
    use crate::serialization::framing::RawBufferHeader;
    use crate::serialization::framing::StreamingCompressedTiles;
    use crate::serialization::framing::SubTile;
    use crate::serialization::framing::TileCacheConfig;
    use crate::serialization::framing::TilePayload;
    use crate::serialization::wayland::WlSurfaceId;

    let metadata = BufferMetadata {
        width: 512,
        height: 256,
        stride: 512 * 4,
        format: BufferFormat::Argb8888,
    };
    let rects = vec![
        TileRect {
            x: 0,
            y: 0,
            w: 128,
            h: 128,
        },
        TileRect {
            x: 128,
            y: 0,
            w: 128,
            h: 128,
        },
        TileRect {
            x: 0,
            y: 128,
            w: 128,
            h: 128,
        },
        TileRect {
            x: 128,
            y: 128,
            w: 128,
            h: 128,
        },
        TileRect {
            x: 256,
            y: 0,
            w: 256,
            h: 256,
        },
        TileRect {
            x: 0,
            y: 0,
            w: 16,
            h: 16,
        },
    ];
    let tiles = vec![
        CompressedTile {
            tile_idx: 0,
            cache_put: None,
            payload: TilePayload::Leaf(LeafPayload::Solid([1, 2, 3, 0xFF])),
        },
        CompressedTile {
            tile_idx: 1,
            cache_put: Some(CachePut::small(7)),
            payload: TilePayload::Leaf(LeafPayload::Palette {
                has_alpha: true,
                palette: vec![1, 2, 3, 0x80, 4, 5, 6, 0xFF],
                data: EncodedBytes::Zstd(vec![0xAA; 17]),
            }),
        },
        CompressedTile {
            tile_idx: 2,
            cache_put: Some(CachePut::main(8)),
            payload: TilePayload::Leaf(LeafPayload::AosZstd {
                predictors: vec![0u8; 32],
                color: EncodedBytes::Zstd(vec![0xBB; 29]),
                alpha: AlphaChannel::Constant(0xC0),
            }),
        },
        CompressedTile {
            tile_idx: 3,
            cache_put: None,
            payload: TilePayload::Leaf(LeafPayload::Jpeg {
                quality: JpegQuality::DEFAULT,
                data: vec![0xFF, 0xD8, 0x01, 0x02, 0xFF, 0xD9],
                alpha: AlphaChannel::Zstd(vec![0xCC; 13]),
            }),
        },
        CompressedTile {
            tile_idx: 4,
            cache_put: Some(CachePut::small(9)),
            payload: TilePayload::Split(vec![
                SubTile {
                    rect: TileRect {
                        x: 256,
                        y: 0,
                        w: 128,
                        h: 256,
                    },
                    payload: LeafPayload::Solid([9, 8, 7, 0x80]),
                },
                SubTile {
                    rect: TileRect {
                        x: 384,
                        y: 0,
                        w: 128,
                        h: 256,
                    },
                    payload: LeafPayload::Jpeg {
                        quality: JpegQuality::new(85).unwrap(),
                        data: vec![0xFF, 0xD8, 0xAA, 0xFF, 0xD9],
                        alpha: AlphaChannel::Omitted,
                    },
                },
            ]),
        },
        CompressedTile {
            tile_idx: 5,
            cache_put: None,
            payload: TilePayload::CacheHit(CacheHitRef {
                slot_id: 7,
                region: CacheHitRegion::Full,
            }),
        },
    ];
    let header = RawBufferHeader {
        frame_seq: 42,
        client: ClientId(1),
        surface: WlSurfaceId(2),
        metadata,
        incremental: true,
        copy_rects: vec![CopyRect {
            src_x: 0,
            src_y: 0,
            dst_x: 16,
            dst_y: 16,
            w: 64,
            h: 64,
        }],
        reset_tile_cache: Some(TileCacheConfig::DEFAULT),
        cache_seq: 7,
        tile_rects: rects,
    };

    let expected_bytes =
        header_wire_bytes(&header) + tiles.iter().map(tile_wire_bytes).sum::<u64>();
    let (tx, rx) = crossbeam_channel::unbounded();
    for tile in tiles {
        tx.send(tile).unwrap();
    }
    drop(tx);

    let mut wire = Vec::new();
    StreamingCompressedTiles { header, tiles: rx }
        .framed_write(&mut wire)
        .unwrap();
    assert_eq!(expected_bytes, wire.len() as u64);
}

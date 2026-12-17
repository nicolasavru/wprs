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

use std::mem::MaybeUninit;
use std::num::NonZeroUsize;
use std::sync::Mutex;

use proptest::prelude::*;
use rkyv::util::AlignedVec;

use super::assert_canvas_matches_frame;
use super::assert_decodes_at_both_alignments;
use super::fill_smooth_photo;
use super::fill_ui_text;
use super::make_textured_document;
use super::rect_psnr_rgb;
use super::test_roundtrip_2d;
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
use crate::filtering::decompress_and_unfilter;
use crate::filtering::decompress_and_unfilter_streaming;
use crate::filtering::encode::MIN_JPEG_DIM;
use crate::filtering::encode::encode_jpeg_leaf;
use crate::filtering::encode::fast_log2_f32;
use crate::filtering::encode::filter_alpha_from_bgra;
use crate::filtering::encode::filter_alpha_from_bgra_with;
use crate::filtering::encode::filter_and_compress_full_streaming_with_tier;
use crate::filtering::encode::filter_and_compress_incremental_streaming_with_tier;
use crate::filtering::encode::filter_aos_zstd_leaf;
use crate::filtering::encode::filter_hybrid_tile;
use crate::filtering::encode::filter_lossless_leaf;
use crate::filtering::encode::filter_non_palette_lossless_leaf;
use crate::filtering::encode::probe_literal_only_huffman;
use crate::filtering::encode::try_encode_palette_leaf;
use crate::filtering::encode_prepared_frame;
use crate::filtering::filter_and_compress;
use crate::filtering::filter_and_compress_full_streaming;
use crate::filtering::filter_and_compress_incremental_streaming;
use crate::filtering::finalize_full_frame;
use crate::filtering::finalize_incremental_frame;
use crate::filtering::phase_a::tile_quadrants;
use crate::filtering::snapshot_full_frame;
use crate::filtering::snapshot_incremental_frame;
use crate::filtering::tile_cache::TileEncodeMeta;
use crate::filtering::tile_hash::RectScanMeta;
use crate::filtering::view::EncodeImage;
use crate::filtering::view::ImagePointer;
use crate::filtering::view::OwnedImagePointer;
use crate::filtering::view::TileViewMut;
use crate::serialization::ClientId;
use crate::serialization::framing::AlphaChannel;
use crate::serialization::framing::CompressedTile;
use crate::serialization::framing::CompressedTileStream;
use crate::serialization::framing::CompressedTiles;
use crate::serialization::framing::CompressionMode;
use crate::serialization::framing::EncodedBytes;
use crate::serialization::framing::JpegSubsamp;
use crate::serialization::framing::LeafPayload;
use crate::serialization::framing::RowBand;
use crate::serialization::framing::SUBTILE_H;
use crate::serialization::framing::SUBTILE_W;
use crate::serialization::framing::StreamingCompressedTiles;
use crate::serialization::framing::SubTile;
use crate::serialization::framing::TILE_W;
use crate::serialization::framing::TilePayload;
use crate::serialization::framing::TileRect;
use crate::serialization::wayland::BufferFormat;
use crate::serialization::wayland::BufferMetadata;
use crate::serialization::wayland::WlSurfaceId;
use crate::sharding_compression::CompressorWorkerState;
use crate::sharding_compression::ShardingCompressor;
use crate::sharding_compression::ShardingDecompressor;
use crate::sharding_compression::WorkerZstdCompressor;
use crate::sharding_compression::compress_bytes;
use crate::vec4u8::Vec4u8;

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
            assert!(matches!(
                tiles.tiles[0].payload,
                TilePayload::Leaf(LeafPayload::Palette { has_alpha, .. })
                    if has_alpha == translucent
            ));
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
        assert!(matches!(
            t_opaque_argb.tiles[0].payload,
            TilePayload::Leaf(LeafPayload::AosZstd {
                alpha: AlphaChannel::Omitted,
                ..
            })
        ));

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
        assert!(matches!(
            t_const_a.tiles[0].payload,
            TilePayload::Leaf(LeafPayload::AosZstd {
                alpha: AlphaChannel::Constant(0x80),
                ..
            })
        ));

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
        assert!(matches!(
            t_var_a.tiles[0].payload,
            TilePayload::Leaf(LeafPayload::AosZstd {
                alpha: AlphaChannel::Uncompressed(_) | AlphaChannel::Zstd(_),
                ..
            })
        ));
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
fn test_incremental_quadrant_skip_and_shadow_sync() {
    with_test_codec(|compressor, decompressor| {
        let tr = |x, y, w, h| TileRect { x, y, w, h };

        for format in [BufferFormat::Argb8888, BufferFormat::Xrgb8888] {
            for pad_bytes in [0i32, 16i32] {
                let width = 400i32;
                let height = 360i32;
                let stride = width * 4 + pad_bytes;
                let stride_us = stride as usize;
                let vis_bytes = (width * 4) as usize;
                let len = stride_us * height as usize;
                let metadata = BufferMetadata {
                    width,
                    height,
                    stride,
                    format,
                };

                let mut frame = test_vec(len);
                let mut shadow = ShadowBuffer::new();
                let mut client_canvas = AlignedVec::<64>::with_capacity(len);
                client_canvas.resize(len, 0xCC);

                let apply_stream = |streaming: StreamingCompressedTiles,
                                    decomp: &mut ShardingDecompressor,
                                    canvas: &mut [u8]| {
                    let mut wire = Vec::new();
                    streaming.framed_write(&mut wire).unwrap();
                    let mut rdr = wire.as_slice();
                    let mut rx_stream = None;
                    CompressedTileStream::read_from_stream(&mut rdr, |s| {
                        rx_stream = Some(s);
                        Ok(())
                    })
                    .unwrap();
                    assert!(rdr.is_empty());
                    let validated = ValidatedTileStream::new(rx_stream.unwrap()).unwrap();
                    decompress_and_unfilter_streaming(validated, decomp, canvas, None).unwrap();
                };

                let check_canvas = |canvas: &[u8], expected: &[u8]| {
                    for y in 0..height as usize {
                        let row = y * stride_us;
                        for x in 0..width as usize {
                            let px = row + x * 4;
                            let exp_a = if format == BufferFormat::Xrgb8888 {
                                0xFF
                            } else {
                                expected[px + 3]
                            };
                            assert_eq!(
                                &canvas[px..px + 4],
                                &[expected[px], expected[px + 1], expected[px + 2], exp_a],
                                "pixel ({x},{y}) mismatch (format={format:?}, pad={pad_bytes})"
                            );
                        }
                        assert_eq!(
                            &canvas[row + vis_bytes..row + stride_us],
                            &vec![0xCCu8; pad_bytes as usize][..],
                            "stride padding modified on row {y}"
                        );
                    }
                };

                let set_px = |buf: &mut [u8], x: usize, y: usize, bgr_xor: u8, a_xor: u8| {
                    let off = y * stride_us + x * 4;
                    buf[off] ^= bgr_xor;
                    buf[off + 1] ^= bgr_xor.rotate_left(1);
                    buf[off + 2] ^= bgr_xor.rotate_left(2);
                    buf[off + 3] ^= a_xor;
                };

                // Step 0: Initial full sync populates `shadow` and client canvas.
                {
                    let ptr = frame.as_ptr();
                    // SAFETY: `frame` outlives `bp`.
                    let bp = unsafe { BufferPointer::new(&ptr, len) };
                    let mut streaming = None;
                    filter_and_compress_full_streaming(
                        bp,
                        ClientId(1),
                        WlSurfaceId(2),
                        metadata,
                        CompressionMode::Lossless,
                        Some(&mut shadow),
                        None,
                        compressor,
                        |s| streaming = Some(s),
                    );
                    apply_stream(streaming.unwrap(), decompressor, &mut client_canvas);
                }
                check_canvas(&client_canvas, &frame);

                // Step 1: Zero-dirty full-frame scan -> returns empty and NEVER calls `on_stream_ready`.
                {
                    let ptr = frame.as_ptr();
                    // SAFETY: `frame` outlives `bp`.
                    let bp = unsafe { BufferPointer::new(&ptr, len) };
                    let mut called = false;
                    let diff = filter_and_compress_incremental_streaming(
                        bp,
                        ClientId(1),
                        WlSurfaceId(2),
                        metadata,
                        CompressionMode::Lossless,
                        None,
                        &mut shadow,
                        None,
                        compressor,
                        |_| called = true,
                    );
                    assert!(diff.is_unchanged());
                    assert!(!called);
                }

                // Step 2: Perturbing ONLY the alpha/X byte -> skipped on Xrgb8888,
                // caught as a tight `1x1` crop on Argb8888!
                set_px(&mut frame, 10, 20, 0, 0x55);
                {
                    let ptr = frame.as_ptr();
                    // SAFETY: `frame` outlives `bp`.
                    let bp = unsafe { BufferPointer::new(&ptr, len) };
                    let mut streaming = None;
                    let diff = filter_and_compress_incremental_streaming(
                        bp,
                        ClientId(1),
                        WlSurfaceId(2),
                        metadata,
                        CompressionMode::Lossless,
                        None,
                        &mut shadow,
                        None,
                        compressor,
                        |s| streaming = Some(s),
                    );
                    if format == BufferFormat::Xrgb8888 {
                        assert!(diff.is_unchanged());
                        assert!(streaming.is_none());
                    } else {
                        assert_eq!(diff.dirty_tiles, vec![tr(10, 20, 1, 1)]);
                        apply_stream(streaming.unwrap(), decompressor, &mut client_canvas);
                    }
                }
                check_canvas(&client_canvas, &frame);

                // Step 3: Scattered single-pixel edits across 4 distinct quadrants
                // emit tight `1x1` cropped rects in raster order.
                set_px(&mut frame, 150, 10, 0x33, 0);
                set_px(&mut frame, 390, 5, 0x44, 0);
                set_px(&mut frame, 260, 200, 0x55, 0);
                set_px(&mut frame, 200, 300, 0x66, 0);
                {
                    let ptr = frame.as_ptr();
                    // SAFETY: `frame` outlives `bp`.
                    let bp = unsafe { BufferPointer::new(&ptr, len) };
                    let mut streaming = None;
                    let diff = filter_and_compress_incremental_streaming(
                        bp,
                        ClientId(1),
                        WlSurfaceId(2),
                        metadata,
                        CompressionMode::Lossless,
                        None,
                        &mut shadow,
                        None,
                        compressor,
                        |s| streaming = Some(s),
                    );
                    assert_eq!(
                        diff.dirty_tiles,
                        vec![
                            tr(150, 10, 1, 1),
                            tr(390, 5, 1, 1),
                            tr(260, 200, 1, 1),
                            tr(200, 300, 1, 1),
                        ]
                    );
                    apply_stream(streaming.unwrap(), decompressor, &mut client_canvas);
                }
                check_canvas(&client_canvas, &frame);

                // Step 4: All 4 quadrants exceed the crop threshold in (0,0,256,256)
                // -> coalesces to ONE `256x256` tile! Same for all 2 quadrants in
                // bottom-right (256,256,144,104) -> ONE `144x104` tile!
                for (qx0, qy0, qw, qh) in [
                    (0usize, 0usize, 128usize, 128usize),
                    (128, 0, 128, 128),
                    (0, 128, 128, 128),
                    (128, 128, 128, 128),
                    (256, 256, 128, 104),
                    (384, 256, 16, 104),
                ] {
                    set_px(&mut frame, qx0 + 1, qy0 + 1, 0x11, 0);
                    set_px(&mut frame, qx0 + qw - 2, qy0 + qh - 2, 0x22, 0);
                }
                {
                    let ptr = frame.as_ptr();
                    // SAFETY: `frame` outlives `bp`.
                    let bp = unsafe { BufferPointer::new(&ptr, len) };
                    let mut streaming = None;
                    let diff = filter_and_compress_incremental_streaming(
                        bp,
                        ClientId(1),
                        WlSurfaceId(2),
                        metadata,
                        CompressionMode::Lossless,
                        None,
                        &mut shadow,
                        None,
                        compressor,
                        |s| streaming = Some(s),
                    );
                    assert_eq!(
                        diff.dirty_tiles,
                        vec![tr(0, 0, 256, 256), tr(256, 256, 144, 104)]
                    );
                    apply_stream(streaming.unwrap(), decompressor, &mut client_canvas);
                }
                check_canvas(&client_canvas, &frame);

                // Step 5: `< 8`-row partial band (1D strip): unchanged -> skipped;
                // changed -> emits single 1D strip and updates shadow.
                let thin_band = [RowBand { y0: 40, y1: 43 }];
                {
                    let ptr = frame.as_ptr();
                    // SAFETY: `frame` outlives `bp`.
                    let bp = unsafe { BufferPointer::new(&ptr, len) };
                    let diff = filter_and_compress_incremental_streaming(
                        bp,
                        ClientId(1),
                        WlSurfaceId(2),
                        metadata,
                        CompressionMode::Lossless,
                        Some(&thin_band),
                        &mut shadow,
                        None,
                        compressor,
                        |_| panic!("unchanged 1D strip must not emit stream"),
                    );
                    assert!(diff.is_unchanged());
                }
                set_px(&mut frame, 300, 41, 0x77, 0);
                {
                    let ptr = frame.as_ptr();
                    // SAFETY: `frame` outlives `bp`.
                    let bp = unsafe { BufferPointer::new(&ptr, len) };
                    let mut streaming = None;
                    let diff = filter_and_compress_incremental_streaming(
                        bp,
                        ClientId(1),
                        WlSurfaceId(2),
                        metadata,
                        CompressionMode::Lossless,
                        Some(&thin_band),
                        &mut shadow,
                        None,
                        compressor,
                        |s| streaming = Some(s),
                    );
                    assert_eq!(diff.dirty_tiles, vec![tr(0, 40, 400, 3)]);
                    apply_stream(streaming.unwrap(), decompressor, &mut client_canvas);
                }
                check_canvas(&client_canvas, &frame);

                // Step 6: Immediately re-scanning the full frame sees 0 dirty tiles,
                // proving the shadow buffer stayed bit-exact across all edits.
                {
                    let ptr = frame.as_ptr();
                    // SAFETY: `frame` outlives `bp`.
                    let bp = unsafe { BufferPointer::new(&ptr, len) };
                    let diff = filter_and_compress_incremental_streaming(
                        bp,
                        ClientId(1),
                        WlSurfaceId(2),
                        metadata,
                        CompressionMode::Lossless,
                        None,
                        &mut shadow,
                        None,
                        compressor,
                        |_| panic!("shadow desynchronized after multi-frame edits"),
                    );
                    assert!(diff.is_unchanged());
                }

                // Step 7: Empty bands slice returns empty immediately.
                {
                    let ptr = frame.as_ptr();
                    // SAFETY: `frame` outlives `bp`.
                    let bp = unsafe { BufferPointer::new(&ptr, len) };
                    let diff = filter_and_compress_incremental_streaming(
                        bp,
                        ClientId(1),
                        WlSurfaceId(2),
                        metadata,
                        CompressionMode::Lossless,
                        Some(&[]),
                        &mut shadow,
                        None,
                        compressor,
                        |_| panic!("empty bands must not emit stream"),
                    );
                    assert!(diff.is_unchanged());
                }
            }
        }
    });
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_hybrid_quadtree_merge_split_and_quality() {
    with_test_codec(|compressor, decompressor| {
        let tr = |x, y, w, h| TileRect { x, y, w, h };
        let hybrid_444 = CompressionMode::hybrid_default();

        // 1. All-text `256x256` (both <= 256 palette AND > 256 ClearType with >= 35% bg)
        //    must NOT split and must decode bit-exact (`max_err == 0`).
        let meta_256 = BufferMetadata {
            width: 256,
            height: 256,
            stride: 256 * 4,
            format: BufferFormat::Xrgb8888,
        };
        for cleartype in [false, true] {
            let mut text_buf = vec![0u8; 256 * 256 * 4];
            fill_ui_text(&mut text_buf, 256, tr(0, 0, 256, 256), cleartype);
            let ptr = text_buf.as_ptr();
            // SAFETY: `text_buf` outlives `bp`.
            let bp = unsafe { BufferPointer::new(&ptr, text_buf.len()) };
            let tiles = filter_and_compress(bp, meta_256, hybrid_444, compressor);
            assert_eq!(tiles.tiles.len(), 1);
            if cleartype {
                assert!(matches!(
                    tiles.tiles[0].payload,
                    TilePayload::Leaf(LeafPayload::BandRepRow { .. })
                ));
            } else {
                assert!(matches!(
                    tiles.tiles[0].payload,
                    TilePayload::Leaf(LeafPayload::Palette { .. })
                ));
            }
            assert_decodes_at_both_alignments(&tiles, &text_buf, decompressor);
        }

        // 2. All-photo `256x256` must merge into ONE `LeafPayload::Jpeg` across all
        //    subsampling modes, preserve high PSNR, and write byte 3 == `0xFF` on Xrgb8888.
        let mut photo_buf = vec![0u8; 256 * 256 * 4];
        fill_smooth_photo(&mut photo_buf, 256, tr(0, 0, 256, 256), 0x12);
        for (subsamp, min_psnr) in [
            (JpegSubsamp::Sub444, 38.0),
            (JpegSubsamp::Sub422, 36.0),
            (JpegSubsamp::Sub420, 34.0),
        ] {
            let mode = CompressionMode::Hybrid {
                quality: 90,
                subsamp,
            };
            let ptr = photo_buf.as_ptr();
            // SAFETY: `photo_buf` outlives `bp`.
            let bp = unsafe { BufferPointer::new(&ptr, photo_buf.len()) };
            let tiles = filter_and_compress(bp, meta_256, mode, compressor);
            assert_eq!(tiles.tiles.len(), 1);
            assert!(matches!(
                tiles.tiles[0].payload,
                TilePayload::Leaf(LeafPayload::Jpeg {
                    alpha: AlphaChannel::Omitted,
                    ..
                })
            ));
            let mut out = vec![0x33u8; photo_buf.len()];
            decompress_and_unfilter(&tiles, decompressor, &mut out).unwrap();
            assert!(
                out.as_chunks::<4>().0.iter().all(|px| px[3] == 0xFF),
                "Xrgb8888 JPEG decode must set byte 3 to 0xFF ({subsamp:?})"
            );
            let psnr = rect_psnr_rgb(&photo_buf, &out, 256, tr(0, 0, 256, 256));
            assert!(
                psnr >= min_psnr,
                "expected PSNR >= {min_psnr} dB for {subsamp:?}, got {psnr:.2}"
            );
        }

        // 3. Mixed `256x256` tile (TL palette UI text, TR ClearType text, BL & BR photos)
        //    must emit `TilePayload::Split` of 4 quadrants where text quadrants decode
        //    BIT-EXACT and photo quadrants decode as JPEG with high PSNR through wire framing.
        let mut mixed = vec![0u8; 256 * 256 * 4];
        let q_tl = tr(0, 0, 128, 128);
        let q_tr = tr(128, 0, 128, 128);
        let q_bl = tr(0, 128, 128, 128);
        let q_br = tr(128, 128, 128, 128);
        fill_ui_text(&mut mixed, 256, q_tl, false);
        fill_ui_text(&mut mixed, 256, q_tr, true);
        fill_smooth_photo(&mut mixed, 256, q_bl, 0xFF);
        fill_smooth_photo(&mut mixed, 256, q_br, 0xFF);

        let ptr = mixed.as_ptr();
        // SAFETY: `mixed` outlives `bp`.
        let bp = unsafe { BufferPointer::new(&ptr, mixed.len()) };
        let mut streaming_opt = None;
        filter_and_compress_full_streaming(
            bp,
            ClientId(1),
            WlSurfaceId(2),
            meta_256,
            hybrid_444,
            None,
            None,
            compressor,
            |s| streaming_opt = Some(s),
        );
        let mut wire = Vec::new();
        streaming_opt.unwrap().framed_write(&mut wire).unwrap();

        let mut rx_stream = None;
        let mut rdr = wire.as_slice();
        CompressedTileStream::read_from_stream(&mut rdr, |s| {
            rx_stream = Some(s);
            Ok(())
        })
        .unwrap();
        assert!(rdr.is_empty());
        let stream = rx_stream.unwrap();
        let wire_tiles: Vec<CompressedTile> = stream
            .tiles
            .into_iter()
            .collect::<crate::prelude::Result<Vec<_>>>()
            .unwrap();
        assert_eq!(wire_tiles.len(), 1);
        let TilePayload::Split(subs) = &wire_tiles[0].payload else {
            panic!("expected TilePayload::Split for mixed 256x256 tile");
        };
        assert_eq!(subs.len(), 4);
        assert!(matches!(subs[0].payload, LeafPayload::Palette { .. }));
        assert!(matches!(subs[1].payload, LeafPayload::BandRepRow { .. }));
        assert!(matches!(subs[2].payload, LeafPayload::Jpeg { .. }));
        assert!(matches!(subs[3].payload, LeafPayload::Jpeg { .. }));

        let mut mixed_out = vec![0x55u8; mixed.len()];
        decompress_and_unfilter(
            &CompressedTiles {
                metadata: meta_256,
                tile_rects: stream.header.tile_rects,
                tiles: wire_tiles,
            },
            decompressor,
            &mut mixed_out,
        )
        .unwrap();
        assert!(rect_psnr_rgb(&mixed, &mixed_out, 256, q_tl).is_infinite());
        assert!(rect_psnr_rgb(&mixed, &mixed_out, 256, q_tr).is_infinite());
        assert!(rect_psnr_rgb(&mixed, &mixed_out, 256, q_bl) >= 38.0);
        assert!(rect_psnr_rgb(&mixed, &mixed_out, 256, q_br) >= 38.0);

        // 4. Non-splittable `<= 128x128` photo encodes as a single JPEG leaf;
        //    thin/small `< 16`px photos stay lossless bit-exact.
        for (w, h, expect_jpeg) in [(100i32, 80i32, true), (256, 12, false), (12, 256, false)] {
            let meta = BufferMetadata {
                width: w,
                height: h,
                stride: w * 4,
                format: BufferFormat::Xrgb8888,
            };
            let mut buf = vec![0u8; (w * h * 4) as usize];
            fill_smooth_photo(&mut buf, w as usize, tr(0, 0, w as u32, h as u32), 0xFF);
            let ptr = buf.as_ptr();
            // SAFETY: `buf` outlives `bp`.
            let bp = unsafe { BufferPointer::new(&ptr, buf.len()) };
            let tiles = filter_and_compress(bp, meta, hybrid_444, compressor);
            assert_eq!(tiles.tiles.len(), 1);
            assert_eq!(
                matches!(
                    tiles.tiles[0].payload,
                    TilePayload::Leaf(LeafPayload::Jpeg { .. })
                ),
                expect_jpeg
            );
            if !expect_jpeg {
                assert_decodes_at_both_alignments(&tiles, &buf, decompressor);
            }
        }

        // 5. Mixed edge tile (`256x132`): top-left text, top-right photo, bottom
        //    `128x4` slivers (`h < MIN_JPEG_DIM`) must stay lossless inside `Split`.
        let meta_edge = BufferMetadata {
            width: 256,
            height: 132,
            stride: 256 * 4,
            format: BufferFormat::Xrgb8888,
        };
        let mut edge_buf = vec![0u8; 256 * 132 * 4];
        fill_ui_text(&mut edge_buf, 256, tr(0, 0, 128, 128), false);
        fill_smooth_photo(&mut edge_buf, 256, tr(128, 0, 128, 128), 0xFF);
        fill_smooth_photo(&mut edge_buf, 256, tr(0, 128, 256, 4), 0xFF);
        let ptr = edge_buf.as_ptr();
        // SAFETY: `edge_buf` outlives `bp`.
        let bp = unsafe { BufferPointer::new(&ptr, edge_buf.len()) };
        let edge_tiles = filter_and_compress(bp, meta_edge, hybrid_444, compressor);
        let TilePayload::Split(edge_subs) = &edge_tiles.tiles[0].payload else {
            panic!("expected Split for mixed 256x132 tile");
        };
        assert_eq!(edge_subs.len(), 4);
        assert!(matches!(edge_subs[0].payload, LeafPayload::Palette { .. }));
        assert!(matches!(edge_subs[1].payload, LeafPayload::Jpeg { .. }));
        assert!(!matches!(edge_subs[2].payload, LeafPayload::Jpeg { .. }));
        assert!(!matches!(edge_subs[3].payload, LeafPayload::Jpeg { .. }));
    });
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_hybrid_argb_translucent_jpeg_bit_exact_alpha() {
    with_test_codec(|compressor, decompressor| {
        let meta = BufferMetadata {
            width: 256,
            height: 256,
            stride: 256 * 4,
            format: BufferFormat::Argb8888,
        };
        let mode = CompressionMode::hybrid_default();
        let full = TileRect {
            x: 0,
            y: 0,
            w: 256,
            h: 256,
        };

        // Constant translucent alpha (`0x77`).
        let mut const_a = vec![0u8; 256 * 256 * 4];
        fill_smooth_photo(&mut const_a, 256, full, 0x77);
        let ptr = const_a.as_ptr();
        // SAFETY: `const_a` outlives `bp`.
        let bp = unsafe { BufferPointer::new(&ptr, const_a.len()) };
        let tiles = filter_and_compress(bp, meta, mode, compressor);
        assert!(matches!(
            tiles.tiles[0].payload,
            TilePayload::Leaf(LeafPayload::Jpeg {
                alpha: AlphaChannel::Constant(0x77),
                ..
            })
        ));
        let mut out = vec![0u8; const_a.len()];
        decompress_and_unfilter(&tiles, decompressor, &mut out).unwrap();
        assert!(out.as_chunks::<4>().0.iter().all(|px| px[3] == 0x77));
        assert!(rect_psnr_rgb(&const_a, &out, 256, full) >= 38.0);

        // Varying alpha gradient on photo -> bit-exact alpha channel on every pixel.
        let mut var_a = const_a;
        for y in 0..256usize {
            for x in 0..256usize {
                var_a[(y * 256 + x) * 4 + 3] = ((x + y * 3) & 0xFF) as u8;
            }
        }
        let ptr = var_a.as_ptr();
        // SAFETY: `var_a` outlives `bp`.
        let bp = unsafe { BufferPointer::new(&ptr, var_a.len()) };
        let tiles = filter_and_compress(bp, meta, mode, compressor);
        assert!(matches!(
            tiles.tiles[0].payload,
            TilePayload::Leaf(LeafPayload::Jpeg {
                alpha: AlphaChannel::Uncompressed(_) | AlphaChannel::Zstd(_),
                ..
            })
        ));
        out.fill(0);
        decompress_and_unfilter(&tiles, decompressor, &mut out).unwrap();
        for (i, (got, exp)) in out
            .as_chunks::<4>()
            .0
            .iter()
            .zip(var_a.as_chunks::<4>().0.iter())
            .enumerate()
        {
            assert_eq!(got[3], exp[3], "alpha mismatch at pixel {i}");
        }
        assert!(rect_psnr_rgb(&var_a, &out, 256, full) >= 38.0);
    });
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_hybrid_incremental_skip_zero_generation_loss() {
    with_test_codec(|compressor, decompressor| {
        let tr = |x, y, w, h| TileRect { x, y, w, h };
        let meta = BufferMetadata {
            width: 256,
            height: 256,
            stride: 256 * 4,
            format: BufferFormat::Xrgb8888,
        };
        let mode = CompressionMode::Hybrid {
            quality: 85,
            subsamp: JpegSubsamp::Sub420,
        };
        let mut frame = vec![0u8; 256 * 256 * 4];
        fill_smooth_photo(&mut frame, 256, tr(0, 0, 256, 256), 0xFF);
        let mut shadow = ShadowBuffer::new();
        let mut canvas = vec![0u8; frame.len()];

        // Initial full sync encodes JPEG and snapshots raw `wl_shm` into `shadow`.
        {
            let ptr = frame.as_ptr();
            // SAFETY: `frame` outlives `bp`.
            let bp = unsafe { BufferPointer::new(&ptr, frame.len()) };
            let mut streaming = None;
            filter_and_compress_full_streaming(
                bp,
                ClientId(1),
                WlSurfaceId(2),
                meta,
                mode,
                Some(&mut shadow),
                None,
                compressor,
                |s| streaming = Some(s),
            );
            let mut wire = Vec::new();
            streaming.unwrap().framed_write(&mut wire).unwrap();
            let mut rx = None;
            CompressedTileStream::read_from_stream(&mut wire.as_slice(), |s| {
                rx = Some(s);
                Ok(())
            })
            .unwrap();
            let validated = ValidatedTileStream::new(rx.unwrap()).unwrap();
            decompress_and_unfilter_streaming(validated, decompressor, &mut canvas, None).unwrap();
        }
        let canvas_after_f1 = canvas.clone();

        // Unchanged frame emits 0 tiles -> zero generation loss.
        {
            let ptr = frame.as_ptr();
            // SAFETY: `frame` outlives `bp`.
            let bp = unsafe { BufferPointer::new(&ptr, frame.len()) };
            let diff = filter_and_compress_incremental_streaming(
                bp,
                ClientId(1),
                WlSurfaceId(2),
                meta,
                mode,
                None,
                &mut shadow,
                None,
                compressor,
                |_| panic!("unchanged hybrid frame must emit 0 tiles"),
            );
            assert!(diff.is_unchanged());
        }

        // Edit only top-left `128x128` quadrant -> only TL transmitted; untouched
        // quadrants keep exact Frame-1 decoded bytes with zero generation loss.
        fill_ui_text(&mut frame, 256, tr(0, 0, 128, 128), false);
        {
            let ptr = frame.as_ptr();
            // SAFETY: `frame` outlives `bp`.
            let bp = unsafe { BufferPointer::new(&ptr, frame.len()) };
            let mut streaming = None;
            let diff = filter_and_compress_incremental_streaming(
                bp,
                ClientId(1),
                WlSurfaceId(2),
                meta,
                mode,
                None,
                &mut shadow,
                None,
                compressor,
                |s| streaming = Some(s),
            );
            assert_eq!(diff.dirty_tiles, vec![tr(0, 0, 128, 128)]);
            let mut wire = Vec::new();
            streaming.unwrap().framed_write(&mut wire).unwrap();
            let mut rx = None;
            CompressedTileStream::read_from_stream(&mut wire.as_slice(), |s| {
                rx = Some(s);
                Ok(())
            })
            .unwrap();
            let validated = ValidatedTileStream::new(rx.unwrap()).unwrap();
            decompress_and_unfilter_streaming(validated, decompressor, &mut canvas, None).unwrap();
        }
        // TL text quadrant is bit-exact; untouched quadrants are byte-identical to Frame 1.
        assert!(rect_psnr_rgb(&frame, &canvas, 256, tr(0, 0, 128, 128)).is_infinite());
        for y in 0..256usize {
            for x in 0..256usize {
                if x >= 128 || y >= 128 {
                    let off = (y * 256 + x) * 4;
                    assert_eq!(&canvas[off..off + 4], &canvas_after_f1[off..off + 4]);
                }
            }
        }
    });
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_tight_bbox_crop_odd_shapes_alpha_hybrid_and_cross_tier_parity() {
    with_test_codec(|compressor, decompressor| {
        let tr = |x, y, w, h| TileRect { x, y, w, h };
        let tiers = arch::Tier::supported_tiers();
        let width = 300usize;
        let height = 280usize;

        for format in [BufferFormat::Xrgb8888, BufferFormat::Argb8888] {
            for pad_bytes in [0usize, 16usize] {
                let stride = width * 4 + pad_bytes;
                let len = stride * height;
                let meta = BufferMetadata {
                    width: width as i32,
                    height: height as i32,
                    stride: stride as i32,
                    format,
                };
                let base = test_vec(len);

                // Construct an incremental frame exercising:
                // - Q(0,0): scattered interior multi-pixel edit (`13..=29, 7..=25` -> `17x19` odd bbox)
                // - Q(1,0): single-pixel `1x1` edit at `(191, 43)`
                // - Q(0,1): alpha-only edit at `(55, 177)` (ignored on Xrgb, `1x1` on Argb)
                // - Q(2,1): odd clipped right-edge edit (`259..=298, 140..=145` -> `40x6`)
                let mut edited = base.clone();
                edited[7 * stride + 13 * 4] ^= 0x55;
                edited[25 * stride + 29 * 4 + 2] ^= 0x33;
                edited[43 * stride + 191 * 4 + 1] ^= 0x77;
                edited[177 * stride + 55 * 4 + 3] ^= 0x40;
                edited[140 * stride + 259 * 4] ^= 0x19;
                edited[145 * stride + 298 * 4 + 1] ^= 0x2A;

                let mut expected_rects = vec![tr(13, 7, 17, 19), tr(191, 43, 1, 1)];
                if format == BufferFormat::Argb8888 {
                    expected_rects.push(tr(55, 177, 1, 1));
                }
                expected_rects.push(tr(259, 140, 40, 6));

                let mut ref_shadow: Option<Vec<u8>> = None;
                for &tier in &tiers {
                    let mut shadow = ShadowBuffer::new();
                    let mut canvas = AlignedVec::<64>::with_capacity(len);
                    canvas.resize(len, 0xCC);
                    {
                        let p = base.as_ptr();
                        // SAFETY: `base` outlives `bp`.
                        let bp = unsafe { BufferPointer::new(&p, len) };
                        let mut st = None;
                        filter_and_compress_full_streaming_with_tier(
                            tier,
                            bp,
                            ClientId(1),
                            WlSurfaceId(10),
                            meta,
                            CompressionMode::Lossless,
                            Some(&mut shadow),
                            None,
                            compressor,
                            |s| st = Some(s),
                        );
                        let mut wire = Vec::new();
                        st.unwrap().framed_write(&mut wire).unwrap();
                        let mut rx = None;
                        CompressedTileStream::read_from_stream(&mut wire.as_slice(), |s| {
                            rx = Some(s);
                            Ok(())
                        })
                        .unwrap();
                        let validated = ValidatedTileStream::new(rx.unwrap()).unwrap();
                        decompress_and_unfilter_streaming(
                            validated,
                            decompressor,
                            &mut canvas,
                            None,
                        )
                        .unwrap();
                    }

                    let p = edited.as_ptr();
                    // SAFETY: `edited` outlives `bp`.
                    let bp = unsafe { BufferPointer::new(&p, len) };
                    let mut st = None;
                    let diff = filter_and_compress_incremental_streaming_with_tier(
                        tier,
                        bp,
                        ClientId(1),
                        WlSurfaceId(10),
                        meta,
                        CompressionMode::Lossless,
                        None,
                        &mut shadow,
                        None,
                        FrameHints::default(),
                        None,
                        compressor,
                        |s| st = Some(s),
                    );
                    assert_eq!(
                        diff.dirty_tiles, expected_rects,
                        "cropped rects mismatch tier={tier:?} format={format:?} pad={pad_bytes}"
                    );
                    let mut wire = Vec::new();
                    st.unwrap().framed_write(&mut wire).unwrap();
                    let mut rx = None;
                    CompressedTileStream::read_from_stream(&mut wire.as_slice(), |s| {
                        rx = Some(s);
                        Ok(())
                    })
                    .unwrap();
                    let validated = ValidatedTileStream::new(rx.unwrap()).unwrap();
                    decompress_and_unfilter_streaming(validated, decompressor, &mut canvas, None)
                        .unwrap();
                    assert_canvas_matches_frame(&canvas, &edited, meta, 0xCC);
                    if let Some(prev) = &ref_shadow {
                        assert_eq!(
                            shadow.pixels(),
                            prev.as_slice(),
                            "shadow mismatch across tiers ({tier:?}, {format:?})"
                        );
                    } else {
                        ref_shadow = Some(shadow.into_pixels());
                    }
                }
            }
        }

        // Hybrid mode on odd-sized cropped patches (`17x19` photo -> JPEG,
        // `11x13` photo -> lossless fallback because `< MIN_JPEG_DIM`).
        let h_meta = BufferMetadata {
            width: 256,
            height: 256,
            stride: 256 * 4,
            format: BufferFormat::Argb8888,
        };
        let h_len = 256 * 256 * 4;
        let mut f0 = vec![0xFFu8; h_len];
        fill_ui_text(&mut f0, 256, tr(0, 0, 256, 256), true);
        let mut f1 = f0.clone();
        fill_smooth_photo(&mut f1, 256, tr(13, 11, 17, 19), 0x80);
        fill_smooth_photo(&mut f1, 256, tr(141, 17, 11, 13), 0xC0);

        let mut shadow = ShadowBuffer::new();
        let mut canvas = vec![0u8; h_len];
        {
            let p = f0.as_ptr();
            // SAFETY: `f0` outlives `bp`.
            let bp = unsafe { BufferPointer::new(&p, h_len) };
            let mut st = None;
            filter_and_compress_full_streaming(
                bp,
                ClientId(1),
                WlSurfaceId(11),
                h_meta,
                CompressionMode::hybrid_default(),
                Some(&mut shadow),
                None,
                compressor,
                |s| st = Some(s),
            );
            let mut wire = Vec::new();
            st.unwrap().framed_write(&mut wire).unwrap();
            let mut rx = None;
            CompressedTileStream::read_from_stream(&mut wire.as_slice(), |s| {
                rx = Some(s);
                Ok(())
            })
            .unwrap();
            let validated = ValidatedTileStream::new(rx.unwrap()).unwrap();
            decompress_and_unfilter_streaming(validated, decompressor, &mut canvas, None).unwrap();
        }
        {
            let p = f1.as_ptr();
            // SAFETY: `f1` outlives `bp`.
            let bp = unsafe { BufferPointer::new(&p, h_len) };
            let mut st = None;
            let diff = filter_and_compress_incremental_streaming(
                bp,
                ClientId(1),
                WlSurfaceId(11),
                h_meta,
                CompressionMode::hybrid_default(),
                None,
                &mut shadow,
                None,
                compressor,
                |s| st = Some(s),
            );
            assert_eq!(
                diff.dirty_tiles,
                vec![tr(13, 11, 17, 19), tr(141, 17, 11, 13)]
            );
            let mut wire = Vec::new();
            st.unwrap().framed_write(&mut wire).unwrap();
            let mut rx = None;
            CompressedTileStream::read_from_stream(&mut wire.as_slice(), |s| {
                rx = Some(s);
                Ok(())
            })
            .unwrap();
            let validated = ValidatedTileStream::new(rx.unwrap()).unwrap();
            decompress_and_unfilter_streaming(validated, decompressor, &mut canvas, None).unwrap();
            // `< MIN_JPEG_DIM` patch (`11x13`) stays strictly lossless, and alpha is
            // bit-exact everywhere including inside the `17x19` JPEG patch.
            assert!(rect_psnr_rgb(&f1, &canvas, 256, tr(141, 17, 11, 13)).is_infinite());
            assert!(rect_psnr_rgb(&f1, &canvas, 256, tr(13, 11, 17, 19)) > 30.0);
            for (i, (got, exp)) in canvas
                .as_chunks::<4>()
                .0
                .iter()
                .zip(f1.as_chunks::<4>().0.iter())
                .enumerate()
            {
                assert_eq!(got[3], exp[3], "hybrid cropped alpha mismatch at px {i}");
            }
        }
    });
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_filter_hybrid_tile_single_pass_bit_exact_parity() {
    // Exact oracle for RGB `is_text_safe` matching the reference two-pass
    // Exact reference implementations of the multi-pass hybrid classifier
    // (`<= 256` unique RGB/BGRA colors, `>= 35%` dominant RGB, bimodal smooth-gradient
    // + multi-stroke sharp edges, and 1-cut edge-gated guillotine splits).
    fn ref_unique_colors<const HAS_ALPHA: bool>(
        frame: &[u8],
        stride_px: usize,
        rect: TileRect,
        all_opaque: bool,
    ) -> usize {
        let mut set = std::collections::HashSet::<u32>::new();
        for ry in 0..rect.h as usize {
            for rx in 0..rect.w as usize {
                let off = ((rect.y as usize + ry) * stride_px + rect.x as usize + rx) * 4;
                let a = if HAS_ALPHA && !all_opaque {
                    frame[off + 3]
                } else {
                    0xFF
                };
                let px = u32::from_le_bytes([frame[off], frame[off + 1], frame[off + 2], a]);
                set.insert(px);
                if set.len() > 256 {
                    return 257;
                }
            }
        }
        set.len()
    }

    fn ref_is_text_safe(
        frame: &[u8],
        stride_px: usize,
        rect: TileRect,
        min_row_runs: usize,
    ) -> bool {
        let mut counts = std::collections::HashMap::<u32, usize>::new();
        let tw = rect.w as usize;
        let th = rect.h as usize;
        let n_px = tw * th;
        for ry in 0..th {
            for rx in 0..tw {
                let off = ((rect.y as usize + ry) * stride_px + rect.x as usize + rx) * 4;
                let rgb = u32::from_le_bytes([frame[off], frame[off + 1], frame[off + 2], 0xFF]);
                *counts.entry(rgb).or_insert(0) += 1;
            }
        }
        if counts.len() <= 256 {
            return true;
        }
        if counts.values().copied().max().unwrap_or(0) * 100 >= n_px * 35 {
            return true;
        }
        if tw < 2 || th < 6 {
            return false;
        }
        let n_pairs = th * (tw - 1);
        let mut smooth = 0usize;
        let mut sharp = 0usize;
        let mut text_rows = 0usize;
        for ry in 0..th {
            let mut prev_sharp = false;
            let mut runs = 0usize;
            for rx in 1..tw {
                let o1 = ((rect.y as usize + ry) * stride_px + rect.x as usize + rx) * 4;
                let o0 = o1 - 4;
                let d = frame[o1]
                    .abs_diff(frame[o0])
                    .max(frame[o1 + 1].abs_diff(frame[o0 + 1]))
                    .max(frame[o1 + 2].abs_diff(frame[o0 + 2]));
                if d <= 3 {
                    smooth += 1;
                    prev_sharp = false;
                } else if d >= 40 {
                    sharp += 1;
                    if !prev_sharp {
                        runs += 1;
                    }
                    prev_sharp = true;
                } else {
                    prev_sharp = false;
                }
            }
            if runs >= min_row_runs {
                text_rows += 1;
            }
        }
        let mid = n_pairs - smooth - sharp;
        smooth * 100 >= n_pairs * 60
            && sharp * 100 >= n_pairs
            && mid * 100 <= n_pairs * 12
            && text_rows >= 6
    }

    fn ref_has_crisp_edges(frame: &[u8], stride_px: usize, rect: TileRect) -> bool {
        let tw = rect.w as usize;
        let th = rect.h as usize;
        if tw < 4 || th < 4 {
            return false;
        }
        let mut sharp = 0usize;
        let mut text_rows = 0usize;
        for ry in 0..th {
            let mut prev_sharp = false;
            let mut runs = 0usize;
            for rx in 1..tw {
                let o1 = ((rect.y as usize + ry) * stride_px + rect.x as usize + rx) * 4;
                let o0 = o1 - 4;
                let d = frame[o1]
                    .abs_diff(frame[o0])
                    .max(frame[o1 + 1].abs_diff(frame[o0 + 1]))
                    .max(frame[o1 + 2].abs_diff(frame[o0 + 2]));
                if d >= 40 {
                    sharp += 1;
                    if !prev_sharp {
                        runs += 1;
                    }
                    prev_sharp = true;
                } else {
                    prev_sharp = false;
                }
            }
            if runs >= 3 {
                text_rows += 1;
            }
            if sharp >= 24 && text_rows >= 4 {
                return true;
            }
        }
        false
    }

    #[derive(Copy, Clone)]
    enum RefGuillotine {
        None,
        RescuedLossless,
        Split {
            first: TileRect,
            second: TileRect,
            text_first: bool,
        },
    }

    fn ref_try_guillotine<const HAS_ALPHA: bool>(
        frame: &[u8],
        img: ImagePointer<'_, Vec4u8>,
        stride_px: usize,
        rect: TileRect,
        all_opaque: bool,
        is_text_safe: bool,
        grid: usize,
    ) -> RefGuillotine {
        if ref_unique_colors::<HAS_ALPHA>(frame, stride_px, rect, all_opaque) <= 256 {
            return RefGuillotine::None;
        }
        if !is_text_safe {
            if rect.w < 32 || rect.h < 32 {
                return RefGuillotine::None;
            }
            let Some(cut) = crate::filtering::palette::find_guillotine_cut_with(
                arch::ScalarKernel,
                img,
                rect,
                grid,
                MIN_JPEG_DIM,
                true,
            ) else {
                return RefGuillotine::None;
            };
            let (ts_rect, ph_rect) = cut.split_rects(rect);
            if !ref_has_crisp_edges(frame, stride_px, ts_rect) {
                return RefGuillotine::None;
            }
            let ts_runs = if ts_rect.w >= 96 { 6 } else { 4 };
            if !ref_is_text_safe(frame, stride_px, ts_rect, ts_runs) {
                return RefGuillotine::None;
            }
            let ph_runs = if ph_rect.w >= 96 { 6 } else { 4 };
            if ref_is_text_safe(frame, stride_px, ph_rect, ph_runs) {
                return RefGuillotine::RescuedLossless;
            }
            let (first, second) = if cut.text_first {
                (ts_rect, ph_rect)
            } else {
                (ph_rect, ts_rect)
            };
            RefGuillotine::Split {
                first,
                second,
                text_first: cut.text_first,
            }
        } else {
            if rect.w < 64 || rect.h < 64 {
                return RefGuillotine::None;
            }
            let Some(cut) = crate::filtering::palette::find_guillotine_cut_with(
                arch::ScalarKernel,
                img,
                rect,
                grid,
                24,
                false,
            ) else {
                return RefGuillotine::None;
            };
            let (ts_rect, ph_rect) = cut.split_rects(rect);
            if (ph_rect.w as usize) * (ph_rect.h as usize) < 2048 {
                return RefGuillotine::None;
            }
            let ph_runs = if ph_rect.w >= 96 { 6 } else { 4 };
            if ref_is_text_safe(frame, stride_px, ph_rect, ph_runs) {
                return RefGuillotine::None;
            }
            let ts_runs = if ts_rect.w >= 96 { 6 } else { 4 };
            if !ref_is_text_safe(frame, stride_px, ts_rect, ts_runs) {
                return RefGuillotine::None;
            }
            let (first, second) = if cut.text_first {
                (ts_rect, ph_rect)
            } else {
                (ph_rect, ts_rect)
            };
            RefGuillotine::Split {
                first,
                second,
                text_first: cut.text_first,
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn ref_filter_hybrid_tile<const HAS_ALPHA: bool>(
        tier: arch::Tier,
        frame: &[u8],
        img: ImagePointer<'_, Vec4u8>,
        stride_px: usize,
        rect: TileRect,
        quality: u8,
        subsamp: JpegSubsamp,
        meta: &TileEncodeMeta,
        state: &mut CompressorWorkerState,
    ) -> TilePayload {
        if let Some(px) = meta.tile.solid_px {
            return TilePayload::Leaf(LeafPayload::Solid(px));
        }
        let tw = rect.w as usize;
        let th = rect.h as usize;
        if tw < MIN_JPEG_DIM || th < MIN_JPEG_DIM {
            return TilePayload::Leaf(filter_lossless_leaf::<HAS_ALPHA>(
                tier, img, rect, meta.tile, None, false, false, state,
            ));
        }
        if let Some(leaf) = try_encode_palette_leaf::<HAS_ALPHA>(
            tier,
            img,
            rect,
            meta.tile.all_opaque,
            false,
            state,
        ) {
            return TilePayload::Leaf(leaf);
        }
        let grid = if subsamp == JpegSubsamp::Sub420 {
            16
        } else {
            8
        };
        if tw <= SUBTILE_W && th <= SUBTILE_H {
            let mut is_safe = ref_is_text_safe(frame, stride_px, rect, 6);
            match ref_try_guillotine::<HAS_ALPHA>(
                frame,
                img,
                stride_px,
                rect,
                meta.tile.all_opaque,
                is_safe,
                grid,
            ) {
                RefGuillotine::None => {},
                RefGuillotine::RescuedLossless => is_safe = true,
                RefGuillotine::Split {
                    first,
                    second,
                    text_first,
                } => {
                    let (ts_rect, ph_rect) = if text_first {
                        (first, second)
                    } else {
                        (second, first)
                    };
                    let ts_meta = RectScanMeta {
                        solid_px: None,
                        all_opaque: meta.tile.all_opaque,
                    };
                    let ts_payload = filter_lossless_leaf::<HAS_ALPHA>(
                        tier, img, ts_rect, ts_meta, None, false, false, state,
                    );
                    let ph_payload = if HAS_ALPHA && !meta.tile.all_opaque {
                        encode_jpeg_leaf::<true>(
                            tier,
                            EncodeImage::Shared(img),
                            ph_rect,
                            quality,
                            subsamp,
                            false,
                            false,
                            state,
                        )
                    } else {
                        encode_jpeg_leaf::<false>(
                            tier,
                            EncodeImage::Shared(img),
                            ph_rect,
                            quality,
                            subsamp,
                            false,
                            false,
                            state,
                        )
                    };
                    let (p0, p1) = if text_first {
                        (ts_payload, ph_payload)
                    } else {
                        (ph_payload, ts_payload)
                    };
                    return TilePayload::Split(vec![
                        SubTile {
                            rect: first,
                            payload: p0,
                        },
                        SubTile {
                            rect: second,
                            payload: p1,
                        },
                    ]);
                },
            }
            return TilePayload::Leaf(if is_safe {
                if HAS_ALPHA && !meta.tile.all_opaque {
                    filter_non_palette_lossless_leaf::<true>(
                        tier, img, rect, None, false, false, state,
                    )
                } else {
                    filter_non_palette_lossless_leaf::<false>(
                        tier, img, rect, None, false, false, state,
                    )
                }
            } else if HAS_ALPHA && !meta.tile.all_opaque {
                encode_jpeg_leaf::<true>(
                    tier,
                    EncodeImage::Shared(img),
                    rect,
                    quality,
                    subsamp,
                    false,
                    false,
                    state,
                )
            } else {
                encode_jpeg_leaf::<false>(
                    tier,
                    EncodeImage::Shared(img),
                    rect,
                    quality,
                    subsamp,
                    false,
                    false,
                    state,
                )
            });
        }
        let (quads, n_quads) = tile_quadrants(rect);
        let mut safe = [false; 4];
        let mut g_splits = [RefGuillotine::None; 4];
        let mut any_g = false;
        let mut text_safe_count = 0usize;
        for q in 0..n_quads {
            let mut is_safe =
                meta.quads[q].solid_px.is_some() || ref_is_text_safe(frame, stride_px, quads[q], 6);
            if meta.quads[q].solid_px.is_none() {
                match ref_try_guillotine::<HAS_ALPHA>(
                    frame,
                    img,
                    stride_px,
                    quads[q],
                    meta.quads[q].all_opaque,
                    is_safe,
                    grid,
                ) {
                    RefGuillotine::None => {},
                    RefGuillotine::RescuedLossless => is_safe = true,
                    split @ RefGuillotine::Split { .. } => {
                        g_splits[q] = split;
                        any_g = true;
                    },
                }
            }
            safe[q] = is_safe;
            text_safe_count += usize::from(is_safe);
        }
        if !any_g && text_safe_count == n_quads {
            TilePayload::Leaf(if HAS_ALPHA && !meta.tile.all_opaque {
                filter_non_palette_lossless_leaf::<true>(tier, img, rect, None, false, false, state)
            } else {
                filter_non_palette_lossless_leaf::<false>(
                    tier, img, rect, None, false, false, state,
                )
            })
        } else if !any_g && text_safe_count == 0 {
            TilePayload::Leaf(if HAS_ALPHA && !meta.tile.all_opaque {
                encode_jpeg_leaf::<true>(
                    tier,
                    EncodeImage::Shared(img),
                    rect,
                    quality,
                    subsamp,
                    false,
                    false,
                    state,
                )
            } else {
                encode_jpeg_leaf::<false>(
                    tier,
                    EncodeImage::Shared(img),
                    rect,
                    quality,
                    subsamp,
                    false,
                    false,
                    state,
                )
            })
        } else {
            let mut sub_tiles = Vec::with_capacity(n_quads + 4);
            for q in 0..n_quads {
                let qrect = quads[q];
                let qmeta = meta.quads[q];
                if let RefGuillotine::Split {
                    first,
                    second,
                    text_first,
                } = g_splits[q]
                {
                    let (ts_rect, ph_rect) = if text_first {
                        (first, second)
                    } else {
                        (second, first)
                    };
                    let ts_meta = RectScanMeta {
                        solid_px: None,
                        all_opaque: qmeta.all_opaque,
                    };
                    let ts_payload = filter_lossless_leaf::<HAS_ALPHA>(
                        tier, img, ts_rect, ts_meta, None, false, false, state,
                    );
                    let ph_payload = if HAS_ALPHA && !qmeta.all_opaque {
                        encode_jpeg_leaf::<true>(
                            tier,
                            EncodeImage::Shared(img),
                            ph_rect,
                            quality,
                            subsamp,
                            false,
                            false,
                            state,
                        )
                    } else {
                        encode_jpeg_leaf::<false>(
                            tier,
                            EncodeImage::Shared(img),
                            ph_rect,
                            quality,
                            subsamp,
                            false,
                            false,
                            state,
                        )
                    };
                    let (p0, p1) = if text_first {
                        (ts_payload, ph_payload)
                    } else {
                        (ph_payload, ts_payload)
                    };
                    sub_tiles.push(SubTile {
                        rect: first,
                        payload: p0,
                    });
                    sub_tiles.push(SubTile {
                        rect: second,
                        payload: p1,
                    });
                    continue;
                }
                let payload = if let Some(px) = qmeta.solid_px {
                    LeafPayload::Solid(px)
                } else if safe[q] {
                    filter_lossless_leaf::<HAS_ALPHA>(
                        tier, img, qrect, qmeta, None, false, false, state,
                    )
                } else if (qrect.w as usize) < MIN_JPEG_DIM || (qrect.h as usize) < MIN_JPEG_DIM {
                    if HAS_ALPHA && !qmeta.all_opaque {
                        filter_aos_zstd_leaf::<true>(tier, img, qrect, state)
                    } else {
                        filter_aos_zstd_leaf::<false>(tier, img, qrect, state)
                    }
                } else if HAS_ALPHA && !qmeta.all_opaque {
                    encode_jpeg_leaf::<true>(
                        tier,
                        EncodeImage::Shared(img),
                        qrect,
                        quality,
                        subsamp,
                        false,
                        false,
                        state,
                    )
                } else {
                    encode_jpeg_leaf::<false>(
                        tier,
                        EncodeImage::Shared(img),
                        qrect,
                        quality,
                        subsamp,
                        false,
                        false,
                        state,
                    )
                };
                sub_tiles.push(SubTile {
                    rect: qrect,
                    payload,
                });
            }
            TilePayload::Split(sub_tiles)
        }
    }

    fn scan_meta<const HAS_ALPHA: bool>(
        frame: &[u8],
        stride_px: usize,
        rect: TileRect,
    ) -> RectScanMeta {
        let mut first = None;
        let mut solid = true;
        let mut all_opaque = true;
        for ry in 0..rect.h as usize {
            for rx in 0..rect.w as usize {
                let off = ((rect.y as usize + ry) * stride_px + rect.x as usize + rx) * 4;
                let mut px = [frame[off], frame[off + 1], frame[off + 2], frame[off + 3]];
                if !HAS_ALPHA {
                    px[3] = 0xFF;
                } else if px[3] != 0xFF {
                    all_opaque = false;
                }
                match first {
                    None => first = Some(px),
                    Some(f) if f != px => solid = false,
                    _ => {},
                }
            }
        }
        RectScanMeta {
            solid_px: if solid { first } else { None },
            all_opaque,
        }
    }

    fn build_tile_meta<const HAS_ALPHA: bool>(
        frame: &[u8],
        stride_px: usize,
        rect: TileRect,
    ) -> TileEncodeMeta {
        let tile = scan_meta::<HAS_ALPHA>(frame, stride_px, rect);
        let mut quads = [RectScanMeta::UNKNOWN; 4];
        if rect.w as usize > SUBTILE_W || rect.h as usize > SUBTILE_H {
            let (qs, nq) = tile_quadrants(rect);
            for q in 0..nq {
                quads[q] = scan_meta::<HAS_ALPHA>(frame, stride_px, qs[q]);
            }
        }
        TileEncodeMeta { tile, quads }
    }

    fn fill_solid(buf: &mut [u8], stride: usize, r: TileRect, px: [u8; 4]) {
        for ry in 0..r.h as usize {
            for rx in 0..r.w as usize {
                let off = ((r.y as usize + ry) * stride + r.x as usize + rx) * 4;
                buf[off..off + 4].copy_from_slice(&px);
            }
        }
    }

    fn fill_n_colors(
        buf: &mut [u8],
        stride: usize,
        r: TileRect,
        n_colors: usize,
        salt: usize,
        alpha_fn: impl Fn(usize) -> u8,
    ) {
        for ry in 0..r.h as usize {
            for rx in 0..r.w as usize {
                let i = ry * r.w as usize + rx;
                let c = (i % n_colors) + salt;
                let off = ((r.y as usize + ry) * stride + r.x as usize + rx) * 4;
                buf[off] = (c & 0xFF) as u8;
                buf[off + 1] = ((c >> 8) & 0xFF) as u8;
                buf[off + 2] = ((c * 37) & 0xFF) as u8;
                buf[off + 3] = alpha_fn(i);
            }
        }
    }

    fn fill_dominant_bg(
        buf: &mut [u8],
        stride: usize,
        r: TileRect,
        dom_count: usize,
        late: bool,
        alpha_fn: impl Fn(usize) -> u8,
    ) {
        let n = r.w as usize * r.h as usize;
        for ry in 0..r.h as usize {
            for rx in 0..r.w as usize {
                let i = ry * r.w as usize + rx;
                let is_dom = if late {
                    i >= n - dom_count
                } else {
                    i < dom_count
                };
                let off = ((r.y as usize + ry) * stride + r.x as usize + rx) * 4;
                if is_dom {
                    buf[off] = 240;
                    buf[off + 1] = 242;
                    buf[off + 2] = 245;
                } else {
                    let u = i + 500;
                    buf[off] = (u & 0xFF) as u8;
                    buf[off + 1] = ((u >> 8) & 0xFF) as u8;
                    buf[off + 2] = ((u.wrapping_mul(13)) & 0xFF) as u8;
                }
                buf[off + 3] = alpha_fn(i);
            }
        }
    }

    let tr = |x, y, w, h| TileRect { x, y, w, h };
    let tier = arch::Tier::detect();
    let stride = 300usize;
    let canvas_h = 280usize;
    let mut comp_got = ShardingCompressor::new(NonZeroUsize::new(1).unwrap(), 1).unwrap();
    let mut comp_ref = ShardingCompressor::new(NonZeroUsize::new(1).unwrap(), 1).unwrap();

    let mut check_case = |label: &str, buf: &[u8], rect: TileRect| {
        let owned_img = OwnedImagePointer::from_bytes(buf, stride, canvas_h, stride);
        let img = owned_img.as_image_pointer();
        let meta_xrgb = build_tile_meta::<false>(buf, stride, rect);
        let meta_argb = build_tile_meta::<true>(buf, stride, rect);

        for (m_tag, m_x, m_a) in [
            ("known", meta_xrgb, meta_argb),
            ("unknown", TileEncodeMeta::UNKNOWN, TileEncodeMeta::UNKNOWN),
        ] {
            let got_pair = Mutex::new(None);
            comp_got.pool.execute(1, |st_got| {
                let gx = filter_hybrid_tile::<false>(
                    tier,
                    EncodeImage::Owned(owned_img),
                    rect,
                    85,
                    JpegSubsamp::Sub420,
                    false,
                    false,
                    &m_x,
                    None,
                    st_got,
                );
                let ga = filter_hybrid_tile::<true>(
                    tier,
                    EncodeImage::Owned(owned_img),
                    rect,
                    85,
                    JpegSubsamp::Sub420,
                    false,
                    false,
                    &m_a,
                    None,
                    st_got,
                );
                *got_pair.lock().unwrap() = Some((gx, ga));
            });
            let ref_pair = Mutex::new(None);
            comp_ref.pool.execute(1, |st_ref| {
                let rx = ref_filter_hybrid_tile::<false>(
                    tier,
                    buf,
                    img,
                    stride,
                    rect,
                    85,
                    JpegSubsamp::Sub420,
                    &m_x,
                    st_ref,
                );
                let ra = ref_filter_hybrid_tile::<true>(
                    tier,
                    buf,
                    img,
                    stride,
                    rect,
                    85,
                    JpegSubsamp::Sub420,
                    &m_a,
                    st_ref,
                );
                *ref_pair.lock().unwrap() = Some((rx, ra));
            });
            let (got_x, got_a) = got_pair.into_inner().unwrap().unwrap();
            let (ref_x, ref_a) = ref_pair.into_inner().unwrap().unwrap();
            assert_eq!(got_x, ref_x, "Xrgb8888 mismatch on {label} ({m_tag})");
            assert_eq!(got_a, ref_a, "Argb8888 mismatch on {label} ({m_tag})");
        }
    };

    // 1. Non-splittable leaves (`<= 128x128`): Solid, 2/16/256 palette, 257 boundary,
    //    DominantBg (below & above 35%, early & late, translucent RGB dominant), Photo, thin strip.
    for rect in [
        tr(8, 6, 128, 128),
        tr(4, 4, 73, 51),
        tr(0, 0, 16, 16),
        tr(0, 0, 128, 8),
    ] {
        let n = rect.w as usize * rect.h as usize;
        let thresh = (n * 35).div_ceil(100);
        let mut buf = vec![0xAAu8; stride * canvas_h * 4];

        fill_solid(&mut buf, stride, rect, [10, 20, 30, 0xFF]);
        check_case("leaf_solid", &buf, rect);

        for n_col in [2usize, 16, 256] {
            fill_n_colors(&mut buf, stride, rect, n_col, 0, |i| {
                0x80 + ((i * 7) & 0x7F) as u8
            });
            check_case("leaf_palette_var_alpha", &buf, rect);
            fill_n_colors(&mut buf, stride, rect, n_col, 0, |_| 0xFF);
            check_case("leaf_palette_opaque", &buf, rect);
        }

        if n >= 257 {
            fill_n_colors(&mut buf, stride, rect, 257, 0, |_| 0xFF);
            check_case("leaf_257_photo", &buf, rect);

            fill_dominant_bg(&mut buf, stride, rect, thresh - 1, false, |_| 0xFF);
            check_case("leaf_dom_below_early", &buf, rect);

            fill_dominant_bg(&mut buf, stride, rect, thresh, false, |_| 0xFF);
            check_case("leaf_dom_at_early", &buf, rect);

            fill_dominant_bg(&mut buf, stride, rect, thresh, true, |_| 0xFF);
            check_case("leaf_dom_at_late", &buf, rect);

            fill_dominant_bg(&mut buf, stride, rect, thresh, true, |i| {
                0x80 + (i & 0x3F) as u8
            });
            check_case("leaf_dom_at_late_translucent", &buf, rect);
        }
    }

    // 2. Splittable `256x256` tiles:
    let r256 = tr(12, 8, 256, 256);
    let q0 = tr(12, 8, 128, 128);
    let q1 = tr(140, 8, 128, 128);
    let q2 = tr(12, 136, 128, 128);
    let q3 = tr(140, 136, 128, 128);
    let mut buf = vec![0x55u8; stride * canvas_h * 4];

    // (a) Whole-tile <= 256 palette
    fill_n_colors(&mut buf, stride, r256, 200, 0, |_| 0xFF);
    check_case("split_whole_palette", &buf, r256);

    // (b) All-Photo
    fill_n_colors(&mut buf, stride, r256, 10_000, 0, |_| 0xFF);
    check_case("split_all_photo", &buf, r256);

    // (c1) All-TextSafe with `ovf_ry >= 128`
    fill_n_colors(&mut buf, stride, q0, 100, 0, |_| 0xFF);
    fill_n_colors(&mut buf, stride, q1, 100, 100, |_| 0xFF);
    fill_n_colors(&mut buf, stride, q2, 100, 200, |_| 0xFF);
    fill_n_colors(&mut buf, stride, q3, 100, 300, |_| 0xFF);
    check_case("split_all_textsafe_ovf_ge_128", &buf, r256);

    // (c2) All-TextSafe with `ovf_ry < 128`
    let q_thresh = (128 * 128 * 35usize).div_ceil(100);
    fill_dominant_bg(&mut buf, stride, q0, q_thresh + 200, false, |_| 0xFF);
    fill_dominant_bg(&mut buf, stride, q1, q_thresh + 200, true, |_| 0xFF);
    fill_dominant_bg(&mut buf, stride, q2, q_thresh + 200, false, |i| {
        0x90 + (i & 0x1F) as u8
    });
    fill_n_colors(&mut buf, stride, q3, 12, 0, |_| 0xFF);
    check_case("split_all_textsafe_ovf_lt_128_mixed_alpha", &buf, r256);

    // (d1) Mixed Split with `ovf_ry < 128`
    fill_solid(&mut buf, stride, q0, [11, 22, 33, 0xFF]);
    fill_n_colors(&mut buf, stride, q1, 8000, 0, |_| 0xFF);
    fill_n_colors(&mut buf, stride, q2, 64, 0, |i| 0xC0 + (i & 3) as u8);
    fill_dominant_bg(&mut buf, stride, q3, q_thresh, true, |_| 0xFF);
    check_case("split_mixed_ovf_lt_128", &buf, r256);

    // (d2) Mixed Split with `ovf_ry >= 128`
    fill_n_colors(&mut buf, stride, q0, 80, 0, |_| 0xFF);
    fill_n_colors(&mut buf, stride, q1, 80, 80, |_| 0xFF);
    fill_n_colors(&mut buf, stride, q2, 120, 400, |_| 0xFF);
    fill_n_colors(&mut buf, stride, q3, 8000, 1000, |_| 0xFF);
    check_case("split_mixed_ovf_ge_128", &buf, r256);

    // (d3) Translucent mixed split where Q0 has <= 256 RGB colors but > 256 BGRA colors
    fill_n_colors(&mut buf, stride, q0, 32, 0, |i| 0x80 + (i & 0x3F) as u8);
    fill_n_colors(&mut buf, stride, q1, 16, 0, |_| 0xFF);
    fill_n_colors(&mut buf, stride, q2, 8000, 0, |i| 0xA0 + (i & 0x1F) as u8);
    fill_solid(&mut buf, stride, q3, [44, 55, 66, 0x80]);
    check_case("split_mixed_translucent_rgb_vs_bgra", &buf, r256);

    // 3. Splittable 2-quadrant edge tiles:
    let rv = tr(10, 10, 100, 200);
    fill_n_colors(&mut buf, stride, tr(10, 10, 100, 128), 32, 0, |_| 0xFF);
    fill_n_colors(&mut buf, stride, tr(10, 138, 100, 72), 4000, 0, |_| 0xFF);
    check_case("edge_vertical_2quad_ovf_ge_128", &buf, rv);

    let rh = tr(10, 10, 200, 100);
    fill_n_colors(&mut buf, stride, tr(10, 10, 128, 100), 16, 0, |_| 0xFF);
    fill_n_colors(&mut buf, stride, tr(138, 10, 72, 100), 4000, 0, |_| 0xFF);
    check_case("edge_horizontal_2quad", &buf, rh);

    let re = tr(0, 0, 256, 136);
    fill_n_colors(&mut buf, stride, tr(0, 0, 256, 128), 20, 0, |_| 0xFF);
    fill_n_colors(&mut buf, stride, tr(0, 128, 256, 8), 2000, 0, |_| 0xFF);
    check_case("edge_256x136_thin_bottom_photo", &buf, re);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_hybrid_bimodal_protects_gradient_text_and_keeps_photos_jpeg() {
    let mut comp = ShardingCompressor::new(NonZeroUsize::new(1).unwrap(), 1).unwrap();
    let mut decomp = ShardingDecompressor::new(NonZeroUsize::new(1).unwrap()).unwrap();
    let hybrid = CompressionMode::Hybrid {
        quality: 90,
        subsamp: JpegSubsamp::Sub444,
    };
    let encode_and_check = |label: &str,
                            frame: &[u8],
                            w: usize,
                            h: usize,
                            expect_lossless: bool,
                            comp: &mut ShardingCompressor,
                            decomp: &mut ShardingDecompressor| {
        let meta = BufferMetadata {
            width: w as i32,
            height: h as i32,
            stride: (w * 4) as i32,
            format: BufferFormat::Xrgb8888,
        };
        let ptr = frame.as_ptr();
        // SAFETY: `frame` outlives `bp` for the duration of `filter_and_compress`.
        let bp = unsafe { BufferPointer::new(&ptr, frame.len()) };
        let ct = filter_and_compress(bp, meta, hybrid, comp);
        assert_eq!(ct.tiles.len(), 1, "{label}: expected 1 tile");
        let mut decoded = vec![0u8; frame.len()];
        decompress_and_unfilter(&ct, decomp, &mut decoded).unwrap();
        if expect_lossless {
            assert!(
                matches!(
                    ct.tiles[0].payload,
                    TilePayload::Leaf(LeafPayload::AosZstd { .. })
                ),
                "{label}: expected bimodal TextSafe AosZstd, got {:?}",
                ct.tiles[0].payload
            );
            assert_eq!(decoded, frame, "{label}: lossless decode must be bit-exact");
        } else {
            assert!(
                matches!(
                    ct.tiles[0].payload,
                    TilePayload::Leaf(LeafPayload::Jpeg { .. })
                ),
                "{label}: expected Photo Jpeg, got {:?}",
                ct.tiles[0].payload
            );
        }
    };

    let (w, h) = (128usize, 128usize);

    // 1. Positive: crisp white glyph strokes over smooth 2D gradient (>256 colors, <2% dom).
    let mut grad_text = vec![0u8; w * h * 4];
    for y in 0..h {
        for x in 0..w {
            let off = (y * w + x) * 4;
            let stroke = (16..40).contains(&y) && (x % 8) < 2 && (10..110).contains(&x);
            if stroke {
                grad_text[off..off + 4].copy_from_slice(&[255, 255, 255, 0xFF]);
            } else {
                grad_text[off] = (180 - x / 2) as u8;
                grad_text[off + 1] = (55 + y / 2) as u8;
                grad_text[off + 2] = (90 + (x + y) / 2) as u8;
                grad_text[off + 3] = 0xFF;
            }
        }
    }
    encode_and_check("grad_text", &grad_text, w, h, true, &mut comp, &mut decomp);

    // 2. Positive: multi-band syntax diff (5 bands <25% each + AA strokes, >256 colors).
    let bands: [[u8; 3]; 5] = [
        [255, 242, 232],
        [230, 228, 255],
        [228, 248, 224],
        [250, 248, 246],
        [212, 242, 255],
    ];
    let mut multiband = vec![0u8; w * h * 4];
    for y in 0..h {
        let band = bands[(y * 5) / h];
        for x in 0..w {
            let off = (y * w + x) * 4;
            let phase = x % 7;
            // Add slight horizontal tint across gutter/body so unique RGB > 256.
            let bg = [
                band[0].saturating_sub((x / 16) as u8),
                band[1].saturating_sub((y % 8) as u8),
                band[2],
            ];
            let px = if (y % 16) < 10 && phase < 2 && (8..120).contains(&x) {
                [35, 30, 160]
            } else if (y % 16) < 10 && phase == 2 && (8..120).contains(&x) {
                // 1-px AA blend
                [(bg[0] / 2) + 17, (bg[1] / 2) + 15, (bg[2] / 2) + 80]
            } else {
                bg
            };
            multiband[off..off + 4].copy_from_slice(&[px[0], px[1], px[2], 0xFF]);
        }
    }
    encode_and_check(
        "multiband_diff",
        &multiband,
        w,
        h,
        true,
        &mut comp,
        &mut decomp,
    );

    // 3. Negative: pure smooth 2D gradient (>256 colors, 0 sharp edges) -> Jpeg.
    let mut pure_grad = vec![0u8; w * h * 4];
    for y in 0..h {
        for x in 0..w {
            let off = (y * w + x) * 4;
            pure_grad[off] = (40 + x) as u8;
            pure_grad[off + 1] = (60 + y) as u8;
            pure_grad[off + 2] = (80 + (x + y) / 2) as u8;
            pure_grad[off + 3] = 0xFF;
        }
    }
    encode_and_check("pure_grad", &pure_grad, w, h, false, &mut comp, &mut decomp);

    // 4. Negative: bokeh + single glossy diagonal specular ribbon (2 runs/row) -> Jpeg.
    let mut ribbon = pure_grad.clone();
    for y in 0..h {
        let cx = 24 + y / 2;
        for x in cx.saturating_sub(2)..=(cx + 2).min(w - 1) {
            let off = (y * w + x) * 4;
            ribbon[off..off + 4].copy_from_slice(&[252, 252, 252, 0xFF]);
        }
    }
    encode_and_check(
        "glossy_ribbon_2runs",
        &ribbon,
        w,
        h,
        false,
        &mut comp,
        &mut decomp,
    );

    // 5. Negative: broadband natural-like texture (`mid` steps 8..30) -> Jpeg.
    let mut rng = 0x1234_5678_9ABC_DEF0u64;
    let mut photo = vec![0u8; w * h * 4];
    let mut cur = [120u8; 3];
    for y in 0..h {
        for x in 0..w {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            for (c, ch) in cur.iter_mut().enumerate() {
                let delta = ((rng >> (40 + c * 6)) & 31) as i16 - 16;
                *ch = (i16::from(*ch) + delta).clamp(10, 245) as u8;
            }
            let off = (y * w + x) * 4;
            photo[off..off + 4].copy_from_slice(&[cur[0], cur[1], cur[2], 0xFF]);
        }
    }
    encode_and_check(
        "broadband_photo",
        &photo,
        w,
        h,
        false,
        &mut comp,
        &mut decomp,
    );
}

/// Generates a deterministic high-entropy photographic frame guaranteed to
/// exceed `TextSafe` thresholds on every tile (forcing `LeafPayload::Jpeg`).
fn make_photo_bgra(
    w: usize,
    h: usize,
    stride: usize,
    alpha_fn: impl Fn(usize, usize) -> u8,
) -> Vec<u8> {
    let mut buf = vec![0xA5u8; h * stride];
    for y in 0..h {
        for x in 0..w {
            let mut z = ((x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                ^ ((y as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
            z = (z ^ (z >> 30)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let off = y * stride + x * 4;
            buf[off] = ((x * 5 + y * 3) as u8).wrapping_add((z & 0x3F) as u8);
            buf[off + 1] = ((x * 2 + y * 7) as u8).wrapping_add(((z >> 8) & 0x3F) as u8);
            buf[off + 2] = ((x * 9 + y * 4) as u8).wrapping_add(((z >> 16) & 0x3F) as u8);
            buf[off + 3] = alpha_fn(x, y);
        }
    }
    buf
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_turbojpeg_bgra_sets_alpha_0xff_strided_and_edges() {
    let mut comp = ShardingCompressor::new(NonZeroUsize::new(1).unwrap(), 1).unwrap();
    let mut decomp = ShardingDecompressor::new(NonZeroUsize::new(1).unwrap()).unwrap();
    for &(tw, th) in &[
        (16, 16),
        (17, 19),
        (31, 33),
        (64, 48),
        (128, 128),
        (255, 19),
        (256, 256),
    ] {
        let stride_px = tw + 13;
        let src = make_photo_bgra(stride_px, th + 5, stride_px * 4, |x, y| {
            ((x * 11 + y * 7) & 0xFE) as u8
        });
        let jpeg_slot = Mutex::new(Vec::new());
        comp.pool.execute(1, |state| {
            let tile_ptr = unsafe { src.as_ptr().add((3 * stride_px + 7) * 4) };
            let out = unsafe {
                state
                    .compress_jpeg_strided_raw(
                        tile_ptr,
                        tw,
                        stride_px * 4,
                        th,
                        85,
                        JpegSubsamp::Sub420,
                        false,
                        crate::sharding_compression::JpegQuantMode::ZeroBias,
                    )
                    .unwrap()
            };
            *jpeg_slot.lock().unwrap() = out;
        });
        let jpeg = jpeg_slot.into_inner().unwrap();
        // Compare strided encode bit-for-bit against packed encode.
        let mut packed = vec![0u8; tw * th * 4];
        for ry in 0..th {
            let s = ((3 + ry) * stride_px + 7) * 4;
            packed[ry * tw * 4..(ry + 1) * tw * 4].copy_from_slice(&src[s..s + tw * 4]);
        }
        let jpeg_packed_slot = Mutex::new(Vec::new());
        comp.pool.execute(1, |state| {
            state.jpeg_pixels.resize(packed.len(), 0);
            state.jpeg_pixels[..packed.len()].copy_from_slice(&packed);
            let out = state
                .compress_jpeg_from_scratch(
                    tw,
                    th,
                    85,
                    JpegSubsamp::Sub420,
                    false,
                    crate::sharding_compression::JpegQuantMode::ZeroBias,
                )
                .unwrap();
            *jpeg_packed_slot.lock().unwrap() = out;
        });
        let jpeg_packed = jpeg_packed_slot.into_inner().unwrap();
        assert_eq!(
            jpeg, jpeg_packed,
            "strided vs packed JPEG mismatch {tw}x{th}"
        );

        // Decode strided into a poisoned canvas (both aligned and +4 unaligned)
        // and verify every decoded pixel's byte 3 is 0xFF and surrounding
        // sentinel bytes are completely untouched.
        for &x_off in &[8usize, 9usize] {
            let dst_stride_px = tw + x_off + 11;
            let dst_h = th + 4;
            let canvas_cell = Mutex::new(vec![0x5Au8; dst_h * dst_stride_px * 4]);
            decomp.pool.execute(1, |state| {
                let mut canvas = canvas_cell.lock().unwrap();
                let dst_ptr = unsafe { canvas.as_mut_ptr().add((2 * dst_stride_px + x_off) * 4) };
                unsafe {
                    state
                        .decompress_jpeg_into_raw(&jpeg, 85, tw, th, dst_ptr, dst_stride_px * 4)
                        .unwrap();
                }
            });
            let canvas = canvas_cell.into_inner().unwrap();
            for y in 0..dst_h {
                for x in 0..dst_stride_px {
                    let off = (y * dst_stride_px + x) * 4;
                    if (2..2 + th).contains(&y) && (x_off..x_off + tw).contains(&x) {
                        assert_eq!(
                            canvas[off + 3],
                            0xFF,
                            "BGRA byte 3 != 0xFF at ({x},{y}) for {tw}x{th} x_off={x_off}"
                        );
                    } else {
                        assert_eq!(
                            &canvas[off..off + 4],
                            &[0x5A; 4],
                            "strided decode overwrote out-of-rect pixel ({x},{y}) for {tw}x{th}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_hybrid_strided_jpeg_corners_edges_and_alpha() {
    let mut comp = ShardingCompressor::new(NonZeroUsize::new(4).unwrap(), 1).unwrap();
    let mut decomp = ShardingDecompressor::new(NonZeroUsize::new(4).unwrap()).unwrap();
    let mode = CompressionMode::Hybrid {
        quality: 85,
        subsamp: JpegSubsamp::Sub420,
    };

    // Cover:
    // - 533x301 with padded stride (`+12` bytes): exercises all 4 corners,
    //   non-right-edge bottom tile `(0, 256, 256, 45)`, middle bottom tile
    //   `(256, 256, 256, 45)`, and bottom-right corner `(512, 256, 21, 45)`.
    // - 512x512 mixed Split tiles (top-left solid, top-right photo,
    //   bottom-left palette, bottom-right photo) so cached & uncached
    //   Split JPEG quadrant decoding runs at non-zero quadrant offsets.
    let cases: &[(usize, usize, usize, BufferFormat, u8)] = &[
        (533, 301, 533 * 4, BufferFormat::Xrgb8888, 0),
        (533, 301, 533 * 4 + 12, BufferFormat::Xrgb8888, 0),
        (533, 301, 533 * 4, BufferFormat::Argb8888, 1), // opaque 0xFF
        (533, 301, 533 * 4 + 12, BufferFormat::Argb8888, 2), // constant 0x7E
        (533, 301, 533 * 4 + 12, BufferFormat::Argb8888, 3), // varying alpha
        (512, 512, 512 * 4, BufferFormat::Xrgb8888, 4), // mixed Split Xrgb
        (512, 512, 512 * 4, BufferFormat::Argb8888, 5), // mixed Split translucent
    ];

    for &(w, h, stride, format, kind) in cases {
        let mut src = match kind {
            0 => make_photo_bgra(w, h, stride, |x, y| ((x + y) & 0xFF) as u8),
            1 => make_photo_bgra(w, h, stride, |_, _| 0xFF),
            2 => make_photo_bgra(w, h, stride, |_, _| 0x7E),
            3 => make_photo_bgra(w, h, stride, |x, y| {
                0x20u8.wrapping_add(((x * 3 + y * 5) & 0xDF) as u8)
            }),
            4 | 5 => {
                let mut buf = make_photo_bgra(w, h, stride, |x, y| {
                    if kind == 4 {
                        0xFF
                    } else {
                        0x40u8.wrapping_add(((x + y * 3) & 0xBF) as u8)
                    }
                });
                // Make top-left 128x128 quadrant of each 256x256 tile solid
                // and bottom-left 128x128 a 4-color palette to force Split!
                for ty in (0..h).step_by(256) {
                    for tx in (0..w).step_by(256) {
                        for ry in 0..128 {
                            for rx in 0..128 {
                                let off = (ty + ry) * stride + (tx + rx) * 4;
                                let a = if kind == 4 { 0xFF } else { 0xE0 };
                                buf[off..off + 4].copy_from_slice(&[0xF0, 0xF0, 0xF0, a]);
                                let off2 = (ty + 128 + ry) * stride + (tx + rx) * 4;
                                let c = ((rx ^ ry) & 3) as u8 * 60;
                                buf[off2..off2 + 4].copy_from_slice(&[c, c, 0x20, a]);
                            }
                        }
                    }
                }
                buf
            },
            _ => unreachable!(),
        };
        // Zero stride padding bytes so comparison matches zeroed shadow padding.
        if stride > w * 4 {
            for y in 0..h {
                src[y * stride + w * 4..(y + 1) * stride].fill(0);
            }
        }
        let meta = BufferMetadata {
            width: w as i32,
            height: h as i32,
            stride: stride as i32,
            format,
        };
        let p = src.as_ptr();
        let bp = unsafe { BufferPointer::new(&p, src.len()) };

        // 1. Stateless bounce path (`shadow_out = None`) produces baseline wire & pixels.
        let stateless_tiles = filter_and_compress(bp, meta, mode, &mut comp);
        let mut stateless_out = vec![0xAAu8; src.len()];
        decompress_and_unfilter(&stateless_tiles, &mut decomp, &mut stateless_out).unwrap();

        // 2. Owned-shadow cold-fill + cached decode must produce bit-identical
        //    wire tiles AND bit-identical decoded pixels (and exact lossless alpha!).
        for use_cache in [false, true] {
            let mut shadow = ShadowBuffer::new();
            let mut srv_cache = ServerTileCache::new();
            let mut cli_cache = ClientTileCache::new();
            let mut stream_opt = None;
            filter_and_compress_full_streaming(
                bp,
                ClientId(1),
                WlSurfaceId(1),
                meta,
                mode,
                Some(&mut shadow),
                use_cache.then_some(&mut srv_cache),
                &mut comp,
                |s| stream_opt = Some(s),
            );
            let mut wire = Vec::new();
            stream_opt.unwrap().framed_write(&mut wire).unwrap();

            let read_stream = |wire_bytes: &[u8]| -> ValidatedTileStream {
                let mut stream_opt = None;
                let mut rdr = wire_bytes;
                CompressedTileStream::read_from_stream(&mut rdr, |s| {
                    stream_opt = Some(s);
                    Ok(())
                })
                .unwrap();
                ValidatedTileStream::new(stream_opt.unwrap()).unwrap()
            };
            let validated = read_stream(&wire);

            // Test at both 64B-aligned and +4 unaligned destination offsets.
            let mut out_storage = vec![0xCCu8; src.len() + 68];
            let aligned_off = (64 - (out_storage.as_ptr() as usize & 63)) & 63;
            for &byte_off in &[aligned_off, aligned_off + 4] {
                let mut cc = ClientTileCache::new();
                let validated2 = read_stream(&wire);
                let out = &mut out_storage[byte_off..byte_off + src.len()];
                out.fill(0x55);
                decompress_and_unfilter_streaming(
                    validated2,
                    &mut decomp,
                    out,
                    use_cache.then_some(&mut cc),
                )
                .unwrap();
                for y in 0..h {
                    for x in 0..w {
                        let off = y * stride + x * 4;
                        assert_eq!(
                            &out[off..off + 4],
                            &stateless_out[off..off + 4],
                            "strided vs stateless pixel mismatch ({x},{y}) kind={kind} cache={use_cache} off={byte_off}"
                        );
                        let expected_a = if format == BufferFormat::Xrgb8888 {
                            0xFF
                        } else {
                            src[off + 3]
                        };
                        assert_eq!(
                            out[off + 3],
                            expected_a,
                            "alpha mismatch ({x},{y}) kind={kind} cache={use_cache}"
                        );
                    }
                }
            }

            // Also test incremental Phase-B strided encode/decode after mutating bottom-right.
            let mut out_main = vec![0u8; src.len()];
            decompress_and_unfilter_streaming(
                validated,
                &mut decomp,
                &mut out_main,
                use_cache.then_some(&mut cli_cache),
            )
            .unwrap();
            let mut src2 = src.clone();
            for y in (h - 40)..h {
                for x in (w - 40)..w {
                    let off = y * stride + x * 4;
                    src2[off] ^= 0x33;
                    src2[off + 1] ^= 0x55;
                    src2[off + 2] ^= 0x11;
                    if format == BufferFormat::Argb8888 && matches!(kind, 3 | 5) {
                        src2[off + 3] ^= 0x22;
                    }
                }
            }
            let p2 = src2.as_ptr();
            let bp2 = unsafe { BufferPointer::new(&p2, src2.len()) };
            let mut inc_stream = None;
            let res = filter_and_compress_incremental_streaming(
                bp2,
                ClientId(1),
                WlSurfaceId(1),
                meta,
                mode,
                None,
                &mut shadow,
                use_cache.then_some(&mut srv_cache),
                &mut comp,
                |s| inc_stream = Some(s),
            );
            assert!(!res.is_unchanged());
            let mut wire2 = Vec::new();
            inc_stream.unwrap().framed_write(&mut wire2).unwrap();
            let val2 = read_stream(&wire2);
            decompress_and_unfilter_streaming(
                val2,
                &mut decomp,
                &mut out_main,
                use_cache.then_some(&mut cli_cache),
            )
            .unwrap();
            for y in 0..h {
                for x in 0..w {
                    let off = y * stride + x * 4;
                    let expected_a = if format == BufferFormat::Xrgb8888 {
                        0xFF
                    } else {
                        src2[off + 3]
                    };
                    assert_eq!(
                        out_main[off + 3],
                        expected_a,
                        "incremental alpha mismatch ({x},{y}) kind={kind} cache={use_cache}"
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
    use crate::serialization::TileCacheConfig;
    use crate::serialization::framing::JpegSubsamp;
    use crate::serialization::framing::RawBufferHeader;
    use crate::serialization::framing::StreamingCompressedTiles;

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
                quality: 90,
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
                // SAFETY: `f0` is live for `byte_len` bytes.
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
                let (hdr0, prep0) = finalize_full_frame(
                    snap0,
                    ClientId(1),
                    WlSurfaceId(10),
                    Some(&sh_split),
                    Some(&mut srv_split),
                );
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
                        None,
                        FrameHints::default(),
                        Some(&srv_split),
                        compressor,
                    ),
                    IncrementalSnapshotOutcome::Unchanged
                ));

                // Frame 1 (incremental edit).
                let p1 = f1.as_ptr();
                // SAFETY: `f1` is live for `byte_len` bytes.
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
                    None,
                    FrameHints::default(),
                    Some(&srv_split),
                    compressor,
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
                let (hdr_w, prep_w) = finalize_full_frame(
                    snap_w,
                    ClientId(1),
                    WlSurfaceId(11),
                    Some(&sh_warm),
                    Some(&mut srv_split),
                );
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
        // SAFETY: `strip` is live for `strip.len()` bytes.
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
        let (hdr_1d, prep_1d) = finalize_full_frame(
            snap_1d,
            ClientId(1),
            WlSurfaceId(20),
            Some(&sh_1d),
            Some(&mut srv_1d),
        );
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

        // Disconnected `tiles_rx` aborts the uncommitted frame cleanly without
        // wiping the already-committed server tile cache state.
        let prev_occupied = srv_1d.occupied_slots();
        let prev_digest = srv_1d.state_digest();
        let snap_disc = snapshot_full_frame(
            bps,
            meta_1d,
            CompressionMode::Lossless,
            &mut sh_1d,
            Some(&srv_1d),
            compressor,
        );
        let (_hdr_disc, prep_disc) = finalize_full_frame(
            snap_disc,
            ClientId(1),
            WlSurfaceId(20),
            Some(&sh_1d),
            Some(&mut srv_1d),
        );
        let (tx_disc, rx_disc) = crossbeam_channel::unbounded();
        drop(rx_disc);
        encode_prepared_frame(
            prep_disc,
            &mut sh_1d,
            Some(&mut srv_1d),
            compressor,
            tx_disc,
        );
        assert_eq!(srv_1d.occupied_slots(), prev_occupied);
        assert_eq!(srv_1d.state_digest(), prev_digest);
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
                let img = ImagePointer::new(bp, tw, th, stride_px);
                let payload = filter_aos_zstd_leaf::<true>(tier, img, rect, state);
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
                    let owned_img = OwnedImagePointer::from_slice(&frame, tw, th, stride_px);
                    for (owned_shadow, enc_img) in [
                        (true, EncodeImage::Owned(owned_img)),
                        (false, EncodeImage::Shared(img)),
                    ] {
                        let LeafPayload::Jpeg { alpha: ja, .. } = encode_jpeg_leaf::<true>(
                            tier,
                            enc_img,
                            rect,
                            85,
                            JpegSubsamp::Sub420,
                            false,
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
            let decoded_cell = Mutex::new(&mut decoded);
            decomp.pool.execute(1, |dstate| {
                let mut decoded_guard = decoded_cell.lock().unwrap();
                let dst = TileViewMut::from_slice(&mut decoded_guard, tw, th, stride_px);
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
                let img = ImagePointer::new(bp, tw, th, stride_px);
                let payload = filter_aos_zstd_leaf::<true>(tier, img, rect, state);
                let LeafPayload::AosZstd { alpha, .. } = &payload else {
                    panic!("expected AosZstd");
                };
                assert_eq!(
                    *alpha, exp_alpha,
                    "AosZstd alpha parity mismatch {tw}x{th} break_ry={break_ry}"
                );
                *aos_slot.lock().unwrap() = Some(payload);

                if tw >= MIN_JPEG_DIM && th >= MIN_JPEG_DIM {
                    let owned_img = OwnedImagePointer::from_slice(&frame, tw, th, stride_px);
                    for (owned_shadow, enc_img) in [
                        (true, EncodeImage::Owned(owned_img)),
                        (false, EncodeImage::Shared(img)),
                    ] {
                        let LeafPayload::Jpeg { alpha: ja, .. } = encode_jpeg_leaf::<true>(
                            tier,
                            enc_img,
                            rect,
                            85,
                            JpegSubsamp::Sub420,
                            false,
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
            let decoded_cell = Mutex::new(&mut decoded);
            decomp.pool.execute(1, |dstate| {
                let mut decoded_guard = decoded_cell.lock().unwrap();
                let dst = TileViewMut::from_slice(&mut decoded_guard, tw, th, stride_px);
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
        TileRect {
            x: 16,
            y: 0,
            w: 8,
            h: 4,
        },
        TileRect {
            x: 24,
            y: 0,
            w: 8,
            h: 4,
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
                quality: 90,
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
                        quality: 85,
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
        CompressedTile {
            tile_idx: 6,
            cache_put: None,
            payload: TilePayload::Leaf(LeafPayload::BandRepRow {
                dict_id: 0,
                is_rep: vec![0b0000_0010],
                fallback_bg: None,
                color: EncodedBytes::Zstd(vec![0xDD; 11]),
                alpha: AlphaChannel::Omitted,
            }),
        },
        CompressedTile {
            tile_idx: 7,
            cache_put: Some(CachePut::main(10)),
            payload: TilePayload::Leaf(LeafPayload::BandRepRow {
                dict_id: 0,
                is_rep: vec![0b0000_0000],
                fallback_bg: Some([10, 20, 30]),
                color: EncodedBytes::Uncompressed(vec![0xFF]),
                alpha: AlphaChannel::Constant(0x90),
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
        dict_ops: Vec::new(),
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

#[test]
#[cfg_attr(miri, ignore)]
fn test_hybrid_l2_cache_hit_across_adaptive_quality_shifts() {
    use crate::filtering::ClientTileCache;
    use crate::filtering::ServerTileCache;
    use crate::filtering::ValidatedTileStream;
    use crate::filtering::decompress_and_unfilter_streaming;
    use crate::filtering::filter_and_compress_full_streaming;
    use crate::filtering::filter_and_compress_incremental_streaming;
    use crate::serialization::ClientId;
    use crate::serialization::framing::CompressedTileStream;
    use crate::serialization::framing::TileCacheConfig;
    use crate::serialization::wayland::WlSurfaceId;

    let w = 256usize;
    let h = 256usize;
    let meta = BufferMetadata {
        width: w as i32,
        height: h as i32,
        stride: (w * 4) as i32,
        format: BufferFormat::Xrgb8888,
    };
    let mut frame_a = vec![0u8; w * h * 4];
    let mut frame_b = vec![0u8; w * h * 4];
    for y in 0..h {
        for x in 0..w {
            let off = (y * w + x) * 4;
            frame_a[off] = ((x * 3 + y * 5) ^ ((x * y) >> 4)) as u8;
            frame_a[off + 1] = ((x * 7 + y * 2 + 41) ^ ((x + y) >> 1)) as u8;
            frame_a[off + 2] = ((x * 2 + y * 9 + 83) ^ (x.wrapping_mul(13) >> 3)) as u8;
            frame_a[off + 3] = 0xFF;

            frame_b[off] = ((x * 11 + y * 3 + 19) ^ ((x * y) >> 3)) as u8;
            frame_b[off + 1] = ((x * 5 + y * 13 + 7) ^ (y >> 1)) as u8;
            frame_b[off + 2] = ((x * 17 + y * 7 + 53) ^ (x >> 1)) as u8;
            frame_b[off + 3] = 0xFF;
        }
    }

    let mut comp = ShardingCompressor::new(NonZeroUsize::new(1).unwrap(), 1).unwrap();
    let mut decomp = ShardingDecompressor::new(NonZeroUsize::new(1).unwrap()).unwrap();
    let mut shadow = ShadowBuffer::new();
    let mut srv_cache = ServerTileCache::with_config(TileCacheConfig::DEFAULT);
    // `L1 = 0` forces every cache hit to re-decode the compressed L2
    // `LeafPayload::Jpeg` slot using its self-contained `quality` byte.
    let mut cli_cache = ClientTileCache::with_budgets(0, TileCacheConfig::DEFAULT);

    let mode_q90 = CompressionMode::Hybrid {
        quality: 90,
        subsamp: JpegSubsamp::Sub444,
    };
    let mode_q70 = CompressionMode::Hybrid {
        quality: 70,
        subsamp: JpegSubsamp::Sub420,
    };

    let run_frame = |src: &[u8],
                     mode: CompressionMode,
                     full: bool,
                     shadow: &mut ShadowBuffer,
                     srv_cache: &mut ServerTileCache,
                     cli_cache: &mut ClientTileCache,
                     comp: &mut ShardingCompressor,
                     decomp: &mut ShardingDecompressor,
                     out: &mut [u8]|
     -> Vec<CompressedTile> {
        let p = src.as_ptr();
        let bp = unsafe { BufferPointer::new(&p, src.len()) };
        let mut streamed = None;
        if full {
            filter_and_compress_full_streaming(
                bp,
                ClientId(1),
                WlSurfaceId(1),
                meta,
                mode,
                Some(shadow),
                Some(srv_cache),
                comp,
                |s| streamed = Some(s),
            );
        } else {
            let res = filter_and_compress_incremental_streaming(
                bp,
                ClientId(1),
                WlSurfaceId(1),
                meta,
                mode,
                None,
                shadow,
                Some(srv_cache),
                comp,
                |s| streamed = Some(s),
            );
            assert!(!res.is_unchanged());
        }
        let mut wire = Vec::new();
        streamed.unwrap().framed_write(&mut wire).unwrap();

        let mut rdr = wire.as_slice();
        let mut inspect_stream = None;
        CompressedTileStream::read_from_stream(&mut rdr, |s| {
            inspect_stream = Some(s);
            Ok(())
        })
        .unwrap();
        let wire_tiles: Vec<CompressedTile> = inspect_stream
            .unwrap()
            .tiles
            .into_iter()
            .map(Result::unwrap)
            .collect();

        let mut rdr2 = wire.as_slice();
        let mut read_back = None;
        CompressedTileStream::read_from_stream(&mut rdr2, |s| {
            read_back = Some(s);
            Ok(())
        })
        .unwrap();
        let val = ValidatedTileStream::new(read_back.unwrap()).unwrap();
        decompress_and_unfilter_streaming(val, decomp, out, Some(cli_cache)).unwrap();
        wire_tiles
    };

    let mut out1 = vec![0u8; frame_a.len()];
    let tiles1 = run_frame(
        &frame_a,
        mode_q90,
        true,
        &mut shadow,
        &mut srv_cache,
        &mut cli_cache,
        &mut comp,
        &mut decomp,
        &mut out1,
    );
    assert!(matches!(
        tiles1[0].payload,
        TilePayload::Leaf(LeafPayload::Jpeg { quality: 90, .. })
    ));
    assert!(tiles1[0].cache_put.is_some());

    // Frame 2 switches to Q70, moving the single decompressor worker's cached
    // DQT table from Q90 to Q70.
    let mut out2 = out1.clone();
    let tiles2 = run_frame(
        &frame_b,
        mode_q70,
        false,
        &mut shadow,
        &mut srv_cache,
        &mut cli_cache,
        &mut comp,
        &mut decomp,
        &mut out2,
    );
    assert!(matches!(
        tiles2[0].payload,
        TilePayload::Leaf(LeafPayload::Jpeg { quality: 70, .. })
    ));

    // Frame 3 returns to `frame_a` while still in Q70 mode: must hit the L2
    // Q90 slot and re-decode bit-identically to Frame 1.
    let mut out3 = out2.clone();
    let tiles3 = run_frame(
        &frame_a,
        mode_q70,
        false,
        &mut shadow,
        &mut srv_cache,
        &mut cli_cache,
        &mut comp,
        &mut decomp,
        &mut out3,
    );
    assert!(matches!(tiles3[0].payload, TilePayload::CacheHit(_)));
    assert_eq!(out3, out1);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_fast_link_lossless_and_hybrid_roundtrip_and_bypasses_strip_rans() {
    use crate::serialization::framing::CompressedTileStream;

    // 512x256 frame with a smooth noisy photo tile on the left (`x in 0..256`)
    // and sharp textured UI/text content on the right (`x in 256..512`).
    let width = 512usize;
    let height = 256usize;
    let stride = width * 4;
    let make_mixed = |format: BufferFormat| -> Vec<u8> {
        let mut frame = make_textured_document(width, height, stride, format);
        let mut prng = 0x517C_C1B7_2722_0A95u64;
        for y in 0..height {
            for x in 0..256usize {
                prng = prng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let noise = ((prng >> 56) as i16 % 9) - 4;
                let off = y * stride + x * 4;
                frame[off] = ((x as i16 + noise).clamp(0, 255)) as u8;
                frame[off + 1] = (((y as i16 + x as i16) / 2 + noise).clamp(0, 255)) as u8;
                frame[off + 2] = ((255 - y as i16 + noise).clamp(0, 255)) as u8;
                frame[off + 3] = if format == BufferFormat::Xrgb8888 {
                    0xFF
                } else {
                    ((x ^ y) & 0xFF) as u8
                };
            }
        }
        frame
    };

    let mut comp = ShardingCompressor::new(NonZeroUsize::new(2).unwrap(), 1).unwrap();
    let mut decomp = ShardingDecompressor::new(NonZeroUsize::new(2).unwrap()).unwrap();

    for format in [BufferFormat::Xrgb8888, BufferFormat::Argb8888] {
        let src = make_mixed(format);
        let meta = BufferMetadata {
            width: width as i32,
            height: height as i32,
            stride: stride as i32,
            format,
        };

        // Default LAN (`strip_rans = false, fast_link = false`) skips
        // `StripRans` and emits `AosZstd`.
        let mut lan_shadow = ShadowBuffer::default();
        let lan_snap = snapshot_full_frame(
            BufferPointer::from_slice(&src),
            meta,
            CompressionMode::Lossless,
            &mut lan_shadow,
            None,
            &mut comp,
        );
        let (lan_header, lan_prepared) = finalize_full_frame(
            lan_snap,
            ClientId(1),
            WlSurfaceId(10),
            Some(&lan_shadow),
            None,
        );
        let (ltx, lrx) = crossbeam_channel::unbounded();
        encode_prepared_frame(lan_prepared, &mut lan_shadow, None, &mut comp, ltx);
        let lan_tiles: Vec<CompressedTile> = lrx.try_iter().collect();
        let lan_photo = lan_tiles
            .iter()
            .find(|t| lan_header.tile_rects[t.tile_idx as usize].x == 0)
            .expect("missing LAN photo tile");
        assert!(
            matches!(
                lan_photo.payload,
                TilePayload::Leaf(LeafPayload::AosZstd { .. })
            ),
            "expected default LAN photo tile to use AosZstd, got {:?}",
            lan_photo.payload
        );

        // WAN Lossless (`strip_rans = true, fast_link = false`) uses
        // `StripRans` on the photo tile.
        let mut base_shadow = ShadowBuffer::default();
        let base_snap = snapshot_full_frame(
            BufferPointer::from_slice(&src),
            meta,
            CompressionMode::Lossless,
            &mut base_shadow,
            None,
            &mut comp,
        );
        let (base_header, mut base_prepared) = finalize_full_frame(
            base_snap,
            ClientId(1),
            WlSurfaceId(10),
            Some(&base_shadow),
            None,
        );
        base_prepared.set_strip_rans(true);
        let (btx, brx) = crossbeam_channel::unbounded();
        encode_prepared_frame(base_prepared, &mut base_shadow, None, &mut comp, btx);
        let base_tiles: Vec<CompressedTile> = brx.try_iter().collect();
        let base_photo = base_tiles
            .iter()
            .find(|t| base_header.tile_rects[t.tile_idx as usize].x == 0)
            .expect("missing baseline photo tile");
        assert!(
            matches!(
                base_photo.payload,
                TilePayload::Leaf(LeafPayload::StripRans { .. })
            ),
            "expected WAN Lossless photo tile to use StripRans, got {:?}",
            base_photo.payload
        );

        // Lossless FastLink: defense-in-depth bypasses `StripRans` even when
        // `set_strip_rans(true)` is also set, emitting `LeafPayload::AosZstd`
        // (LitOnly 4-way Huffman) while LZ tiles use `NoHuf` Zstd; the entire
        // frame decodes bit-exact via the untouched standard decoder.
        let mut shadow = ShadowBuffer::default();
        let snap = snapshot_full_frame(
            BufferPointer::from_slice(&src),
            meta,
            CompressionMode::Lossless,
            &mut shadow,
            None,
            &mut comp,
        );
        let (header, mut prepared) =
            finalize_full_frame(snap, ClientId(1), WlSurfaceId(1), Some(&shadow), None);
        prepared.set_strip_rans(true);
        prepared.set_fast_link(true);
        let (tx, rx) = crossbeam_channel::unbounded();
        encode_prepared_frame(prepared, &mut shadow, None, &mut comp, tx);
        let tiles: Vec<CompressedTile> = rx.try_iter().collect();
        assert!(
            tiles
                .iter()
                .all(|t| !matches!(t.payload, TilePayload::Leaf(LeafPayload::StripRans { .. }))),
            "FastLink must bypass StripRans"
        );
        let photo_tile = tiles
            .iter()
            .find(|t| header.tile_rects[t.tile_idx as usize].x == 0)
            .expect("missing photo tile");
        assert!(
            matches!(
                photo_tile.payload,
                TilePayload::Leaf(LeafPayload::AosZstd { .. })
            ),
            "expected AosZstd on FastLink photo tile, got {:?}",
            photo_tile.payload
        );

        let (dtx, drx) = crossbeam_channel::unbounded();
        for tile in tiles {
            dtx.send(Ok(tile)).unwrap();
        }
        drop(dtx);
        let validated = ValidatedTileStream::new(CompressedTileStream { header, tiles: drx })
            .expect("valid stream");
        let mut decoded = vec![0u8; src.len()];
        decompress_and_unfilter_streaming(validated, &mut decomp, &mut decoded, None).unwrap();
        if format == BufferFormat::Xrgb8888 {
            for (got, exp) in decoded
                .as_chunks::<4>()
                .0
                .iter()
                .zip(src.as_chunks::<4>().0)
            {
                assert_eq!(&got[..3], &exp[..3]);
                assert_eq!(got[3], 0xFF);
            }
        } else {
            assert_eq!(decoded, src);
        }

        // Hybrid FastLink: round-trips cleanly and keeps the right-hand
        // TextSafe tile bit-exact.
        let mut h_shadow = ShadowBuffer::default();
        let h_snap = snapshot_full_frame(
            BufferPointer::from_slice(&src),
            meta,
            CompressionMode::hybrid_default(),
            &mut h_shadow,
            None,
            &mut comp,
        );
        let (h_header, mut h_prepared) =
            finalize_full_frame(h_snap, ClientId(1), WlSurfaceId(2), Some(&h_shadow), None);
        h_prepared.set_fast_link(true);
        let (htx, hrx) = crossbeam_channel::unbounded();
        encode_prepared_frame(h_prepared, &mut h_shadow, None, &mut comp, htx);
        let (hdtx, hdrx) = crossbeam_channel::unbounded();
        for tile in hrx.try_iter() {
            hdtx.send(Ok(tile)).unwrap();
        }
        drop(hdtx);
        let h_val = ValidatedTileStream::new(CompressedTileStream {
            header: h_header,
            tiles: hdrx,
        })
        .expect("valid hybrid stream");
        let mut h_decoded = vec![0u8; src.len()];
        decompress_and_unfilter_streaming(h_val, &mut decomp, &mut h_decoded, None).unwrap();
        for y in 0..height {
            for x in 256..width {
                let off = y * stride + x * 4;
                assert_eq!(&h_decoded[off..off + 3], &src[off..off + 3]);
                if format == BufferFormat::Argb8888 {
                    assert_eq!(h_decoded[off + 3], src[off + 3]);
                }
            }
        }
    }

    // Incompressible white noise under FastLink falls back cleanly to
    // `EncodedBytes::Uncompressed` and decodes bit-exact via untouched decoder
    // (both `256x256` `BandRepRow` and `20x20` `< SEL_S8_MIN_PIXELS` `AosZstd`).
    let mut prng = 0x9E37_79B9_7F4A_7C15u64;
    let mut noise = vec![0u8; 256 * 256 * 4];
    for px in noise.as_chunks_mut::<4>().0 {
        prng = prng.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = prng;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let b = z.to_le_bytes();
        px[0] = b[0];
        px[1] = b[1];
        px[2] = b[2];
        px[3] = 0xFF;
    }
    for (surf_id, dim) in [(3u64, 256usize), (4u64, 20usize)] {
        let len = dim * dim * 4;
        let meta = BufferMetadata {
            width: dim as i32,
            height: dim as i32,
            stride: (dim * 4) as i32,
            format: BufferFormat::Xrgb8888,
        };
        let mut n_shadow = ShadowBuffer::default();
        let n_snap = snapshot_full_frame(
            BufferPointer::from_slice(&noise[..len]),
            meta,
            CompressionMode::Lossless,
            &mut n_shadow,
            None,
            &mut comp,
        );
        let (n_header, mut n_prepared) = finalize_full_frame(
            n_snap,
            ClientId(1),
            WlSurfaceId(surf_id),
            Some(&n_shadow),
            None,
        );
        n_prepared.set_fast_link(true);
        let (ntx, nrx) = crossbeam_channel::unbounded();
        encode_prepared_frame(n_prepared, &mut n_shadow, None, &mut comp, ntx);
        let n_tiles: Vec<CompressedTile> = nrx.try_iter().collect();
        assert!(
            matches!(
                n_tiles[0].payload,
                TilePayload::Leaf(
                    LeafPayload::AosZstd {
                        color: EncodedBytes::Uncompressed(_),
                        ..
                    } | LeafPayload::BandRepRow {
                        color: EncodedBytes::Uncompressed(_),
                        ..
                    }
                )
            ),
            "expected Uncompressed fallback for dim={dim}, got {:?}",
            n_tiles[0].payload
        );
        let (ndtx, ndrx) = crossbeam_channel::unbounded();
        for tile in n_tiles {
            ndtx.send(Ok(tile)).unwrap();
        }
        drop(ndtx);
        let n_val = ValidatedTileStream::new(CompressedTileStream {
            header: n_header,
            tiles: ndrx,
        })
        .unwrap();
        let mut n_decoded = vec![0u8; len];
        decompress_and_unfilter_streaming(n_val, &mut decomp, &mut n_decoded, None).unwrap();
        assert_eq!(n_decoded, noise[..len]);
    }
}

/// Extracts the Y-component `(h_samp << 4) | v_samp` byte from a baseline SOF0
/// marker (`0xFF 0xC0`), returning `0x11` for 4:4:4 and `0x22` for 4:2:0.
fn jpeg_sof0_y_samp(jpeg: &[u8]) -> u8 {
    let mut i = 2usize;
    while i + 4 <= jpeg.len() {
        assert_eq!(jpeg[i], 0xFF, "expected JPEG marker at offset {i}");
        let marker = jpeg[i + 1];
        if marker == 0xC0 {
            // SOF0 layout: [FF, C0, len_hi, len_lo, prec, h_hi, h_lo, w_hi, w_lo, n_comp, id0, hv0, ...]
            return jpeg[i + 11];
        }
        let seg_len = usize::from(u16::from_be_bytes([jpeg[i + 2], jpeg[i + 3]]));
        i += 2 + seg_len;
    }
    panic!("SOF0 marker not found in JPEG stream");
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_hybrid_420_chroma_bleed_promotes_to_444_and_slashes_max_error() {
    let tier = arch::Tier::detect();
    let tw = 64usize;
    let th = 64usize;
    let rect = TileRect {
        x: 0,
        y: 0,
        w: tw as u32,
        h: th as u32,
    };

    // 1. Saturated red-on-cyan sharp 1px stripes (severe 4:2:0 chroma bleed).
    let mut bleed_tile = vec![0u8; tw * th * 4];
    for y in 0..th {
        for x in 0..tw {
            let off = (y * tw + x) * 4;
            let stripe = ((x + y * 3) & 3) == 0;
            if stripe {
                bleed_tile[off] = 20;
                bleed_tile[off + 1] = 30;
                bleed_tile[off + 2] = 240;
            } else {
                bleed_tile[off] = 230;
                bleed_tile[off + 1] = 200;
                bleed_tile[off + 2] = 20;
            }
            bleed_tile[off + 3] = 0xFF;
        }
    }

    // 2. Smooth low-chroma gradient (no chroma bleed -> must remain 4:2:0).
    let mut smooth_tile = vec![0u8; tw * th * 4];
    for y in 0..th {
        for x in 0..tw {
            let off = (y * tw + x) * 4;
            let luma = (40 + x * 2 + y) as u8;
            smooth_tile[off] = luma.saturating_sub(8);
            smooth_tile[off + 1] = luma;
            smooth_tile[off + 2] = luma.saturating_add(6);
            smooth_tile[off + 3] = 0xFF;
        }
    }

    let mut comp = ShardingCompressor::new(NonZeroUsize::new(1).unwrap(), 1).unwrap();
    let mut decomp = crate::sharding_compression::DecompressorWorkerState::new(0).unwrap();

    for (label, pixels, expected_sof0) in [
        ("chroma_bleed", &bleed_tile, 0x11u8),
        ("smooth_low_chroma", &smooth_tile, 0x22u8),
    ] {
        let px_vec: &[Vec4u8] = bytemuck::cast_slice(pixels);
        let out_slot = std::sync::Mutex::new(None);
        comp.pool.execute(1, |state| {
            let owned_img = OwnedImagePointer::from_slice(px_vec, tw, th, tw);
            let img = owned_img.as_image_pointer();
            let LeafPayload::Jpeg { data: owned, .. } = encode_jpeg_leaf::<false>(
                tier,
                EncodeImage::Owned(owned_img),
                rect,
                85,
                JpegSubsamp::Sub420,
                false,
                false,
                state,
            ) else {
                panic!("expected Jpeg leaf for {label}");
            };
            let LeafPayload::Jpeg { data: bounced, .. } = encode_jpeg_leaf::<false>(
                tier,
                EncodeImage::Shared(img),
                rect,
                85,
                JpegSubsamp::Sub420,
                false,
                false,
                state,
            ) else {
                panic!("expected Jpeg leaf for {label}");
            };
            let raw_420 = if expected_sof0 == 0x11 {
                // SAFETY: `pixels` holds `tw * th * 4` contiguous bytes.
                unsafe {
                    state
                        .compress_jpeg_strided_raw(
                            pixels.as_ptr(),
                            tw,
                            tw * 4,
                            th,
                            85,
                            JpegSubsamp::Sub420,
                            false,
                            crate::sharding_compression::JpegQuantMode::ZeroBias,
                        )
                        .unwrap()
                }
            } else {
                Vec::new()
            };
            *out_slot.lock().unwrap() = Some((owned, bounced, raw_420));
        });
        let (d_owned, d_bounced, raw_420) = out_slot.into_inner().unwrap().unwrap();
        assert_eq!(
            d_owned, d_bounced,
            "owned-shadow and bounced wl_shm paths must match for {label}"
        );
        assert_eq!(
            jpeg_sof0_y_samp(&d_owned),
            expected_sof0,
            "unexpected SOF0 subsampling for {label}"
        );

        decomp
            .decompress_jpeg_to_scratch(&d_owned, 85, tw, th)
            .unwrap();
        let max_err_promoted = pixels
            .as_chunks::<4>()
            .0
            .iter()
            .zip(decomp.jpeg_pixels[..tw * th * 4].as_chunks::<4>().0.iter())
            .flat_map(|(a, b)| {
                [
                    a[0].abs_diff(b[0]),
                    a[1].abs_diff(b[1]),
                    a[2].abs_diff(b[2]),
                ]
            })
            .max()
            .unwrap();

        if expected_sof0 == 0x11 {
            decomp
                .decompress_jpeg_to_scratch(&raw_420, 85, tw, th)
                .unwrap();
            let max_err_420 = pixels
                .as_chunks::<4>()
                .0
                .iter()
                .zip(decomp.jpeg_pixels[..tw * th * 4].as_chunks::<4>().0.iter())
                .flat_map(|(a, b)| {
                    [
                        a[0].abs_diff(b[0]),
                        a[1].abs_diff(b[1]),
                        a[2].abs_diff(b[2]),
                    ]
                })
                .max()
                .unwrap();
            assert!(
                max_err_promoted * 2 < max_err_420,
                "expected 4:4:4 promotion to slash MaxE: promoted={max_err_promoted} vs 420={max_err_420}"
            );
        }
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_hybrid_guillotine_cat1_rescue_cat2_halo_trim_and_8subtile_roundtrip() {
    let mut comp = ShardingCompressor::new(NonZeroUsize::new(1).unwrap(), 1).unwrap();
    let mut decomp = ShardingDecompressor::new(NonZeroUsize::new(1).unwrap()).unwrap();
    let mode_444 = CompressionMode::Hybrid {
        quality: 91,
        subsamp: JpegSubsamp::Sub444,
    };

    let tri = |v: usize| -> u8 {
        let m = v % 420;
        if m < 210 { m as u8 } else { (420 - m) as u8 }
    };
    let fill_photo = |buf: &mut [u8], stride: usize, r: TileRect, seed: u32| {
        for ry in 0..r.h as usize {
            for rx in 0..r.w as usize {
                let off = ((r.y as usize + ry) * stride + r.x as usize + rx) * 4;
                // Mid-range broadband triangle texture (`d = 7..=19` per pixel, `> 256` colors, no sharp jumps).
                let v = tri(rx * 13 + ry * 17 + seed as usize);
                let w = tri(rx * 19 + ry * 11 + (seed * 3) as usize);
                let u = tri(rx * 7 + ry * 23 + (seed * 5) as usize);
                buf[off] = v;
                buf[off + 1] = w;
                buf[off + 2] = u;
                buf[off + 3] = 0xFF;
            }
        }
    };
    let fill_crisp_text = |buf: &mut [u8], stride: usize, r: TileRect| {
        for ry in 0..r.h as usize {
            for rx in 0..r.w as usize {
                let off = ((r.y as usize + ry) * stride + r.x as usize + rx) * 4;
                let stroke = (rx % 8) < 2 && (ry % 6) < 4;
                let bg = 240u8.saturating_sub((ry / 3) as u8);
                let c = if stroke { 20u8 } else { bg };
                buf[off] = c;
                buf[off + 1] = c;
                buf[off + 2] = c;
                buf[off + 3] = 0xFF;
            }
        }
    };

    // 1. Category 1 (blurred-text rescue inside `Photo` quadrant): 32 px crisp text
    //    banner over 96 px broadband photo -> must Split with lossless text half
    //    (`MaxE == 0` after full round-trip!) and JPEG photo half.
    let tier = arch::Tier::detect();
    let mut cat1 = vec![0xFFu8; 128 * 128 * 4];
    fill_crisp_text(
        &mut cat1,
        128,
        TileRect {
            x: 0,
            y: 0,
            w: 128,
            h: 32,
        },
    );
    fill_photo(
        &mut cat1,
        128,
        TileRect {
            x: 0,
            y: 32,
            w: 128,
            h: 96,
        },
        7,
    );
    let meta_128 = BufferMetadata {
        width: 128,
        height: 128,
        stride: 128 * 4,
        format: BufferFormat::Xrgb8888,
    };
    let c1_ptr = cat1.as_ptr();
    // SAFETY: `cat1` outlives `c1_bp`.
    let c1_bp = unsafe { BufferPointer::new(&c1_ptr, cat1.len()) };
    let c1_tiles = super::filter_and_compress_with_tier(tier, c1_bp, meta_128, mode_444, &mut comp);
    let TilePayload::Split(c1_subs) = &c1_tiles.tiles[0].payload else {
        panic!(
            "expected Cat 1 guillotine Split, got {:?}",
            c1_tiles.tiles[0].payload
        );
    };
    assert_eq!(c1_subs.len(), 2);
    assert!(!matches!(c1_subs[0].payload, LeafPayload::Jpeg { .. }));
    assert!(matches!(c1_subs[1].payload, LeafPayload::Jpeg { .. }));
    let mut c1_dec = vec![0u8; cat1.len()];
    decompress_and_unfilter(&c1_tiles, &mut decomp, &mut c1_dec).unwrap();
    assert_eq!(
        &c1_dec[..128 * 32 * 4],
        &cat1[..128 * 32 * 4],
        "Cat 1 rescued text banner must decode bit-exact"
    );

    // 2. Category 2 (JPEG halo trimming inside `TextSafeNoPalette` quadrant):
    //    40% white solid header (`52` rows) + `76` rows photo -> whole quad has
    //    `> 35%` dominant BG (`TextSafeNoPalette`), guillotine must trim the
    //    photo portion to `Jpeg` while keeping the solid/text header lossless.
    let mut cat2 = vec![0xFFu8; 128 * 128 * 4];
    fill_photo(
        &mut cat2,
        128,
        TileRect {
            x: 0,
            y: 56,
            w: 128,
            h: 72,
        },
        19,
    );
    let c2_ptr = cat2.as_ptr();
    // SAFETY: `cat2` outlives `c2_bp`.
    let c2_bp = unsafe { BufferPointer::new(&c2_ptr, cat2.len()) };
    let c2_tiles = super::filter_and_compress_with_tier(tier, c2_bp, meta_128, mode_444, &mut comp);
    let TilePayload::Split(c2_subs) = &c2_tiles.tiles[0].payload else {
        panic!(
            "expected Cat 2 guillotine Split, got {:?}",
            c2_tiles.tiles[0].payload
        );
    };
    assert_eq!(c2_subs.len(), 2);
    assert!(!matches!(c2_subs[0].payload, LeafPayload::Jpeg { .. }));
    assert!(matches!(c2_subs[1].payload, LeafPayload::Jpeg { .. }));

    // 3. Smooth sky + photo (zero crisp text edges): must remain single JPEG leaf (0 FP).
    let mut sky = vec![0xFFu8; 128 * 128 * 4];
    for ry in 0..48usize {
        for rx in 0..128usize {
            let off = (ry * 128 + rx) * 4;
            sky[off] = 220u8.saturating_sub((ry / 2) as u8);
            sky[off + 1] = 170u8.saturating_sub((ry / 3) as u8);
            sky[off + 2] = 110u8;
        }
    }
    fill_photo(
        &mut sky,
        128,
        TileRect {
            x: 0,
            y: 48,
            w: 128,
            h: 80,
        },
        31,
    );
    let s_ptr = sky.as_ptr();
    // SAFETY: `sky` outlives `s_bp`.
    let s_bp = unsafe { BufferPointer::new(&s_ptr, sky.len()) };
    let s_tiles = super::filter_and_compress_with_tier(tier, s_bp, meta_128, mode_444, &mut comp);
    assert!(
        matches!(
            s_tiles.tiles[0].payload,
            TilePayload::Leaf(LeafPayload::Jpeg { .. })
        ),
        "smooth sky + photo must not false-positive into Cat 1 Split: {:?}",
        s_tiles.tiles[0].payload
    );

    // 4. Full `256x256` tile where ALL 4 quadrants split into 2 (`8` sub-tiles):
    //    verify wire framing (`framed_write` / `read_from_stream`) and decode round-trip!
    let mut full256 = vec![0xFFu8; 256 * 256 * 4];
    for (q_idx, &(qx, qy)) in [(0u32, 0u32), (128, 0), (0, 128), (128, 128)]
        .iter()
        .enumerate()
    {
        fill_crisp_text(
            &mut full256,
            256,
            TileRect {
                x: qx,
                y: qy,
                w: 128,
                h: 32,
            },
        );
        fill_photo(
            &mut full256,
            256,
            TileRect {
                x: qx,
                y: qy + 32,
                w: 128,
                h: 96,
            },
            100 + q_idx as u32 * 13,
        );
    }
    let meta_256 = BufferMetadata {
        width: 256,
        height: 256,
        stride: 256 * 4,
        format: BufferFormat::Xrgb8888,
    };
    let f_ptr = full256.as_ptr();
    // SAFETY: `full256` outlives `f_bp`.
    let f_bp = unsafe { BufferPointer::new(&f_ptr, full256.len()) };
    let mut streaming_opt = None;
    filter_and_compress_full_streaming(
        f_bp,
        ClientId(1),
        WlSurfaceId(2),
        meta_256,
        mode_444,
        None,
        None,
        &mut comp,
        |s| streaming_opt = Some(s),
    );
    let mut wire = Vec::new();
    streaming_opt.unwrap().framed_write(&mut wire).unwrap();
    let mut rx_stream = None;
    let mut rdr = wire.as_slice();
    CompressedTileStream::read_from_stream(&mut rdr, |s| {
        rx_stream = Some(s);
        Ok(())
    })
    .unwrap();
    assert!(rdr.is_empty());
    let stream = rx_stream.unwrap();
    let wire_tiles: Vec<CompressedTile> = stream
        .tiles
        .into_iter()
        .collect::<crate::prelude::Result<Vec<_>>>()
        .unwrap();
    assert_eq!(wire_tiles.len(), 1);
    let TilePayload::Split(subs8) = &wire_tiles[0].payload else {
        panic!("expected 8-subtile Split, got {:?}", wire_tiles[0].payload);
    };
    assert_eq!(subs8.len(), 8);
    let mut dec256 = vec![0u8; full256.len()];
    decompress_and_unfilter(
        &CompressedTiles {
            metadata: meta_256,
            tile_rects: stream.header.tile_rects,
            tiles: wire_tiles,
        },
        &mut decomp,
        &mut dec256,
    )
    .unwrap();
    for &(qx, qy) in &[(0usize, 0usize), (128, 0), (0, 128), (128, 128)] {
        for ry in 0..32usize {
            let off = ((qy + ry) * 256 + qx) * 4;
            assert_eq!(
                &dec256[off..off + 128 * 4],
                &full256[off..off + 128 * 4],
                "8-subtile rescued text mismatch at quad ({qx},{qy}) row {ry}"
            );
        }
    }
}

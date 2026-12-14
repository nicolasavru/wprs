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

use proptest::prelude::*;
use rkyv::util::AlignedVec;

use super::assert_canvas_matches_frame;
use super::assert_decodes_at_both_alignments;
use super::fill_smooth_photo;
use super::fill_ui_text;
use super::rect_psnr_rgb;
use super::test_roundtrip_2d;
use super::test_vec;
use super::with_test_codec;
use crate::buffer_pointer::BufferPointer;
use crate::filtering::FrameHints;
use crate::filtering::ValidatedTileStream;
use crate::filtering::arch;
use crate::filtering::decompress_and_unfilter;
use crate::filtering::decompress_and_unfilter_streaming;
use crate::filtering::encode::filter_and_compress_full_streaming_with_tier;
use crate::filtering::encode::filter_and_compress_incremental_streaming_with_tier;
use crate::filtering::filter_and_compress;
use crate::filtering::filter_and_compress_full_streaming;
use crate::filtering::filter_and_compress_incremental_streaming;
use crate::serialization::ClientId;
use crate::serialization::framing::AlphaChannel;
use crate::serialization::framing::CompressedTile;
use crate::serialization::framing::CompressedTileStream;
use crate::serialization::framing::CompressedTiles;
use crate::serialization::framing::CompressionMode;
use crate::serialization::framing::JpegSubsamp;
use crate::serialization::framing::LeafPayload;
use crate::serialization::framing::RowBand;
use crate::serialization::framing::StreamingCompressedTiles;
use crate::serialization::framing::TilePayload;
use crate::serialization::framing::TileRect;
use crate::serialization::wayland::BufferFormat;
use crate::serialization::wayland::BufferMetadata;
use crate::serialization::wayland::WlSurfaceId;
use crate::sharding_compression::ShardingDecompressor;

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
                let mut shadow = Vec::new();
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
                    TilePayload::Leaf(LeafPayload::AosZstd { .. })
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
        assert!(matches!(subs[1].payload, LeafPayload::AosZstd { .. }));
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
        let mut shadow = Vec::new();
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

                let mut ref_shadow = None;
                for &tier in &tiers {
                    let mut shadow = Vec::new();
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
                            &shadow, prev,
                            "shadow mismatch across tiers ({tier:?}, {format:?})"
                        );
                    } else {
                        ref_shadow = Some(shadow);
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

        let mut shadow = Vec::new();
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

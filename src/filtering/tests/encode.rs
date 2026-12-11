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

use super::test_roundtrip_2d;
use super::test_vec;
use super::with_test_codec;
use crate::buffer_pointer::BufferPointer;
use crate::filtering::ValidatedTileStream;
use crate::filtering::decompress_and_unfilter_streaming;
use crate::filtering::filter_and_compress_full_streaming;
use crate::filtering::filter_and_compress_incremental_streaming;
use crate::serialization::ClientId;
use crate::serialization::framing::AlphaChannel;
use crate::serialization::framing::CompressedTileStream;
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
        assert!(
            t_solid
                .tiles
                .iter()
                .all(|t| matches!(t.payload, TilePayload::Solid([0x20, 0x70, 0xD0, 0xFF])))
        );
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
        assert!(
            t_trans
                .tiles
                .iter()
                .all(|t| matches!(t.payload, TilePayload::Solid([0x20, 0x70, 0xD0, 0x80])))
        );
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
                TilePayload::Palette {
                    has_alpha,
                    ..
                } if has_alpha == translucent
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
            TilePayload::AosZstd {
                alpha: AlphaChannel::Omitted,
                ..
            }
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
            TilePayload::AosZstd {
                alpha: AlphaChannel::Constant(0x80),
                ..
            }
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
            TilePayload::AosZstd {
                alpha: AlphaChannel::Uncompressed(_) | AlphaChannel::Zstd(_),
                ..
            }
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
                    decompress_and_unfilter_streaming(validated, decomp, canvas).unwrap();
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
                        Some(&mut shadow),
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
                    let dirty = filter_and_compress_incremental_streaming(
                        bp,
                        ClientId(1),
                        WlSurfaceId(2),
                        metadata,
                        None,
                        &mut shadow,
                        compressor,
                        |_| called = true,
                    );
                    assert!(dirty.is_empty());
                    assert!(!called);
                }

                // Step 2: Perturbing ONLY the alpha/X byte -> skipped on Xrgb8888,
                // caught on Argb8888!
                set_px(&mut frame, 10, 20, 0, 0x55);
                {
                    let ptr = frame.as_ptr();
                    // SAFETY: `frame` outlives `bp`.
                    let bp = unsafe { BufferPointer::new(&ptr, len) };
                    let mut streaming = None;
                    let dirty = filter_and_compress_incremental_streaming(
                        bp,
                        ClientId(1),
                        WlSurfaceId(2),
                        metadata,
                        None,
                        &mut shadow,
                        compressor,
                        |s| streaming = Some(s),
                    );
                    if format == BufferFormat::Xrgb8888 {
                        assert!(dirty.is_empty());
                        assert!(streaming.is_none());
                    } else {
                        assert_eq!(dirty, vec![tr(0, 0, 128, 128)]);
                        apply_stream(streaming.unwrap(), decompressor, &mut client_canvas);
                    }
                }
                check_canvas(&client_canvas, &frame);

                // Step 3: 1 dirty quadrant in (0,0,256,256) + 2 dirty quadrants in clipped
                // right edge (256,0,144,256) + 1 dirty quadrant in bottom edge (0,256,256,104).
                set_px(&mut frame, 150, 10, 0x33, 0);
                set_px(&mut frame, 390, 5, 0x44, 0);
                set_px(&mut frame, 260, 200, 0x55, 0);
                set_px(&mut frame, 200, 300, 0x66, 0);
                {
                    let ptr = frame.as_ptr();
                    // SAFETY: `frame` outlives `bp`.
                    let bp = unsafe { BufferPointer::new(&ptr, len) };
                    let mut streaming = None;
                    let dirty = filter_and_compress_incremental_streaming(
                        bp,
                        ClientId(1),
                        WlSurfaceId(2),
                        metadata,
                        None,
                        &mut shadow,
                        compressor,
                        |s| streaming = Some(s),
                    );
                    assert_eq!(
                        dirty,
                        vec![
                            tr(128, 0, 128, 128),
                            tr(384, 0, 16, 128),
                            tr(256, 128, 128, 128),
                            tr(128, 256, 128, 104),
                        ]
                    );
                    apply_stream(streaming.unwrap(), decompressor, &mut client_canvas);
                }
                check_canvas(&client_canvas, &frame);

                // Step 4: All 4 quadrants dirty in (0,0,256,256) -> coalesces to ONE `256x256`
                // tile! Also all 2 quadrants dirty in bottom-right (256,256,144,104) -> ONE
                // `144x104` tile!
                set_px(&mut frame, 1, 1, 0x11, 0);
                set_px(&mut frame, 130, 1, 0x11, 0);
                set_px(&mut frame, 1, 130, 0x11, 0);
                set_px(&mut frame, 130, 130, 0x11, 0);
                set_px(&mut frame, 260, 260, 0x22, 0);
                set_px(&mut frame, 395, 355, 0x22, 0);
                {
                    let ptr = frame.as_ptr();
                    // SAFETY: `frame` outlives `bp`.
                    let bp = unsafe { BufferPointer::new(&ptr, len) };
                    let mut streaming = None;
                    let dirty = filter_and_compress_incremental_streaming(
                        bp,
                        ClientId(1),
                        WlSurfaceId(2),
                        metadata,
                        None,
                        &mut shadow,
                        compressor,
                        |s| streaming = Some(s),
                    );
                    assert_eq!(dirty, vec![tr(0, 0, 256, 256), tr(256, 256, 144, 104)]);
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
                    let dirty = filter_and_compress_incremental_streaming(
                        bp,
                        ClientId(1),
                        WlSurfaceId(2),
                        metadata,
                        Some(&thin_band),
                        &mut shadow,
                        compressor,
                        |_| panic!("unchanged 1D strip must not emit stream"),
                    );
                    assert!(dirty.is_empty());
                }
                set_px(&mut frame, 300, 41, 0x77, 0);
                {
                    let ptr = frame.as_ptr();
                    // SAFETY: `frame` outlives `bp`.
                    let bp = unsafe { BufferPointer::new(&ptr, len) };
                    let mut streaming = None;
                    let dirty = filter_and_compress_incremental_streaming(
                        bp,
                        ClientId(1),
                        WlSurfaceId(2),
                        metadata,
                        Some(&thin_band),
                        &mut shadow,
                        compressor,
                        |s| streaming = Some(s),
                    );
                    assert_eq!(dirty, vec![tr(0, 40, 400, 3)]);
                    apply_stream(streaming.unwrap(), decompressor, &mut client_canvas);
                }
                check_canvas(&client_canvas, &frame);

                // Step 6: Immediately re-scanning the full frame sees 0 dirty tiles,
                // proving the shadow buffer stayed bit-exact across all edits.
                {
                    let ptr = frame.as_ptr();
                    // SAFETY: `frame` outlives `bp`.
                    let bp = unsafe { BufferPointer::new(&ptr, len) };
                    let dirty = filter_and_compress_incremental_streaming(
                        bp,
                        ClientId(1),
                        WlSurfaceId(2),
                        metadata,
                        None,
                        &mut shadow,
                        compressor,
                        |_| panic!("shadow desynchronized after multi-frame edits"),
                    );
                    assert!(dirty.is_empty());
                }

                // Step 7: Empty bands slice returns empty immediately.
                {
                    let ptr = frame.as_ptr();
                    // SAFETY: `frame` outlives `bp`.
                    let bp = unsafe { BufferPointer::new(&ptr, len) };
                    let dirty = filter_and_compress_incremental_streaming(
                        bp,
                        ClientId(1),
                        WlSurfaceId(2),
                        metadata,
                        Some(&[]),
                        &mut shadow,
                        compressor,
                        |_| panic!("empty bands must not emit stream"),
                    );
                    assert!(dirty.is_empty());
                }
            }
        }
    });
}

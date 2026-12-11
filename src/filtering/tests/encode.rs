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
use crate::filtering::compute_partial_row_bands;
use crate::filtering::decompress_and_unfilter_streaming;
use crate::filtering::filter_and_compress_streaming;
use crate::serialization::ClientId;
use crate::serialization::framing::AlphaChannel;
use crate::serialization::framing::CompressedTileStream;
use crate::serialization::framing::TilePayload;
use crate::serialization::geometry::Rectangle;
use crate::serialization::wayland::BufferFormat;
use crate::serialization::wayland::BufferMetadata;
use crate::serialization::wayland::WlSurfaceId;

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
fn test_partial_row_bands_streaming_roundtrip() {
    with_test_codec(|compressor, decompressor| {
        for format in [BufferFormat::Argb8888, BufferFormat::Xrgb8888] {
            for pad_bytes in [0i32, 16i32] {
                let width = 480i32;
                let height = 600i32;
                let stride = width * 4 + pad_bytes;
                let len = (stride * height) as usize;
                let mut frame0 = test_vec(len);
                let frame1: Vec<u8> = (0..len).map(|i| ((i * 11 + 7) % 255) as u8).collect();
                let mut frame1_expected = frame1.clone();
                if format == BufferFormat::Xrgb8888 {
                    for px in frame0.as_chunks_mut::<4>().0 {
                        px[3] = 0xFF;
                    }
                    for px in frame1_expected.as_chunks_mut::<4>().0 {
                        px[3] = 0xFF;
                    }
                }

                // Band 1: 1 row (`< 8` -> 1D strip fallback); Band 2: 180 rows (2D tiles).
                let partial_bands = compute_partial_row_bands(
                    &[
                        Rectangle::new(0, 3, width, 1),
                        Rectangle::new(50, 300, 100, 180),
                    ],
                    width,
                    height,
                )
                .unwrap();

                for bands_case in [None, Some(Vec::new()), Some(partial_bands)] {
                    let metadata = BufferMetadata {
                        width,
                        height,
                        stride,
                        format,
                    };
                    let ptr = frame1.as_ptr();
                    // SAFETY: `frame1` outlives `buf_ptr` for the duration of this test.
                    let buf_ptr = unsafe { BufferPointer::new(&ptr, len) };

                    let mut streaming_opt = None;
                    filter_and_compress_streaming(
                        buf_ptr,
                        ClientId(1),
                        WlSurfaceId(2),
                        metadata,
                        bands_case.clone(),
                        compressor,
                        |s| streaming_opt = Some(s),
                    );
                    let mut wire = Vec::new();
                    streaming_opt.unwrap().framed_write(&mut wire).unwrap();

                    let mut client_canvas = AlignedVec::<64>::with_capacity(len);
                    client_canvas.extend_from_slice(&frame0);
                    let mut wire_slice = wire.as_slice();
                    let mut tile_stream_opt = None;
                    CompressedTileStream::read_from_stream(&mut wire_slice, |tile_stream| {
                        tile_stream_opt = Some(tile_stream);
                        Ok(())
                    })
                    .unwrap();
                    decompress_and_unfilter_streaming(
                        ValidatedTileStream::new(tile_stream_opt.unwrap()).unwrap(),
                        decompressor,
                        &mut client_canvas,
                    )
                    .unwrap();

                    let visible_bytes = (width * 4) as usize;
                    let stride_us = stride as usize;
                    for y in 0..height as usize {
                        let row_damaged = match &bands_case {
                            None => true,
                            Some(bs) => bs
                                .iter()
                                .any(|b| (b.y0 as usize..b.y1 as usize).contains(&y)),
                        };
                        let row_off = y * stride_us;
                        let exp_row = if row_damaged {
                            &frame1_expected[row_off..row_off + visible_bytes]
                        } else {
                            &frame0[row_off..row_off + visible_bytes]
                        };
                        assert_eq!(
                            &client_canvas[row_off..row_off + visible_bytes],
                            exp_row,
                            "row {y} mismatch (format={format:?}, pad={pad_bytes})"
                        );
                        // Stride padding bytes must remain untouched.
                        assert_eq!(
                            &client_canvas[row_off + visible_bytes..row_off + stride_us],
                            &frame0[row_off + visible_bytes..row_off + stride_us],
                            "stride padding modified on row {y}"
                        );
                    }
                }
            }
        }
    });
}

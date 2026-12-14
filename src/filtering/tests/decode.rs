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

use std::borrow::Cow;
use std::num::NonZeroUsize;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;

use rkyv::util::AlignedVec;

use super::fill_smooth_photo;
use super::test_vec;
use super::with_test_codec;
use crate::buffer_pointer::BufferPointer;
use crate::filtering::AosKernel;
use crate::filtering::ClientTileCache;
use crate::filtering::ScalarKernel;
use crate::filtering::ServerTileCache;
use crate::filtering::ValidatedTileStream;
use crate::filtering::arch;
use crate::filtering::decode::unfilter_tiles_parallel_with_tier;
use crate::filtering::decompress_and_unfilter;
use crate::filtering::decompress_and_unfilter_streaming;
use crate::filtering::filter_and_compress;
use crate::filtering::filter_and_compress_full_streaming;
use crate::serialization::ClientId;
use crate::serialization::framing::AlphaChannel;
use crate::serialization::framing::CachePut;
use crate::serialization::framing::CompressedTile;
use crate::serialization::framing::CompressedTileStream;
use crate::serialization::framing::CompressedTiles;
use crate::serialization::framing::CompressionMode;
use crate::serialization::framing::EncodedBytes;
use crate::serialization::framing::LeafPayload;
use crate::serialization::framing::RawBufferHeader;
use crate::serialization::framing::SubTile;
use crate::serialization::framing::TilePayload;
use crate::serialization::framing::TileRect;
use crate::serialization::wayland::BufferFormat;
use crate::serialization::wayland::BufferMetadata;
use crate::serialization::wayland::WlSurfaceId;
use crate::sharding_compression::ShardingCompressor;
use crate::sharding_compression::ShardingDecompressor;
use crate::vec4u8::Vec4u8;

#[test]
#[cfg_attr(miri, ignore)]
fn test_tile_pipeline_errors_and_disjoint_validation() {
    with_test_codec(|compressor, decompressor| {
        let meta = BufferMetadata {
            width: 64,
            height: 64,
            stride: 64 * 4,
            format: BufferFormat::Argb8888,
        };
        let mut out = vec![0u8; 64 * 64 * 4];

        // Overlapping TileRects must be rejected before writing!
        let overlapping = CompressedTiles {
            metadata: meta,
            tile_rects: vec![
                TileRect {
                    x: 0,
                    y: 0,
                    w: 40,
                    h: 40,
                },
                TileRect {
                    x: 39,
                    y: 39,
                    w: 25,
                    h: 25,
                },
            ],
            tiles: vec![
                CompressedTile {
                    tile_idx: 0,
                    cache_put: None,
                    payload: TilePayload::Leaf(LeafPayload::Solid([1, 2, 3, 0xFF])),
                },
                CompressedTile {
                    tile_idx: 1,
                    cache_put: None,
                    payload: TilePayload::Leaf(LeafPayload::Solid([4, 5, 6, 0xFF])),
                },
            ],
        };
        assert!(decompress_and_unfilter(&overlapping, decompressor, &mut out).is_err());

        // Duplicate `tile_idx` and out-of-range `tile_idx` must be rejected!
        let r0 = TileRect {
            x: 0,
            y: 0,
            w: 32,
            h: 64,
        };
        let r1 = TileRect {
            x: 32,
            y: 0,
            w: 32,
            h: 64,
        };
        for bad_indices in [[0u32, 0], [0, 2]] {
            let dup = CompressedTiles {
                metadata: meta,
                tile_rects: vec![r0, r1],
                tiles: vec![
                    CompressedTile {
                        tile_idx: bad_indices[0],
                        cache_put: None,
                        payload: TilePayload::Leaf(LeafPayload::Solid([1, 2, 3, 0xFF])),
                    },
                    CompressedTile {
                        tile_idx: bad_indices[1],
                        cache_put: None,
                        payload: TilePayload::Leaf(LeafPayload::Solid([4, 5, 6, 0xFF])),
                    },
                ],
            };
            assert!(decompress_and_unfilter(&dup, decompressor, &mut out).is_err());
        }

        // Out-of-bounds TileRect (`x + w > width`, `y + h > height`, empty `w == 0`).
        for bad_rect in [
            TileRect {
                x: 32,
                y: 0,
                w: 33,
                h: 64,
            },
            TileRect {
                x: 0,
                y: 32,
                w: 64,
                h: 33,
            },
            TileRect {
                x: 0,
                y: 0,
                w: 0,
                h: 10,
            },
        ] {
            let bad = CompressedTiles {
                metadata: meta,
                tile_rects: vec![bad_rect],
                tiles: vec![CompressedTile {
                    tile_idx: 0,
                    cache_put: None,
                    payload: TilePayload::Leaf(LeafPayload::Solid([1, 2, 3, 0xFF])),
                }],
            };
            assert!(decompress_and_unfilter(&bad, decompressor, &mut out).is_err());
        }

        // Invalid row-0 predictor (`Up = 2`, `SubUp = 3`), wrong predictor length,
        // non-zero predictor padding bits, bad payload lengths, bad Zstd data.
        let r4x3 = TileRect {
            x: 0,
            y: 0,
            w: 4,
            h: 3,
        };
        for bad_payload in [
            LeafPayload::AosZstd {
                predictors: vec![2], // Up on row 0
                color: EncodedBytes::Uncompressed(vec![0u8; 4 * 3 * 3]),
                alpha: AlphaChannel::Omitted,
            },
            LeafPayload::AosZstd {
                predictors: vec![3], // SubUp on row 0
                color: EncodedBytes::Uncompressed(vec![0u8; 4 * 3 * 3]),
                alpha: AlphaChannel::Omitted,
            },
            LeafPayload::AosZstd {
                predictors: vec![0, 0], // wrong len (expected 1)
                color: EncodedBytes::Uncompressed(vec![0u8; 4 * 3 * 3]),
                alpha: AlphaChannel::Omitted,
            },
            LeafPayload::AosZstd {
                predictors: vec![0b01_00_00_00], // non-zero padding bits for h=3
                color: EncodedBytes::Uncompressed(vec![0u8; 4 * 3 * 3]),
                alpha: AlphaChannel::Omitted,
            },
            LeafPayload::AosZstd {
                predictors: vec![0],
                color: EncodedBytes::Uncompressed(vec![0u8; 35]), // != 36
                alpha: AlphaChannel::Omitted,
            },
            LeafPayload::AosZstd {
                predictors: vec![0],
                color: EncodedBytes::Zstd(vec![0xFF, 0x00, 0x01]),
                alpha: AlphaChannel::Omitted,
            },
            LeafPayload::AosZstd {
                predictors: vec![0],
                color: EncodedBytes::Uncompressed(vec![0u8; 36]),
                alpha: AlphaChannel::Uncompressed(vec![0u8; 11]), // != 12
            },
            LeafPayload::Palette {
                has_alpha: false,
                palette: vec![1, 2, 3, 4, 5, 6, 7, 8, 9],
                data: EncodedBytes::Uncompressed(vec![0b11, 0, 0]), // index 3 >= 3
            },
        ] {
            let bad = CompressedTiles {
                metadata: meta,
                tile_rects: vec![r4x3],
                tiles: vec![CompressedTile {
                    tile_idx: 0,
                    cache_put: None,
                    payload: TilePayload::Leaf(bad_payload),
                }],
            };
            assert!(decompress_and_unfilter(&bad, decompressor, &mut out).is_err());
        }

        // Translucent payloads rejected on Xrgb8888.
        let xrgb_meta = BufferMetadata {
            format: BufferFormat::Xrgb8888,
            ..meta
        };
        for bad_xrgb in [
            LeafPayload::Solid([1, 2, 3, 0x80]),
            LeafPayload::Palette {
                has_alpha: true,
                palette: vec![1, 2, 3, 0x80, 4, 5, 6, 0xFF],
                data: EncodedBytes::Uncompressed(vec![0, 0]),
            },
            LeafPayload::AosZstd {
                predictors: vec![0],
                color: EncodedBytes::Uncompressed(vec![0u8; 36]),
                alpha: AlphaChannel::Constant(0x80),
            },
            LeafPayload::Jpeg {
                data: vec![0xFF, 0xD8, 0xFF, 0xD9],
                alpha: AlphaChannel::Constant(0x80),
            },
        ] {
            let bad = CompressedTiles {
                metadata: xrgb_meta,
                tile_rects: vec![r4x3],
                tiles: vec![CompressedTile {
                    tile_idx: 0,
                    cache_put: None,
                    payload: TilePayload::Leaf(bad_xrgb),
                }],
            };
            assert!(decompress_and_unfilter(&bad, decompressor, &mut out).is_err());
        }

        // Multi-tile frame: early drop in `on_stream_ready` (with and without shadow),
        // out-of-order arrival, undersized `output_buf`, missing tile, and upfront
        // `ValidatedTileStream::new` rejections.
        let meta_2 = BufferMetadata {
            width: 300,
            height: 20,
            stride: 300 * 4,
            format: BufferFormat::Argb8888,
        };
        let data_2 = test_vec(300 * 20 * 4);
        let ptr_2 = data_2.as_ptr();
        // SAFETY: `data_2` outlives `bp_2` for the duration of this test.
        let bp_2 = unsafe { BufferPointer::new(&ptr_2, data_2.len()) };

        filter_and_compress_full_streaming(
            bp_2,
            ClientId(1),
            WlSurfaceId(1),
            meta_2,
            CompressionMode::Lossless,
            None,
            None,
            compressor,
            drop,
        );
        let mut shadow_dropped = crate::filtering::ShadowBuffer::new();
        filter_and_compress_full_streaming(
            bp_2,
            ClientId(1),
            WlSurfaceId(1),
            meta_2,
            CompressionMode::Lossless,
            Some(&mut shadow_dropped),
            None,
            compressor,
            drop,
        );
        assert_eq!(shadow_dropped.pixels(), data_2.as_slice());

        let mut two_tiles =
            filter_and_compress(bp_2, meta_2, CompressionMode::Lossless, compressor);
        assert_eq!(two_tiles.tiles.len(), 2);
        two_tiles.tiles.reverse();
        let mut reversed_out = vec![0u8; data_2.len()];
        decompress_and_unfilter(&two_tiles, decompressor, &mut reversed_out).unwrap();
        assert_eq!(reversed_out, data_2);

        let mut short_out = vec![0u8; data_2.len() - 4];
        assert!(decompress_and_unfilter(&two_tiles, decompressor, &mut short_out).is_err());

        // Streaming missing tile (`done < n_tiles`).
        let (tx_short, rx_short) = crossbeam_channel::unbounded();
        tx_short.send(Ok(two_tiles.tiles[0].clone())).unwrap();
        drop(tx_short);
        let validated_short = ValidatedTileStream::new(CompressedTileStream {
            header: RawBufferHeader {
                frame_seq: 1,
                client: ClientId(1),
                surface: WlSurfaceId(1),
                metadata: meta_2,
                incremental: false,
                copy_rects: Vec::new(),
                reset_tile_cache: None,
                tile_rects: two_tiles.tile_rects.clone(),
            },
            tiles: rx_short,
        })
        .unwrap();
        assert!(
            decompress_and_unfilter_streaming(
                validated_short,
                decompressor,
                &mut reversed_out,
                None
            )
            .is_err()
        );

        // Upfront `ValidatedTileStream::new` rejections:
        let bad_headers = [
            // Non-incremental with empty rects.
            RawBufferHeader {
                frame_seq: 1,
                client: ClientId(1),
                surface: WlSurfaceId(1),
                metadata: meta,
                incremental: false,
                copy_rects: Vec::new(),
                reset_tile_cache: None,
                tile_rects: vec![],
            },
            // Non-incremental covering only half the frame.
            RawBufferHeader {
                frame_seq: 1,
                client: ClientId(1),
                surface: WlSurfaceId(1),
                metadata: meta,
                incremental: false,
                copy_rects: Vec::new(),
                reset_tile_cache: None,
                tile_rects: vec![TileRect {
                    x: 0,
                    y: 0,
                    w: 32,
                    h: 64,
                }],
            },
            // Incremental overlapping rects.
            RawBufferHeader {
                frame_seq: 1,
                client: ClientId(1),
                surface: WlSurfaceId(1),
                metadata: meta,
                incremental: true,
                copy_rects: Vec::new(),
                reset_tile_cache: None,
                tile_rects: vec![
                    TileRect {
                        x: 0,
                        y: 0,
                        w: 40,
                        h: 40,
                    },
                    TileRect {
                        x: 39,
                        y: 39,
                        w: 25,
                        h: 25,
                    },
                ],
            },
            // Out-of-bounds rect.
            RawBufferHeader {
                frame_seq: 1,
                client: ClientId(1),
                surface: WlSurfaceId(1),
                metadata: meta,
                incremental: true,
                copy_rects: Vec::new(),
                reset_tile_cache: None,
                tile_rects: vec![TileRect {
                    x: 32,
                    y: 0,
                    w: 33,
                    h: 64,
                }],
            },
            // Non-incremental with CopyRect.
            RawBufferHeader {
                frame_seq: 1,
                client: ClientId(1),
                surface: WlSurfaceId(1),
                metadata: meta,
                incremental: false,
                copy_rects: vec![crate::serialization::framing::CopyRect {
                    src_x: 0,
                    src_y: 8,
                    dst_x: 0,
                    dst_y: 0,
                    w: 64,
                    h: 56,
                }],
                reset_tile_cache: None,
                tile_rects: vec![TileRect {
                    x: 0,
                    y: 0,
                    w: 64,
                    h: 64,
                }],
            },
        ];
        for bad_header in bad_headers {
            let (_tx, rx) = crossbeam_channel::unbounded();
            let stream = CompressedTileStream {
                header: bad_header,
                tiles: rx,
            };
            assert!(ValidatedTileStream::new(stream).is_err());
        }
    });
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_jpeg_and_split_decoder_errors() {
    with_test_codec(|compressor, decompressor| {
        let tr = |x, y, w, h| TileRect { x, y, w, h };

        // Encode a valid `32x32` JPEG payload.
        let mut small_photo = vec![0u8; 32 * 32 * 4];
        fill_smooth_photo(&mut small_photo, 32, tr(0, 0, 32, 32), 0xFF);
        let ptr = small_photo.as_ptr();
        // SAFETY: `small_photo` outlives `bp`.
        let bp = unsafe { BufferPointer::new(&ptr, small_photo.len()) };
        let encoded = filter_and_compress(
            bp,
            BufferMetadata {
                width: 32,
                height: 32,
                stride: 32 * 4,
                format: BufferFormat::Xrgb8888,
            },
            CompressionMode::hybrid_default(),
            compressor,
        );
        let TilePayload::Leaf(LeafPayload::Jpeg {
            data: valid_32x32_jpeg,
            ..
        }) = &encoded.tiles[0].payload
        else {
            panic!("expected 32x32 JPEG leaf");
        };

        // Mismatched JPEG dimensions (both larger `64x64` and smaller `16x16` target rects)
        // must fail loudly instead of writing partial pixels or overflowing.
        for dim in [64i32, 16i32] {
            let meta = BufferMetadata {
                width: dim,
                height: dim,
                stride: dim * 4,
                format: BufferFormat::Xrgb8888,
            };
            let mut out = vec![0u8; (dim * dim * 4) as usize];
            let bad = CompressedTiles {
                metadata: meta,
                tile_rects: vec![tr(0, 0, dim as u32, dim as u32)],
                tiles: vec![CompressedTile {
                    tile_idx: 0,
                    cache_put: None,
                    payload: TilePayload::Leaf(LeafPayload::Jpeg {
                        data: valid_32x32_jpeg.clone(),
                        alpha: AlphaChannel::Omitted,
                    }),
                }],
            };
            assert!(decompress_and_unfilter(&bad, decompressor, &mut out).is_err());
        }

        // Empty and corrupt JPEG payloads must fail.
        let meta_32 = BufferMetadata {
            width: 32,
            height: 32,
            stride: 32 * 4,
            format: BufferFormat::Xrgb8888,
        };
        let mut out_32 = vec![0u8; 32 * 32 * 4];
        for bad_bytes in [Vec::new(), vec![0x00, 0x01, 0x02, 0x03]] {
            let bad = CompressedTiles {
                metadata: meta_32,
                tile_rects: vec![tr(0, 0, 32, 32)],
                tiles: vec![CompressedTile {
                    tile_idx: 0,
                    cache_put: None,
                    payload: TilePayload::Leaf(LeafPayload::Jpeg {
                        data: bad_bytes,
                        alpha: AlphaChannel::Omitted,
                    }),
                }],
            };
            assert!(decompress_and_unfilter(&bad, decompressor, &mut out_32).is_err());
        }

        // Invalid Split tiles passed directly to `decompress_and_unfilter` must fail.
        let meta_256 = BufferMetadata {
            width: 256,
            height: 256,
            stride: 256 * 4,
            format: BufferFormat::Xrgb8888,
        };
        let mut out_256 = vec![0u8; 256 * 256 * 4];
        let solid = LeafPayload::Solid([1, 2, 3, 0xFF]);
        for (parent_rect, bad_subs) in [
            // Non-splittable `128x128`
            (
                tr(0, 0, 128, 128),
                vec![
                    SubTile {
                        rect: tr(0, 0, 64, 128),
                        payload: solid.clone(),
                    },
                    SubTile {
                        rect: tr(64, 0, 64, 128),
                        payload: solid.clone(),
                    },
                ],
            ),
            // Count 1 (< 2)
            (
                tr(0, 0, 256, 256),
                vec![SubTile {
                    rect: tr(0, 0, 256, 256),
                    payload: solid.clone(),
                }],
            ),
            // Count 5 (> 4)
            (
                tr(0, 0, 256, 256),
                vec![
                    SubTile {
                        rect: tr(0, 0, 128, 128),
                        payload: solid.clone(),
                    },
                    SubTile {
                        rect: tr(128, 0, 128, 128),
                        payload: solid.clone(),
                    },
                    SubTile {
                        rect: tr(0, 128, 128, 128),
                        payload: solid.clone(),
                    },
                    SubTile {
                        rect: tr(128, 128, 64, 128),
                        payload: solid.clone(),
                    },
                    SubTile {
                        rect: tr(192, 128, 64, 128),
                        payload: solid.clone(),
                    },
                ],
            ),
            // Overlapping sub-rects whose summed area equals parent area
            (
                tr(0, 0, 256, 256),
                vec![
                    SubTile {
                        rect: tr(0, 0, 160, 256),
                        payload: solid.clone(),
                    },
                    SubTile {
                        rect: tr(64, 0, 96, 256),
                        payload: solid.clone(),
                    },
                ],
            ),
            // Incomplete coverage
            (
                tr(0, 0, 256, 256),
                vec![
                    SubTile {
                        rect: tr(0, 0, 128, 256),
                        payload: solid.clone(),
                    },
                    SubTile {
                        rect: tr(128, 0, 127, 256),
                        payload: solid,
                    },
                ],
            ),
        ] {
            let bad = CompressedTiles {
                metadata: meta_256,
                tile_rects: vec![parent_rect],
                tiles: vec![CompressedTile {
                    tile_idx: 0,
                    cache_put: None,
                    payload: TilePayload::Split(bad_subs),
                }],
            };
            assert!(decompress_and_unfilter(&bad, decompressor, &mut out_256).is_err());
        }
    });
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_palette_streaming_roundtrip_and_malformed_unfilter_all_tiers() {
    use rkyv::util::AlignedVec;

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
                    // SAFETY: `src` outlives `bp` for this iteration.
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
            // SAFETY: `tile_rects` is validated within `meta` and `canvas` has exact frame byte length.
            let res = unsafe {
                unfilter_tiles_parallel_with_tier(
                    tier,
                    &mut decomp,
                    meta,
                    canvas.len(),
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
                // SAFETY: `row_px` outlives `bp`.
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
                    // SAFETY: `tile_rects` is validated within `meta` and `canvas` has exact frame byte length.
                    unsafe {
                        unfilter_tiles_parallel_with_tier(
                            tier,
                            &mut decomp,
                            meta,
                            canvas.len(),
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

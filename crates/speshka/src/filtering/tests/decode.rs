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

use super::AlignedBuf64;
use super::fill_smooth_photo;
use super::test_vec;
use super::with_test_codec;
use crate::buffer_pointer::BufferPointer;
use crate::filtering::AosKernel;
use crate::filtering::ClientTileCache;
use crate::filtering::ScalarKernel;
use crate::filtering::ServerTileCache;
use crate::filtering::ShadowBuffer;
use crate::filtering::TileOverlayKind;
use crate::filtering::TileOverlaySpan;
use crate::filtering::ValidatedTileStream;
use crate::filtering::apply_copy_rects_in_place_parallel;
use crate::filtering::arch;
use crate::filtering::decode::TileDecodeMode;
use crate::filtering::decode::unfilter_tiles_parallel_with_tier;
use crate::filtering::decompress_and_unfilter;
use crate::filtering::decompress_and_unfilter_streaming;
use crate::filtering::decompress_and_unfilter_streaming_with_stride;
use crate::filtering::decompress_and_unfilter_streaming_with_stride_and_overlay;
use crate::filtering::decompress_cache_puts_only_tiles;
use crate::filtering::filter_and_compress;
use crate::filtering::filter_and_compress_full_streaming;
use crate::filtering::filter_and_compress_incremental_streaming;
use crate::filtering::padded_shm_stride;
use crate::filtering::padded_stride_bytes;
use crate::filtering::resolve_cache_hits_and_commit_with_stride;
use crate::format::AlphaChannel;
use crate::format::BufferFormat;
use crate::format::BufferMetadata;
use crate::format::CachePut;
use crate::format::CompressedTile;
use crate::format::CompressedTileStream;
use crate::format::CompressedTiles;
use crate::format::CompressionMode;
use crate::format::EncodedBytes;
use crate::format::JpegQuality;
use crate::format::JpegSubsamp;
use crate::format::LeafPayload;
use crate::format::RawBufferHeader;
use crate::format::SubTile;
use crate::format::TilePayload;
use crate::format::TileRect;
use crate::format::ValidatedHeader;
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
                quality: JpegQuality::new(90).unwrap(),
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
            1,
            1,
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
            1,
            1,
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
                client: 1,
                surface: 1,
                metadata: meta_2,
                incremental: false,
                copy_rects: Vec::new(),
                reset_tile_cache: None,
                dict_ops: Vec::new(),
                cache_seq: 0,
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
                client: 1,
                surface: 1,
                metadata: meta,
                incremental: false,
                copy_rects: Vec::new(),
                reset_tile_cache: None,
                dict_ops: Vec::new(),
                cache_seq: 0,
                tile_rects: vec![],
            },
            // Non-incremental covering only half the frame.
            RawBufferHeader {
                frame_seq: 1,
                client: 1,
                surface: 1,
                metadata: meta,
                incremental: false,
                copy_rects: Vec::new(),
                reset_tile_cache: None,
                dict_ops: Vec::new(),
                cache_seq: 0,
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
                client: 1,
                surface: 1,
                metadata: meta,
                incremental: true,
                copy_rects: Vec::new(),
                reset_tile_cache: None,
                dict_ops: Vec::new(),
                cache_seq: 0,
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
                client: 1,
                surface: 1,
                metadata: meta,
                incremental: true,
                copy_rects: Vec::new(),
                reset_tile_cache: None,
                dict_ops: Vec::new(),
                cache_seq: 0,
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
                client: 1,
                surface: 1,
                metadata: meta,
                incremental: false,
                copy_rects: vec![crate::format::CopyRect {
                    src_x: 0,
                    src_y: 8,
                    dst_x: 0,
                    dst_y: 0,
                    w: 64,
                    h: 56,
                }],
                reset_tile_cache: None,
                dict_ops: Vec::new(),
                cache_seq: 0,
                tile_rects: vec![TileRect {
                    x: 0,
                    y: 0,
                    w: 64,
                    h: 64,
                }],
            },
            // Excessive tile count (`5 > 2 * 2`).
            RawBufferHeader {
                frame_seq: 0,
                client: 1,
                surface: 1,
                metadata: BufferMetadata {
                    width: 2,
                    height: 2,
                    stride: 8,
                    format: BufferFormat::Xrgb8888,
                },
                incremental: true,
                copy_rects: Vec::new(),
                reset_tile_cache: None,
                dict_ops: Vec::new(),
                cache_seq: 0,
                tile_rects: vec![
                    TileRect {
                        x: 0,
                        y: 0,
                        w: 1,
                        h: 1,
                    };
                    5
                ],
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
            quality: valid_32x32_quality,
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
                        quality: *valid_32x32_quality,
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
                        quality: JpegQuality::new(90).unwrap(),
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
            // Non-splittable `< MIN_SPLIT_DIM` (`24x128`)
            (
                tr(0, 0, 24, 128),
                vec![
                    SubTile {
                        rect: tr(0, 0, 12, 128),
                        payload: solid.clone(),
                    },
                    SubTile {
                        rect: tr(12, 0, 12, 128),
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
            // Count 9 (> MAX_SPLIT_SUBTILES = 8)
            (
                tr(0, 0, 256, 256),
                vec![
                    SubTile {
                        rect: tr(0, 0, 128, 64),
                        payload: solid.clone(),
                    },
                    SubTile {
                        rect: tr(0, 64, 128, 64),
                        payload: solid.clone(),
                    },
                    SubTile {
                        rect: tr(128, 0, 128, 64),
                        payload: solid.clone(),
                    },
                    SubTile {
                        rect: tr(128, 64, 128, 64),
                        payload: solid.clone(),
                    },
                    SubTile {
                        rect: tr(0, 128, 128, 64),
                        payload: solid.clone(),
                    },
                    SubTile {
                        rect: tr(0, 192, 128, 64),
                        payload: solid.clone(),
                    },
                    SubTile {
                        rect: tr(128, 128, 64, 128),
                        payload: solid.clone(),
                    },
                    SubTile {
                        rect: tr(192, 128, 64, 64),
                        payload: solid.clone(),
                    },
                    SubTile {
                        rect: tr(192, 192, 64, 64),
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
                        1,
                        1,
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
                    let mut dst = AlignedBuf64::with_len_filled(src.len(), 0xEE);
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
            let mut canvas = AlignedBuf64::with_len_filled(64 * 4 * 4, 0xA5);
            let tile = CompressedTile {
                tile_idx: 0,
                cache_put: None,
                payload: TilePayload::Leaf(payload.clone()),
            };
            let emitted = AtomicBool::new(false);
            let validated = ValidatedHeader::from_tile_layout(meta, &tile_rects).unwrap();
            let res = unfilter_tiles_parallel_with_tier(
                tier,
                &mut decomp,
                validated,
                meta.stride as usize,
                TileDecodeMode::Full {
                    output_buf: &mut canvas,
                    tile_cache: None,
                },
                || (!emitted.swap(true, Ordering::Relaxed)).then(|| Ok(Cow::Borrowed(&tile))),
            );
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
                    let mut canvas = AlignedBuf64::with_len_filled(tw * th * 4, 0x5A);
                    let tile = CompressedTile {
                        tile_idx: 0,
                        cache_put: use_cache.then_some(CachePut::small(0)),
                        payload: TilePayload::Leaf(payload.clone()),
                    };
                    let emitted = AtomicBool::new(false);
                    let validated = ValidatedHeader::from_tile_layout(meta, &tile_rects).unwrap();
                    unfilter_tiles_parallel_with_tier(
                        tier,
                        &mut decomp,
                        validated,
                        meta.stride as usize,
                        TileDecodeMode::Full {
                            output_buf: &mut canvas,
                            tile_cache: use_cache.then_some(&mut cache),
                        },
                        || {
                            (!emitted.swap(true, Ordering::Relaxed))
                                .then(|| Ok(Cow::Borrowed(&tile)))
                        },
                    )
                    .unwrap();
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
fn test_padded_stride_bytes_and_shm_stride() {
    assert_eq!(padded_stride_bytes(0), Some(0));
    assert_eq!(padded_stride_bytes(1), Some(64));
    assert_eq!(padded_stride_bytes(15), Some(64));
    assert_eq!(padded_stride_bytes(16), Some(64));
    assert_eq!(padded_stride_bytes(17), Some(128));
    assert_eq!(padded_stride_bytes(1366), Some(5504));
    assert_eq!(padded_stride_bytes(1921), Some(7744));
    assert_eq!(padded_stride_bytes(3839), Some(15360));
    // Already 64-byte multiples (standard & power-of-2 widths) stay unchanged.
    for w in [1024usize, 1920, 2048, 2560, 3072, 3840, 4096] {
        assert_eq!(padded_stride_bytes(w), Some(w * 4), "width={w}");
    }
    assert_eq!(padded_stride_bytes(usize::MAX), None);

    let meta_for = |w: i32, h: i32, stride: i32| BufferMetadata {
        width: w,
        height: h,
        stride,
        format: BufferFormat::Xrgb8888,
    };
    assert_eq!(padded_shm_stride(meta_for(1366, 768, 1366 * 4)), 5504);
    assert_eq!(padded_shm_stride(meta_for(1921, 1080, 1921 * 4)), 7744);
    assert_eq!(padded_shm_stride(meta_for(3839, 2160, 3839 * 4)), 15360);
    assert_eq!(padded_shm_stride(meta_for(1920, 1080, 1920 * 4)), 7680);
    assert_eq!(padded_shm_stride(meta_for(3840, 2160, 3840 * 4)), 15360);
    assert_eq!(padded_shm_stride(meta_for(4096, 2160, 4096 * 4)), 16384);
    // Non-positive dimensions fall back to wire stride.
    assert_eq!(padded_shm_stride(meta_for(0, 100, 0)), 0);
    assert_eq!(padded_shm_stride(meta_for(100, 0, 400)), 400);
    // Overflowing `i32::MAX - 63` total buffer size falls back to wire stride.
    let huge = meta_for(1_048_577, 512, 1_048_577 * 4);
    assert_eq!(padded_shm_stride(huge), huge.stride);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_padded_stride_decode_roundtrip_scroll_cache_and_validation() {
    let mut comp = ShardingCompressor::new(NonZeroUsize::new(2).unwrap(), 1).unwrap();
    let mut decomp = ShardingDecompressor::new(NonZeroUsize::new(2).unwrap()).unwrap();

    let make_rich_frame = |w: usize, h: usize, scroll_y: usize, has_alpha: bool| -> Vec<u8> {
        let stride = w * 4;
        let mut out = vec![0u8; h * stride];
        for y in 0..h {
            let wy = y + scroll_y;
            for x in 0..w {
                let off = y * stride + x * 4;
                let tx = x / 256;
                let (b, g, r) = if tx == 0 && (wy / 256).is_multiple_of(2) {
                    // High-entropy AoS gradient tile.
                    (
                        ((x.wrapping_mul(7) ^ wy.wrapping_mul(13)) & 0xFF) as u8,
                        ((x.wrapping_mul(3).wrapping_add(wy.wrapping_mul(5))) & 0xFF) as u8,
                        ((x.wrapping_add(wy.wrapping_mul(11))) & 0xFF) as u8,
                    )
                } else if tx == 1 {
                    // Low-color Palette tile.
                    let idx = ((x >> 2) ^ (wy >> 1)) & 15;
                    (
                        (idx * 17) as u8,
                        (idx * 11 + 20) as u8,
                        (240 - idx * 9) as u8,
                    )
                } else if x + 16 >= w {
                    (((x + wy) & 0xFF) as u8, 0x44, 0xCC)
                } else {
                    (0x20, 0x60, 0xA0)
                };
                let a = if has_alpha {
                    0x80u8.wrapping_add(((x ^ wy) & 0x7F) as u8)
                } else {
                    0xFF
                };
                out[off..off + 4].copy_from_slice(&[b, g, r, a]);
            }
        }
        out
    };

    let check_canvas = |canvas: &[u8], expected: &[u8], w: usize, h: usize, local_stride: usize| {
        let vis = w * 4;
        for y in 0..h {
            let c_off = y * local_stride;
            let e_off = y * vis;
            assert_eq!(
                &canvas[c_off..c_off + vis],
                &expected[e_off..e_off + vis],
                "visible pixel mismatch row {y} (w={w}, local_stride={local_stride})"
            );
            assert!(
                canvas[c_off + vis..c_off + local_stride]
                    .iter()
                    .all(|&b| b == 0xA5),
                "trailing row padding overwritten on row {y} (w={w}, local_stride={local_stride})"
            );
        }
    };

    for &(w, h) in &[(517usize, 320usize), (1024, 320), (1366, 320)] {
        for format in [BufferFormat::Xrgb8888, BufferFormat::Argb8888] {
            let has_alpha = format == BufferFormat::Argb8888;
            let wire_stride = w * 4;
            let meta = BufferMetadata {
                width: w as i32,
                height: h as i32,
                stride: wire_stride as i32,
                format,
            };
            let local_stride = padded_shm_stride(meta) as usize;
            assert!(local_stride.is_multiple_of(64));
            assert!(local_stride >= wire_stride);
            if !wire_stride.is_multiple_of(64) {
                assert!(local_stride > wire_stride);
            }

            let f0 = make_rich_frame(w, h, 0, has_alpha);
            let f1 = make_rich_frame(w, h, 64, has_alpha);
            let mut srv = ServerTileCache::new();
            let mut cli = ClientTileCache::new();
            let mut shadow = ShadowBuffer::new();

            let dec_len = h * local_stride;
            let mut backing = AlignedBuf64::with_len_filled(dec_len, 0xA5);
            let canvas = &mut *backing;
            assert_eq!((canvas.as_ptr() as usize) % 64, 0);

            // Frame 0: full cold frame (AoS + Palette + Solid + right edge).
            let mut wire0 = Vec::new();
            let p0 = f0.as_ptr();
            // SAFETY: `f0` is a live initialized frame slice for this encode call.
            let bp0 = unsafe { BufferPointer::new(&p0, f0.len()) };
            let mut st0 = None;
            filter_and_compress_full_streaming(
                bp0,
                1,
                1,
                meta,
                CompressionMode::Lossless,
                Some(&mut shadow),
                Some(&mut srv),
                &mut comp,
                |s| st0 = Some(s),
            );
            st0.unwrap().framed_write(&mut wire0).unwrap();
            let mut rdr = wire0.as_slice();
            let mut parsed = None;
            CompressedTileStream::read_from_stream(&mut rdr, |s| {
                parsed = Some(s);
                Ok(())
            })
            .unwrap();
            let val0 = ValidatedTileStream::new(parsed.unwrap()).unwrap();
            decompress_and_unfilter_streaming_with_stride(
                val0,
                &mut decomp,
                canvas,
                local_stride,
                Some(&mut cli),
            )
            .unwrap();
            check_canvas(canvas, &f0, w, h, local_stride);

            // Frame 1: vertical scroll (`dy = -64`) + newly exposed dirty strip.
            let mut wire1 = Vec::new();
            let p1 = f1.as_ptr();
            // SAFETY: `f1` is a live initialized frame slice for this encode call.
            let bp1 = unsafe { BufferPointer::new(&p1, f1.len()) };
            let mut st1 = None;
            let diff1 = filter_and_compress_incremental_streaming(
                bp1,
                1,
                1,
                meta,
                CompressionMode::Lossless,
                None,
                &mut shadow,
                Some(&mut srv),
                &mut comp,
                |s| st1 = Some(s),
            );
            assert!(
                !diff1.copy_rects.is_empty(),
                "expected copy rects for {w}x{h}"
            );
            st1.unwrap().framed_write(&mut wire1).unwrap();
            let mut rdr1 = wire1.as_slice();
            let mut parsed1 = None;
            CompressedTileStream::read_from_stream(&mut rdr1, |s| {
                parsed1 = Some(s);
                Ok(())
            })
            .unwrap();
            let val1 = ValidatedTileStream::new(parsed1.unwrap()).unwrap();
            if !val1.copy_rects().is_empty() {
                apply_copy_rects_in_place_parallel(
                    canvas,
                    local_stride,
                    val1.copy_rects(),
                    &mut decomp,
                );
            }
            decompress_and_unfilter_streaming_with_stride(
                val1,
                &mut decomp,
                canvas,
                local_stride,
                Some(&mut cli),
            )
            .unwrap();
            check_canvas(canvas, &f1, w, h, local_stride);

            // Frame 2: return to `f0` exercising `ClientTileCache` `CacheHit` blits.
            let mut wire2 = Vec::new();
            let p2 = f0.as_ptr();
            // SAFETY: `f0` is a live initialized frame slice for this encode call.
            let bp2 = unsafe { BufferPointer::new(&p2, f0.len()) };
            let mut st2 = None;
            filter_and_compress_incremental_streaming(
                bp2,
                1,
                1,
                meta,
                CompressionMode::Lossless,
                None,
                &mut shadow,
                Some(&mut srv),
                &mut comp,
                |s| st2 = Some(s),
            );
            st2.unwrap().framed_write(&mut wire2).unwrap();
            let mut rdr2 = wire2.as_slice();
            let mut parsed2 = None;
            CompressedTileStream::read_from_stream(&mut rdr2, |s| {
                parsed2 = Some(s);
                Ok(())
            })
            .unwrap();
            let val2 = ValidatedTileStream::new(parsed2.unwrap()).unwrap();
            if !val2.copy_rects().is_empty() {
                apply_copy_rects_in_place_parallel(
                    canvas,
                    local_stride,
                    val2.copy_rects(),
                    &mut decomp,
                );
            }
            decompress_and_unfilter_streaming_with_stride(
                val2,
                &mut decomp,
                canvas,
                local_stride,
                Some(&mut cli),
            )
            .unwrap();
            check_canvas(canvas, &f0, w, h, local_stride);
        }
    }

    // Hybrid (JPEG + alpha) decode onto a padded odd-width canvas keeps padding intact.
    {
        let (w, h) = (517usize, 320usize);
        let meta = BufferMetadata {
            width: w as i32,
            height: h as i32,
            stride: (w * 4) as i32,
            format: BufferFormat::Argb8888,
        };
        let local_stride = padded_shm_stride(meta) as usize;
        let frame = make_rich_frame(w, h, 0, true);
        let mut wire = Vec::new();
        let p = frame.as_ptr();
        // SAFETY: `frame` is a live initialized frame slice for this encode call.
        let bp = unsafe { BufferPointer::new(&p, frame.len()) };
        let mut st = None;
        filter_and_compress_full_streaming(
            bp,
            1,
            1,
            meta,
            CompressionMode::Hybrid {
                quality: JpegQuality::new(85).unwrap(),
                subsamp: JpegSubsamp::Sub420,
            },
            None,
            None,
            &mut comp,
            |s| st = Some(s),
        );
        st.unwrap().framed_write(&mut wire).unwrap();
        let dec_len = h * local_stride;
        let mut backing = AlignedBuf64::with_len_filled(dec_len, 0xA5);
        let canvas = &mut *backing;
        let mut rdr = wire.as_slice();
        let mut parsed = None;
        CompressedTileStream::read_from_stream(&mut rdr, |s| {
            parsed = Some(s);
            Ok(())
        })
        .unwrap();
        let val = ValidatedTileStream::new(parsed.unwrap()).unwrap();
        decompress_and_unfilter_streaming_with_stride(val, &mut decomp, canvas, local_stride, None)
            .unwrap();
        let vis = w * 4;
        for y in 0..h {
            let c_off = y * local_stride;
            let e_off = y * vis;
            for x in 0..w {
                assert_eq!(canvas[c_off + x * 4 + 3], frame[e_off + x * 4 + 3]);
            }
            assert!(
                canvas[c_off + vis..c_off + local_stride]
                    .iter()
                    .all(|&b| b == 0xA5)
            );
        }
    }

    // Validation errors on invalid `output_stride` / short `output_buf`.
    let meta = BufferMetadata {
        width: 33,
        height: 16,
        stride: 33 * 4,
        format: BufferFormat::Xrgb8888,
    };
    let frame = vec![0x42u8; 33 * 16 * 4];
    let mut wire = Vec::new();
    let p = frame.as_ptr();
    // SAFETY: `frame` is a live initialized frame slice for this encode call.
    let bp = unsafe { BufferPointer::new(&p, frame.len()) };
    let mut st = None;
    filter_and_compress_full_streaming(
        bp,
        1,
        1,
        meta,
        CompressionMode::Lossless,
        None,
        None,
        &mut comp,
        |s| st = Some(s),
    );
    st.unwrap().framed_write(&mut wire).unwrap();

    let parse_val = || {
        let mut rdr = wire.as_slice();
        let mut parsed = None;
        CompressedTileStream::read_from_stream(&mut rdr, |s| {
            parsed = Some(s);
            Ok(())
        })
        .unwrap();
        ValidatedTileStream::new(parsed.unwrap()).unwrap()
    };

    let mut big = vec![0u8; 4096];
    // Non-multiple-of-4 stride rejected.
    assert!(
        decompress_and_unfilter_streaming_with_stride(
            parse_val(),
            &mut decomp,
            &mut big,
            134,
            None
        )
        .is_err()
    );
    // Stride narrower than `width * 4` rejected.
    assert!(
        decompress_and_unfilter_streaming_with_stride(
            parse_val(),
            &mut decomp,
            &mut big,
            128,
            None
        )
        .is_err()
    );
    // Overflowing `height * output_stride` rejected.
    assert!(
        decompress_and_unfilter_streaming_with_stride(
            parse_val(),
            &mut decomp,
            &mut big,
            usize::MAX & !3,
            None,
        )
        .is_err()
    );
    // Output slice shorter than `height * output_stride` rejected.
    let padded = padded_shm_stride(meta) as usize;
    assert_eq!(padded, 192);
    let mut short = vec![0u8; 16 * padded - 4];
    assert!(
        decompress_and_unfilter_streaming_with_stride(
            parse_val(),
            &mut decomp,
            &mut short,
            padded,
            None,
        )
        .is_err()
    );
}

#[test]
fn test_decompress_streaming_with_overlay_records_leaf_split_and_cache_hit_spans() {
    use crossbeam_channel::bounded;

    use crate::format::CacheHitRef;
    use crate::format::CacheHitRegion;
    use crate::format::CachePut;
    use crate::format::TileCacheConfig;

    let mut decomp = ShardingDecompressor::new(NonZeroUsize::MIN).unwrap();
    let cache_cfg = TileCacheConfig::from_l2_bytes(4 * 1024 * 1024);
    let mut cache = ClientTileCache::with_budgets(1024 * 1024, cache_cfg);
    let meta = BufferMetadata {
        width: 136,
        height: 4,
        stride: 136 * 4,
        format: BufferFormat::Xrgb8888,
    };

    // Frame 0: tile 0 is Solid (with CachePut into slot 0), tile 1 is a
    // splittable (`w = 132 > 128`) Split containing Palette + AosZstd sub-tiles.
    let rect0 = TileRect {
        x: 0,
        y: 0,
        w: 4,
        h: 4,
    };
    let rect1 = TileRect {
        x: 4,
        y: 0,
        w: 132,
        h: 4,
    };
    let sub_pal = TileRect {
        x: 4,
        y: 0,
        w: 128,
        h: 4,
    };
    let sub_aos = TileRect {
        x: 132,
        y: 0,
        w: 4,
        h: 4,
    };
    let (tx0, rx0) = bounded(2);
    tx0.send(Ok(CompressedTile {
        tile_idx: 0,
        cache_put: Some(CachePut::main(0)),
        payload: TilePayload::Leaf(LeafPayload::Solid([10, 20, 30, 0xFF])),
    }))
    .unwrap();
    tx0.send(Ok(CompressedTile {
        tile_idx: 1,
        cache_put: None,
        payload: TilePayload::Split(vec![
            SubTile {
                rect: sub_pal,
                payload: LeafPayload::Palette {
                    has_alpha: false,
                    // 2-color palette: 2*3 = 6 bytes, 512 pixels at 1 bpp = 64 bytes.
                    palette: vec![1, 2, 3, 4, 5, 6],
                    data: EncodedBytes::Uncompressed(vec![0xAA; 64]),
                },
            },
            SubTile {
                rect: sub_aos,
                payload: LeafPayload::AosZstd {
                    // 4 rows -> 1 predictor byte (all None = 0), 16 px * 3 B = 48 B.
                    predictors: vec![0u8; 1],
                    color: EncodedBytes::Uncompressed(vec![0x22; 48]),
                    alpha: AlphaChannel::Omitted,
                },
            },
        ]),
    }))
    .unwrap();
    drop(tx0);

    let stream0 = CompressedTileStream {
        header: RawBufferHeader {
            client: 1,
            surface: 1,
            frame_seq: 1,
            metadata: meta,
            incremental: false,
            cache_seq: 1,
            reset_tile_cache: Some(cache_cfg),
            dict_ops: Vec::new(),
            copy_rects: Vec::new(),
            tile_rects: vec![rect0, rect1],
        },
        tiles: rx0,
    };
    let val0 = ValidatedTileStream::new(stream0).unwrap();
    let mut out = vec![0u8; 136 * 4 * 4];
    let mut spans0 = decompress_and_unfilter_streaming_with_stride_and_overlay(
        val0,
        &mut decomp,
        &mut out,
        136 * 4,
        Some(&mut cache),
    )
    .unwrap();
    spans0.sort_by_key(|s| (s.rect.y, s.rect.x));
    assert_eq!(
        spans0,
        vec![
            TileOverlaySpan {
                rect: rect0,
                kind: TileOverlayKind::Solid,
            },
            TileOverlaySpan {
                rect: sub_pal,
                kind: TileOverlayKind::Palette,
            },
            TileOverlaySpan {
                rect: sub_aos,
                kind: TileOverlayKind::AosZstd,
            },
        ]
    );

    // Frame 1: incremental CacheHit referencing slot 0 on rect0.
    let (tx1, rx1) = bounded(1);
    tx1.send(Ok(CompressedTile {
        tile_idx: 0,
        cache_put: None,
        payload: TilePayload::CacheHit(CacheHitRef {
            slot_id: 0,
            region: CacheHitRegion::Full,
        }),
    }))
    .unwrap();
    drop(tx1);
    let stream1 = CompressedTileStream {
        header: RawBufferHeader {
            client: 1,
            surface: 1,
            frame_seq: 2,
            metadata: meta,
            incremental: true,
            cache_seq: 2,
            reset_tile_cache: None,
            dict_ops: Vec::new(),
            copy_rects: Vec::new(),
            tile_rects: vec![rect0],
        },
        tiles: rx1,
    };
    let val1 = ValidatedTileStream::new(stream1).unwrap();
    let spans1 = decompress_and_unfilter_streaming_with_stride_and_overlay(
        val1,
        &mut decomp,
        &mut out,
        136 * 4,
        Some(&mut cache),
    )
    .unwrap();
    assert_eq!(
        spans1,
        vec![TileOverlaySpan {
            rect: rect0,
            kind: TileOverlayKind::CacheHit,
        }]
    );
    // Cache hit wrote exact clean solid pixels into `out`.
    assert_eq!(&out[0..4], &[10, 20, 30, 0xFF]);
}

#[test]
fn test_decompress_streaming_with_overlay_records_band_reprow_and_strip_rans_spans() {
    use crossbeam_channel::bounded;

    use crate::buffer_pointer::BufferPointer;
    use crate::filtering::ScalarKernel;
    use crate::filtering::strip_rans::StripRansEncScratch;
    use crate::filtering::strip_rans::encode_strip_rans_data_with;
    use crate::filtering::view::ImagePointer;

    let mut decomp = ShardingDecompressor::new(NonZeroUsize::MIN).unwrap();
    let meta = BufferMetadata {
        width: 64,
        height: 32,
        stride: 64 * 4,
        format: BufferFormat::Xrgb8888,
    };
    let rect_brep = TileRect {
        x: 0,
        y: 0,
        w: 32,
        h: 32,
    };
    let rect_rans = TileRect {
        x: 32,
        y: 0,
        w: 32,
        h: 32,
    };

    // Row 0 is a template row (`is_rep` bit 0 = 0), rows 1..31 repeat row 0.
    let is_rep = vec![0xFE, 0xFF, 0xFF, 0xFF];
    // SubGreen(B-G, G, R-G) for constant pixel (B=30, G=20, R=10) -> (10, 20, 246).
    let mut tmpl_color = Vec::with_capacity(32 * 3);
    for _ in 0..32 {
        tmpl_color.extend_from_slice(&[10, 20, 246]);
    }

    let mut src_img = vec![Vec4u8(50, 90, 140, 0xFF); 64 * 32];
    for y in 0..32 {
        for x in 32..64 {
            src_img[y * 64 + x] = Vec4u8(
                ((x * 7 + y * 3) & 0xFF) as u8,
                ((x * 5 + y * 11) & 0xFF) as u8,
                ((x * 13 + y * 2) & 0xFF) as u8,
                0xFF,
            );
        }
    }
    let mut enc_scratch = StripRansEncScratch::new_boxed();
    let rans_bytes = encode_strip_rans_data_with(
        ScalarKernel,
        ImagePointer::new(BufferPointer::from_slice(&src_img), 64, 32, 64),
        rect_rans,
        &mut enc_scratch,
    );

    let (tx, rx) = bounded(2);
    tx.send(Ok(CompressedTile {
        tile_idx: 0,
        cache_put: None,
        payload: TilePayload::Leaf(LeafPayload::BandRepRow {
            dict_id: 0,
            is_rep,
            fallback_bg: None,
            color: EncodedBytes::Uncompressed(tmpl_color),
            alpha: AlphaChannel::Omitted,
        }),
    }))
    .unwrap();
    tx.send(Ok(CompressedTile {
        tile_idx: 1,
        cache_put: None,
        payload: TilePayload::Leaf(LeafPayload::StripRans {
            data: rans_bytes,
            alpha: AlphaChannel::Omitted,
        }),
    }))
    .unwrap();
    drop(tx);

    let stream = CompressedTileStream {
        header: RawBufferHeader {
            client: 1,
            surface: 1,
            frame_seq: 1,
            metadata: meta,
            incremental: false,
            cache_seq: 0,
            reset_tile_cache: None,
            dict_ops: Vec::new(),
            copy_rects: Vec::new(),
            tile_rects: vec![rect_brep, rect_rans],
        },
        tiles: rx,
    };
    let val = ValidatedTileStream::new(stream).unwrap();
    let mut out = vec![0u8; 64 * 32 * 4];
    let mut spans = decompress_and_unfilter_streaming_with_stride_and_overlay(
        val,
        &mut decomp,
        &mut out,
        64 * 4,
        None,
    )
    .unwrap();
    spans.sort_by_key(|s| (s.rect.y, s.rect.x));
    assert_eq!(
        spans,
        vec![
            TileOverlaySpan {
                rect: rect_brep,
                kind: TileOverlayKind::BandRepRow,
            },
            TileOverlaySpan {
                rect: rect_rans,
                kind: TileOverlayKind::StripRans,
            },
        ]
    );
    assert_eq!(&out[0..4], &[30, 20, 10, 0xFF]);
    assert_eq!(
        &out[32 * 4..32 * 4 + 4],
        &[src_img[32].0, src_img[32].1, src_img[32].2, 0xFF,]
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_decompress_streaming_with_overlay_records_band_reprow_dict_span() {
    use crossbeam_channel::bounded;

    use crate::format::BandDictKind;
    use crate::format::BandDictMeta;
    use crate::format::BandDictOp;
    use crate::format::TileCacheConfig;

    let mut decomp = ShardingDecompressor::new(NonZeroUsize::MIN).unwrap();
    let cache_cfg = TileCacheConfig::from_l2_bytes(4 * 1024 * 1024);
    let mut cache = ClientTileCache::with_budgets(1024 * 1024, cache_cfg);
    let meta = BufferMetadata {
        width: 4,
        height: 4,
        stride: 16,
        format: BufferFormat::Xrgb8888,
    };
    let rect = TileRect {
        x: 0,
        y: 0,
        w: 4,
        h: 4,
    };
    let dict_bg = [10, 20, 30];
    let (tx, rx) = bounded(1);
    tx.send(Ok(CompressedTile {
        tile_idx: 0,
        cache_put: None,
        payload: TilePayload::Leaf(LeafPayload::BandRepRow {
            dict_id: 7,
            is_rep: vec![0b0000_1110],
            fallback_bg: None,
            // Delta from `dict_bg`: all zero => reconstructs exact `dict_bg`.
            color: EncodedBytes::Uncompressed(vec![0u8; 4 * 3]),
            alpha: AlphaChannel::Omitted,
        }),
    }))
    .unwrap();
    drop(tx);

    let stream = CompressedTileStream {
        header: RawBufferHeader {
            client: 1,
            surface: 1,
            frame_seq: 1,
            metadata: meta,
            incremental: false,
            cache_seq: 1,
            reset_tile_cache: Some(cache_cfg),
            dict_ops: vec![BandDictOp::Define {
                dict_id: 7,
                kind: BandDictKind::RawContent,
                meta: BandDictMeta {
                    dict_bg,
                    dict_pad_h: 0,
                },
                data: EncodedBytes::Uncompressed(vec![0u8; 64]),
            }],
            copy_rects: Vec::new(),
            tile_rects: vec![rect],
        },
        tiles: rx,
    };
    let val = ValidatedTileStream::new(stream).unwrap();
    let mut out = vec![0u8; 4 * 4 * 4];
    let spans = decompress_and_unfilter_streaming_with_stride_and_overlay(
        val,
        &mut decomp,
        &mut out,
        16,
        Some(&mut cache),
    )
    .unwrap();
    assert_eq!(
        spans,
        vec![TileOverlaySpan {
            rect,
            kind: TileOverlayKind::BandRepRowDict,
        }]
    );
    assert_eq!(&out[0..4], &[10, 20, 30, 0xFF]);
}

#[test]
fn streaming_decode_observed_captures_tiles_pre_normalization_and_replays_identically() {
    use crossbeam_channel::bounded;

    use crate::filtering::decompress_and_unfilter_streaming_with_stride_observed;
    use crate::filtering::decompress_and_unfilter_tiles_with_stride;
    use crate::format::CacheHitRef;
    use crate::format::CacheHitRegion;
    use crate::format::CachePut;
    use crate::format::TileCacheConfig;

    let mut decomp = ShardingDecompressor::new(NonZeroUsize::MIN).unwrap();
    let cache_cfg = TileCacheConfig::from_l2_bytes(4 * 1024 * 1024);
    let mut live_cache = ClientTileCache::with_budgets(1024 * 1024, cache_cfg);
    let mut replay_cache = ClientTileCache::with_budgets(1024 * 1024, cache_cfg);

    let meta = BufferMetadata {
        width: 136,
        height: 4,
        stride: 136 * 4,
        format: BufferFormat::Xrgb8888,
    };
    let rect0 = TileRect {
        x: 0,
        y: 0,
        w: 4,
        h: 4,
    };
    let rect1 = TileRect {
        x: 4,
        y: 0,
        w: 132,
        h: 4,
    };
    let sub_pal = TileRect {
        x: 4,
        y: 0,
        w: 128,
        h: 4,
    };
    let sub_aos = TileRect {
        x: 132,
        y: 0,
        w: 4,
        h: 4,
    };

    let tile0 = CompressedTile {
        tile_idx: 0,
        cache_put: Some(CachePut::small(0)),
        payload: TilePayload::Leaf(LeafPayload::Solid([10, 20, 30, 0xFF])),
    };
    let tile1 = CompressedTile {
        tile_idx: 1,
        cache_put: None,
        payload: TilePayload::Split(vec![
            SubTile {
                rect: sub_pal,
                payload: LeafPayload::Palette {
                    has_alpha: false,
                    palette: vec![1, 2, 3, 4, 5, 6],
                    data: EncodedBytes::Uncompressed(vec![0xAA; 64]),
                },
            },
            SubTile {
                rect: sub_aos,
                payload: LeafPayload::AosZstd {
                    predictors: vec![0u8; 1],
                    color: EncodedBytes::Uncompressed(vec![0x22; 48]),
                    alpha: AlphaChannel::Omitted,
                },
            },
        ]),
    };

    let (tx0, rx0) = bounded(2);
    tx0.send(Ok(tile0.clone())).unwrap();
    tx0.send(Ok(tile1.clone())).unwrap();
    drop(tx0);
    let header0 = RawBufferHeader {
        client: 1,
        surface: 1,
        frame_seq: 1,
        metadata: meta,
        incremental: false,
        cache_seq: 1,
        reset_tile_cache: Some(cache_cfg),
        dict_ops: Vec::new(),
        copy_rects: Vec::new(),
        tile_rects: vec![rect0, rect1],
    };
    let val0 = ValidatedTileStream::new(CompressedTileStream {
        header: header0.clone(),
        tiles: rx0,
    })
    .unwrap();
    let mut live_out = vec![0u8; 136 * 4 * 4];
    let capture = decompress_and_unfilter_streaming_with_stride_observed(
        val0,
        &mut decomp,
        &mut live_out,
        136 * 4,
        Some(&mut live_cache),
        true,
        true,
    )
    .unwrap();
    assert_eq!(capture.overlay_spans.len(), 3);
    assert_eq!(capture.recorded_tiles.len(), 2);

    // Captured Split sub-tiles keep frame-space origin (not normalized to 0,0)
    // and replay bit-identically with `decompress_and_unfilter_tiles_with_stride`.
    let mut captured_sorted = capture.recorded_tiles.clone();
    captured_sorted.sort_by_key(|t| t.tile_idx);
    assert_eq!(captured_sorted, vec![tile0, tile1]);

    let mut replay_out = vec![0u8; 136 * 4 * 4];
    decompress_and_unfilter_tiles_with_stride(
        &header0,
        &capture.recorded_tiles,
        &mut decomp,
        &mut replay_out,
        136 * 4,
        Some(&mut replay_cache),
    )
    .unwrap();
    assert_eq!(replay_out, live_out);
    assert_eq!(replay_cache.occupied_slots(), live_cache.occupied_slots());

    // Capture tiles without overlay leaves overlay_spans empty.
    let (tx1, rx1) = bounded(1);
    tx1.send(Ok(CompressedTile {
        tile_idx: 0,
        cache_put: None,
        payload: TilePayload::CacheHit(CacheHitRef {
            slot_id: 0,
            region: CacheHitRegion::Full,
        }),
    }))
    .unwrap();
    drop(tx1);
    let header1 = RawBufferHeader {
        client: 1,
        surface: 1,
        frame_seq: 2,
        metadata: meta,
        incremental: true,
        cache_seq: 2,
        reset_tile_cache: None,
        dict_ops: Vec::new(),
        copy_rects: Vec::new(),
        tile_rects: vec![rect0],
    };
    let val1 = ValidatedTileStream::new(CompressedTileStream {
        header: header1.clone(),
        tiles: rx1,
    })
    .unwrap();
    let capture1 = decompress_and_unfilter_streaming_with_stride_observed(
        val1,
        &mut decomp,
        &mut live_out,
        136 * 4,
        Some(&mut live_cache),
        false,
        true,
    )
    .unwrap();
    assert!(capture1.overlay_spans.is_empty());
    assert_eq!(capture1.recorded_tiles.len(), 1);
    decompress_and_unfilter_tiles_with_stride(
        &header1,
        &capture1.recorded_tiles,
        &mut decomp,
        &mut replay_out,
        136 * 4,
        Some(&mut replay_cache),
    )
    .unwrap();
    assert_eq!(replay_out, live_out);
}

#[test]
fn test_resolve_cache_hits_and_puts_only_tiles_lockstep() {
    use crate::format::CacheHitRef;
    use crate::format::CacheHitRegion;
    use crate::format::TileCacheConfig;

    let mut decomp = ShardingDecompressor::new(NonZeroUsize::new(1).unwrap()).unwrap();
    let meta = BufferMetadata {
        width: 16,
        height: 8,
        stride: 16 * 4,
        format: BufferFormat::Xrgb8888,
    };
    let rect0 = TileRect {
        x: 0,
        y: 0,
        w: 8,
        h: 8,
    };
    let rect1 = TileRect {
        x: 8,
        y: 0,
        w: 8,
        h: 8,
    };
    let cfg = TileCacheConfig::new(1024 * 1024, 64).unwrap();
    let header0 = RawBufferHeader {
        client: 1,
        surface: 1,
        frame_seq: 1,
        metadata: meta,
        incremental: false,
        cache_seq: 1,
        reset_tile_cache: Some(cfg),
        dict_ops: Vec::new(),
        copy_rects: Vec::new(),
        tile_rects: vec![rect0, rect1],
    };
    let tiles0 = vec![
        CompressedTile {
            tile_idx: 0,
            cache_put: Some(CachePut::small(0)),
            payload: TilePayload::Leaf(LeafPayload::Solid([10, 20, 30, 0xFF])),
        },
        CompressedTile {
            tile_idx: 1,
            cache_put: Some(CachePut::small(1)),
            payload: TilePayload::Leaf(LeafPayload::Solid([40, 50, 60, 0xFF])),
        },
    ];

    // PutsOnly admits both slots without requiring any surface pixel buffer.
    let mut puts_cache = ClientTileCache::new();
    decompress_cache_puts_only_tiles(&header0, &tiles0, &mut decomp, &mut puts_cache).unwrap();
    assert_eq!(puts_cache.occupied_slots(), 2);

    // CacheHitsAndPutsOnly skips decoding non-hit tile 1 (leaving sentinel
    // bytes untouched as if an external worker decoded it), while resolving
    // CacheHit tile 0 from slot 0 into `out`.
    let header1 = RawBufferHeader {
        client: 1,
        surface: 1,
        frame_seq: 2,
        metadata: meta,
        incremental: false,
        cache_seq: 2,
        reset_tile_cache: None,
        dict_ops: Vec::new(),
        copy_rects: Vec::new(),
        tile_rects: vec![rect0, rect1],
    };
    let tiles1 = vec![
        CompressedTile {
            tile_idx: 0,
            cache_put: None,
            payload: TilePayload::CacheHit(CacheHitRef {
                slot_id: 0,
                region: CacheHitRegion::Full,
            }),
        },
        CompressedTile {
            tile_idx: 1,
            cache_put: Some(CachePut::small(2)),
            payload: TilePayload::Leaf(LeafPayload::Solid([70, 80, 90, 0xFF])),
        },
    ];
    let mut out = vec![0xEEu8; 16 * 8 * 4];
    resolve_cache_hits_and_commit_with_stride(
        &header1,
        &tiles1,
        &mut decomp,
        &mut out,
        meta.stride as usize,
        &mut puts_cache,
    )
    .unwrap();
    assert_eq!(puts_cache.occupied_slots(), 3);

    for y in 0..8 {
        for x in 0..8 {
            let off = (y * 16 + x) * 4;
            assert_eq!(&out[off..off + 4], &[10, 20, 30, 0xFF]);
        }
        for x in 8..16 {
            let off = (y * 16 + x) * 4;
            assert_eq!(&out[off..off + 4], &[0xEE, 0xEE, 0xEE, 0xEE]);
        }
    }
}

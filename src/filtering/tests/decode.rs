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

use super::fill_smooth_photo;
use super::test_vec;
use super::with_test_codec;
use crate::buffer_pointer::BufferPointer;
use crate::filtering::ValidatedTileStream;
use crate::filtering::decompress_and_unfilter;
use crate::filtering::decompress_and_unfilter_streaming;
use crate::filtering::filter_and_compress;
use crate::filtering::filter_and_compress_full_streaming;
use crate::serialization::ClientId;
use crate::serialization::framing::AlphaChannel;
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
        let mut shadow_dropped = Vec::new();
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
        assert_eq!(shadow_dropped, data_2);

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

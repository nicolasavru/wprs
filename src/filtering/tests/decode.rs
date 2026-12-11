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
use crate::serialization::framing::EncodedBytes;
use crate::serialization::framing::RawBufferHeader;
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
                    payload: TilePayload::Solid([1, 2, 3, 0xFF]),
                },
                CompressedTile {
                    tile_idx: 1,
                    payload: TilePayload::Solid([4, 5, 6, 0xFF]),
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
                        payload: TilePayload::Solid([1, 2, 3, 0xFF]),
                    },
                    CompressedTile {
                        tile_idx: bad_indices[1],
                        payload: TilePayload::Solid([4, 5, 6, 0xFF]),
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
                    payload: TilePayload::Solid([1, 2, 3, 0xFF]),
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
            TilePayload::AosZstd {
                predictors: vec![2], // Up on row 0
                color: EncodedBytes::Uncompressed(vec![0u8; 4 * 3 * 3]),
                alpha: AlphaChannel::Omitted,
            },
            TilePayload::AosZstd {
                predictors: vec![3], // SubUp on row 0
                color: EncodedBytes::Uncompressed(vec![0u8; 4 * 3 * 3]),
                alpha: AlphaChannel::Omitted,
            },
            TilePayload::AosZstd {
                predictors: vec![0, 0], // wrong len (expected 1)
                color: EncodedBytes::Uncompressed(vec![0u8; 4 * 3 * 3]),
                alpha: AlphaChannel::Omitted,
            },
            TilePayload::AosZstd {
                predictors: vec![0b01_00_00_00], // non-zero padding bits for h=3
                color: EncodedBytes::Uncompressed(vec![0u8; 4 * 3 * 3]),
                alpha: AlphaChannel::Omitted,
            },
            TilePayload::AosZstd {
                predictors: vec![0],
                color: EncodedBytes::Uncompressed(vec![0u8; 35]), // != 36
                alpha: AlphaChannel::Omitted,
            },
            TilePayload::AosZstd {
                predictors: vec![0],
                color: EncodedBytes::Zstd(vec![0xFF, 0x00, 0x01]),
                alpha: AlphaChannel::Omitted,
            },
            TilePayload::AosZstd {
                predictors: vec![0],
                color: EncodedBytes::Uncompressed(vec![0u8; 36]),
                alpha: AlphaChannel::Uncompressed(vec![0u8; 11]), // != 12
            },
            TilePayload::Palette {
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
                    payload: bad_payload,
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
            TilePayload::Solid([1, 2, 3, 0x80]),
            TilePayload::Palette {
                has_alpha: true,
                palette: vec![1, 2, 3, 0x80, 4, 5, 6, 0xFF],
                data: EncodedBytes::Uncompressed(vec![0, 0]),
            },
            TilePayload::AosZstd {
                predictors: vec![0],
                color: EncodedBytes::Uncompressed(vec![0u8; 36]),
                alpha: AlphaChannel::Constant(0x80),
            },
        ] {
            let bad = CompressedTiles {
                metadata: xrgb_meta,
                tile_rects: vec![r4x3],
                tiles: vec![CompressedTile {
                    tile_idx: 0,
                    payload: bad_xrgb,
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
            Some(&mut shadow_dropped),
            compressor,
            drop,
        );
        assert_eq!(shadow_dropped, data_2);

        let mut two_tiles = filter_and_compress(bp_2, meta_2, compressor);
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
                tile_rects: two_tiles.tile_rects.clone(),
            },
            tiles: rx_short,
        })
        .unwrap();
        assert!(
            decompress_and_unfilter_streaming(validated_short, decompressor, &mut reversed_out)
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
                tile_rects: vec![],
            },
            // Non-incremental covering only half the frame.
            RawBufferHeader {
                frame_seq: 1,
                client: ClientId(1),
                surface: WlSurfaceId(1),
                metadata: meta,
                incremental: false,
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
                tile_rects: vec![TileRect {
                    x: 32,
                    y: 0,
                    w: 33,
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

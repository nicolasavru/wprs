// Copyright 2025 Google LLC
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

use super::*;
use crate::serialization::MessageType;
use crate::serialization::wayland::BufferFormat;

#[test]
fn test_usize_framed_write_u32_overflow() {
    assert!(
        ((u32::MAX as usize) + 1)
            .framed_write(&mut Vec::new())
            .is_err()
    );
}

#[test]
fn test_vec_u8_framed_read_short_read_and_roundtrip() {
    assert!(Vec::<u8>::framed_read(&mut [0u8, 0, 0, 4, 1, 2].as_slice()).is_err());
    assert!(Vec::<u8>::framed_read(&mut [0xFFu8; 4].as_slice()).is_err());
    assert_eq!(
        Vec::<u8>::framed_read(&mut [0u8, 0, 0, 2, 1, 2].as_slice()).unwrap(),
        vec![1, 2]
    );
}

#[test]
fn test_fixed_width_helpers_roundtrip_and_short_read() {
    let mut wire = Vec::new();
    write_fixed::<7, _>(&mut wire, |cur| {
        cur.put_u8(0xAA);
        cur.put_u16(0x1234);
        cur.put_u32(0xDEAD_BEEF);
    })
    .unwrap();
    assert_eq!(wire, [0xAA, 0x12, 0x34, 0xDE, 0xAD, 0xBE, 0xEF]);

    let decoded = read_fixed::<7, _, _>(&mut wire.as_slice(), |cur| {
        Ok((cur.get_u8(), cur.get_u16(), cur.get_u32()))
    })
    .unwrap();
    assert_eq!(decoded, (0xAA, 0x1234, 0xDEAD_BEEF));

    assert!(
        read_fixed::<7, _, _>(&mut &wire[..6], |cur| {
            Ok((cur.get_u8(), cur.get_u16(), cur.get_u32()))
        })
        .is_err()
    );
}

#[test]
fn test_wire_enum_tags_and_invalid_values() {
    assert_eq!(u8::from(BufferFormat::Argb8888), 0);
    assert_eq!(u8::from(BufferFormat::Xrgb8888), 1);
    assert_eq!(
        decode_tag::<BufferFormat>(0, "BufferFormat").unwrap(),
        BufferFormat::Argb8888
    );
    assert_eq!(
        decode_tag::<BufferFormat>(1, "BufferFormat").unwrap(),
        BufferFormat::Xrgb8888
    );
    assert!(decode_tag::<BufferFormat>(2, "BufferFormat").is_err());

    assert_eq!(u8::from(MessageType::Object), 0);
    assert_eq!(u8::from(MessageType::RawBuffer), 1);
    assert_eq!(u8::from(MessageType::VideoFrame), 2);
    let mut wire = Vec::new();
    MessageType::Object.framed_write(&mut wire).unwrap();
    MessageType::RawBuffer.framed_write(&mut wire).unwrap();
    MessageType::VideoFrame.framed_write(&mut wire).unwrap();
    MessageType::Displaced.framed_write(&mut wire).unwrap();
    assert_eq!(wire, [0, 1, 2, 3]);
    let mut cur = wire.as_slice();
    assert_eq!(
        MessageType::framed_read(&mut cur).unwrap(),
        MessageType::Object
    );
    assert_eq!(
        MessageType::framed_read(&mut cur).unwrap(),
        MessageType::RawBuffer
    );
    assert_eq!(
        MessageType::framed_read(&mut cur).unwrap(),
        MessageType::VideoFrame
    );
    assert_eq!(
        MessageType::framed_read(&mut cur).unwrap(),
        MessageType::Displaced
    );
    assert!(read_tag::<MessageType, _>(&mut [4u8].as_slice(), "MessageType").is_err());
    assert!(read_tag::<MessageType, _>(&mut [].as_slice(), "MessageType").is_err());

    assert_eq!(u8::from(VideoCodec::Av1), 1);
    assert_eq!(
        decode_tag::<VideoCodec>(1, "VideoCodec").unwrap(),
        VideoCodec::Av1
    );
    assert!(decode_tag::<VideoCodec>(0, "VideoCodec").is_err());
    assert!(decode_tag::<VideoCodec>(2, "VideoCodec").is_err());

    assert_eq!(u8::from(VideoColorSpace::Bt709Limited), 0);
    assert_eq!(u8::from(VideoColorSpace::Bt709Full), 1);
    assert_eq!(
        decode_tag::<VideoColorSpace>(0, "VideoColorSpace").unwrap(),
        VideoColorSpace::Bt709Limited
    );
    assert_eq!(
        decode_tag::<VideoColorSpace>(1, "VideoColorSpace").unwrap(),
        VideoColorSpace::Bt709Full
    );
    assert!(decode_tag::<VideoColorSpace>(2, "VideoColorSpace").is_err());
}

#[test]
fn test_u64_framed_roundtrip_and_short_read() {
    for val in [0u64, 1, 123_456_789_012, u64::MAX] {
        let mut wire = Vec::new();
        val.framed_write(&mut wire).unwrap();
        assert_eq!(wire.len(), 8);
        assert_eq!(u64::framed_read(&mut wire.as_slice()).unwrap(), val);
    }
    assert!(u64::framed_read(&mut [0u8; 7].as_slice()).is_err());
}

#[test]
fn test_tile_rect_bounds_and_overlap() {
    let r = TileRect {
        x: 10,
        y: 20,
        w: 256,
        h: 256,
    };
    assert_eq!(r.checked_pixels().unwrap(), TILE_PIXELS);
    assert_eq!(r.validate_in_bounds(266, 276).unwrap(), TILE_PIXELS);
    assert!(r.validate_in_bounds(265, 276).is_err());
    assert!(r.validate_in_bounds(266, 275).is_err());

    // Empty, oversized (> TILE_PIXELS), and u32::MAX overflow rects.
    for bad in [
        TileRect {
            x: 0,
            y: 0,
            w: 0,
            h: 10,
        },
        TileRect {
            x: 0,
            y: 0,
            w: 10,
            h: 0,
        },
        TileRect {
            x: 0,
            y: 0,
            w: 257,
            h: 256,
        },
        TileRect {
            x: u32::MAX,
            y: 0,
            w: 1,
            h: 1,
        },
        TileRect {
            x: 0,
            y: u32::MAX,
            w: 1,
            h: 1,
        },
    ] {
        assert!(bad.validate_in_bounds(1000, 1000).is_err());
    }

    // Adjacent tiles do not overlap; overlapping tiles do.
    let a = TileRect {
        x: 0,
        y: 0,
        w: 10,
        h: 10,
    };
    assert!(!a.overlaps(TileRect {
        x: 10,
        y: 0,
        w: 10,
        h: 10,
    }));
    assert!(!a.overlaps(TileRect {
        x: 0,
        y: 10,
        w: 10,
        h: 10,
    }));
    assert!(a.overlaps(TileRect {
        x: 9,
        y: 9,
        w: 10,
        h: 10,
    }));
    assert!(a.overlaps(a));
}

#[test]
fn test_raw_buffer_header_and_tile_payload_framing() {
    for format in [BufferFormat::Argb8888, BufferFormat::Xrgb8888] {
        for (incremental, tile_rects) in [
            (
                false,
                vec![
                    TileRect {
                        x: 0,
                        y: 0,
                        w: 256,
                        h: 256,
                    },
                    TileRect {
                        x: 256,
                        y: 0,
                        w: 256,
                        h: 256,
                    },
                ],
            ),
            (true, vec![]),
            (
                true,
                vec![
                    TileRect {
                        x: 128,
                        y: 0,
                        w: 128,
                        h: 128,
                    },
                    TileRect {
                        x: 512,
                        y: 256,
                        w: 128,
                        h: 224,
                    },
                ],
            ),
        ] {
            let hdr = RawBufferHeader {
                frame_seq: 123_456,
                client: ClientId(42),
                surface: WlSurfaceId(99),
                metadata: BufferMetadata {
                    width: 640,
                    height: 480,
                    stride: 640 * 4 + 16,
                    format,
                },
                incremental,
                copy_rects: Vec::new(),
                reset_tile_cache: None,
                dict_ops: Vec::new(),
                cache_seq: 0,
                tile_rects,
            };
            let mut wire = Vec::new();
            hdr.framed_write(&mut wire).unwrap();
            let decoded = RawBufferHeader::framed_read(&mut wire.as_slice()).unwrap();
            assert_eq!(decoded, hdr);
            assert_eq!(decoded.metadata.validate().unwrap(), 480 * (640 + 4));
        }
    }

    // Invalid BufferFormat and flags tags must return Err.
    let mut bad = [0u8; RAW_BUFFER_HEADER_LEN];
    bad[36] = 9;
    assert!(RawBufferHeader::framed_read(&mut bad.as_slice()).is_err());

    // `flags = 0x02` (COPY_RECTS without INCREMENTAL) and unknown bits (`0x08`) must fail.
    for bad_flags in [HEADER_FLAG_COPY_RECTS, HEADER_FLAG_CACHE_SEQ, 0x10, 0xFF] {
        let mut bad_hdr = [0u8; RAW_BUFFER_HEADER_LEN];
        bad_hdr[37] = bad_flags;
        assert!(RawBufferHeader::framed_read(&mut bad_hdr.as_slice()).is_err());
    }

    // Invalid metadata and out-of-bounds tile count/rect must fail on both write and read.
    let bad_count_hdr = RawBufferHeader {
        frame_seq: 1,
        client: ClientId(42),
        surface: WlSurfaceId(99),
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
    };
    assert!(bad_count_hdr.framed_write(&mut Vec::new()).is_err());
    let mut bad_count = Vec::new();
    write_fixed::<RAW_BUFFER_HEADER_LEN, _>(&mut bad_count, |cur| {
        cur.put_u64(1);
        cur.put_u64(42);
        cur.put_u64(99);
        cur.put_i32(2);
        cur.put_i32(2);
        cur.put_i32(8);
        cur.put_u8(BufferFormat::Xrgb8888.into());
        cur.put_u8(HEADER_FLAG_INCREMENTAL);
        cur.put_u32(5);
    })
    .unwrap();
    assert!(RawBufferHeader::framed_read(&mut bad_count.as_slice()).is_err());

    let oob_rect_hdr = RawBufferHeader {
        frame_seq: 1,
        client: ClientId(42),
        surface: WlSurfaceId(99),
        metadata: BufferMetadata {
            width: 16,
            height: 16,
            stride: 64,
            format: BufferFormat::Xrgb8888,
        },
        incremental: true,
        copy_rects: Vec::new(),
        reset_tile_cache: None,
        dict_ops: Vec::new(),
        cache_seq: 0,
        tile_rects: vec![TileRect {
            x: 8,
            y: 0,
            w: 16,
            h: 8,
        }],
    };
    assert!(oob_rect_hdr.framed_write(&mut Vec::new()).is_err());
    let mut oob_rect = Vec::new();
    write_fixed::<RAW_BUFFER_HEADER_LEN, _>(&mut oob_rect, |cur| {
        cur.put_u64(1);
        cur.put_u64(42);
        cur.put_u64(99);
        cur.put_i32(16);
        cur.put_i32(16);
        cur.put_i32(64);
        cur.put_u8(BufferFormat::Xrgb8888.into());
        cur.put_u8(HEADER_FLAG_INCREMENTAL);
        cur.put_u32(1);
    })
    .unwrap();
    TileRect {
        x: 8,
        y: 0,
        w: 16,
        h: 8,
    }
    .write_framed_compact(&mut oob_rect)
    .unwrap();
    assert!(RawBufferHeader::framed_read(&mut oob_rect.as_slice()).is_err());

    // Roundtrip all TilePayload variants across Xrgb8888 and Argb8888.
    let rect = TileRect {
        x: 16,
        y: 32,
        w: 4,
        h: 3,
    };
    let rects = [rect];
    let opaque_tiles = [
        CompressedTile {
            tile_idx: 0,
            cache_put: None,
            payload: TilePayload::Leaf(LeafPayload::Solid([10, 20, 30, 0xFF])),
        },
        CompressedTile {
            tile_idx: 0,
            cache_put: None,
            payload: TilePayload::Leaf(LeafPayload::Palette {
                has_alpha: false,
                palette: vec![1, 2, 3, 4, 5, 6],
                data: EncodedBytes::Uncompressed(vec![0x5A, 0x05]),
            }),
        },
        CompressedTile {
            tile_idx: 0,
            cache_put: None,
            payload: TilePayload::Leaf(LeafPayload::Palette {
                has_alpha: false,
                palette: vec![1; 17 * 3],
                data: EncodedBytes::Zstd(vec![9, 8, 7]),
            }),
        },
        CompressedTile {
            tile_idx: 0,
            cache_put: None,
            payload: TilePayload::Leaf(LeafPayload::AosZstd {
                predictors: vec![0b00_10_01_00],
                color: EncodedBytes::Uncompressed(vec![7u8; 4 * 3 * 3]),
                alpha: AlphaChannel::Omitted,
            }),
        },
        CompressedTile {
            tile_idx: 0,
            cache_put: None,
            payload: TilePayload::Leaf(LeafPayload::BandRepRow {
                dict_id: 0,
                is_rep: vec![0b0000_0000],
                fallback_bg: Some([10, 20, 30]),
                color: EncodedBytes::Uncompressed(vec![0x0F]),
                alpha: AlphaChannel::Omitted,
            }),
        },
        CompressedTile {
            tile_idx: 0,
            cache_put: None,
            payload: TilePayload::Leaf(LeafPayload::BandRepRow {
                dict_id: 0,
                is_rep: vec![0b0000_0010],
                fallback_bg: None,
                color: EncodedBytes::Zstd(vec![1, 2, 3, 4]),
                alpha: AlphaChannel::Omitted,
            }),
        },
        CompressedTile {
            tile_idx: 0,
            cache_put: None,
            payload: TilePayload::Leaf(LeafPayload::Jpeg {
                quality: 90,
                data: vec![0xFF, 0xD8, 0xFF, 0xD9],
                alpha: AlphaChannel::Omitted,
            }),
        },
    ];
    for tile in &opaque_tiles {
        for has_alpha in [false, true] {
            let mut wire = Vec::new();
            tile.write_framed(rect, has_alpha, &mut wire).unwrap();
            let decoded =
                CompressedTile::read_framed(&rects, has_alpha, &mut wire.as_slice()).unwrap();
            assert_eq!(&decoded, tile);
        }
    }

    let translucent_tiles = [
        CompressedTile {
            tile_idx: 0,
            cache_put: None,
            payload: TilePayload::Leaf(LeafPayload::Solid([10, 20, 30, 0x80])),
        },
        CompressedTile {
            tile_idx: 0,
            cache_put: None,
            payload: TilePayload::Leaf(LeafPayload::Palette {
                has_alpha: true,
                palette: vec![1, 2, 3, 0x40, 4, 5, 6, 0xFF],
                data: EncodedBytes::Uncompressed(vec![0x5A, 0x05]),
            }),
        },
        CompressedTile {
            tile_idx: 0,
            cache_put: None,
            payload: TilePayload::Leaf(LeafPayload::AosZstd {
                predictors: vec![0],
                color: EncodedBytes::Zstd(vec![1, 2, 3, 4]),
                alpha: AlphaChannel::Constant(0x80),
            }),
        },
        CompressedTile {
            tile_idx: 0,
            cache_put: None,
            payload: TilePayload::Leaf(LeafPayload::AosZstd {
                predictors: vec![0],
                color: EncodedBytes::Zstd(vec![1, 2, 3, 4]),
                alpha: AlphaChannel::Uncompressed(vec![0x55; 12]),
            }),
        },
        CompressedTile {
            tile_idx: 0,
            cache_put: None,
            payload: TilePayload::Leaf(LeafPayload::AosZstd {
                predictors: vec![0],
                color: EncodedBytes::Zstd(vec![1, 2, 3, 4]),
                alpha: AlphaChannel::Zstd(vec![5, 6]),
            }),
        },
        CompressedTile {
            tile_idx: 0,
            cache_put: None,
            payload: TilePayload::Leaf(LeafPayload::BandRepRow {
                dict_id: 0,
                is_rep: vec![0b0000_0010],
                fallback_bg: None,
                color: EncodedBytes::Zstd(vec![1, 2, 3, 4]),
                alpha: AlphaChannel::Constant(0x80),
            }),
        },
        CompressedTile {
            tile_idx: 0,
            cache_put: None,
            payload: TilePayload::Leaf(LeafPayload::BandRepRow {
                dict_id: 0,
                is_rep: vec![0b0000_0000],
                fallback_bg: Some([4, 5, 6]),
                color: EncodedBytes::Uncompressed(vec![0x0F]),
                alpha: AlphaChannel::Uncompressed(vec![0x55; 12]),
            }),
        },
        CompressedTile {
            tile_idx: 0,
            cache_put: None,
            payload: TilePayload::Leaf(LeafPayload::BandRepRow {
                dict_id: 0,
                is_rep: vec![0b0000_0010],
                fallback_bg: None,
                color: EncodedBytes::Zstd(vec![1, 2, 3, 4]),
                alpha: AlphaChannel::Zstd(vec![5, 6]),
            }),
        },
        CompressedTile {
            tile_idx: 0,
            cache_put: None,
            payload: TilePayload::Leaf(LeafPayload::Jpeg {
                quality: 90,
                data: vec![0xFF, 0xD8, 0xAA, 0xFF, 0xD9],
                alpha: AlphaChannel::Constant(0x80),
            }),
        },
        CompressedTile {
            tile_idx: 0,
            cache_put: None,
            payload: TilePayload::Leaf(LeafPayload::Jpeg {
                quality: 85,
                data: vec![0xFF, 0xD8, 0xBB, 0xFF, 0xD9],
                alpha: AlphaChannel::Uncompressed(vec![0x42; 12]),
            }),
        },
        CompressedTile {
            tile_idx: 0,
            cache_put: None,
            payload: TilePayload::Leaf(LeafPayload::Jpeg {
                quality: 70,
                data: vec![0xFF, 0xD8, 0xCC, 0xFF, 0xD9],
                alpha: AlphaChannel::Zstd(vec![7, 8, 9]),
            }),
        },
    ];
    for tile in &translucent_tiles {
        let mut wire = Vec::new();
        tile.write_framed(rect, true, &mut wire).unwrap();
        let decoded = CompressedTile::read_framed(&rects, true, &mut wire.as_slice()).unwrap();
        assert_eq!(&decoded, tile);
        // Translucent payloads must fail on Xrgb8888 (both write and read).
        assert!(tile.write_framed(rect, false, &mut Vec::new()).is_err());
        assert!(CompressedTile::read_framed(&rects, false, &mut wire.as_slice()).is_err());
    }

    // Out-of-bounds tile_idx must fail before reading payload.
    let mut bad_idx = Vec::new();
    1u32.framed_write(&mut bad_idx).unwrap();
    assert!(CompressedTile::read_framed(&rects, true, &mut bad_idx.as_slice()).is_err());

    // Oversized TileRect in `TileRect::read_framed_wide` and `read_framed_compact` must fail.
    let mut oversized_rect_wire = Vec::new();
    TileRect {
        x: 0,
        y: 0,
        w: 512,
        h: 512,
    }
    .write_framed_wide(&mut oversized_rect_wire)
    .unwrap();
    assert!(TileRect::read_framed_wide(&mut oversized_rect_wire.as_slice()).is_err());
    let mut oversized_compact_wire = Vec::new();
    TileRect {
        x: 0,
        y: 0,
        w: 512,
        h: 512,
    }
    .write_framed_compact(&mut oversized_compact_wire)
    .unwrap();
    assert!(TileRect::read_framed_compact(&mut oversized_compact_wire.as_slice()).is_err());

    // Oversized Zstd length (`compress_bound(36) + 1`) with full payload bytes
    // present must fail BEFORE reading or allocating the payload.
    let max_zstd = zstd_compress_bound(4 * 3 * 3);
    let mut oversized_zstd = Vec::new();
    0u32.framed_write(&mut oversized_zstd).unwrap();
    u8::from(PayloadTag::AosOpaque)
        .framed_write(&mut oversized_zstd)
        .unwrap();
    oversized_zstd.push(0); // predictors (1 byte)
    u8::from(CompressionTag::Zstd)
        .framed_write(&mut oversized_zstd)
        .unwrap();
    (max_zstd + 1).framed_write(&mut oversized_zstd).unwrap();
    let header_end = oversized_zstd.len();
    oversized_zstd.resize(header_end + max_zstd + 1, 0xAB);
    let mut rdr = oversized_zstd.as_slice();
    assert!(CompressedTile::read_framed(&rects, false, &mut rdr).is_err());
    assert_eq!(rdr.len(), max_zstd + 1);

    // Wrong uncompressed length on AosZstd color must fail before allocating.
    let mut wrong_raw_len = Vec::new();
    0u32.framed_write(&mut wrong_raw_len).unwrap();
    u8::from(PayloadTag::AosOpaque)
        .framed_write(&mut wrong_raw_len)
        .unwrap();
    wrong_raw_len.push(0);
    u8::from(CompressionTag::Uncompressed)
        .framed_write(&mut wrong_raw_len)
        .unwrap();
    u32::MAX.framed_write(&mut wrong_raw_len).unwrap();
    assert!(CompressedTile::read_framed(&rects, false, &mut wrong_raw_len.as_slice()).is_err());

    // Invalid palette count tag `255` (`257` colors) must fail.
    let mut bad_pal_count = Vec::new();
    0u32.framed_write(&mut bad_pal_count).unwrap();
    u8::from(PayloadTag::PaletteOpaque)
        .framed_write(&mut bad_pal_count)
        .unwrap();
    bad_pal_count.push(255);
    assert!(CompressedTile::read_framed(&rects, false, &mut bad_pal_count.as_slice()).is_err());

    // Malformed BandRepRow wire payloads must fail cleanly without panicking.
    // 1. Bit 0 set in `is_rep`.
    let mut bad_brr_bit0 = Vec::new();
    0u32.framed_write(&mut bad_brr_bit0).unwrap();
    u8::from(PayloadTag::BandRepRowOpaque)
        .framed_write(&mut bad_brr_bit0)
        .unwrap();
    bad_brr_bit0.push(0x01);
    assert!(CompressedTile::read_framed(&rects, false, &mut bad_brr_bit0.as_slice()).is_err());

    // 2. Trailing unused bit set in `is_rep` for `h = 3` (only bits 1..3 valid).
    let mut bad_brr_trail = Vec::new();
    0u32.framed_write(&mut bad_brr_trail).unwrap();
    u8::from(PayloadTag::BandRepRowOpaque)
        .framed_write(&mut bad_brr_trail)
        .unwrap();
    bad_brr_trail.push(0x08);
    assert!(CompressedTile::read_framed(&rects, false, &mut bad_brr_trail.as_slice()).is_err());

    // 3. Oversized uncompressed color length (> plan.max_stream_len) rejected before allocation.
    let mut bad_brr_len = Vec::new();
    0u32.framed_write(&mut bad_brr_len).unwrap();
    u8::from(PayloadTag::BandRepRowOpaque)
        .framed_write(&mut bad_brr_len)
        .unwrap();
    bad_brr_len.push(0x00); // all 3 rows active -> fallback_bg needed
    bad_brr_len.extend_from_slice(&[1, 2, 3]); // fallback_bg
    u8::from(CompressionTag::Uncompressed)
        .framed_write(&mut bad_brr_len)
        .unwrap();
    u32::MAX.framed_write(&mut bad_brr_len).unwrap();
    assert!(CompressedTile::read_framed(&rects, false, &mut bad_brr_len.as_slice()).is_err());

    // 4. Write-side rejection of mismatched `fallback_bg` presence.
    let bad_write_brr = CompressedTile {
        tile_idx: 0,
        cache_put: None,
        payload: TilePayload::Leaf(LeafPayload::BandRepRow {
            dict_id: 0,
            is_rep: vec![0x00],
            fallback_bg: None,
            color: EncodedBytes::Uncompressed(vec![0x0F]),
            alpha: AlphaChannel::Omitted,
        }),
    };
    assert!(
        bad_write_brr
            .write_framed(rect, false, &mut Vec::new())
            .is_err()
    );

    // Malformed StripRans wire payloads must fail cleanly without panicking.
    // 1. Tile smaller than `STRIP_RANS_MIN_DIM` (`32x32`).
    let mut bad_sr_small = Vec::new();
    0u32.framed_write(&mut bad_sr_small).unwrap();
    u8::from(PayloadTag::StripRansOpaque)
        .framed_write(&mut bad_sr_small)
        .unwrap();
    1u32.framed_write(&mut bad_sr_small).unwrap();
    bad_sr_small.push(0xAA);
    assert!(CompressedTile::read_framed(&rects, false, &mut bad_sr_small.as_slice()).is_err());

    // 2. Valid `64x64` tile with empty payload, oversized length, or Alpha tag on Xrgb8888.
    let sr_rect = TileRect {
        x: 0,
        y: 0,
        w: 64,
        h: 64,
    };
    let sr_rects = [sr_rect];
    let mut bad_sr_empty = Vec::new();
    0u32.framed_write(&mut bad_sr_empty).unwrap();
    u8::from(PayloadTag::StripRansOpaque)
        .framed_write(&mut bad_sr_empty)
        .unwrap();
    0u32.framed_write(&mut bad_sr_empty).unwrap();
    assert!(CompressedTile::read_framed(&sr_rects, false, &mut bad_sr_empty.as_slice()).is_err());

    let mut bad_sr_huge = Vec::new();
    0u32.framed_write(&mut bad_sr_huge).unwrap();
    u8::from(PayloadTag::StripRansOpaque)
        .framed_write(&mut bad_sr_huge)
        .unwrap();
    u32::MAX.framed_write(&mut bad_sr_huge).unwrap();
    assert!(CompressedTile::read_framed(&sr_rects, false, &mut bad_sr_huge.as_slice()).is_err());

    let mut bad_sr_alpha_xrgb = Vec::new();
    0u32.framed_write(&mut bad_sr_alpha_xrgb).unwrap();
    u8::from(PayloadTag::StripRansAlpha)
        .framed_write(&mut bad_sr_alpha_xrgb)
        .unwrap();
    1u32.framed_write(&mut bad_sr_alpha_xrgb).unwrap();
    bad_sr_alpha_xrgb.push(0x01);
    assert!(
        CompressedTile::read_framed(&sr_rects, false, &mut bad_sr_alpha_xrgb.as_slice()).is_err()
    );

    // 3. Valid `StripRans` roundtrip (opaque and translucent) + `referenced_dict_ids == 0`.
    for (has_alpha, alpha) in [
        (false, AlphaChannel::Omitted),
        (true, AlphaChannel::Constant(0x7F)),
    ] {
        let tile = CompressedTile {
            tile_idx: 0,
            cache_put: None,
            payload: TilePayload::Leaf(LeafPayload::StripRans {
                data: vec![1, 2, 3, 4],
                alpha,
            }),
        };
        assert_eq!(tile.payload.referenced_dict_ids().1, 0);
        let mut wire = Vec::new();
        tile.write_framed(sr_rect, has_alpha, &mut wire).unwrap();
        let parsed =
            CompressedTile::read_framed(&sr_rects, has_alpha, &mut wire.as_slice()).unwrap();
        assert_eq!(parsed, tile);
    }

    // Invalid payload tag, EncodedBytes tag, and AlphaChannel tag.
    let mut bad_tag = Vec::new();
    0u32.framed_write(&mut bad_tag).unwrap();
    bad_tag.push(99);
    assert!(CompressedTile::read_framed(&rects, true, &mut bad_tag.as_slice()).is_err());
    assert!(EncodedBytes::read_framed(16, &mut [9u8].as_slice()).is_err());
    assert!(AlphaChannel::read_framed(16, &mut [9u8].as_slice()).is_err());
    assert!(
        AlphaChannel::Omitted
            .write_framed(16, &mut Vec::new())
            .is_err()
    );
}

#[test]
fn test_streaming_compressed_tiles_and_errors() {
    let rect0 = TileRect {
        x: 0,
        y: 0,
        w: 64,
        h: 10,
    };
    let rect1 = TileRect {
        x: 0,
        y: 20,
        w: 64,
        h: 6,
    };
    let header = RawBufferHeader {
        frame_seq: 9,
        client: ClientId(7),
        surface: WlSurfaceId(11),
        metadata: BufferMetadata {
            width: 64,
            height: 64,
            stride: 64 * 4 + 16,
            format: BufferFormat::Xrgb8888,
        },
        incremental: true,
        copy_rects: Vec::new(),
        reset_tile_cache: None,
        dict_ops: Vec::new(),
        cache_seq: 0,
        tile_rects: vec![rect0, rect1],
    };
    let tile0 = CompressedTile {
        tile_idx: 0,
        cache_put: None,
        payload: TilePayload::Leaf(LeafPayload::Solid([1, 2, 3, 0xFF])),
    };
    let tile1 = CompressedTile {
        tile_idx: 1,
        cache_put: None,
        payload: TilePayload::Leaf(LeafPayload::AosZstd {
            predictors: vec![0, 0],
            color: EncodedBytes::Zstd(vec![1, 2, 3, 4, 5]),
            alpha: AlphaChannel::Omitted,
        }),
    };
    assert_eq!(
        CompressedTiles {
            metadata: header.metadata,
            tile_rects: header.tile_rects.clone(),
            tiles: vec![tile0.clone(), tile1.clone()],
        }
        .size(),
        3 + 2 + 5
    );

    // `StreamingCompressedTiles::uncompressed_size` accounts for visible
    // pixels in `tile_rects` and `BufferFormat` channel count.
    let full_rect = vec![TileRect {
        x: 0,
        y: 0,
        w: 64,
        h: 64,
    }];
    for (format, rects, expected) in [
        (
            BufferFormat::Xrgb8888,
            header.tile_rects.clone(),
            16 * 64 * 3,
        ),
        (
            BufferFormat::Argb8888,
            header.tile_rects.clone(),
            16 * 64 * 4,
        ),
        (BufferFormat::Xrgb8888, full_rect.clone(), 64 * 64 * 3),
        (BufferFormat::Argb8888, full_rect, 64 * 64 * 4),
    ] {
        let (_tx_u, rx_u) = crossbeam_channel::unbounded();
        let mut h = header.clone();
        h.metadata.format = format;
        h.tile_rects = rects;
        let s = StreamingCompressedTiles {
            header: h,
            tiles: rx_u,
        };
        assert_eq!(s.uncompressed_size(), expected);
    }

    // Full 2-tile roundtrip (exercises `recv()` + `try_recv()` coalescing).
    let (tx, rx) = crossbeam_channel::unbounded();
    tx.send(tile0.clone()).unwrap();
    tx.send(tile1.clone()).unwrap();
    drop(tx);
    let streaming = StreamingCompressedTiles {
        header: header.clone(),
        tiles: rx,
    };
    let mut wire = Vec::new();
    let written_bytes = streaming.framed_write(&mut wire).unwrap();
    assert_eq!(written_bytes, 10);

    let mut received_header = None;
    let mut tiles_rx_opt = None;
    CompressedTileStream::read_from_stream(&mut wire.as_slice(), |stream| {
        received_header = Some(stream.header);
        tiles_rx_opt = Some(stream.tiles);
        Ok(())
    })
    .unwrap();
    assert_eq!(received_header.unwrap(), header);
    let received_tiles: Vec<CompressedTile> = tiles_rx_opt
        .unwrap()
        .into_iter()
        .collect::<Result<Vec<_>>>()
        .unwrap();
    assert_eq!(received_tiles, vec![tile0.clone(), tile1]);

    // Verify immediate header flush, `MAX_COALESCED_TILE_BYTES` batch cap
    // (flushing after `t0 + t1` even with `t2` already queued), and
    // `try_recv()`-empty flush before `t3` arrives.
    struct FlushWriter {
        buf: Vec<u8>,
        flush_offsets: Vec<usize>,
        send_last_at: usize,
        deferred: Option<(crossbeam_channel::Sender<CompressedTile>, CompressedTile)>,
    }
    impl Write for FlushWriter {
        fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
            self.buf.extend_from_slice(data);
            Ok(data.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            self.flush_offsets.push(self.buf.len());
            if self.buf.len() >= self.send_last_at
                && let Some((tx_last, last_tile)) = self.deferred.take()
            {
                tx_last.send(last_tile).unwrap();
            }
            Ok(())
        }
    }

    let half_cap = MAX_COALESCED_TILE_BYTES / 2;
    let large_rects = [
        TileRect {
            x: 0,
            y: 0,
            w: 256,
            h: 256,
        },
        TileRect {
            x: 256,
            y: 0,
            w: 256,
            h: 256,
        },
        TileRect {
            x: 0,
            y: 256,
            w: 256,
            h: 256,
        },
        TileRect {
            x: 256,
            y: 256,
            w: 256,
            h: 256,
        },
    ];
    let pred_len = 256usize.div_ceil(4);
    let large0 = CompressedTile {
        tile_idx: 0,
        cache_put: None,
        payload: TilePayload::Leaf(LeafPayload::AosZstd {
            predictors: vec![0; pred_len],
            color: EncodedBytes::Zstd(vec![0xAA; half_cap - pred_len]),
            alpha: AlphaChannel::Omitted,
        }),
    };
    let large1 = CompressedTile {
        tile_idx: 1,
        cache_put: None,
        payload: TilePayload::Leaf(LeafPayload::AosZstd {
            predictors: vec![0; pred_len],
            color: EncodedBytes::Zstd(vec![0xBB; half_cap - pred_len]),
            alpha: AlphaChannel::Omitted,
        }),
    };
    let small2 = CompressedTile {
        tile_idx: 2,
        cache_put: None,
        payload: TilePayload::Leaf(LeafPayload::Solid([5, 6, 7, 0xFF])),
    };
    let small3 = CompressedTile {
        tile_idx: 3,
        cache_put: None,
        payload: TilePayload::Leaf(LeafPayload::Solid([8, 9, 10, 0xFF])),
    };
    assert_eq!(
        large0.compressed_len() + large1.compressed_len(),
        MAX_COALESCED_TILE_BYTES
    );

    let batch_header = RawBufferHeader {
        frame_seq: 9,
        client: ClientId(7),
        surface: WlSurfaceId(11),
        metadata: BufferMetadata {
            width: 512,
            height: 512,
            stride: 512 * 4,
            format: BufferFormat::Xrgb8888,
        },
        incremental: false,
        copy_rects: Vec::new(),
        reset_tile_cache: None,
        dict_ops: Vec::new(),
        cache_seq: 0,
        tile_rects: large_rects.to_vec(),
    };
    let mut expected_hdr_wire = Vec::new();
    batch_header.framed_write(&mut expected_hdr_wire).unwrap();
    let mut expected_b1 = expected_hdr_wire.clone();
    TileStreamMarker::Tile
        .framed_write(&mut expected_b1)
        .unwrap();
    large0
        .write_framed(large_rects[0], false, &mut expected_b1)
        .unwrap();
    TileStreamMarker::Tile
        .framed_write(&mut expected_b1)
        .unwrap();
    large1
        .write_framed(large_rects[1], false, &mut expected_b1)
        .unwrap();
    let mut expected_b2 = expected_b1.clone();
    TileStreamMarker::Tile
        .framed_write(&mut expected_b2)
        .unwrap();
    small2
        .write_framed(large_rects[2], false, &mut expected_b2)
        .unwrap();
    let mut expected_b3 = expected_b2.clone();
    TileStreamMarker::Tile
        .framed_write(&mut expected_b3)
        .unwrap();
    small3
        .write_framed(large_rects[3], false, &mut expected_b3)
        .unwrap();

    let (tx_batch, rx_batch) = crossbeam_channel::unbounded();
    tx_batch.send(large0).unwrap();
    tx_batch.send(large1).unwrap();
    tx_batch.send(small2).unwrap();
    let mut writer = FlushWriter {
        buf: Vec::new(),
        flush_offsets: Vec::new(),
        send_last_at: expected_b2.len(),
        deferred: Some((tx_batch, small3)),
    };
    let batch_written = StreamingCompressedTiles {
        header: batch_header,
        tiles: rx_batch,
    }
    .framed_write(&mut writer)
    .unwrap();
    assert_eq!(batch_written, MAX_COALESCED_TILE_BYTES + 6);
    assert_eq!(
        writer.flush_offsets,
        vec![
            expected_hdr_wire.len(),
            expected_b1.len(),
            expected_b2.len(),
            expected_b3.len(),
        ]
    );
    assert_eq!(writer.buf, expected_b3);

    // Dropped sender before `n_tiles` are sent must return `Err`.
    for sent_before_drop in [0usize, 1usize] {
        let (tx_short, rx_short) = crossbeam_channel::unbounded();
        for _ in 0..sent_before_drop {
            tx_short.send(tile0.clone()).unwrap();
        }
        drop(tx_short);
        let short_stream = StreamingCompressedTiles {
            header: header.clone(),
            tiles: rx_short,
        };
        assert!(short_stream.framed_write(&mut Vec::new()).is_err());
    }

    // Mid-stream truncation after 1 of 2 tiles must return `Err` AND forward an `Err` item.
    let mut truncated_wire = Vec::new();
    header.framed_write(&mut truncated_wire).unwrap();
    TileStreamMarker::Tile
        .framed_write(&mut truncated_wire)
        .unwrap();
    tile0
        .write_framed(rect0, false, &mut truncated_wire)
        .unwrap();
    let mut truncated_rx_opt = None;
    assert!(
        CompressedTileStream::read_from_stream(&mut truncated_wire.as_slice(), |stream| {
            truncated_rx_opt = Some(stream.tiles);
            Ok(())
        })
        .is_err()
    );
    let items: Vec<Result<CompressedTile>> = truncated_rx_opt.unwrap().into_iter().collect();
    assert_eq!(items.len(), 2);
    assert_eq!(items[0].as_ref().unwrap(), &tile0);
    assert!(items[1].is_err());

    // Early drop of `stream.tiles` must still drain all `n_tiles` off `stream`.
    let mut wire_with_trailer = wire.clone();
    wire_with_trailer.push(0xFE);
    let mut reader = wire_with_trailer.as_slice();
    CompressedTileStream::read_from_stream(&mut reader, |stream| {
        drop(stream.tiles);
        Ok(())
    })
    .unwrap();
    assert_eq!(reader, &[0xFE]);

    // Returning `Err` from `on_stream` must abort immediately after reading `RawBufferHeader`.
    let mut header_only = Vec::new();
    header.framed_write(&mut header_only).unwrap();
    let mut err_reader = wire.as_slice();
    assert!(
        CompressedTileStream::read_from_stream(&mut err_reader, |_| {
            bail!("consumer rejected stream")
        })
        .is_err()
    );
    assert_eq!(err_reader, &wire[header_only.len()..]);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_object_compressor_roundtrip_and_errors() {
    let mut comp = ObjectCompressor::new(1).unwrap();
    let mut decomp = ObjectDecompressor::new().unwrap();

    let mut oversized_raw = Vec::new();
    (MAX_RAW_OBJECT_BYTES + 1)
        .framed_write(&mut oversized_raw)
        .unwrap();
    0u8.framed_write(&mut oversized_raw).unwrap();
    oversized_raw.resize(oversized_raw.len() + MAX_RAW_OBJECT_BYTES + 1, 0xAB);
    assert!(
        decomp
            .read_framed_with(&mut oversized_raw.as_slice(), |_| Ok(()))
            .is_err()
    );
    assert!(decomp.output_buf.is_empty());

    let small: Vec<u8> = (0..512).map(|i| (i % 251) as u8).collect();
    let boundary = vec![0x5Au8; MAX_RAW_OBJECT_BYTES];
    let above_boundary: Vec<u8> = (0..MAX_RAW_OBJECT_BYTES + 1)
        .map(|i| (i % 251) as u8)
        .collect();
    let large: Vec<u8> = (0..16_384).map(|i| ((i * 7 + 3) % 256) as u8).collect();

    for payload in [&small, &boundary, &above_boundary, &large, &small] {
        let mut wire = Vec::new();
        let written = comp.write_framed(payload, &mut wire).unwrap();
        let expect_compressed = payload.len() > MAX_RAW_OBJECT_BYTES;
        assert_eq!(wire[4], u8::from(expect_compressed));
        assert_eq!(
            written,
            if expect_compressed {
                wire.len() - 9
            } else {
                payload.len()
            }
        );
        let mut reader = wire.as_slice();
        let out = decomp
            .read_framed_with(&mut reader, |slice| Ok(slice.to_vec()))
            .unwrap();
        assert_eq!(&out, payload);
        assert!(reader.is_empty());
    }

    let mut mismatched_len = Vec::new();
    comp.write_framed(&large, &mut mismatched_len).unwrap();
    assert_eq!(mismatched_len[4], 1);
    mismatched_len[0..4].copy_from_slice(&(large.len() as u32 + 64).to_be_bytes());
    assert!(
        decomp
            .read_framed_with(&mut mismatched_len.as_slice(), |_| Ok(()))
            .is_err()
    );
    assert_eq!(decomp.output_buf.len(), large.len());

    let big = vec![0u8; 1024 * 1024];
    let mut no_size_comp = Compressor::new(1).unwrap();
    no_size_comp
        .set_parameter(zstd_safe::CParameter::ContentSizeFlag(false))
        .unwrap();
    let no_size_payload = no_size_comp.compress(&big).unwrap();
    let mut no_size_wire = Vec::new();
    big.len().framed_write(&mut no_size_wire).unwrap();
    1u8.framed_write(&mut no_size_wire).unwrap();
    no_size_payload
        .len()
        .framed_write(&mut no_size_wire)
        .unwrap();
    no_size_wire.extend_from_slice(&no_size_payload);
    assert!(
        decomp
            .read_framed_with(&mut no_size_wire.as_slice(), |_| Ok(()))
            .is_err()
    );
    assert_eq!(decomp.output_buf.len(), large.len());

    let mut short_compressed = Vec::new();
    comp.write_framed(&large, &mut short_compressed).unwrap();
    short_compressed[5..9].copy_from_slice(&u32::MAX.to_be_bytes());
    assert!(
        decomp
            .read_framed_with(&mut short_compressed.as_slice(), |_| Ok(()))
            .is_err()
    );

    let mut bad_tag = Vec::new();
    16usize.framed_write(&mut bad_tag).unwrap();
    9u8.framed_write(&mut bad_tag).unwrap();
    assert!(
        decomp
            .read_framed_with(&mut bad_tag.as_slice(), |_| Ok(()))
            .is_err()
    );
}

#[test]
fn test_compression_mode_and_jpeg_subsamp() {
    assert_eq!(JpegSubsamp::default(), JpegSubsamp::Sub444);
    assert_eq!(CompressionMode::default(), CompressionMode::Lossless);
    assert_eq!(
        CompressionMode::hybrid_default(),
        CompressionMode::Hybrid {
            quality: 91,
            subsamp: JpegSubsamp::Sub444,
        }
    );

    for (s, subsamp, tj) in [
        ("444", JpegSubsamp::Sub444, turbojpeg::Subsamp::None),
        ("422", JpegSubsamp::Sub422, turbojpeg::Subsamp::Sub2x1),
        ("420", JpegSubsamp::Sub420, turbojpeg::Subsamp::Sub2x2),
    ] {
        assert_eq!(JpegSubsamp::from_str(s).unwrap(), subsamp);
        assert_eq!(subsamp.to_string(), s);
        assert_eq!(turbojpeg::Subsamp::from(subsamp), tj);
    }
    for bad in ["", "411", "440", "gray", "Sub444"] {
        assert!(JpegSubsamp::from_str(bad).is_err());
    }

    assert!(CompressionMode::Lossless.validate().is_ok());
    assert!(CompressionMode::hybrid_default().validate().is_ok());
    assert!(
        CompressionMode::Hybrid {
            quality: 1,
            subsamp: JpegSubsamp::Sub420,
        }
        .validate()
        .is_ok()
    );
    assert!(
        CompressionMode::Hybrid {
            quality: 100,
            subsamp: JpegSubsamp::Sub422,
        }
        .validate()
        .is_ok()
    );
    for bad_q in [0u8, 101, 255] {
        assert!(
            CompressionMode::Hybrid {
                quality: bad_q,
                subsamp: JpegSubsamp::Sub444,
            }
            .validate()
            .is_err()
        );
    }
}

#[test]
fn test_jpeg_and_split_framing_and_bounds() {
    let tr = |x, y, w, h| TileRect { x, y, w, h };
    let parent_256 = tr(256, 0, 256, 256);
    let parent_256x128 = tr(0, 256, 256, 128);
    let small_128 = tr(0, 0, 128, 128);

    // 4-quadrant Split roundtrip (mixed Solid + Palette + AosZstd + Jpeg).
    let split4 = CompressedTile {
        tile_idx: 0,
        cache_put: None,
        payload: TilePayload::Split(vec![
            SubTile {
                rect: tr(256, 0, 128, 128),
                payload: LeafPayload::Solid([1, 2, 3, 0xFF]),
            },
            SubTile {
                rect: tr(384, 0, 128, 128),
                payload: LeafPayload::Jpeg {
                    quality: 90,
                    data: vec![0xFF, 0xD8, 0x01, 0xFF, 0xD9],
                    alpha: AlphaChannel::Omitted,
                },
            },
            SubTile {
                rect: tr(256, 128, 128, 128),
                payload: LeafPayload::Palette {
                    has_alpha: false,
                    palette: vec![10, 20, 30, 40, 50, 60],
                    data: EncodedBytes::Zstd(vec![1, 2, 3]),
                },
            },
            SubTile {
                rect: tr(384, 128, 128, 128),
                payload: LeafPayload::Jpeg {
                    quality: 85,
                    data: vec![0xFF, 0xD8, 0x02, 0xFF, 0xD9],
                    alpha: AlphaChannel::Constant(0x80),
                },
            },
        ]),
    };
    let mut wire = Vec::new();
    split4.write_framed(parent_256, true, &mut wire).unwrap();
    // Translucent sub-tile fails on Xrgb8888 (both write and read).
    assert!(
        split4
            .write_framed(parent_256, false, &mut Vec::new())
            .is_err()
    );
    assert!(CompressedTile::read_framed(&[parent_256], false, &mut wire.as_slice()).is_err());
    let decoded = CompressedTile::read_framed(&[parent_256], true, &mut wire.as_slice()).unwrap();
    assert_eq!(decoded, split4);

    // 2-quadrant Split on `256x128` roundtrip.
    let split2 = CompressedTile {
        tile_idx: 0,
        cache_put: None,
        payload: TilePayload::Split(vec![
            SubTile {
                rect: tr(0, 256, 128, 128),
                payload: LeafPayload::Solid([9, 8, 7, 0xFF]),
            },
            SubTile {
                rect: tr(128, 256, 128, 128),
                payload: LeafPayload::Jpeg {
                    quality: 70,
                    data: vec![0xFF, 0xD8, 0xFF, 0xD9],
                    alpha: AlphaChannel::Omitted,
                },
            },
        ]),
    };
    let mut wire2 = Vec::new();
    split2
        .write_framed(parent_256x128, false, &mut wire2)
        .unwrap();
    assert_eq!(
        CompressedTile::read_framed(&[parent_256x128], false, &mut wire2.as_slice()).unwrap(),
        split2
    );

    // Oversized JPEG length (`max_jpeg_bytes + 1`) rejected BEFORE reading/allocating payload.
    let small_px = small_128.checked_pixels().unwrap();
    let over_jpeg = max_jpeg_bytes(small_px) + 1;
    let mut bad_jpeg_wire = Vec::new();
    0u32.framed_write(&mut bad_jpeg_wire).unwrap();
    u8::from(PayloadTag::JpegOpaque)
        .framed_write(&mut bad_jpeg_wire)
        .unwrap();
    90u8.framed_write(&mut bad_jpeg_wire).unwrap();
    over_jpeg.framed_write(&mut bad_jpeg_wire).unwrap();
    let hdr_len = bad_jpeg_wire.len();
    bad_jpeg_wire.resize(hdr_len + 16, 0xCD);
    let mut rdr = bad_jpeg_wire.as_slice();
    assert!(CompressedTile::read_framed(&[small_128], false, &mut rdr).is_err());
    assert_eq!(rdr.len(), 16);

    // Empty JPEG payload rejected on both write and read.
    let empty_jpeg = CompressedTile {
        tile_idx: 0,
        cache_put: None,
        payload: TilePayload::Leaf(LeafPayload::Jpeg {
            quality: 90,
            data: Vec::new(),
            alpha: AlphaChannel::Omitted,
        }),
    };
    assert!(
        empty_jpeg
            .write_framed(small_128, false, &mut Vec::new())
            .is_err()
    );
    let mut empty_jpeg_wire = Vec::new();
    0u32.framed_write(&mut empty_jpeg_wire).unwrap();
    u8::from(PayloadTag::JpegOpaque)
        .framed_write(&mut empty_jpeg_wire)
        .unwrap();
    90u8.framed_write(&mut empty_jpeg_wire).unwrap();
    0u32.framed_write(&mut empty_jpeg_wire).unwrap();
    assert!(
        CompressedTile::read_framed(&[small_128], false, &mut empty_jpeg_wire.as_slice()).is_err()
    );

    // Split on non-splittable `< MIN_SPLIT_DIM` (`32x32`) tile rejected before reading count.
    let tiny_24 = tr(0, 0, 24, 128);
    let mut nonsplit_wire = Vec::new();
    0u32.framed_write(&mut nonsplit_wire).unwrap();
    u8::from(PayloadTag::Split)
        .framed_write(&mut nonsplit_wire)
        .unwrap();
    2u8.framed_write(&mut nonsplit_wire).unwrap();
    let mut rdr = nonsplit_wire.as_slice();
    assert!(CompressedTile::read_framed(&[tiny_24], false, &mut rdr).is_err());
    assert_eq!(rdr.len(), 1);

    // Positive round-trip: `128x128` 2-subtile guillotine Split and `256x256` 8-subtile Split.
    let guill_128 = CompressedTile {
        tile_idx: 0,
        cache_put: None,
        payload: TilePayload::Split(vec![
            SubTile {
                rect: tr(0, 0, 128, 48),
                payload: LeafPayload::Solid([10, 20, 30, 0xFF]),
            },
            SubTile {
                rect: tr(0, 48, 128, 80),
                payload: LeafPayload::Solid([40, 50, 60, 0xFF]),
            },
        ]),
    };
    let mut g_wire = Vec::new();
    guill_128
        .write_framed(small_128, false, &mut g_wire)
        .unwrap();
    assert_eq!(
        CompressedTile::read_framed(&[small_128], false, &mut g_wire.as_slice()).unwrap(),
        guill_128
    );

    let split_8 = CompressedTile {
        tile_idx: 0,
        cache_put: None,
        payload: TilePayload::Split(vec![
            SubTile {
                rect: tr(parent_256.x, parent_256.y, 128, 64),
                payload: LeafPayload::Solid([1, 2, 3, 0xFF]),
            },
            SubTile {
                rect: tr(parent_256.x, parent_256.y + 64, 128, 64),
                payload: LeafPayload::Solid([4, 5, 6, 0xFF]),
            },
            SubTile {
                rect: tr(parent_256.x + 128, parent_256.y, 48, 128),
                payload: LeafPayload::Solid([7, 8, 9, 0xFF]),
            },
            SubTile {
                rect: tr(parent_256.x + 176, parent_256.y, 80, 128),
                payload: LeafPayload::Solid([10, 11, 12, 0xFF]),
            },
            SubTile {
                rect: tr(parent_256.x, parent_256.y + 128, 64, 128),
                payload: LeafPayload::Solid([13, 14, 15, 0xFF]),
            },
            SubTile {
                rect: tr(parent_256.x + 64, parent_256.y + 128, 64, 128),
                payload: LeafPayload::Solid([16, 17, 18, 0xFF]),
            },
            SubTile {
                rect: tr(parent_256.x + 128, parent_256.y + 128, 128, 40),
                payload: LeafPayload::Solid([19, 20, 21, 0xFF]),
            },
            SubTile {
                rect: tr(parent_256.x + 128, parent_256.y + 168, 128, 88),
                payload: LeafPayload::Solid([22, 23, 24, 0xFF]),
            },
        ]),
    };
    let mut s8_wire = Vec::new();
    split_8
        .write_framed(parent_256, false, &mut s8_wire)
        .unwrap();
    assert_eq!(
        CompressedTile::read_framed(&[parent_256], false, &mut s8_wire.as_slice()).unwrap(),
        split_8
    );

    // Invalid Split count (`0`, `1`, `9`, `255`) rejected BEFORE reading sub-tiles.
    for bad_count in [0u8, 1, 9, 255] {
        let mut bad_cnt_wire = Vec::new();
        0u32.framed_write(&mut bad_cnt_wire).unwrap();
        u8::from(PayloadTag::Split)
            .framed_write(&mut bad_cnt_wire)
            .unwrap();
        bad_count.framed_write(&mut bad_cnt_wire).unwrap();
        bad_cnt_wire.extend_from_slice(&[0xEE; 16]);
        let mut rdr = bad_cnt_wire.as_slice();
        assert!(CompressedTile::read_framed(&[parent_256], false, &mut rdr).is_err());
        assert_eq!(rdr.len(), 16);
    }

    // Nested Split (tag `PayloadTag::Split` inside a SubTile) must fail!
    let mut nested_wire = Vec::new();
    0u32.framed_write(&mut nested_wire).unwrap();
    u8::from(PayloadTag::Split)
        .framed_write(&mut nested_wire)
        .unwrap();
    2u8.framed_write(&mut nested_wire).unwrap();
    tr(0, 256, 128, 128)
        .write_relative_framed(parent_256x128, &mut nested_wire)
        .unwrap();
    u8::from(PayloadTag::Split)
        .framed_write(&mut nested_wire)
        .unwrap();
    assert!(
        CompressedTile::read_framed(&[parent_256x128], false, &mut nested_wire.as_slice()).is_err()
    );

    // Out-of-bounds, overlapping, and incomplete-coverage Splits must fail on read and validate.
    for bad_subs in [
        // Out of bounds (`x` shifted past parent right edge)
        vec![
            SubTile {
                rect: tr(0, 256, 128, 128),
                payload: LeafPayload::Solid([1, 2, 3, 0xFF]),
            },
            SubTile {
                rect: tr(129, 256, 128, 128),
                payload: LeafPayload::Solid([1, 2, 3, 0xFF]),
            },
        ],
        // Overlapping sub-tiles whose summed area equals parent area (only overlap check catches this).
        vec![
            SubTile {
                rect: tr(0, 256, 160, 128),
                payload: LeafPayload::Solid([1, 2, 3, 0xFF]),
            },
            SubTile {
                rect: tr(64, 256, 96, 128),
                payload: LeafPayload::Solid([1, 2, 3, 0xFF]),
            },
        ],
        // Incomplete coverage (hole in parent)
        vec![
            SubTile {
                rect: tr(0, 256, 128, 128),
                payload: LeafPayload::Solid([1, 2, 3, 0xFF]),
            },
            SubTile {
                rect: tr(128, 256, 127, 128),
                payload: LeafPayload::Solid([1, 2, 3, 0xFF]),
            },
        ],
    ] {
        assert!(validate_split_rects(parent_256x128, &bad_subs).is_err());
        let mut bad_wire = Vec::new();
        0u32.framed_write(&mut bad_wire).unwrap();
        u8::from(PayloadTag::Split)
            .framed_write(&mut bad_wire)
            .unwrap();
        (bad_subs.len() as u8).framed_write(&mut bad_wire).unwrap();
        for sub in &bad_subs {
            sub.rect
                .write_relative_framed(parent_256x128, &mut bad_wire)
                .unwrap();
            sub.payload
                .write_framed(
                    sub.rect,
                    sub.rect.checked_pixels().unwrap(),
                    false,
                    &mut bad_wire,
                )
                .unwrap();
        }
        assert!(
            CompressedTile::read_framed(&[parent_256x128], false, &mut bad_wire.as_slice())
                .is_err()
        );
    }
}

#[test]
fn test_copy_rect_validation_and_footprint_disjointness() {
    let vertical_up = CopyRect {
        src_x: 0,
        src_y: 116,
        dst_x: 0,
        dst_y: 80,
        w: 1920,
        h: 964,
    };
    assert!(vertical_up.is_pure_vertical());
    assert!(!vertical_up.is_pure_horizontal());
    assert_eq!((vertical_up.dx(), vertical_up.dy()), (0, -36));
    assert_eq!(vertical_up.area(), 1920 * 964);
    assert_eq!(
        vertical_up.footprint(),
        TileRect {
            x: 0,
            y: 80,
            w: 1920,
            h: 1000,
        }
    );
    assert_eq!(
        vertical_up.dst_damage_rect(),
        Rectangle::new(0, 80, 1920, 964)
    );
    validate_copy_rects(&[vertical_up], 1920, 1080).unwrap();

    let horiz_left = CopyRect {
        src_x: 128,
        src_y: 40,
        dst_x: 0,
        dst_y: 40,
        w: 1792,
        h: 1000,
    };
    assert!(horiz_left.is_pure_horizontal());
    assert!(!horiz_left.is_pure_vertical());
    assert_eq!((horiz_left.dx(), horiz_left.dy()), (-128, 0));
    validate_copy_rects(&[horiz_left], 1920, 1080).unwrap();

    let four_panes = [
        CopyRect {
            src_x: 0,
            src_y: 64,
            dst_x: 0,
            dst_y: 0,
            w: 900,
            h: 400,
        },
        CopyRect {
            src_x: 960,
            src_y: 0,
            dst_x: 960,
            dst_y: 64,
            w: 900,
            h: 400,
        },
        CopyRect {
            src_x: 80,
            src_y: 540,
            dst_x: 0,
            dst_y: 540,
            w: 820,
            h: 460,
        },
        CopyRect {
            src_x: 1020,
            src_y: 580,
            dst_x: 980,
            dst_y: 540,
            w: 840,
            h: 460,
        },
    ];
    validate_copy_rects(&four_panes, 1920, 1080).unwrap();

    // Reject empty, zero-displacement, out-of-bounds, overflow, too many, and
    // overlapping footprints.
    for bad in [
        CopyRect {
            src_x: 0,
            src_y: 10,
            dst_x: 0,
            dst_y: 0,
            w: 0,
            h: 100,
        },
        CopyRect {
            src_x: 10,
            src_y: 10,
            dst_x: 10,
            dst_y: 10,
            w: 100,
            h: 100,
        },
        CopyRect {
            src_x: 0,
            src_y: 100,
            dst_x: 0,
            dst_y: 0,
            w: 1921,
            h: 500,
        },
        CopyRect {
            src_x: u32::MAX,
            src_y: 0,
            dst_x: 0,
            dst_y: 10,
            w: 10,
            h: 10,
        },
    ] {
        assert!(bad.validate_in_bounds(1920, 1080).is_err());
    }

    let max_panes: Vec<CopyRect> = (0..MAX_COPY_RECTS)
        .map(|i| {
            let col = (i % 4) as u32;
            let row = (i / 4) as u32;
            CopyRect {
                src_x: col * 480 + 16,
                src_y: row * 500 + 32,
                dst_x: col * 480 + 16,
                dst_y: row * 500,
                w: 400,
                h: 420,
            }
        })
        .collect();
    validate_copy_rects(&max_panes, 1920, 1080).unwrap();

    let mut too_many_panes = max_panes.clone();
    too_many_panes.push(CopyRect {
        src_x: 0,
        src_y: 1010,
        dst_x: 0,
        dst_y: 1020,
        w: 100,
        h: 50,
    });
    assert!(validate_copy_rects(&too_many_panes, 1920, 1080).is_err());

    let overlapping = [
        CopyRect {
            src_x: 0,
            src_y: 64,
            dst_x: 0,
            dst_y: 0,
            w: 500,
            h: 400,
        },
        CopyRect {
            src_x: 450,
            src_y: 0,
            dst_x: 450,
            dst_y: 64,
            w: 500,
            h: 400,
        },
    ];
    assert!(validate_copy_rects(&overlapping, 1920, 1080).is_err());

    // Wire roundtrip of RawBufferHeader with 1..=MAX_COPY_RECTS and 0/non-zero tiles.
    let meta = BufferMetadata {
        width: 1920,
        height: 1080,
        stride: 1920 * 4,
        format: BufferFormat::Xrgb8888,
    };
    for (crs, tiles) in [
        (vec![vertical_up], vec![]),
        (
            vec![horiz_left],
            vec![TileRect {
                x: 1792,
                y: 40,
                w: 128,
                h: 256,
            }],
        ),
        (four_panes.to_vec(), vec![]),
        (max_panes, vec![]),
    ] {
        let hdr = RawBufferHeader {
            frame_seq: 77,
            client: ClientId(3),
            surface: WlSurfaceId(9),
            metadata: meta,
            incremental: true,
            copy_rects: crs,
            reset_tile_cache: None,
            dict_ops: Vec::new(),
            cache_seq: 0,
            tile_rects: tiles,
        };
        let mut wire = Vec::new();
        hdr.framed_write(&mut wire).unwrap();
        assert_eq!(
            RawBufferHeader::framed_read(&mut wire.as_slice()).unwrap(),
            hdr
        );
    }

    // Non-incremental RawBufferHeader with CopyRects must fail on write.
    let bad_non_inc = RawBufferHeader {
        frame_seq: 1,
        client: ClientId(1),
        surface: WlSurfaceId(1),
        metadata: meta,
        incremental: false,
        copy_rects: vec![vertical_up],
        reset_tile_cache: None,
        dict_ops: Vec::new(),
        cache_seq: 0,
        tile_rects: vec![],
    };
    assert!(bad_non_inc.framed_write(&mut Vec::new()).is_err());

    // Wire CopyRect count 0 or > MAX_COPY_RECTS must fail on read.
    for bad_n in [0u8, (MAX_COPY_RECTS + 1) as u8] {
        let mut wire = Vec::new();
        write_fixed::<RAW_BUFFER_HEADER_LEN, _>(&mut wire, |cur| {
            cur.put_u64(1);
            cur.put_u64(1);
            cur.put_u64(1);
            cur.put_i32(1920);
            cur.put_i32(1080);
            cur.put_i32(1920 * 4);
            cur.put_u8(BufferFormat::Xrgb8888.into());
            cur.put_u8(HEADER_FLAG_INCREMENTAL | HEADER_FLAG_COPY_RECTS);
            cur.put_u32(0);
        })
        .unwrap();
        bad_n.framed_write(&mut wire).unwrap();
        assert!(RawBufferHeader::framed_read(&mut wire.as_slice()).is_err());
    }
}

#[test]
fn test_tile_cache_framing_roundtrip_and_rejections() {
    let meta = BufferMetadata {
        width: 512,
        height: 256,
        stride: 512 * 4,
        format: BufferFormat::Xrgb8888,
    };
    let rect_256 = TileRect {
        x: 256,
        y: 0,
        w: 256,
        h: 256,
    };
    let rect_128 = TileRect {
        x: 0,
        y: 0,
        w: 128,
        h: 128,
    };

    // 1. RawBufferHeader `reset_tile_cache` roundtrip (DISABLED, custom, DEFAULT).
    for cfg in [
        TileCacheConfig::DISABLED,
        TileCacheConfig::new(32 * 1024 * 1024, 16_384).unwrap(),
        TileCacheConfig::DEFAULT,
    ] {
        let hdr = RawBufferHeader {
            frame_seq: 12,
            client: ClientId(1),
            surface: WlSurfaceId(2),
            metadata: meta,
            incremental: true,
            copy_rects: Vec::new(),
            reset_tile_cache: Some(cfg),
            dict_ops: Vec::new(),
            cache_seq: 0,
            tile_rects: vec![rect_128],
        };
        let mut wire = Vec::new();
        hdr.framed_write(&mut wire).unwrap();
        assert_eq!(
            RawBufferHeader::framed_read(&mut wire.as_slice()).unwrap(),
            hdr
        );

        let seq_hdr = RawBufferHeader {
            cache_seq: 0x0102_0304_0506_0708,
            ..hdr.clone()
        };
        let mut seq_wire = Vec::new();
        seq_hdr.framed_write(&mut seq_wire).unwrap();
        assert_eq!(
            seq_wire.len(),
            RAW_BUFFER_HEADER_LEN + 8 + 8 + TileRect::wire_len_for_frame(512, 512)
        );
        assert_eq!(
            seq_wire.len() as u64,
            crate::filtering::header_wire_bytes(&seq_hdr)
        );
        assert_eq!(
            seq_wire[37],
            HEADER_FLAG_INCREMENTAL | HEADER_FLAG_RESET_TILE_CACHE | HEADER_FLAG_CACHE_SEQ
        );
        assert_eq!(
            RawBufferHeader::framed_read(&mut seq_wire.as_slice()).unwrap(),
            seq_hdr
        );
    }

    // Zero cache_seq with HEADER_FLAG_CACHE_SEQ set or truncated 8-byte seq must fail.
    let mut zero_seq_wire = [0u8; RAW_BUFFER_HEADER_LEN].to_vec();
    zero_seq_wire[24..28].copy_from_slice(&512i32.to_be_bytes());
    zero_seq_wire[28..32].copy_from_slice(&512i32.to_be_bytes());
    zero_seq_wire[32..36].copy_from_slice(&(512i32 * 4).to_be_bytes());
    zero_seq_wire[36] = 1;
    zero_seq_wire[37] = HEADER_FLAG_CACHE_SEQ;
    zero_seq_wire.extend_from_slice(&0u64.to_be_bytes());
    assert!(RawBufferHeader::framed_read(&mut zero_seq_wire.as_slice()).is_err());
    assert!(
        RawBufferHeader::framed_read(&mut &zero_seq_wire[..RAW_BUFFER_HEADER_LEN + 4]).is_err()
    );

    // Invalid `reset_tile_cache` fails on both write and read.
    let bad_hdr = RawBufferHeader {
        frame_seq: 1,
        client: ClientId(1),
        surface: WlSurfaceId(2),
        metadata: meta,
        incremental: true,
        copy_rects: Vec::new(),
        reset_tile_cache: Some(TileCacheConfig {
            l2_budget_bytes: 0,
            max_slots: 1,
        }),
        dict_ops: Vec::new(),
        cache_seq: 0,
        tile_rects: vec![],
    };
    assert!(bad_hdr.framed_write(&mut Vec::new()).is_err());

    // 2. CachePut (Small + Main, widened slot_id > 1024) & CacheHit (Full + quadrants).
    let put_small = CompressedTile {
        tile_idx: 0,
        cache_put: Some(CachePut::small(5000)),
        payload: TilePayload::Leaf(LeafPayload::Solid([1, 2, 3, 0xFF])),
    };
    let put_main = CompressedTile {
        tile_idx: 0,
        cache_put: Some(CachePut::main((MAX_WIRE_TILE_CACHE_SLOTS - 1) as u32)),
        payload: TilePayload::Leaf(LeafPayload::Solid([4, 5, 6, 0xFF])),
    };
    for tile in [&put_small, &put_main] {
        let mut wire = Vec::new();
        tile.write_framed(rect_256, false, &mut wire).unwrap();
        assert_eq!(
            CompressedTile::read_framed(&[rect_256], false, &mut wire.as_slice()).unwrap(),
            *tile
        );
        assert_eq!(tile.compressed_len(), 3 + 3);
    }

    for (rect, region) in [
        (rect_256, CacheHitRegion::Full),
        (rect_128, CacheHitRegion::TopLeft),
        (rect_128, CacheHitRegion::TopRight),
        (rect_128, CacheHitRegion::BottomLeft),
        (rect_128, CacheHitRegion::BottomRight),
    ] {
        let hit = CompressedTile {
            tile_idx: 0,
            cache_put: None,
            payload: TilePayload::CacheHit(CacheHitRef {
                slot_id: 12_345,
                region,
            }),
        };
        let mut wire = Vec::new();
        hit.write_framed(rect, false, &mut wire).unwrap();
        assert_eq!(
            CompressedTile::read_framed(&[rect], false, &mut wire.as_slice()).unwrap(),
            hit
        );
    }

    // 3. Reject malformed CacheHit / CachePut combinations on both write and read.
    let bad_quad_on_256 = CompressedTile {
        tile_idx: 0,
        cache_put: None,
        payload: TilePayload::CacheHit(CacheHitRef {
            slot_id: 0,
            region: CacheHitRegion::TopLeft,
        }),
    };
    assert!(
        bad_quad_on_256
            .write_framed(rect_256, false, &mut Vec::new())
            .is_err()
    );

    let bad_hit_and_put = CompressedTile {
        tile_idx: 0,
        cache_put: Some(CachePut::small(0)),
        payload: TilePayload::CacheHit(CacheHitRef {
            slot_id: 0,
            region: CacheHitRegion::Full,
        }),
    };
    assert!(
        bad_hit_and_put
            .write_framed(rect_256, false, &mut Vec::new())
            .is_err()
    );

    // Wire `CACHE_PUT_MAIN` without `CACHE_PUT` must fail on read.
    let mut bad_main_wire = Vec::new();
    0u32.framed_write(&mut bad_main_wire).unwrap();
    (u8::from(PayloadTag::SolidOpaque) | PAYLOAD_FLAG_CACHE_PUT_MAIN)
        .framed_write(&mut bad_main_wire)
        .unwrap();
    assert!(
        CompressedTile::read_framed(&[rect_128], false, &mut bad_main_wire.as_slice()).is_err()
    );

    // Wire `CacheHit` + `CACHE_PUT` flag must fail on read.
    let mut bad_hit_put_wire = Vec::new();
    0u32.framed_write(&mut bad_hit_put_wire).unwrap();
    (u8::from(PayloadTag::CacheHit) | PAYLOAD_FLAG_CACHE_PUT)
        .framed_write(&mut bad_hit_put_wire)
        .unwrap();
    bad_hit_put_wire.extend_from_slice(&[0u8; 6]);
    assert!(
        CompressedTile::read_framed(&[rect_128], false, &mut bad_hit_put_wire.as_slice()).is_err()
    );

    // 4. `normalize_origin` shifts Split sub-tiles to `(0, 0)` and `validate_put` rejects `CacheHit`.
    let mut split = TilePayload::Split(vec![
        SubTile {
            rect: TileRect {
                x: 256,
                y: 0,
                w: 128,
                h: 256,
            },
            payload: LeafPayload::Solid([1, 2, 3, 0xFF]),
        },
        SubTile {
            rect: TileRect {
                x: 384,
                y: 0,
                w: 128,
                h: 256,
            },
            payload: LeafPayload::Solid([4, 5, 6, 0xFF]),
        },
    ]);
    split.validate_put(rect_256, false).unwrap();
    split.normalize_origin(rect_256.x, rect_256.y);
    let TilePayload::Split(subs) = &split else {
        unreachable!()
    };
    assert_eq!((subs[0].rect.x, subs[0].rect.y), (0, 0));
    assert_eq!((subs[1].rect.x, subs[1].rect.y), (128, 0));
    assert!(
        TilePayload::CacheHit(CacheHitRef {
            slot_id: 0,
            region: CacheHitRegion::Full,
        })
        .validate_put(rect_256, false)
        .is_err()
    );
}

#[test]
fn test_streaming_compressed_tiles_interleave_and_invalid_marker() {
    assert_eq!(u8::from(TileStreamMarker::Tile), 0);
    assert_eq!(u8::from(TileStreamMarker::InterleavedObject), 1);
    assert_eq!(u8::from(TileStreamMarker::Displaced), 2);
    assert_eq!(
        TileStreamMarker::try_from(0u8).unwrap(),
        TileStreamMarker::Tile
    );
    assert_eq!(
        TileStreamMarker::try_from(1u8).unwrap(),
        TileStreamMarker::InterleavedObject
    );
    assert_eq!(
        TileStreamMarker::try_from(2u8).unwrap(),
        TileStreamMarker::Displaced
    );
    assert!(TileStreamMarker::try_from(3u8).is_err());

    let rect0 = TileRect {
        x: 0,
        y: 0,
        w: 16,
        h: 16,
    };
    let rect1 = TileRect {
        x: 16,
        y: 0,
        w: 16,
        h: 16,
    };
    let tile0 = CompressedTile {
        tile_idx: 0,
        cache_put: None,
        payload: TilePayload::Leaf(LeafPayload::Solid([1, 2, 3, 0xFF])),
    };
    let tile1 = CompressedTile {
        tile_idx: 1,
        cache_put: None,
        payload: TilePayload::Leaf(LeafPayload::Solid([4, 5, 6, 0xFF])),
    };

    // 1. Zero-tile stream writes only RawBufferHeader (zero marker bytes).
    let empty_header = RawBufferHeader {
        frame_seq: 1,
        client: ClientId(1),
        surface: WlSurfaceId(2),
        metadata: BufferMetadata {
            width: 32,
            height: 16,
            stride: 32 * 4,
            format: BufferFormat::Xrgb8888,
        },
        incremental: true,
        copy_rects: Vec::new(),
        reset_tile_cache: None,
        dict_ops: Vec::new(),
        cache_seq: 0,
        tile_rects: Vec::new(),
    };
    let mut expected_hdr = Vec::new();
    empty_header.framed_write(&mut expected_hdr).unwrap();
    let (_tx0, rx0) = crossbeam_channel::unbounded();
    let mut empty_wire = Vec::new();
    let empty_written = StreamingCompressedTiles {
        header: empty_header.clone(),
        tiles: rx0,
    }
    .framed_write(&mut empty_wire)
    .unwrap();
    assert_eq!(empty_written, 0);
    assert_eq!(empty_wire, expected_hdr);
    let mut got_empty_tiles = None;
    CompressedTileStream::read_from_stream_with_interleave(
        &mut empty_wire.as_slice(),
        |stream| {
            assert_eq!(stream.header, empty_header);
            got_empty_tiles = Some(stream.tiles);
            Ok(())
        },
        |_| bail!("unexpected interleaved object on 0-tile frame"),
    )
    .unwrap();
    assert!(got_empty_tiles.unwrap().into_iter().next().is_none());

    // 2. Multi-object interleaving before tile0 and between tile0 and tile1.
    let header = RawBufferHeader {
        frame_seq: 2,
        client: ClientId(1),
        surface: WlSurfaceId(2),
        metadata: BufferMetadata {
            width: 32,
            height: 16,
            stride: 32 * 4,
            format: BufferFormat::Xrgb8888,
        },
        incremental: false,
        copy_rects: Vec::new(),
        reset_tile_cache: None,
        dict_ops: Vec::new(),
        cache_seq: 0,
        tile_rects: vec![rect0, rect1],
    };
    let (tx, rx) = crossbeam_channel::unbounded();
    tx.send(tile0.clone()).unwrap();
    tx.send(tile1.clone()).unwrap();
    drop(tx);
    let mut wire = Vec::new();
    let mut call_idx = 0usize;
    let outcome = StreamingCompressedTiles {
        header: header.clone(),
        tiles: rx,
    }
    .framed_write_with_interleave(&mut wire, None, |stream| {
        call_idx += 1;
        if call_idx == 1 {
            TileStreamMarker::InterleavedObject.framed_write(stream)?;
            101u32.framed_write(stream)?;
            TileStreamMarker::InterleavedObject.framed_write(stream)?;
            102u32.framed_write(stream)?;
            Ok(TileInterleaveAction::FlushedObjects)
        } else if call_idx == 2 {
            TileStreamMarker::InterleavedObject.framed_write(stream)?;
            201u32.framed_write(stream)?;
            Ok(TileInterleaveAction::FlushedObjects)
        } else {
            Ok(TileInterleaveAction::None)
        }
    })
    .unwrap();
    assert_eq!(
        outcome,
        TileStreamWriteOutcome::Completed(tile0.compressed_len() + tile1.compressed_len())
    );

    // Plain `read_from_stream` rejects interleaved objects.
    assert!(CompressedTileStream::read_from_stream(&mut wire.as_slice(), |_| Ok(())).is_err());

    // `read_from_stream_with_interleave` delivers all interleaved objects
    // and all tiles bit-exact.
    let mut interleaved = Vec::new();
    let mut tiles_rx = None;
    let read_outcome = CompressedTileStream::read_from_stream_with_interleave(
        &mut wire.as_slice(),
        |stream| {
            assert_eq!(stream.header, header);
            tiles_rx = Some(stream.tiles);
            Ok(())
        },
        |stream| {
            interleaved.push(u32::framed_read(stream)?);
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(read_outcome, TileStreamReadOutcome::Completed);
    assert_eq!(interleaved, vec![101, 102, 201]);
    let decoded_tiles: Vec<CompressedTile> = tiles_rx
        .unwrap()
        .into_iter()
        .collect::<Result<Vec<_>>>()
        .unwrap();
    assert_eq!(decoded_tiles, vec![tile0.clone(), tile1]);

    // 3. Error returned by `on_interleaved_object` propagates to return
    // value and `tiles_rx`.
    let mut err_tiles_rx = None;
    assert!(
        CompressedTileStream::read_from_stream_with_interleave(
            &mut wire.as_slice(),
            |stream| {
                err_tiles_rx = Some(stream.tiles);
                Ok(())
            },
            |_| bail!("interleave handler error"),
        )
        .is_err()
    );
    let err_items: Vec<Result<CompressedTile>> = err_tiles_rx.unwrap().into_iter().collect();
    assert_eq!(err_items.len(), 1);
    assert!(err_items[0].is_err());

    // 4. Mid-stream displacement emits `TileStreamMarker::Displaced`, stops without
    // reading further tiles, and closes `tiles_rx` cleanly.
    let (disp_tx, disp_rx) = crossbeam_channel::unbounded();
    disp_tx.send(tile0.clone()).unwrap();
    let mut disp_wire = Vec::new();
    let mut disp_calls = 0usize;
    let disp_outcome = StreamingCompressedTiles {
        header: header.clone(),
        tiles: disp_rx,
    }
    .framed_write_with_interleave(&mut disp_wire, None, |_| {
        disp_calls += 1;
        if disp_calls == 2 {
            Ok(TileInterleaveAction::Displaced)
        } else {
            Ok(TileInterleaveAction::None)
        }
    })
    .unwrap();
    assert_eq!(disp_outcome, TileStreamWriteOutcome::Displaced);
    assert!(CompressedTileStream::read_from_stream(&mut disp_wire.as_slice(), |_| Ok(())).is_err());
    let mut disp_tiles_rx = None;
    let disp_read = CompressedTileStream::read_from_stream_with_interleave(
        &mut disp_wire.as_slice(),
        |stream| {
            disp_tiles_rx = Some(stream.tiles);
            Ok(())
        },
        |_| bail!("unexpected interleaved object"),
    )
    .unwrap();
    assert_eq!(disp_read, TileStreamReadOutcome::Displaced);
    let disp_items: Vec<CompressedTile> = disp_tiles_rx
        .unwrap()
        .into_iter()
        .collect::<Result<Vec<_>>>()
        .unwrap();
    assert_eq!(disp_items, vec![tile0.clone()]);

    // 5. Invalid tile stream marker is rejected and forwarded to `tiles_rx`.
    let mut bad_marker_wire = Vec::new();
    header.framed_write(&mut bad_marker_wire).unwrap();
    TileStreamMarker::Tile
        .framed_write(&mut bad_marker_wire)
        .unwrap();
    tile0
        .write_framed(rect0, false, &mut bad_marker_wire)
        .unwrap();
    3u8.framed_write(&mut bad_marker_wire).unwrap();
    let mut bad_rx = None;
    assert!(
        CompressedTileStream::read_from_stream_with_interleave(
            &mut bad_marker_wire.as_slice(),
            |stream| {
                bad_rx = Some(stream.tiles);
                Ok(())
            },
            |_| Ok(()),
        )
        .is_err()
    );
    let bad_items: Vec<Result<CompressedTile>> = bad_rx.unwrap().into_iter().collect();
    assert_eq!(bad_items.len(), 2);
    assert_eq!(bad_items[0].as_ref().unwrap(), &tile0);
    assert!(bad_items[1].is_err());
}

fn assert_tile_exact_capacity(tile: &CompressedTile) {
    match &tile.payload {
        TilePayload::Leaf(LeafPayload::AosZstd {
            predictors,
            color,
            alpha,
        }) => {
            assert_eq!(predictors.capacity(), predictors.len());
            match color {
                EncodedBytes::Zstd(v) | EncodedBytes::Uncompressed(v) => {
                    assert_eq!(v.capacity(), v.len());
                },
            }
            match alpha {
                AlphaChannel::Omitted | AlphaChannel::Constant(_) => {},
                AlphaChannel::Zstd(v) | AlphaChannel::Uncompressed(v) => {
                    assert_eq!(v.capacity(), v.len());
                },
            }
        },
        TilePayload::Leaf(LeafPayload::Jpeg { data, alpha, .. }) => {
            assert_eq!(data.capacity(), data.len());
            match alpha {
                AlphaChannel::Omitted | AlphaChannel::Constant(_) => {},
                AlphaChannel::Zstd(v) | AlphaChannel::Uncompressed(v) => {
                    assert_eq!(v.capacity(), v.len());
                },
            }
        },
        TilePayload::Leaf(LeafPayload::Palette { palette, data, .. }) => {
            assert_eq!(palette.capacity(), palette.len());
            match data {
                EncodedBytes::Zstd(v) | EncodedBytes::Uncompressed(v) => {
                    assert_eq!(v.capacity(), v.len());
                },
            }
        },
        other => panic!("unexpected payload in exact-capacity test: {other:?}"),
    }
}

fn exact_capacity_test_tiles() -> (TileRect, Vec<(CompressedTile, bool)>) {
    let (dim, z1, z2, z3, j1) = if cfg!(miri) {
        (32u32, 1_200usize, 2_400usize, 1_080usize, 2_000usize)
    } else {
        (256u32, 65_537usize, 160_000usize, 65_600usize, 180_000usize)
    };
    let n_px = (dim * dim) as usize;
    let pred_len = (dim as usize).div_ceil(4);
    let rect = TileRect {
        x: 0,
        y: 0,
        w: dim,
        h: dim,
    };
    let tiles = vec![
        (
            CompressedTile {
                tile_idx: 0,
                cache_put: None,
                payload: TilePayload::Leaf(LeafPayload::AosZstd {
                    predictors: vec![3; pred_len],
                    color: EncodedBytes::Zstd(vec![0x11; z1]),
                    alpha: AlphaChannel::Omitted,
                }),
            },
            false,
        ),
        (
            CompressedTile {
                tile_idx: 0,
                cache_put: Some(CachePut::small(7)),
                payload: TilePayload::Leaf(LeafPayload::AosZstd {
                    predictors: vec![1; pred_len],
                    color: EncodedBytes::Zstd(vec![0x44; z2]),
                    alpha: AlphaChannel::Zstd(vec![0x55; z3]),
                }),
            },
            true,
        ),
        (
            CompressedTile {
                tile_idx: 0,
                cache_put: None,
                payload: TilePayload::Leaf(LeafPayload::AosZstd {
                    predictors: vec![2; pred_len],
                    color: EncodedBytes::Uncompressed(vec![0x22; n_px * 3]),
                    alpha: AlphaChannel::Uncompressed(vec![0x66; n_px]),
                }),
            },
            true,
        ),
        (
            CompressedTile {
                tile_idx: 0,
                cache_put: None,
                payload: TilePayload::Leaf(LeafPayload::Jpeg {
                    quality: 90,
                    data: vec![0x33; j1],
                    alpha: AlphaChannel::Omitted,
                }),
            },
            false,
        ),
        (
            CompressedTile {
                tile_idx: 0,
                cache_put: None,
                payload: TilePayload::Leaf(LeafPayload::Palette {
                    has_alpha: false,
                    palette: vec![0x77; 256 * 3],
                    data: EncodedBytes::Uncompressed(vec![0x88; n_px]),
                }),
            },
            false,
        ),
    ];
    (rect, tiles)
}

#[test]
fn test_read_exact_bounded_capacity_and_untrusted_cap() {
    struct ChunkedReader<'a> {
        data: &'a [u8],
        pos: usize,
        max_chunk: usize,
    }

    impl Read for ChunkedReader<'_> {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            let rem = self.data.len() - self.pos;
            if rem == 0 {
                return Ok(0);
            }
            let n = rem.min(buf.len()).min(self.max_chunk);
            buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
            self.pos += n;
            Ok(n)
        }
    }

    let lengths: &[usize] = if cfg!(miri) {
        &[0, 1, 100, 1024, 4097]
    } else {
        &[
            0,
            1,
            100,
            TILE_PIXELS,
            TILE_PIXELS + 1,
            131_073,
            TILE_PIXELS * 3,
        ]
    };
    for &len in lengths {
        let payload: Vec<u8> = (0..len)
            .map(|i| (i.wrapping_mul(31) ^ (i >> 8)) as u8)
            .collect();
        let max_chunk = if len <= 100 { 13 } else { 1000 };

        let mut reader = ChunkedReader {
            data: &payload,
            pos: 0,
            max_chunk,
        };
        let decoded = read_exact_vec(&mut reader, len).unwrap();
        assert_eq!(decoded, payload);
        assert_eq!(
            decoded.capacity(),
            decoded.len(),
            "expected exact capacity for len={len}"
        );

        // Exact-slice fast path also preserves exact capacity.
        let mut slice = payload.as_slice();
        let decoded_slice = read_exact_vec(&mut slice, len).unwrap();
        assert_eq!(decoded_slice, payload);
        assert_eq!(decoded_slice.capacity(), decoded_slice.len());

        if len > 0 {
            let mut short_bounded = ChunkedReader {
                data: &payload[..len - 1],
                pos: 0,
                max_chunk,
            };
            assert!(read_exact_vec(&mut short_bounded, len).is_err());

            let mut short_capped = ChunkedReader {
                data: &payload[..len - 1],
                pos: 0,
                max_chunk,
            };
            assert!(read_exact_vec_capped(&mut short_capped, len).is_err());
        }
    }

    let (rect, tiles) = exact_capacity_test_tiles();
    for (tile, has_alpha) in &tiles {
        let mut wire = Vec::new();
        tile.write_framed(rect, *has_alpha, &mut wire).unwrap();

        // Multi-chunk reader (1000 B chunks) exercises repeated `read_to_end`
        // reads without over-allocating or doubling capacity beyond `len`.
        let mut reader = ChunkedReader {
            data: &wire,
            pos: 0,
            max_chunk: 1000,
        };
        let decoded = CompressedTile::read_framed(&[rect], *has_alpha, &mut reader).unwrap();
        assert_eq!(decoded, *tile);
        assert_tile_exact_capacity(&decoded);

        // Truncated stream (1 byte short) must return an error.
        let mut short_reader = ChunkedReader {
            data: &wire[..wire.len() - 1],
            pos: 0,
            max_chunk: 1000,
        };
        assert!(CompressedTile::read_framed(&[rect], *has_alpha, &mut short_reader).is_err());
    }

    // `Vec::<u8>::framed_read` rejects lengths above `MAX_OBJECT_UNCOMPRESSED_BYTES`
    // immediately and keeps `TILE_PIXELS` initial-cap protection for valid-but-large
    // truncated streams.
    for forged_len in [
        MAX_OBJECT_UNCOMPRESSED_BYTES as u32,
        (MAX_OBJECT_UNCOMPRESSED_BYTES as u32) + 1,
        0x4000_0000u32,
        u32::MAX,
    ] {
        let mut forged = Vec::new();
        forged_len.framed_write(&mut forged).unwrap();
        forged.extend_from_slice(&[1, 2, 3, 4]);
        let mut rdr = forged.as_slice();
        assert!(Vec::<u8>::framed_read(&mut rdr).is_err());
        if forged_len as usize > MAX_OBJECT_UNCOMPRESSED_BYTES {
            assert_eq!(rdr.len(), 4);
        }
    }

    // Valid > TILE_PIXELS payloads still round-trip through `Vec::<u8>::framed_read`.
    if !cfg!(miri) {
        let large = vec![0xA5u8; TILE_PIXELS + 4096];
        let mut wire = Vec::new();
        large.framed_write(&mut wire).unwrap();
        let mut reader = ChunkedReader {
            data: &wire,
            pos: 0,
            max_chunk: 1000,
        };
        assert_eq!(Vec::<u8>::framed_read(&mut reader).unwrap(), large);
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_read_exact_bounded_capacity_unix_stream() {
    use std::io::BufReader;
    use std::os::unix::net::UnixStream;
    use std::thread;

    let lengths = [
        0usize,
        1,
        100,
        TILE_PIXELS,
        TILE_PIXELS + 1,
        131_073,
        TILE_PIXELS * 3,
    ];
    let (rect, tiles) = exact_capacity_test_tiles();
    let expected_payloads: Vec<Vec<u8>> = lengths
        .iter()
        .map(|&len| {
            (0..len)
                .map(|i| (i.wrapping_mul(17) ^ (i >> 7)) as u8)
                .collect()
        })
        .collect();
    let writer_payloads = expected_payloads.clone();
    let writer_tiles = tiles.clone();

    let (mut tx, rx) = UnixStream::pair().unwrap();
    let writer = thread::spawn(move || {
        for payload in &writer_payloads {
            tx.write_all(payload).unwrap();
        }
        for (tile, has_alpha) in &writer_tiles {
            tile.write_framed(rect, *has_alpha, &mut tx).unwrap();
        }
    });

    let mut reader = BufReader::with_capacity(256 * 1024, rx);
    for expected in &expected_payloads {
        let decoded = read_exact_vec(&mut reader, expected.len()).unwrap();
        assert_eq!(decoded, *expected);
        assert_eq!(
            decoded.capacity(),
            decoded.len(),
            "expected exact capacity over BufReader<UnixStream> for len={}",
            expected.len()
        );
    }
    for (tile, has_alpha) in &tiles {
        let decoded = CompressedTile::read_framed(&[rect], *has_alpha, &mut reader).unwrap();
        assert_eq!(decoded, *tile);
        assert_tile_exact_capacity(&decoded);
    }
    writer.join().unwrap();
}

#[test]
fn test_jpeg_leaf_quality_roundtrip_and_bounds() {
    let rect = TileRect {
        x: 0,
        y: 0,
        w: 16,
        h: 16,
    };
    let tile_rects = [rect];

    for quality in [MIN_JPEG_QUALITY, 50, 70, 85, 90, 95, MAX_JPEG_QUALITY] {
        for (alpha, has_alpha) in [
            (AlphaChannel::Omitted, false),
            (AlphaChannel::Constant(0x7F), true),
        ] {
            let tile = CompressedTile {
                tile_idx: 0,
                cache_put: None,
                payload: TilePayload::Leaf(LeafPayload::Jpeg {
                    quality,
                    data: vec![0xFF, 0xD8, quality, 0xFF, 0xD9],
                    alpha,
                }),
            };
            assert!(tile.payload.validate_put(rect, has_alpha).is_ok());
            assert_eq!(
                tile.payload.payload_len(),
                1 + 5 + if has_alpha { 1 } else { 0 }
            );
            let mut wire = Vec::new();
            tile.write_framed(rect, has_alpha, &mut wire).unwrap();
            let decoded =
                CompressedTile::read_framed(&tile_rects, has_alpha, &mut wire.as_slice()).unwrap();
            assert_eq!(decoded, tile);
        }
    }

    // Out-of-range qualities (`0`, `101`, `255`) must fail on `validate_put`,
    // `write_framed`, and `read_framed` BEFORE reading the payload length.
    for bad_q in [0u8, MAX_JPEG_QUALITY + 1, 255] {
        let bad_tile = CompressedTile {
            tile_idx: 0,
            cache_put: None,
            payload: TilePayload::Leaf(LeafPayload::Jpeg {
                quality: bad_q,
                data: vec![0xFF, 0xD8, 0xFF, 0xD9],
                alpha: AlphaChannel::Omitted,
            }),
        };
        assert!(bad_tile.payload.validate_put(rect, false).is_err());
        assert!(bad_tile.write_framed(rect, false, &mut Vec::new()).is_err());

        for (tag, has_alpha) in [
            (u8::from(PayloadTag::JpegOpaque), false),
            (u8::from(PayloadTag::JpegAlpha), true),
        ] {
            let mut wire = Vec::new();
            0u32.framed_write(&mut wire).unwrap();
            tag.framed_write(&mut wire).unwrap();
            bad_q.framed_write(&mut wire).unwrap();
            // Trailing unread sentinel bytes (including a huge length) must not be consumed.
            u32::MAX.framed_write(&mut wire).unwrap();
            wire.extend_from_slice(&[0xAB; 8]);
            let mut rdr = wire.as_slice();
            assert!(CompressedTile::read_framed(&tile_rects, has_alpha, &mut rdr).is_err());
            assert_eq!(rdr.len(), 12);
        }
    }
}

#[test]
fn test_video_frame_framing_roundtrip_and_bounds() {
    for format in [BufferFormat::Argb8888, BufferFormat::Xrgb8888] {
        for color_space in [VideoColorSpace::Bt709Limited, VideoColorSpace::Bt709Full] {
            for (dst_x, dst_y, dst_w, dst_h, encoded_w, encoded_h, is_keyframe, expect_full) in [
                (0u32, 0u32, 1920u32, 1080u32, 1920u32, 1080u32, true, true),
                (0, 0, 1920, 1080, 960, 540, false, true),
                // Top-left sub-rect at (0, 0) with smaller dst_width/dst_height is distinct from
                // a 2x-downscaled full-surface video frame!
                (0, 0, 960, 540, 960, 540, true, false),
                (256, 128, 640, 360, 640, 360, true, false),
                (1280, 720, 640, 360, 320, 180, false, false),
            ] {
                let frame = VideoFrame {
                    frame_seq: 42_001,
                    client: ClientId(7),
                    surface: WlSurfaceId(99),
                    metadata: BufferMetadata {
                        width: 1920,
                        height: 1080,
                        stride: 1920 * 4 + 32,
                        format,
                    },
                    codec: VideoCodec::Av1,
                    color_space,
                    dst_x,
                    dst_y,
                    dst_width: dst_w,
                    dst_height: dst_h,
                    encoded_width: encoded_w,
                    encoded_height: encoded_h,
                    is_keyframe,
                    capture_ts_us: 123_456_789_012,
                    payload: vec![0x12, 0x00, 0x0A, 0xAB, 0xCD, 0xEF],
                };
                frame.validate().unwrap();
                assert_eq!(frame.is_full_surface(), expect_full);
                assert_eq!(
                    frame.dst_rect(),
                    TileRect {
                        x: dst_x,
                        y: dst_y,
                        w: dst_w,
                        h: dst_h,
                    }
                );
                let mut wire = Vec::new();
                frame.framed_write(&mut wire).unwrap();
                assert_eq!(wire.len() as u64, frame.wire_bytes());
                assert_eq!(wire.len(), VIDEO_FRAME_HEADER_LEN + 6);
                let decoded = VideoFrame::framed_read(&mut wire.as_slice()).unwrap();
                assert_eq!(decoded, frame);
                let debug_str = format!("{decoded:?}");
                assert!(debug_str.contains("payload_len: 6"));
                assert!(debug_str.contains("capture_ts_us: 123456789012"));
                assert!(debug_str.contains(&format!("dst_x: {dst_x}")));
                assert!(debug_str.contains(&format!("dst_width: {dst_w}")));
            }
        }
    }

    let make_hdr = |fmt: u8,
                    codec: u8,
                    cs: u8,
                    flags: u8,
                    dst_x: u32,
                    dst_y: u32,
                    dst_w: u32,
                    dst_h: u32,
                    enc_w: u32,
                    enc_h: u32,
                    payload_len: u32| {
        let mut hdr = [0u8; VIDEO_FRAME_HEADER_LEN];
        hdr[24..28].copy_from_slice(&640i32.to_be_bytes());
        hdr[28..32].copy_from_slice(&360i32.to_be_bytes());
        hdr[32..36].copy_from_slice(&(640i32 * 4).to_be_bytes());
        hdr[36] = fmt;
        hdr[37] = codec;
        hdr[38] = cs;
        hdr[39] = flags;
        hdr[40..44].copy_from_slice(&dst_x.to_be_bytes());
        hdr[44..48].copy_from_slice(&dst_y.to_be_bytes());
        hdr[48..52].copy_from_slice(&dst_w.to_be_bytes());
        hdr[52..56].copy_from_slice(&dst_h.to_be_bytes());
        hdr[56..60].copy_from_slice(&enc_w.to_be_bytes());
        hdr[60..64].copy_from_slice(&enc_h.to_be_bytes());
        hdr[64..72].copy_from_slice(&0u64.to_be_bytes());
        hdr[72..76].copy_from_slice(&payload_len.to_be_bytes());
        hdr
    };

    // Invalid format, codec, color space, flags, dst rect bounds/overflow,
    // encoded dims exceeding dst rect, empty payload, and oversized payload
    // must all fail BEFORE allocating or reading payload bytes.
    for bad in [
        make_hdr(2, 1, 1, 0, 0, 0, 640, 360, 640, 360, 4),
        make_hdr(1, 0, 1, 0, 0, 0, 640, 360, 640, 360, 4),
        make_hdr(1, 9, 1, 0, 0, 0, 640, 360, 640, 360, 4),
        make_hdr(1, 1, 2, 0, 0, 0, 640, 360, 640, 360, 4),
        make_hdr(1, 1, 1, 0x02, 0, 0, 640, 360, 640, 360, 4),
        // Zero dst dimensions.
        make_hdr(1, 1, 1, 0, 0, 0, 0, 360, 640, 360, 4),
        make_hdr(1, 1, 1, 0, 0, 0, 640, 0, 640, 360, 4),
        // Out-of-bounds dst_x + dst_width or dst_y + dst_height.
        make_hdr(1, 1, 1, 0, 1, 0, 640, 360, 640, 360, 4),
        make_hdr(1, 1, 1, 0, 0, 1, 640, 360, 640, 360, 4),
        make_hdr(1, 1, 1, 0, 400, 0, 241, 128, 240, 128, 4),
        make_hdr(1, 1, 1, 0, 0, 200, 128, 161, 128, 160, 4),
        // u32::MAX overflow on dst_x + dst_width and dst_y + dst_height.
        make_hdr(1, 1, 1, 0, u32::MAX, 0, 128, 128, 128, 128, 4),
        make_hdr(1, 1, 1, 0, 0, u32::MAX, 128, 128, 128, 128, 4),
        make_hdr(1, 1, 1, 0, 128, 0, u32::MAX, 128, 128, 128, 4),
        make_hdr(1, 1, 1, 0, 0, 128, 128, u32::MAX, 128, 128, 4),
        // Encoded dims invalid or exceeding dst rect.
        make_hdr(1, 1, 1, 0, 0, 0, 640, 360, 0, 360, 4),
        make_hdr(1, 1, 1, 0, 0, 0, 640, 360, 641, 360, 4),
        make_hdr(1, 1, 1, 0, 0, 0, 640, 360, 640, 361, 4),
        make_hdr(1, 1, 1, 0, 128, 64, 256, 128, 257, 128, 4),
        make_hdr(1, 1, 1, 0, 128, 64, 256, 128, 256, 129, 4),
        // Invalid payload lengths.
        make_hdr(1, 1, 1, 0, 0, 0, 640, 360, 640, 360, 0),
        make_hdr(
            1,
            1,
            1,
            0,
            0,
            0,
            640,
            360,
            640,
            360,
            (MAX_VIDEO_FRAME_PAYLOAD_BYTES as u32) + 1,
        ),
    ] {
        let mut wire = bad.to_vec();
        wire.extend_from_slice(&[0x55; 8]);
        let mut rdr = wire.as_slice();
        assert!(VideoFrame::framed_read(&mut rdr).is_err());
        assert_eq!(rdr.len(), 8);
    }

    // Write-side validation rejects invalid sub-rect VideoFrames before writing bytes.
    let mut bad_frame = VideoFrame {
        frame_seq: 1,
        client: ClientId(1),
        surface: WlSurfaceId(1),
        metadata: BufferMetadata {
            width: 640,
            height: 360,
            stride: 640 * 4,
            format: BufferFormat::Xrgb8888,
        },
        codec: VideoCodec::Av1,
        color_space: VideoColorSpace::Bt709Full,
        dst_x: 512,
        dst_y: 0,
        dst_width: 256,
        dst_height: 128,
        encoded_width: 256,
        encoded_height: 128,
        is_keyframe: true,
        capture_ts_us: 0,
        payload: vec![0xAA],
    };
    assert!(bad_frame.validate().is_err());
    let mut out = Vec::new();
    assert!(bad_frame.framed_write(&mut out).is_err());
    assert!(out.is_empty());

    bad_frame.dst_x = 0;
    bad_frame.dst_width = 256;
    bad_frame.encoded_width = 300;
    assert!(bad_frame.validate().is_err());
}

#[test]
fn test_band_dict_payload_and_compact_subtile_rect_rejections() {
    let rect8 = TileRect {
        x: 0,
        y: 0,
        w: 8,
        h: 8,
    };
    // BandRepRowDict with dict_id == 0 must be rejected on wire read.
    let mut bad_dict0 = Vec::new();
    0u32.framed_write(&mut bad_dict0).unwrap();
    u8::from(PayloadTag::BandRepRowDictOpaque)
        .framed_write(&mut bad_dict0)
        .unwrap();
    0u32.framed_write(&mut bad_dict0).unwrap();
    bad_dict0.push(0x00);
    assert!(CompressedTile::read_framed(&[rect8], false, &mut bad_dict0.as_slice()).is_err());

    // Relative SubTile exceeding parent width or dy overflow must be rejected on read and write.
    let parent = TileRect {
        x: 128,
        y: 128,
        w: 160,
        h: 160,
    };
    let oob_sub = CompressedTile {
        tile_idx: 0,
        cache_put: None,
        payload: TilePayload::Split(vec![
            SubTile {
                rect: TileRect {
                    x: 128,
                    y: 128,
                    w: 160,
                    h: 80,
                },
                payload: LeafPayload::Solid([1, 2, 3, 0xFF]),
            },
            SubTile {
                rect: TileRect {
                    x: 128,
                    y: 208,
                    w: 161,
                    h: 80,
                },
                payload: LeafPayload::Solid([4, 5, 6, 0xFF]),
            },
        ]),
    };
    assert!(
        oob_sub
            .write_framed(parent, false, &mut Vec::new())
            .is_err()
    );

    // Corrupt wire relative SubTile with dx=200 (exceeds parent.w=160) rejected on read.
    let mut bad_rel = Vec::new();
    0u32.framed_write(&mut bad_rel).unwrap();
    u8::from(PayloadTag::Split)
        .framed_write(&mut bad_rel)
        .unwrap();
    2u8.framed_write(&mut bad_rel).unwrap();
    bad_rel.extend_from_slice(&[200, 0, 15, 15]);
    assert!(CompressedTile::read_framed(&[parent], false, &mut bad_rel.as_slice()).is_err());
}

#[test]
fn test_vec_u8_and_object_bound_invariants() {
    assert!(
        zstd_compress_bound(MAX_OBJECT_UNCOMPRESSED_BYTES) <= MAX_OBJECT_COMPRESSED_BYTES,
        "MAX_OBJECT_COMPRESSED_BYTES ({MAX_OBJECT_COMPRESSED_BYTES}) must cover zstd compress_bound({MAX_OBJECT_UNCOMPRESSED_BYTES}) ({})",
        zstd_compress_bound(MAX_OBJECT_UNCOMPRESSED_BYTES)
    );

    // `Vec::<u8>::framed_read` rejects `MAX_OBJECT_UNCOMPRESSED_BYTES + 1`
    // immediately without draining trailing stream bytes.
    let mut oversized_vec = Vec::new();
    (MAX_OBJECT_UNCOMPRESSED_BYTES + 1)
        .framed_write(&mut oversized_vec)
        .unwrap();
    oversized_vec.extend_from_slice(&[0x5Au8; 16]);
    let mut rdr = oversized_vec.as_slice();
    assert!(Vec::<u8>::framed_read(&mut rdr).is_err());
    assert_eq!(rdr.len(), 16);

    // Truncated `VideoFrame` claiming `MAX_VIDEO_FRAME_PAYLOAD_BYTES` fails
    // cleanly without preallocating the full 16 MiB payload buffer.
    let mut truncated_video = [0u8; VIDEO_FRAME_HEADER_LEN];
    truncated_video[24..28].copy_from_slice(&640i32.to_be_bytes());
    truncated_video[28..32].copy_from_slice(&360i32.to_be_bytes());
    truncated_video[32..36].copy_from_slice(&(640i32 * 4).to_be_bytes());
    truncated_video[36] = u8::from(BufferFormat::Xrgb8888);
    truncated_video[37] = u8::from(VideoCodec::Av1);
    truncated_video[38] = u8::from(VideoColorSpace::Bt709Full);
    truncated_video[40..44].copy_from_slice(&640u32.to_be_bytes());
    truncated_video[44..48].copy_from_slice(&360u32.to_be_bytes());
    truncated_video[48..52].copy_from_slice(&(MAX_VIDEO_FRAME_PAYLOAD_BYTES as u32).to_be_bytes());
    let mut video_wire = truncated_video.to_vec();
    video_wire.extend_from_slice(&[0xAB; 4]);
    assert!(VideoFrame::framed_read(&mut video_wire.as_slice()).is_err());
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_object_compressor_and_decompressor_size_bounds() {
    assert!(
        zstd_safe::compress_bound(MAX_OBJECT_UNCOMPRESSED_BYTES) <= MAX_OBJECT_COMPRESSED_BYTES
    );

    let mut comp = ObjectCompressor::new(1).unwrap();
    let mut decomp = ObjectDecompressor::new().unwrap();

    // Real tiny valid zstd decompression bomb expanding to
    // `MAX_OBJECT_UNCOMPRESSED_BYTES + 1` bytes.
    let bomb_raw = vec![0u8; MAX_OBJECT_UNCOMPRESSED_BYTES + 1];

    // Write-side bounds reject oversized inputs before writing any bytes.
    let mut comp_out = Vec::new();
    assert!(comp.write_framed(&bomb_raw, &mut comp_out).is_err());
    assert!(comp_out.is_empty());

    let mut vec_out = Vec::new();
    assert!(bomb_raw.framed_write(&mut vec_out).is_err());
    assert!(vec_out.is_empty());

    let mut raw_zstd = Compressor::new(1).unwrap();
    let bomb_zstd = raw_zstd.compress(&bomb_raw).unwrap();
    assert!(
        bomb_zstd.len() < 64 * 1024,
        "expected tiny compressed bomb frame, got {} bytes",
        bomb_zstd.len()
    );
    drop(bomb_raw);

    // 1. `uncompressed_size = MAX_OBJECT_UNCOMPRESSED_BYTES + 1` with a real
    // zstd bomb payload must be rejected immediately before reading compressed
    // bytes or growing `output_buf` / `compressed_scratch`.
    let mut bomb_wire = Vec::new();
    (MAX_OBJECT_UNCOMPRESSED_BYTES + 1)
        .framed_write(&mut bomb_wire)
        .unwrap();
    u8::from(CompressionTag::Zstd)
        .framed_write(&mut bomb_wire)
        .unwrap();
    bomb_zstd.len().framed_write(&mut bomb_wire).unwrap();
    bomb_wire.extend_from_slice(&bomb_zstd);
    let mut bomb_rdr = bomb_wire.as_slice();
    assert!(decomp.read_framed_with(&mut bomb_rdr, |_| Ok(())).is_err());
    assert_eq!(bomb_rdr.len(), 4 + bomb_zstd.len());
    assert!(decomp.output_buf.is_empty());
    assert!(decomp.compressed_scratch.is_empty());

    // 2. Crafted `uncompressed_size = u32::MAX` also fails immediately.
    let mut huge_uncomp_wire = Vec::new();
    u32::MAX.framed_write(&mut huge_uncomp_wire).unwrap();
    u8::from(CompressionTag::Zstd)
        .framed_write(&mut huge_uncomp_wire)
        .unwrap();
    huge_uncomp_wire.extend_from_slice(&[0xCC; 12]);
    let mut huge_uncomp_rdr = huge_uncomp_wire.as_slice();
    assert!(
        decomp
            .read_framed_with(&mut huge_uncomp_rdr, |_| Ok(()))
            .is_err()
    );
    assert_eq!(huge_uncomp_rdr.len(), 12);
    assert!(decomp.output_buf.is_empty());
    assert!(decomp.compressed_scratch.is_empty());

    // 3. `compressed_len = MAX_OBJECT_COMPRESSED_BYTES + 1` (and `u32::MAX`)
    // must be rejected immediately before reading payload bytes or allocating
    // `compressed_scratch`.
    for bad_compressed_len in [MAX_OBJECT_COMPRESSED_BYTES + 1, u32::MAX as usize] {
        let mut oversized_comp_wire = Vec::new();
        (MAX_RAW_OBJECT_BYTES + 128)
            .framed_write(&mut oversized_comp_wire)
            .unwrap();
        u8::from(CompressionTag::Zstd)
            .framed_write(&mut oversized_comp_wire)
            .unwrap();
        bad_compressed_len
            .framed_write(&mut oversized_comp_wire)
            .unwrap();
        oversized_comp_wire.extend_from_slice(&[0xDD; 16]);
        let mut comp_rdr = oversized_comp_wire.as_slice();
        assert!(decomp.read_framed_with(&mut comp_rdr, |_| Ok(())).is_err());
        assert_eq!(comp_rdr.len(), 16);
        assert!(decomp.compressed_scratch.is_empty());
        assert!(decomp.output_buf.is_empty());
    }

    // 4. Normal payload still round-trips and reuses high-water `output_buf`.
    let normal: Vec<u8> = (0..16_384).map(|i| ((i * 13 + 7) & 0xFF) as u8).collect();
    let mut normal_wire = Vec::new();
    comp.write_framed(&normal, &mut normal_wire).unwrap();
    let decoded = decomp
        .read_framed_with(&mut normal_wire.as_slice(), |s| Ok(s.to_vec()))
        .unwrap();
    assert_eq!(decoded, normal);
    assert_eq!(decomp.output_buf.len(), normal.len());
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_object_compressor_and_decompressor_shrink_oversized_scratch() {
    let mut comp = ObjectCompressor::new(1).unwrap();
    let mut decomp = ObjectDecompressor::new().unwrap();

    // 4 MiB payload (> MAX_RETAINED_OBJECT_BUF_BYTES) grows scratch buffers
    // transiently, then shrinks all three buffers back to <= 256 KiB.
    let large: Vec<u8> = (0usize..(4 * 1024 * 1024))
        .map(|i| ((i.wrapping_mul(31) ^ (i >> 9)) & 0xFF) as u8)
        .collect();
    let mut wire = Vec::new();
    comp.write_framed(&large, &mut wire).unwrap();
    assert!(
        comp.zstd_scratch.capacity() <= MAX_RETAINED_OBJECT_BUF_BYTES,
        "zstd_scratch retained {} > {MAX_RETAINED_OBJECT_BUF_BYTES}",
        comp.zstd_scratch.capacity()
    );

    let decoded = decomp
        .read_framed_with(&mut wire.as_slice(), |s| Ok(s.to_vec()))
        .unwrap();
    assert_eq!(decoded, large);
    assert!(
        decomp.compressed_scratch.capacity() <= MAX_RETAINED_OBJECT_BUF_BYTES,
        "compressed_scratch retained {} > {MAX_RETAINED_OBJECT_BUF_BYTES}",
        decomp.compressed_scratch.capacity()
    );
    assert!(
        decomp.output_buf.capacity() <= MAX_RETAINED_OBJECT_BUF_BYTES,
        "output_buf retained {} > {MAX_RETAINED_OBJECT_BUF_BYTES}",
        decomp.output_buf.capacity()
    );

    // Follow-up small object still works cleanly with bounded buffers.
    let small = vec![0x7Au8; 8192];
    let mut small_wire = Vec::new();
    comp.write_framed(&small, &mut small_wire).unwrap();
    let decoded_small = decomp
        .read_framed_with(&mut small_wire.as_slice(), |s| Ok(s.to_vec()))
        .unwrap();
    assert_eq!(decoded_small, small);
    assert!(comp.zstd_scratch.capacity() <= MAX_RETAINED_OBJECT_BUF_BYTES);
    assert!(decomp.compressed_scratch.capacity() <= MAX_RETAINED_OBJECT_BUF_BYTES);
    assert!(decomp.output_buf.capacity() <= MAX_RETAINED_OBJECT_BUF_BYTES);
}

#[test]
fn test_raw_buffer_wire_byte_budget_and_receiver_interleave_cap() {
    assert_eq!(max_frame_wire_bytes(0, 0), 4 * 1024 * 1024);
    assert_eq!(
        max_frame_wire_bytes(1920, 1080),
        2 * 1920 * 1080 * 4 + 4 * 1024 * 1024
    );
    assert_eq!(max_frame_wire_bytes(16_384, 16_384), MAX_FRAME_WIRE_BYTES);

    // Receiver enforces `MAX_INTERLEAVED_OBJECTS_PER_RAW_BUFFER` even if a
    // malicious sender emits unlimited `InterleavedObject` markers before tile 0.
    let rect = TileRect {
        x: 0,
        y: 0,
        w: 8,
        h: 8,
    };
    let header = RawBufferHeader {
        frame_seq: 1,
        client: ClientId(1),
        surface: WlSurfaceId(1),
        metadata: BufferMetadata {
            width: 8,
            height: 8,
            stride: 32,
            format: BufferFormat::Xrgb8888,
        },
        incremental: false,
        copy_rects: Vec::new(),
        reset_tile_cache: None,
        dict_ops: Vec::new(),
        cache_seq: 0,
        tile_rects: vec![rect],
    };
    let mut wire = Vec::new();
    header.framed_write(&mut wire).unwrap();
    for i in 0..=(MAX_INTERLEAVED_OBJECTS_PER_RAW_BUFFER as u32) {
        TileStreamMarker::InterleavedObject
            .framed_write(&mut wire)
            .unwrap();
        i.framed_write(&mut wire).unwrap();
    }
    let mut seen = 0usize;
    let mut rx_opt = None;
    let res = CompressedTileStream::read_from_stream_with_interleave(
        &mut wire.as_slice(),
        |stream| {
            rx_opt = Some(stream.tiles);
            Ok(())
        },
        |stream| {
            let _ = u32::framed_read(stream)?;
            seen += 1;
            Ok(())
        },
    );
    assert!(res.is_err());
    assert_eq!(seen, MAX_INTERLEAVED_OBJECTS_PER_RAW_BUFFER);
    let items: Vec<Result<CompressedTile>> = rx_opt.unwrap().into_iter().collect();
    assert_eq!(items.len(), 1);
    assert!(items[0].is_err());
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_raw_buffer_wire_byte_budget_rejects_oversized_tile_stream() {
    let rect = TileRect {
        x: 0,
        y: 0,
        w: 256,
        h: 256,
    };
    let budget = max_frame_wire_bytes(256, 256);
    assert_eq!(budget, 2 * 256 * 256 * 4 + 4 * 1024 * 1024);
    let per_tile_bytes = 384 * 1024;
    let n_tiles = budget / per_tile_bytes + 2;
    let header = RawBufferHeader {
        frame_seq: 7,
        client: ClientId(1),
        surface: WlSurfaceId(1),
        metadata: BufferMetadata {
            width: 256,
            height: 256,
            stride: 256 * 4,
            format: BufferFormat::Xrgb8888,
        },
        incremental: false,
        copy_rects: Vec::new(),
        reset_tile_cache: None,
        dict_ops: Vec::new(),
        cache_seq: 0,
        tile_rects: vec![rect; n_tiles],
    };
    let mut wire = Vec::new();
    header.framed_write(&mut wire).unwrap();
    for idx in 0..n_tiles {
        TileStreamMarker::Tile.framed_write(&mut wire).unwrap();
        let tile = CompressedTile {
            tile_idx: idx as u32,
            cache_put: None,
            payload: TilePayload::Leaf(LeafPayload::Jpeg {
                quality: DEFAULT_JPEG_QUALITY,
                data: vec![0xD8; per_tile_bytes],
                alpha: AlphaChannel::Omitted,
            }),
        };
        tile.write_framed(rect, false, &mut wire).unwrap();
    }
    let mut rx_opt = None;
    let res = CompressedTileStream::read_from_stream(&mut wire.as_slice(), |stream| {
        rx_opt = Some(stream.tiles);
        Ok(())
    });
    assert!(res.is_err());
    let items: Vec<Result<CompressedTile>> = rx_opt.unwrap().into_iter().collect();
    assert!(items.last().is_some_and(Result::is_err));
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_raw_buffer_bounded_tile_channel_backpressure() {
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;
    use std::sync::atomic::Ordering;
    use std::thread;
    use std::time::Duration;

    let rect = TileRect {
        x: 0,
        y: 0,
        w: 8,
        h: 8,
    };
    let n_tiles = 12usize;
    let header = RawBufferHeader {
        frame_seq: 11,
        client: ClientId(1),
        surface: WlSurfaceId(1),
        metadata: BufferMetadata {
            width: 8,
            height: 8,
            stride: 32,
            format: BufferFormat::Xrgb8888,
        },
        incremental: false,
        copy_rects: Vec::new(),
        reset_tile_cache: None,
        dict_ops: Vec::new(),
        cache_seq: 0,
        tile_rects: vec![rect; n_tiles],
    };
    let mut wire = Vec::new();
    header.framed_write(&mut wire).unwrap();
    for idx in 0..n_tiles {
        TileStreamMarker::Tile.framed_write(&mut wire).unwrap();
        let tile = CompressedTile {
            tile_idx: idx as u32,
            cache_put: None,
            payload: TilePayload::Leaf(LeafPayload::Solid([idx as u8, 1, 2, 0xFF])),
        };
        tile.write_framed(rect, false, &mut wire).unwrap();
    }

    let (stream_tx, stream_rx) = crossbeam_channel::bounded(1);
    let done = Arc::new(AtomicBool::new(false));
    let done_bg = Arc::clone(&done);
    let producer = thread::spawn(move || {
        let outcome = CompressedTileStream::read_from_stream_with_interleave_and_complete(
            &mut wire.as_slice(),
            Some(4),
            |stream| {
                stream_tx.send(stream).unwrap();
                Ok(())
            },
            |_| bail!("unexpected interleaved object"),
            || {},
        )
        .unwrap();
        assert_eq!(outcome, TileStreamReadOutcome::Completed);
        done_bg.store(true, Ordering::Release);
    });

    let stream = stream_rx.recv().unwrap();
    // Bounded channel capacity is 4, so the 12-tile producer must block until we
    // begin draining tiles.
    thread::sleep(Duration::from_millis(30));
    assert!(!done.load(Ordering::Acquire));

    let received: Vec<CompressedTile> = stream
        .tiles
        .into_iter()
        .collect::<Result<Vec<_>>>()
        .unwrap();
    assert_eq!(received.len(), n_tiles);
    producer.join().unwrap();
    assert!(done.load(Ordering::Acquire));
}

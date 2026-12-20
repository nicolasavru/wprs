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

use std::str::FromStr;

use super::*;

#[test]
fn frame_spec_and_header_wire_bytes_roundtrip() {
    let spec = FrameSpec::tight(1920, 1080, BufferFormat::Xrgb8888).unwrap();
    let meta = spec.metadata().unwrap();
    assert_eq!(spec.byte_len().unwrap(), 1920 * 1080 * 4);
    assert!(FrameSpec::tight(0, 100, BufferFormat::Argb8888).is_err());

    let hdr = RawBufferHeader {
        frame_seq: 42,
        client: 1,
        surface: 7,
        metadata: meta,
        incremental: true,
        copy_rects: Vec::new(),
        reset_tile_cache: None,
        dict_ops: Vec::new(),
        cache_seq: 9,
        tile_rects: vec![TileRect {
            x: 0,
            y: 0,
            w: 128,
            h: 128,
        }],
    };
    let mut wire = Vec::new();
    hdr.framed_write(&mut wire).unwrap();
    assert_eq!(wire.len() as u64, header_wire_bytes(&hdr));
    let decoded = RawBufferHeader::framed_read(&mut wire.as_slice()).unwrap();
    assert_eq!(decoded, hdr);
}

#[cfg(all(any(feature = "encode", feature = "decode"), not(miri)))]
#[test]
fn zstd_compress_bound_matches_libzstd_exact() {
    for &size in &[
        0usize,
        1,
        63,
        64,
        255,
        256,
        512,
        4096,
        65_536,
        (128 << 10) - 1,
        128 << 10,
        (128 << 10) + 1,
        196_608,
        1_048_576,
        64 * 1024 * 1024,
    ] {
        assert_eq!(
            zstd_compress_bound(size),
            zstd::zstd_safe::compress_bound(size),
            "mismatch at src_size={size}"
        );
    }
}

#[test]
fn zstd_compress_bound_monotonic_on_small_sizes() {
    assert!(zstd_compress_bound(0) >= 64);
    assert!(zstd_compress_bound(196_608) > 196_608);
}

fn write_u24<W: Write>(val: u32, stream: &mut W) -> Result<()> {
    assert!(val <= 0x00FF_FFFF, "u24 value {val:#010x} exceeds 24 bits");
    write_fixed::<3, _>(stream, |cur| cur.put_uint(u64::from(val), 3))
}

#[cfg(target_pointer_width = "64")]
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
                frame_seq: 123_456_789,
                client: 42,
                surface: 99,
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

    // Valid fixed prefix helper for negative header tests (`640x480` Xrgb).
    let make_header_prefix = |w: i32, h: i32, stride: i32, fmt: u8, inc: u8, n_tiles: u32| {
        let mut buf = [0u8; RAW_BUFFER_HEADER_LEN];
        buf[24..28].copy_from_slice(&w.to_be_bytes());
        buf[28..32].copy_from_slice(&h.to_be_bytes());
        buf[32..36].copy_from_slice(&stride.to_be_bytes());
        buf[36] = fmt;
        buf[37] = inc;
        buf[38..42].copy_from_slice(&n_tiles.to_be_bytes());
        buf
    };

    // Invalid BufferFormat, incremental tag, invalid metadata, and excessive
    // tile count (`> width * height` or `> MAX_FRAME_TILES`) must fail
    // before reading/allocating tile rects.
    assert!(
        RawBufferHeader::framed_read(
            &mut make_header_prefix(640, 480, 640 * 4, 9, 0, 0).as_slice()
        )
        .is_err()
    );
    assert!(
        RawBufferHeader::framed_read(
            &mut make_header_prefix(640, 480, 640 * 4, 1, 2, 0).as_slice()
        )
        .is_err()
    );
    assert!(
        RawBufferHeader::framed_read(&mut make_header_prefix(0, 480, 640 * 4, 1, 0, 0).as_slice())
            .is_err()
    );
    // Excessive tile count (`> width * height` or `> MAX_FRAME_TILES`) must
    // fail BEFORE reading or allocating any `TileRect`s.
    let unit_rect = TileRect {
        x: 0,
        y: 0,
        w: 1,
        h: 1,
    };
    let mut too_many_for_2x2 = make_header_prefix(2, 2, 8, 1, 1, 5).to_vec();
    for _ in 0..5 {
        unit_rect
            .write_framed_compact(&mut too_many_for_2x2)
            .unwrap();
    }
    let mut rdr = too_many_for_2x2.as_slice();
    assert!(RawBufferHeader::framed_read(&mut rdr).is_err());
    assert_eq!(rdr.len(), 5 * TILE_RECT_COMPACT_LEN);

    let mut too_many_global =
        make_header_prefix(3840, 2160, 3840 * 4, 1, 1, MAX_FRAME_TILES as u32 + 1).to_vec();
    unit_rect
        .write_framed_compact(&mut too_many_global)
        .unwrap();
    let mut rdr = too_many_global.as_slice();
    assert!(RawBufferHeader::framed_read(&mut rdr).is_err());
    assert_eq!(rdr.len(), TILE_RECT_COMPACT_LEN);

    let bad_count_hdr = RawBufferHeader {
        frame_seq: 1,
        client: 42,
        surface: 99,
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
        tile_rects: vec![unit_rect; 5],
    };
    assert!(bad_count_hdr.framed_write(&mut Vec::new()).is_err());

    assert!(
        RawBufferHeader::framed_read(
            &mut make_header_prefix(3840, 2160, 3840 * 4, 1, 1, u32::MAX).as_slice()
        )
        .is_err()
    );

    // Out-of-bounds TileRect in header must fail immediately on write and read.
    let oob_rect_hdr = RawBufferHeader {
        frame_seq: 1,
        client: 42,
        surface: 99,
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
    let mut oob_hdr = make_header_prefix(64, 64, 64 * 4, 1, 1, 1).to_vec();
    TileRect {
        x: 32,
        y: 0,
        w: 33,
        h: 64,
    }
    .write_framed_compact(&mut oob_hdr)
    .unwrap();
    assert!(RawBufferHeader::framed_read(&mut oob_hdr.as_slice()).is_err());

    // Roundtrip all TilePayload variants across Xrgb8888 and Argb8888.
    let rect = TileRect {
        x: 16,
        y: 32,
        w: 4,
        h: 3,
    };
    let tile_rects = [rect];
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
                quality: JpegQuality::DEFAULT,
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
                CompressedTile::read_framed(&tile_rects, has_alpha, &mut wire.as_slice()).unwrap();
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
                quality: JpegQuality::DEFAULT,
                data: vec![0xFF, 0xD8, 0xAA, 0xFF, 0xD9],
                alpha: AlphaChannel::Constant(0x80),
            }),
        },
        CompressedTile {
            tile_idx: 0,
            cache_put: None,
            payload: TilePayload::Leaf(LeafPayload::Jpeg {
                quality: JpegQuality::new(85).unwrap(),
                data: vec![0xFF, 0xD8, 0xBB, 0xFF, 0xD9],
                alpha: AlphaChannel::Uncompressed(vec![0x42; 12]),
            }),
        },
        CompressedTile {
            tile_idx: 0,
            cache_put: None,
            payload: TilePayload::Leaf(LeafPayload::Jpeg {
                quality: JpegQuality::new(70).unwrap(),
                data: vec![0xFF, 0xD8, 0xCC, 0xFF, 0xD9],
                alpha: AlphaChannel::Zstd(vec![7, 8, 9]),
            }),
        },
    ];
    for tile in &translucent_tiles {
        let mut wire = Vec::new();
        tile.write_framed(rect, true, &mut wire).unwrap();
        let decoded = CompressedTile::read_framed(&tile_rects, true, &mut wire.as_slice()).unwrap();
        assert_eq!(&decoded, tile);
        // Translucent payloads must fail on Xrgb8888 (both write and read).
        assert!(tile.write_framed(rect, false, &mut Vec::new()).is_err());
        assert!(CompressedTile::read_framed(&tile_rects, false, &mut wire.as_slice()).is_err());
    }

    // Out-of-range `tile_idx` must fail before reading payload.
    let mut oob_idx_wire = Vec::new();
    1u32.framed_write(&mut oob_idx_wire).unwrap();
    assert!(CompressedTile::read_framed(&tile_rects, true, &mut oob_idx_wire.as_slice()).is_err());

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
    1u8.framed_write(&mut oversized_zstd).unwrap(); // EncodedBytes::Zstd
    (max_zstd + 1).framed_write(&mut oversized_zstd).unwrap();
    let header_end = oversized_zstd.len();
    oversized_zstd.resize(header_end + max_zstd + 1, 0xAB);
    let mut rdr = oversized_zstd.as_slice();
    assert!(CompressedTile::read_framed(&tile_rects, false, &mut rdr).is_err());
    assert_eq!(rdr.len(), max_zstd + 1);

    // Wrong uncompressed length on AosZstd color must fail before allocating.
    let mut wrong_raw_len = Vec::new();
    0u32.framed_write(&mut wrong_raw_len).unwrap();
    u8::from(PayloadTag::AosOpaque)
        .framed_write(&mut wrong_raw_len)
        .unwrap();
    wrong_raw_len.push(0);
    0u8.framed_write(&mut wrong_raw_len).unwrap();
    u32::MAX.framed_write(&mut wrong_raw_len).unwrap();
    assert!(
        CompressedTile::read_framed(&tile_rects, false, &mut wrong_raw_len.as_slice()).is_err()
    );

    // Invalid palette count tag `255` (`257` colors) must fail.
    let mut bad_pal_count = Vec::new();
    0u32.framed_write(&mut bad_pal_count).unwrap();
    u8::from(PayloadTag::PaletteOpaque)
        .framed_write(&mut bad_pal_count)
        .unwrap();
    bad_pal_count.push(255);
    assert!(
        CompressedTile::read_framed(&tile_rects, false, &mut bad_pal_count.as_slice()).is_err()
    );

    // Malformed BandRepRow wire payloads must fail cleanly without panicking.
    // 1. Bit 0 set in `is_rep`.
    let mut bad_brr_bit0 = Vec::new();
    0u32.framed_write(&mut bad_brr_bit0).unwrap();
    u8::from(PayloadTag::BandRepRowOpaque)
        .framed_write(&mut bad_brr_bit0)
        .unwrap();
    bad_brr_bit0.push(0x01);
    assert!(CompressedTile::read_framed(&tile_rects, false, &mut bad_brr_bit0.as_slice()).is_err());

    // 2. Trailing unused bit set in `is_rep` for `h = 3` (only bits 1..3 valid).
    let mut bad_brr_trail = Vec::new();
    0u32.framed_write(&mut bad_brr_trail).unwrap();
    u8::from(PayloadTag::BandRepRowOpaque)
        .framed_write(&mut bad_brr_trail)
        .unwrap();
    bad_brr_trail.push(0x08);
    assert!(
        CompressedTile::read_framed(&tile_rects, false, &mut bad_brr_trail.as_slice()).is_err()
    );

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
    assert!(CompressedTile::read_framed(&tile_rects, false, &mut bad_brr_len.as_slice()).is_err());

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
    assert!(CompressedTile::read_framed(&tile_rects, false, &mut bad_sr_small.as_slice()).is_err());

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
    assert!(CompressedTile::read_framed(&tile_rects, true, &mut bad_tag.as_slice()).is_err());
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
        frame_seq: 1,
        client: 7,
        surface: 11,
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

    // `StreamingCompressedTiles::uncompressed_size` accounts for exact
    // `tile_rects` pixel area and `BufferFormat` channel count.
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
        frame_seq: 2,
        client: 7,
        surface: 11,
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
                    quality: JpegQuality::DEFAULT,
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
                    quality: JpegQuality::new(85).unwrap(),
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
                    quality: JpegQuality::new(70).unwrap(),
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
            quality: JpegQuality::DEFAULT,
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
fn test_copy_rects_framing_and_malformed_bounds() {
    let meta = BufferMetadata {
        width: 1920,
        height: 1080,
        stride: 1920 * 4,
        format: BufferFormat::Xrgb8888,
    };

    // Roundtrip vertical, horizontal, 2D diagonal, and multi-pane (up to MAX_COPY_RECTS)
    // CopyRects, both with and without dirty tiles.
    let vertical_up = CopyRect {
        src_x: 0,
        src_y: 116,
        dst_x: 0,
        dst_y: 80,
        w: 1920,
        h: 964,
    };
    let vertical_down = CopyRect {
        src_x: 300,
        src_y: 60,
        dst_x: 300,
        dst_y: 180,
        w: 1608,
        h: 880,
    };
    let horiz_left = CopyRect {
        src_x: 128,
        src_y: 40,
        dst_x: 0,
        dst_y: 40,
        w: 1792,
        h: 1000,
    };
    let diagonal = CopyRect {
        src_x: 200,
        src_y: 150,
        dst_x: 104,
        dst_y: 86,
        w: 1200,
        h: 700,
    };
    let four_panes = vec![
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
            h: 500,
        },
        CopyRect {
            src_x: 1000,
            src_y: 600,
            dst_x: 1100,
            dst_y: 650,
            w: 700,
            h: 400,
        },
    ];

    assert!(vertical_up.is_pure_vertical());
    assert!(!vertical_up.is_pure_horizontal());
    assert_eq!(vertical_up.dx(), 0);
    assert_eq!(vertical_up.dy(), -36);
    assert!(horiz_left.is_pure_horizontal());
    assert!(!horiz_left.is_pure_vertical());
    assert_eq!(horiz_left.dx(), -128);
    assert_eq!(horiz_left.dy(), 0);
    assert!(!diagonal.is_pure_vertical());
    assert!(!diagonal.is_pure_horizontal());
    assert_eq!(diagonal.dx(), -96);
    assert_eq!(diagonal.dy(), -64);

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

    for (rects, tiles) in [
        (vec![vertical_up], vec![]),
        (
            vec![vertical_up],
            vec![TileRect {
                x: 0,
                y: 1024,
                w: 256,
                h: 56,
            }],
        ),
        (vec![vertical_down], vec![]),
        (vec![horiz_left], vec![]),
        (vec![diagonal], vec![]),
        (four_panes, vec![]),
        (max_panes, vec![]),
    ] {
        validate_copy_rects(&rects, 1920, 1080).unwrap();
        for &cr in &rects {
            let dst = cr.dst_rect();
            assert_eq!(
                cr.dst_damage_rect(),
                DamageRect::new(dst.x as i32, dst.y as i32, dst.w as i32, dst.h as i32)
            );
        }
        let hdr = RawBufferHeader {
            frame_seq: 77,
            client: 5,
            surface: 9,
            metadata: meta,
            incremental: true,
            copy_rects: rects.clone(),
            reset_tile_cache: None,
            dict_ops: Vec::new(),
            cache_seq: 0,
            tile_rects: tiles.clone(),
        };
        let mut wire = Vec::new();
        hdr.framed_write(&mut wire).unwrap();
        assert_eq!(
            wire.len(),
            RAW_BUFFER_HEADER_LEN
                + 1
                + rects.len() * COPY_RECT_LEN
                + tiles.len() * TILE_RECT_COMPACT_LEN
        );
        assert_eq!(wire[37], HEADER_FLAG_INCREMENTAL | HEADER_FLAG_COPY_RECTS);
        let decoded = RawBufferHeader::framed_read(&mut wire.as_slice()).unwrap();
        assert_eq!(decoded, hdr);
    }

    // Non-copy header adds zero wire bytes (still 42 B fixed prefix).
    let plain_hdr = RawBufferHeader {
        frame_seq: 78,
        client: 5,
        surface: 9,
        metadata: meta,
        incremental: true,
        copy_rects: Vec::new(),
        reset_tile_cache: None,
        dict_ops: Vec::new(),
        cache_seq: 0,
        tile_rects: vec![],
    };
    let mut plain_wire = Vec::new();
    plain_hdr.framed_write(&mut plain_wire).unwrap();
    assert_eq!(plain_wire.len(), RAW_BUFFER_HEADER_LEN);

    // Non-incremental header with `copy_rects` must fail on write AND read.
    let valid_cr = CopyRect {
        src_x: 0,
        src_y: 16,
        dst_x: 0,
        dst_y: 0,
        w: 640,
        h: 464,
    };
    let bad_non_inc = RawBufferHeader {
        frame_seq: 1,
        client: 1,
        surface: 1,
        metadata: meta,
        incremental: false,
        copy_rects: vec![valid_cr],
        reset_tile_cache: None,
        dict_ops: Vec::new(),
        cache_seq: 0,
        tile_rects: vec![],
    };
    assert!(bad_non_inc.framed_write(&mut Vec::new()).is_err());

    // Malformed CopyRect bounds: zero displacement, zero w/h, out-of-bounds src/dst,
    // and u32::MAX arithmetic overflows.
    let bad_rects = [
        CopyRect {
            src_x: 10,
            src_y: 20,
            dst_x: 10,
            dst_y: 20,
            w: 640,
            h: 480,
        },
        CopyRect {
            src_x: 0,
            src_y: 10,
            dst_x: 0,
            dst_y: 0,
            w: 0,
            h: 480,
        },
        CopyRect {
            src_x: 0,
            src_y: 10,
            dst_x: 0,
            dst_y: 0,
            w: 640,
            h: 0,
        },
        CopyRect {
            src_x: 1900,
            src_y: 0,
            dst_x: 0,
            dst_y: 0,
            w: 21,
            h: 480,
        },
        CopyRect {
            src_x: 0,
            src_y: 0,
            dst_x: 1900,
            dst_y: 0,
            w: 21,
            h: 480,
        },
        CopyRect {
            src_x: 0,
            src_y: 1000,
            dst_x: 0,
            dst_y: 0,
            w: 640,
            h: 81,
        },
        CopyRect {
            src_x: 0,
            src_y: 0,
            dst_x: 0,
            dst_y: 1000,
            w: 640,
            h: 81,
        },
        CopyRect {
            src_x: u32::MAX,
            src_y: 0,
            dst_x: 0,
            dst_y: 0,
            w: 1,
            h: 480,
        },
        CopyRect {
            src_x: 0,
            src_y: u32::MAX,
            dst_x: 0,
            dst_y: 0,
            w: 640,
            h: 1,
        },
        CopyRect {
            src_x: 0,
            src_y: 0,
            dst_x: u32::MAX,
            dst_y: 0,
            w: 1,
            h: 480,
        },
        CopyRect {
            src_x: 0,
            src_y: 0,
            dst_x: 0,
            dst_y: u32::MAX,
            w: 640,
            h: 1,
        },
    ];

    let make_raw_prefix = |w: i32, h: i32, flags: u8| {
        let mut wire = [0u8; RAW_BUFFER_HEADER_LEN].to_vec();
        wire[24..28].copy_from_slice(&w.to_be_bytes());
        wire[28..32].copy_from_slice(&h.to_be_bytes());
        wire[32..36].copy_from_slice(&(w * 4).to_be_bytes());
        wire[36] = 1; // Xrgb8888
        wire[37] = flags;
        wire[38..42].copy_from_slice(&0u32.to_be_bytes());
        wire
    };

    for bad_cr in bad_rects {
        assert!(bad_cr.validate_in_bounds(1920, 1080).is_err());
        let mut wire =
            make_raw_prefix(1920, 1080, HEADER_FLAG_INCREMENTAL | HEADER_FLAG_COPY_RECTS);
        wire.push(1);
        bad_cr.write_framed(&mut wire).unwrap();
        assert!(
            RawBufferHeader::framed_read(&mut wire.as_slice()).is_err(),
            "expected error for malformed CopyRect {bad_cr:?}"
        );
    }

    // Overlapping dst rects, dst/src aliasing, and overlapping footprints must fail
    // on both write and read!
    let bad_pairs = [
        // Direct dst overlap
        vec![
            CopyRect {
                src_x: 0,
                src_y: 64,
                dst_x: 0,
                dst_y: 0,
                w: 500,
                h: 400,
            },
            CopyRect {
                src_x: 400,
                src_y: 64,
                dst_x: 400,
                dst_y: 0,
                w: 500,
                h: 400,
            },
        ],
        // Disjoint dsts, but cr0.dst overlaps cr1.src (aliasing!)
        vec![
            CopyRect {
                src_x: 0,
                src_y: 0,
                dst_x: 400,
                dst_y: 0,
                w: 300,
                h: 300,
            },
            CopyRect {
                src_x: 400,
                src_y: 0,
                dst_x: 800,
                dst_y: 0,
                w: 300,
                h: 300,
            },
        ],
        // Disjoint src/dst rects, but bounding-box footprints overlap
        vec![
            CopyRect {
                src_x: 0,
                src_y: 0,
                dst_x: 600,
                dst_y: 600,
                w: 200,
                h: 200,
            },
            CopyRect {
                src_x: 600,
                src_y: 0,
                dst_x: 0,
                dst_y: 600,
                w: 200,
                h: 200,
            },
        ],
    ];
    for pair in bad_pairs {
        assert!(validate_copy_rects(&pair, 1920, 1080).is_err());
        let bad_hdr = RawBufferHeader {
            frame_seq: 2,
            client: 1,
            surface: 1,
            metadata: meta,
            incremental: true,
            copy_rects: pair.clone(),
            reset_tile_cache: None,
            dict_ops: Vec::new(),
            cache_seq: 0,
            tile_rects: vec![],
        };
        assert!(bad_hdr.framed_write(&mut Vec::new()).is_err());
        let mut wire =
            make_raw_prefix(1920, 1080, HEADER_FLAG_INCREMENTAL | HEADER_FLAG_COPY_RECTS);
        wire.push(pair.len() as u8);
        for cr in pair {
            cr.write_framed(&mut wire).unwrap();
        }
        assert!(RawBufferHeader::framed_read(&mut wire.as_slice()).is_err());
    }

    // Count == 0 and count > MAX_COPY_RECTS must fail on write (count > MAX) and read.
    let too_many_panes: Vec<CopyRect> = (0..=MAX_COPY_RECTS)
        .map(|i| {
            let x = (i as u32) * 100;
            CopyRect {
                src_x: x,
                src_y: 0,
                dst_x: x,
                dst_y: 10,
                w: 50,
                h: 50,
            }
        })
        .collect();
    assert!(validate_copy_rects(&too_many_panes, 1920, 1080).is_err());
    for bad_count in [0u8, (MAX_COPY_RECTS + 1) as u8, 255u8] {
        let mut wire =
            make_raw_prefix(1920, 1080, HEADER_FLAG_INCREMENTAL | HEADER_FLAG_COPY_RECTS);
        wire.push(bad_count);
        for _ in 0..bad_count.min(6) {
            valid_cr.write_framed(&mut wire).unwrap();
        }
        assert!(RawBufferHeader::framed_read(&mut wire.as_slice()).is_err());
    }

    // Invalid flags (`0x02` = non-incremental + copy_rects, `0x20`/`0x40` = reserved bits)
    // and truncated payload must fail cleanly.
    for bad_flag in [HEADER_FLAG_COPY_RECTS, 0x20, 0x40, 0xFF] {
        let mut wire = make_raw_prefix(640, 480, bad_flag);
        wire.push(1);
        valid_cr.write_framed(&mut wire).unwrap();
        assert!(RawBufferHeader::framed_read(&mut wire.as_slice()).is_err());
    }
    let mut truncated = make_raw_prefix(640, 480, HEADER_FLAG_INCREMENTAL | HEADER_FLAG_COPY_RECTS);
    truncated.push(1);
    truncated.extend_from_slice(&[0u8; 10]);
    assert!(RawBufferHeader::framed_read(&mut truncated.as_slice()).is_err());
}

#[test]
fn test_tile_cache_framing_and_malformed_bounds() {
    // 0. `TileCacheConfig` constructors, validation, clamping, and derived bounds.
    assert!(!TileCacheConfig::DISABLED.is_enabled());
    assert_eq!(TileCacheConfig::DISABLED.slot_id_limit(), 0);
    assert_eq!(TileCacheConfig::DISABLED.small_budget_bytes(), 0);
    assert!(TileCacheConfig::DISABLED.validate().is_ok());
    assert!(TileCacheConfig::DEFAULT.is_enabled());
    assert_eq!(
        TileCacheConfig::DEFAULT.l2_budget_bytes as usize,
        DEFAULT_TILE_CACHE_L2_BYTES
    );
    assert_eq!(TileCacheConfig::DEFAULT.max_slots, 131_072);
    assert_eq!(
        TileCacheConfig::DEFAULT.slot_id_limit(),
        131_072 + MAX_FRAME_CACHE_PUTS
    );
    assert_eq!(TileCacheConfig::from_l2_bytes(0), TileCacheConfig::DISABLED);
    assert_eq!(
        TileCacheConfig::from_l2_bytes(usize::MAX).l2_budget_bytes as usize,
        MAX_TILE_CACHE_L2_BYTES
    );
    assert_eq!(
        TileCacheConfig::from_l2_bytes(usize::MAX).max_slots as usize,
        MAX_TILE_CACHE_SLOTS
    );
    assert_eq!(
        TileCacheConfig {
            l2_budget_bytes: u32::MAX,
            max_slots: u32::MAX,
        }
        .clamped(),
        TileCacheConfig {
            l2_budget_bytes: MAX_TILE_CACHE_L2_BYTES as u32,
            max_slots: MAX_TILE_CACHE_SLOTS as u32,
        }
    );
    assert_eq!(
        TileCacheConfig {
            l2_budget_bytes: 0,
            max_slots: 128,
        }
        .clamped(),
        TileCacheConfig::DISABLED
    );
    assert_eq!(
        TileCacheConfig {
            l2_budget_bytes: 1024,
            max_slots: 0,
        }
        .clamped(),
        TileCacheConfig::DISABLED
    );
    for bad_cfg in [
        TileCacheConfig {
            l2_budget_bytes: 0,
            max_slots: 1,
        },
        TileCacheConfig {
            l2_budget_bytes: 1024,
            max_slots: 0,
        },
        TileCacheConfig {
            l2_budget_bytes: MAX_TILE_CACHE_L2_BYTES as u32 + 1,
            max_slots: 64,
        },
        TileCacheConfig {
            l2_budget_bytes: 1024,
            max_slots: MAX_TILE_CACHE_SLOTS as u32 + 1,
        },
    ] {
        assert!(bad_cfg.validate().is_err());
    }

    let meta = BufferMetadata {
        width: 512,
        height: 512,
        stride: 512 * 4,
        format: BufferFormat::Argb8888,
    };
    let rect_256 = TileRect {
        x: 0,
        y: 0,
        w: 256,
        h: 256,
    };
    let rect_128 = TileRect {
        x: 256,
        y: 0,
        w: 128,
        h: 128,
    };

    // 1. Header roundtrip with `reset_tile_cache: Some(cfg)` (enabled & disabled).
    for cfg in [
        TileCacheConfig::DEFAULT,
        TileCacheConfig::DISABLED,
        TileCacheConfig::new(16 * 1024 * 1024, 8192).unwrap(),
    ] {
        let reset_hdr = RawBufferHeader {
            frame_seq: 1,
            client: 2,
            surface: 3,
            metadata: meta,
            incremental: false,
            copy_rects: Vec::new(),
            reset_tile_cache: Some(cfg),
            dict_ops: Vec::new(),
            cache_seq: 0,
            tile_rects: vec![rect_256],
        };
        let mut wire = Vec::new();
        reset_hdr.framed_write(&mut wire).unwrap();
        assert_eq!(
            wire.len(),
            RAW_BUFFER_HEADER_LEN + 8 + TILE_RECT_COMPACT_LEN
        );
        assert_eq!(wire[37], HEADER_FLAG_RESET_TILE_CACHE);
        assert_eq!(
            RawBufferHeader::framed_read(&mut wire.as_slice()).unwrap(),
            reset_hdr
        );

        let seq_hdr = RawBufferHeader {
            cache_seq: 0x0102_0304_0506_0708,
            ..reset_hdr.clone()
        };
        let mut seq_wire = Vec::new();
        seq_hdr.framed_write(&mut seq_wire).unwrap();
        assert_eq!(
            seq_wire.len(),
            RAW_BUFFER_HEADER_LEN + 8 + 8 + TileRect::wire_len_for_frame(512, 512)
        );
        assert_eq!(seq_wire.len() as u64, header_wire_bytes(&seq_hdr));
        assert_eq!(
            seq_wire[37],
            HEADER_FLAG_RESET_TILE_CACHE | HEADER_FLAG_CACHE_SEQ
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

    // Malformed `reset_tile_cache` rejected on both write and read.
    let bad_reset_cfg = TileCacheConfig {
        l2_budget_bytes: MAX_TILE_CACHE_L2_BYTES as u32 + 1,
        max_slots: 64,
    };
    let bad_reset_hdr = RawBufferHeader {
        frame_seq: 1,
        client: 2,
        surface: 3,
        metadata: meta,
        incremental: false,
        copy_rects: Vec::new(),
        reset_tile_cache: Some(bad_reset_cfg),
        dict_ops: Vec::new(),
        cache_seq: 0,
        tile_rects: Vec::new(),
    };
    assert!(bad_reset_hdr.framed_write(&mut Vec::new()).is_err());

    let mut bad_reset_wire = [0u8; RAW_BUFFER_HEADER_LEN].to_vec();
    bad_reset_wire[24..28].copy_from_slice(&512i32.to_be_bytes());
    bad_reset_wire[28..32].copy_from_slice(&512i32.to_be_bytes());
    bad_reset_wire[32..36].copy_from_slice(&(512i32 * 4).to_be_bytes());
    bad_reset_wire[36] = 1;
    bad_reset_wire[37] = HEADER_FLAG_RESET_TILE_CACHE;
    bad_reset_wire.extend_from_slice(&bad_reset_cfg.l2_budget_bytes.to_be_bytes());
    bad_reset_wire.extend_from_slice(&bad_reset_cfg.max_slots.to_be_bytes());
    assert!(RawBufferHeader::framed_read(&mut bad_reset_wire.as_slice()).is_err());
    // Truncated 8-byte config must also fail.
    assert!(
        RawBufferHeader::framed_read(&mut &bad_reset_wire[..RAW_BUFFER_HEADER_LEN + 4]).is_err()
    );

    // 2. Roundtrip 24-bit `CacheHit` (all 5 regions, including `slot_id > 1024`)
    //    and `CachePut` (`small` + `main` on Leaf & Split).
    for slot_id in [0u32, 1024, 65_536, (MAX_WIRE_TILE_CACHE_SLOTS - 1) as u32] {
        for region in [
            CacheHitRegion::Full,
            CacheHitRegion::TopLeft,
            CacheHitRegion::TopRight,
            CacheHitRegion::BottomLeft,
            CacheHitRegion::BottomRight,
        ] {
            let target_rect = if region == CacheHitRegion::Full {
                rect_256
            } else {
                rect_128
            };
            let hit = CompressedTile {
                tile_idx: 0,
                cache_put: None,
                payload: TilePayload::CacheHit(CacheHitRef { slot_id, region }),
            };
            let mut w = Vec::new();
            hit.write_framed(target_rect, true, &mut w).unwrap();
            assert_eq!(w.len(), 4 + 1 + 3);
            let dec = CompressedTile::read_framed(&[target_rect], true, &mut w.as_slice()).unwrap();
            assert_eq!(dec, hit);
        }
    }

    for put in [
        CachePut::small(42),
        CachePut::main(42),
        CachePut::small(100_000),
        CachePut::main((MAX_WIRE_TILE_CACHE_SLOTS - 1) as u32),
    ] {
        let put_solid = CompressedTile {
            tile_idx: 0,
            cache_put: Some(put),
            payload: TilePayload::Leaf(LeafPayload::Solid([10, 20, 30, 0xFF])),
        };
        let mut w = Vec::new();
        put_solid.write_framed(rect_128, false, &mut w).unwrap();
        assert_eq!(w.len(), 4 + 1 + 3 + 3);
        assert_eq!(
            put_solid.payload.l2_cached_bytes(),
            3 + L2_SLOT_OVERHEAD_BYTES
        );
        assert_eq!(
            CompressedTile::read_framed(&[rect_128], false, &mut w.as_slice()).unwrap(),
            put_solid
        );
        assert!(put_solid.payload.validate_put(rect_128, false).is_ok());
    }

    let put_split = CompressedTile {
        tile_idx: 0,
        cache_put: Some(CachePut::main(20_000)),
        payload: TilePayload::Split(vec![
            SubTile {
                rect: TileRect {
                    x: 0,
                    y: 0,
                    w: 128,
                    h: 256,
                },
                payload: LeafPayload::Solid([1, 2, 3, 0xFF]),
            },
            SubTile {
                rect: TileRect {
                    x: 128,
                    y: 0,
                    w: 128,
                    h: 256,
                },
                payload: LeafPayload::Solid([4, 5, 6, 0xFF]),
            },
        ]),
    };
    let mut ws = Vec::new();
    put_split.write_framed(rect_256, false, &mut ws).unwrap();
    assert_eq!(
        CompressedTile::read_framed(&[rect_256], false, &mut ws.as_slice()).unwrap(),
        put_split
    );
    assert!(put_split.payload.validate_put(rect_256, false).is_ok());

    // `normalize_origin` shifts Split sub-rects relative to `(0, 0)` without changing `l2_cached_bytes`.
    let mut shifted = TilePayload::Split(vec![
        SubTile {
            rect: TileRect {
                x: 256,
                y: 512,
                w: 128,
                h: 256,
            },
            payload: LeafPayload::Solid([1, 2, 3, 0xFF]),
        },
        SubTile {
            rect: TileRect {
                x: 384,
                y: 512,
                w: 128,
                h: 256,
            },
            payload: LeafPayload::Solid([4, 5, 6, 0xFF]),
        },
    ]);
    let bytes_before = shifted.l2_cached_bytes();
    shifted.normalize_origin(256, 512);
    assert_eq!(shifted.l2_cached_bytes(), bytes_before);
    assert_eq!(shifted, put_split.payload);

    // 3. Reject malformed `CacheHit` / `CachePut` combinations on write & read.
    // CacheHit + CachePut together.
    assert!(
        CompressedTile {
            tile_idx: 0,
            cache_put: Some(CachePut::small(0)),
            payload: TilePayload::CacheHit(CacheHitRef {
                slot_id: 0,
                region: CacheHitRegion::Full,
            }),
        }
        .write_framed(rect_128, false, &mut Vec::new())
        .is_err()
    );
    // Out-of-range `cache_put` slot_id.
    assert!(
        CompressedTile {
            tile_idx: 0,
            cache_put: Some(CachePut::small(MAX_WIRE_TILE_CACHE_SLOTS as u32)),
            payload: TilePayload::Leaf(LeafPayload::Solid([0, 0, 0, 0xFF])),
        }
        .write_framed(rect_128, false, &mut Vec::new())
        .is_err()
    );
    // Out-of-range `CacheHit` slot_id.
    assert!(
        CompressedTile {
            tile_idx: 0,
            cache_put: None,
            payload: TilePayload::CacheHit(CacheHitRef {
                slot_id: MAX_WIRE_TILE_CACHE_SLOTS as u32,
                region: CacheHitRegion::Full,
            }),
        }
        .write_framed(rect_128, false, &mut Vec::new())
        .is_err()
    );
    // Quadrant `CacheHitRegion` targeting a `256x256` rect must fail.
    assert!(
        CompressedTile {
            tile_idx: 0,
            cache_put: None,
            payload: TilePayload::CacheHit(CacheHitRef {
                slot_id: 0,
                region: CacheHitRegion::TopLeft,
            }),
        }
        .write_framed(rect_256, false, &mut Vec::new())
        .is_err()
    );

    // Wire-level malformed checks:
    // - `PAYLOAD_FLAG_CACHE_PUT | PayloadTag::CacheHit`
    let mut hit_with_put = Vec::new();
    0u32.framed_write(&mut hit_with_put).unwrap();
    (PAYLOAD_FLAG_CACHE_PUT | u8::from(PayloadTag::CacheHit))
        .framed_write(&mut hit_with_put)
        .unwrap();
    write_u24(0, &mut hit_with_put).unwrap();
    assert!(CompressedTile::read_framed(&[rect_128], false, &mut hit_with_put.as_slice()).is_err());

    // - `PAYLOAD_FLAG_CACHE_PUT_MAIN` without `PAYLOAD_FLAG_CACHE_PUT`
    let mut main_without_put = Vec::new();
    0u32.framed_write(&mut main_without_put).unwrap();
    (PAYLOAD_FLAG_CACHE_PUT_MAIN | u8::from(PayloadTag::SolidOpaque))
        .framed_write(&mut main_without_put)
        .unwrap();
    main_without_put.extend_from_slice(&[1, 2, 3]);
    assert!(
        CompressedTile::read_framed(&[rect_128], false, &mut main_without_put.as_slice()).is_err()
    );

    // - Invalid `CacheHitRef` region bits (`5`, `7`), out-of-range slot, and > 24-bit raw
    assert!(CacheHitRef::from_u24(0x0100_0000).is_err());
    for bad_packed in [
        5u32 << CACHE_REGION_SHIFT,
        7u32 << CACHE_REGION_SHIFT,
        MAX_WIRE_TILE_CACHE_SLOTS as u32,
    ] {
        assert!(CacheHitRef::from_u24(bad_packed).is_err());
        let mut bw = Vec::new();
        0u32.framed_write(&mut bw).unwrap();
        u8::from(PayloadTag::CacheHit)
            .framed_write(&mut bw)
            .unwrap();
        write_u24(bad_packed, &mut bw).unwrap();
        assert!(CompressedTile::read_framed(&[rect_128], false, &mut bw.as_slice()).is_err());
    }

    // - Wire `CachePut` with `slot_id == MAX_WIRE_TILE_CACHE_SLOTS`
    let mut bad_put = Vec::new();
    0u32.framed_write(&mut bad_put).unwrap();
    (PAYLOAD_FLAG_CACHE_PUT | u8::from(PayloadTag::SolidOpaque))
        .framed_write(&mut bad_put)
        .unwrap();
    write_u24(MAX_WIRE_TILE_CACHE_SLOTS as u32, &mut bad_put).unwrap();
    bad_put.extend_from_slice(&[1, 2, 3]);
    assert!(CompressedTile::read_framed(&[rect_128], false, &mut bad_put.as_slice()).is_err());

    // - Wire quadrant `CacheHit` for a `256x256` rect
    let mut quad_on_256 = Vec::new();
    0u32.framed_write(&mut quad_on_256).unwrap();
    u8::from(PayloadTag::CacheHit)
        .framed_write(&mut quad_on_256)
        .unwrap();
    let packed_quad = CacheHitRef {
        slot_id: 0,
        region: CacheHitRegion::BottomRight,
    }
    .to_u24()
    .unwrap();
    write_u24(packed_quad, &mut quad_on_256).unwrap();
    assert!(CompressedTile::read_framed(&[rect_256], false, &mut quad_on_256.as_slice()).is_err());
}

#[test]
fn test_streaming_compressed_tiles_interleave_and_invalid_marker() {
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
        client: 1,
        surface: 2,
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
        client: 1,
        surface: 2,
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
                    quality: JpegQuality::DEFAULT,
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

    for raw_q in [MIN_JPEG_QUALITY, 50, 70, 85, 90, 95, MAX_JPEG_QUALITY] {
        let quality = JpegQuality::new(raw_q).unwrap();
        for (alpha, has_alpha) in [
            (AlphaChannel::Omitted, false),
            (AlphaChannel::Constant(0x7F), true),
        ] {
            let tile = CompressedTile {
                tile_idx: 0,
                cache_put: None,
                payload: TilePayload::Leaf(LeafPayload::Jpeg {
                    quality,
                    data: vec![0xFF, 0xD8, raw_q, 0xFF, 0xD9],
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

    // Out-of-range wire quality bytes (`0`, `101`, `255`) must fail on
    // `read_framed` BEFORE reading the payload length.
    for bad_q in [0u8, MAX_JPEG_QUALITY + 1, 255] {
        assert!(JpegQuality::new(bad_q).is_err());

        for (tag, has_alpha) in [
            (PayloadTag::JpegOpaque, false),
            (PayloadTag::JpegAlpha, true),
        ] {
            let mut wire = Vec::new();
            0u32.framed_write(&mut wire).unwrap();
            u8::from(tag).framed_write(&mut wire).unwrap();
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
fn test_wire_enum_discriminants_and_invalid_tags() {
    for (variant, expected) in [(BufferFormat::Argb8888, 0u8), (BufferFormat::Xrgb8888, 1)] {
        assert_eq!(u8::from(variant), expected);
        assert_eq!(BufferFormat::try_from(expected).unwrap(), variant);
    }
    for bad in [2u8, 3, 127, 255] {
        assert!(BufferFormat::try_from(bad).is_err());
    }

    for (variant, expected) in [
        (CacheHitRegion::Full, 0u8),
        (CacheHitRegion::TopLeft, 1),
        (CacheHitRegion::TopRight, 2),
        (CacheHitRegion::BottomLeft, 3),
        (CacheHitRegion::BottomRight, 4),
    ] {
        assert_eq!(u8::from(variant), expected);
        assert_eq!(CacheHitRegion::try_from(expected).unwrap(), variant);
    }
    for bad in [5u8, 6, 7, 255] {
        assert!(CacheHitRegion::try_from(bad).is_err());
    }

    for (variant, expected) in [
        (CompressionTag::Uncompressed, 0u8),
        (CompressionTag::Zstd, 1),
    ] {
        assert_eq!(u8::from(variant), expected);
        assert_eq!(CompressionTag::try_from(expected).unwrap(), variant);
    }
    for bad in [2u8, 128, 255] {
        assert!(CompressionTag::try_from(bad).is_err());
    }

    for (variant, expected) in [
        (AlphaChannelTag::Constant, 0u8),
        (AlphaChannelTag::Uncompressed, 1),
        (AlphaChannelTag::Zstd, 2),
    ] {
        assert_eq!(u8::from(variant), expected);
        assert_eq!(AlphaChannelTag::try_from(expected).unwrap(), variant);
    }
    for bad in [3u8, 128, 255] {
        assert!(AlphaChannelTag::try_from(bad).is_err());
    }

    for (variant, expected, has_alpha) in [
        (PayloadTag::SolidOpaque, 0u8, false),
        (PayloadTag::SolidAlpha, 1, true),
        (PayloadTag::PaletteOpaque, 2, false),
        (PayloadTag::PaletteAlpha, 3, true),
        (PayloadTag::AosOpaque, 4, false),
        (PayloadTag::AosAlpha, 5, true),
        (PayloadTag::JpegOpaque, 6, false),
        (PayloadTag::JpegAlpha, 7, true),
        (PayloadTag::Split, 8, false),
        (PayloadTag::CacheHit, 9, false),
        (PayloadTag::BandRepRowOpaque, 10, false),
        (PayloadTag::BandRepRowAlpha, 11, true),
        (PayloadTag::BandRepRowDictOpaque, 12, false),
        (PayloadTag::BandRepRowDictAlpha, 13, true),
        (PayloadTag::StripRansOpaque, 14, false),
        (PayloadTag::StripRansAlpha, 15, true),
    ] {
        assert_eq!(u8::from(variant), expected);
        assert_eq!(PayloadTag::try_from(expected).unwrap(), variant);
        assert_eq!(variant.has_alpha(), has_alpha);
    }
    for bad in [16u8, 0x40, 0x80, 255] {
        assert!(PayloadTag::try_from(bad).is_err());
    }

    for (variant, expected) in [
        (TileStreamMarker::Tile, 0u8),
        (TileStreamMarker::InterleavedObject, 1),
        (TileStreamMarker::Displaced, 2),
    ] {
        assert_eq!(u8::from(variant), expected);
        assert_eq!(TileStreamMarker::try_from(expected).unwrap(), variant);
        let mut wire = Vec::new();
        variant.framed_write(&mut wire).unwrap();
        assert_eq!(wire, [expected]);
        assert_eq!(
            TileStreamMarker::framed_read(&mut wire.as_slice()).unwrap(),
            variant
        );
    }
    for bad in [3u8, 128, 255] {
        assert!(TileStreamMarker::try_from(bad).is_err());
        assert!(TileStreamMarker::framed_read(&mut [bad].as_slice()).is_err());
    }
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
fn test_write_side_zstd_bound_validation() {
    let rect = TileRect {
        x: 0,
        y: 0,
        w: 4,
        h: 3,
    };
    let pixels = rect.checked_pixels().unwrap();
    let over_color = vec![0xAA; zstd_compress_bound(pixels * 3) + 1];
    let over_alpha = vec![0xBB; zstd_compress_bound(pixels) + 1];
    let over_pal = vec![0xCC; zstd_compress_bound(packed_palette_indices_len(pixels, 2)) + 1];

    for (payload, has_alpha) in [
        (
            LeafPayload::AosZstd {
                predictors: vec![0],
                color: EncodedBytes::Zstd(over_color),
                alpha: AlphaChannel::Omitted,
            },
            false,
        ),
        (
            LeafPayload::AosZstd {
                predictors: vec![0],
                color: EncodedBytes::Zstd(vec![1, 2, 3]),
                alpha: AlphaChannel::Zstd(over_alpha.clone()),
            },
            true,
        ),
        (
            LeafPayload::Jpeg {
                quality: JpegQuality::DEFAULT,
                data: vec![0xFF, 0xD8, 0xFF, 0xD9],
                alpha: AlphaChannel::Zstd(over_alpha),
            },
            true,
        ),
        (
            LeafPayload::Palette {
                has_alpha: false,
                palette: vec![1, 2, 3, 4, 5, 6],
                data: EncodedBytes::Zstd(over_pal),
            },
            false,
        ),
    ] {
        let tile = CompressedTile {
            tile_idx: 0,
            cache_put: None,
            payload: TilePayload::Leaf(payload),
        };
        assert!(tile.payload.validate_put(rect, has_alpha).is_err());
        assert!(tile.write_framed(rect, has_alpha, &mut Vec::new()).is_err());
    }
}

#[test]
fn test_jpeg_subsamp_and_quality_parsing() {
    assert_eq!(JpegSubsamp::default(), JpegSubsamp::Sub444);
    assert_eq!(CompressionMode::default(), CompressionMode::Lossless);
    assert_eq!(
        CompressionMode::hybrid_default(),
        CompressionMode::Hybrid {
            quality: JpegQuality::DEFAULT,
            subsamp: JpegSubsamp::Sub444,
        }
    );

    for (s, subsamp) in [
        ("444", JpegSubsamp::Sub444),
        ("422", JpegSubsamp::Sub422),
        ("420", JpegSubsamp::Sub420),
    ] {
        assert_eq!(JpegSubsamp::from_str(s).unwrap(), subsamp);
        assert_eq!(subsamp.to_string(), s);
    }
    for bad in ["", "411", "440", "gray", "Sub444"] {
        assert!(JpegSubsamp::from_str(bad).is_err());
    }

    assert_eq!(
        JpegQuality::new_checked(MIN_JPEG_QUALITY),
        Some(JpegQuality::MIN)
    );
    assert_eq!(
        JpegQuality::new_checked(MAX_JPEG_QUALITY),
        Some(JpegQuality::MAX)
    );
    assert_eq!(JpegQuality::try_from(85).unwrap().get(), 85);
    assert_eq!(u8::from(JpegQuality::DEFAULT), DEFAULT_JPEG_QUALITY);
    for bad_q in [0u8, 101, 255] {
        assert_eq!(JpegQuality::new_checked(bad_q), None);
        assert!(JpegQuality::new(bad_q).is_err());
        assert!(JpegQuality::try_from(bad_q).is_err());
    }
}

#[test]
fn test_jpeg_subsamp_turbojpeg_mapping() {
    for (subsamp, tj) in [
        (JpegSubsamp::Sub444, turbojpeg::Subsamp::None),
        (JpegSubsamp::Sub422, turbojpeg::Subsamp::Sub2x1),
        (JpegSubsamp::Sub420, turbojpeg::Subsamp::Sub2x2),
    ] {
        assert_eq!(turbojpeg::Subsamp::from(subsamp), tj);
    }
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
        client: 1,
        surface: 1,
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
        client: 1,
        surface: 1,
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
                quality: JpegQuality::DEFAULT,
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
        client: 1,
        surface: 1,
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

#[test]
fn test_peek_raw_buffer_header_len_all_sections_and_partial_prefixes() {
    let header = RawBufferHeader {
        frame_seq: 42,
        client: 7,
        surface: 9,
        metadata: BufferMetadata {
            width: 256,
            height: 256,
            stride: 256 * 4,
            format: BufferFormat::Argb8888,
        },
        incremental: true,
        copy_rects: vec![CopyRect {
            src_x: 0,
            src_y: 16,
            dst_x: 0,
            dst_y: 0,
            w: 128,
            h: 128,
        }],
        reset_tile_cache: Some(TileCacheConfig::new(1024 * 1024, 64).unwrap()),
        dict_ops: vec![
            BandDictOp::Define {
                dict_id: 3,
                kind: BandDictKind::RawContent,
                meta: BandDictMeta {
                    dict_bg: [10, 20, 30],
                    dict_pad_h: 8,
                },
                data: EncodedBytes::Uncompressed(vec![0xAB; 32]),
            },
            BandDictOp::Retire { dict_id: 2 },
        ],
        cache_seq: 11,
        tile_rects: vec![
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
        ],
    };
    let mut wire = Vec::new();
    header.framed_write(&mut wire).unwrap();

    // Every strict prefix returns Ok(None); exact and with trailing bytes return exact len.
    for prefix_len in 0..wire.len() {
        assert_eq!(
            peek_raw_buffer_header_len(&wire[..prefix_len]).unwrap(),
            None,
            "prefix_len={prefix_len}"
        );
    }
    assert_eq!(peek_raw_buffer_header_len(&wire).unwrap(), Some(wire.len()));
    let mut with_tail = wire.clone();
    with_tail.extend_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);
    assert_eq!(
        peek_raw_buffer_header_len(&with_tail).unwrap(),
        Some(wire.len())
    );

    // Invalid flags fail immediately without needing the rest of the header.
    let mut bad_flags = wire.clone();
    bad_flags[37] = 0x80;
    assert!(peek_raw_buffer_header_len(&bad_flags[..RAW_BUFFER_HEADER_LEN]).is_err());

    // CopyRects flag without incremental fails immediately.
    let mut bad_copy = wire.clone();
    bad_copy[37] = HEADER_FLAG_COPY_RECTS;
    assert!(peek_raw_buffer_header_len(&bad_copy[..RAW_BUFFER_HEADER_LEN]).is_err());
}

#[test]
fn test_peek_compressed_tile_len_all_payload_variants() {
    let rect_small = TileRect {
        x: 0,
        y: 0,
        w: 32,
        h: 32,
    };
    let rect_split = TileRect {
        x: 0,
        y: 0,
        w: 256,
        h: 256,
    };
    let tile_rects = [rect_small, rect_split];
    let n_px = 32 * 32;
    let is_rep_stateless = vec![0u8; 32usize.div_ceil(8)];
    let plan = BandRepRowPlan::from_wire_bytes(32, 32, &is_rep_stateless).unwrap();
    let band_stream = vec![0x55u8; plan.min_stream_len];
    let dict_plan = BandRepRowPlan::from_wire_bytes_dict_bounds(32, 32, &is_rep_stateless).unwrap();
    let dict_stream = vec![0x66u8; dict_plan.min_stream_len];

    let tiles = vec![
        CompressedTile {
            tile_idx: 0,
            cache_put: None,
            payload: TilePayload::Leaf(LeafPayload::Solid([1, 2, 3, 0xFF])),
        },
        CompressedTile {
            tile_idx: 0,
            cache_put: Some(CachePut::small(7)),
            payload: TilePayload::Leaf(LeafPayload::Solid([1, 2, 3, 0x80])),
        },
        CompressedTile {
            tile_idx: 0,
            cache_put: Some(CachePut::main(9)),
            payload: TilePayload::Leaf(LeafPayload::Palette {
                has_alpha: true,
                palette: vec![1, 2, 3, 4, 5, 6, 7, 8],
                data: EncodedBytes::Uncompressed(vec![0u8; packed_palette_indices_len(n_px, 2)]),
            }),
        },
        CompressedTile {
            tile_idx: 0,
            cache_put: None,
            payload: TilePayload::Leaf(LeafPayload::AosZstd {
                predictors: vec![0u8; 32usize.div_ceil(4)],
                color: EncodedBytes::Uncompressed(vec![0u8; n_px * 3]),
                alpha: AlphaChannel::Constant(0x7F),
            }),
        },
        CompressedTile {
            tile_idx: 0,
            cache_put: None,
            payload: TilePayload::Leaf(LeafPayload::Jpeg {
                quality: JpegQuality::new(80).unwrap(),
                data: vec![0xFF, 0xD8, 0xFF, 0xD9],
                alpha: AlphaChannel::Uncompressed(vec![0xCC; n_px]),
            }),
        },
        CompressedTile {
            tile_idx: 0,
            cache_put: None,
            payload: TilePayload::Leaf(LeafPayload::BandRepRow {
                dict_id: 0,
                is_rep: is_rep_stateless.clone(),
                fallback_bg: plan.needs_fallback_bg.then_some([1, 2, 3]),
                color: EncodedBytes::Uncompressed(band_stream),
                alpha: AlphaChannel::Omitted,
            }),
        },
        CompressedTile {
            tile_idx: 0,
            cache_put: None,
            payload: TilePayload::Leaf(LeafPayload::BandRepRow {
                dict_id: 5,
                is_rep: is_rep_stateless,
                fallback_bg: None,
                color: EncodedBytes::Uncompressed(dict_stream),
                alpha: AlphaChannel::Constant(0xAA),
            }),
        },
        CompressedTile {
            tile_idx: 0,
            cache_put: None,
            payload: TilePayload::Leaf(LeafPayload::StripRans {
                data: vec![0x42; 16],
                alpha: AlphaChannel::Omitted,
            }),
        },
        CompressedTile {
            tile_idx: 0,
            cache_put: None,
            payload: TilePayload::CacheHit(CacheHitRef {
                slot_id: 12,
                region: CacheHitRegion::Full,
            }),
        },
        CompressedTile {
            tile_idx: 1,
            cache_put: Some(CachePut::small(15)),
            payload: TilePayload::Split(vec![
                SubTile {
                    rect: TileRect {
                        x: 0,
                        y: 0,
                        w: 128,
                        h: 256,
                    },
                    payload: LeafPayload::Solid([10, 20, 30, 0xFF]),
                },
                SubTile {
                    rect: TileRect {
                        x: 128,
                        y: 0,
                        w: 128,
                        h: 256,
                    },
                    payload: LeafPayload::Solid([40, 50, 60, 0x90]),
                },
            ]),
        },
    ];

    for (idx, tile) in tiles.iter().enumerate() {
        let rect = tile_rects[tile.tile_idx as usize];
        let mut wire = Vec::new();
        tile.write_framed(rect, true, &mut wire).unwrap();
        // Check a representative spread of truncated prefixes (fast under Miri).
        for prefix_len in [
            0,
            1,
            3,
            4,
            5,
            wire.len() / 2,
            wire.len().saturating_sub(2),
            wire.len() - 1,
        ] {
            if prefix_len < wire.len() {
                assert_eq!(
                    peek_compressed_tile_len(&wire[..prefix_len], &tile_rects, true).unwrap(),
                    None,
                    "case {idx} prefix_len={prefix_len}"
                );
            }
        }
        assert_eq!(
            peek_compressed_tile_len(&wire, &tile_rects, true).unwrap(),
            Some(wire.len()),
            "case {idx} exact len"
        );
        let mut with_tail = wire.clone();
        with_tail.extend_from_slice(&[1, 2, 3, 4]);
        assert_eq!(
            peek_compressed_tile_len(&with_tail, &tile_rects, true).unwrap(),
            Some(wire.len()),
            "case {idx} with tail"
        );
    }

    // Out-of-bounds tile_idx and invalid tag fail immediately.
    assert!(peek_compressed_tile_len(&99u32.to_be_bytes(), &tile_rects, true).is_err());
    let mut bad_tag = 0u32.to_be_bytes().to_vec();
    bad_tag.push(0x3F);
    assert!(peek_compressed_tile_len(&bad_tag, &tile_rects, true).is_err());
}

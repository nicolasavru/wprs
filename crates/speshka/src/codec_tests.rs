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

#[cfg(all(feature = "encode", feature = "decode"))]
use std::io::Cursor;
#[cfg(all(feature = "encode", feature = "decode"))]
use std::num::NonZeroUsize;

#[cfg(all(feature = "encode", feature = "decode"))]
use crate::codec::Decoder;
#[cfg(all(feature = "encode", feature = "decode"))]
use crate::codec::Encoder;
#[cfg(all(feature = "encode", feature = "decode"))]
use crate::format::BufferFormat;
#[cfg(all(feature = "encode", feature = "decode", feature = "jpeg"))]
use crate::format::CompressionMode;
#[cfg(all(feature = "encode", feature = "decode"))]
use crate::format::DamageRect;
#[cfg(all(feature = "encode", feature = "decode"))]
use crate::format::EncodeOptions;
#[cfg(all(feature = "encode", feature = "decode"))]
use crate::format::FrameSpec;
#[cfg(all(feature = "encode", feature = "decode", feature = "jpeg"))]
use crate::format::JpegQuality;
#[cfg(all(feature = "encode", feature = "decode", feature = "jpeg"))]
use crate::format::JpegSubsamp;
#[cfg(all(feature = "encode", feature = "decode"))]
use crate::format::TileCacheConfig;

#[cfg(all(feature = "encode", feature = "decode"))]
fn make_test_frame(w: usize, h: usize, seed: u8, format: BufferFormat) -> Vec<u8> {
    let mut out = vec![0u8; w * h * 4];
    for y in 0..h {
        for x in 0..w {
            let off = (y * w + x) * 4;
            let b = ((x * 5 + y * 3) as u8).wrapping_add(seed);
            let g = ((x * 2 + y * 7) as u8).wrapping_add(seed.wrapping_mul(3));
            let r = (((x ^ y) * 11) as u8).wrapping_add(seed);
            let a = if format.has_alpha() {
                if (x + y) % 17 == 0 { 0x80 } else { 0xFF }
            } else {
                0xFF
            };
            out[off] = b;
            out[off + 1] = g;
            out[off + 2] = r;
            out[off + 3] = a;
        }
    }
    out
}

#[cfg(all(feature = "encode", feature = "decode"))]
#[test]
#[cfg_attr(miri, ignore)]
fn standalone_encoder_decoder_lossless_stateful_partial_damage_and_streaming() {
    let workers = NonZeroUsize::new(2).unwrap();
    let l2_cfg = TileCacheConfig::from_l2_bytes(4 * 1024 * 1024);
    let mut enc = Encoder::with_tile_cache(workers, l2_cfg).unwrap();
    let mut dec = Decoder::with_tile_cache(workers, 4 * 1024 * 1024, l2_cfg).unwrap();

    let w = 320usize;
    let h = 272usize;
    let spec = FrameSpec::tight(w as u32, h as u32, BufferFormat::Argb8888).unwrap();
    let mut frame = make_test_frame(w, h, 1, BufferFormat::Argb8888);
    let mut canvas = vec![0u8; w * h * 4];

    // 1. Keyframe via batch API.
    let wire1 = enc
        .encode_frame(&frame, spec, &EncodeOptions::new().with_frame_seq(1))
        .unwrap();
    let res1 = dec.decode_frame(&wire1, &mut canvas, w * 4).unwrap();
    assert!(!res1.header.incremental);
    assert_eq!(res1.header.frame_seq, 1);
    assert_eq!(canvas, frame);

    // 2. Identical frame produces a zero-tile incremental no-op frame.
    let wire2 = enc
        .encode_frame(&frame, spec, &EncodeOptions::new().with_frame_seq(2))
        .unwrap();
    let res2 = dec.decode_frame(&wire2, &mut canvas, w * 4).unwrap();
    assert!(res2.header.incremental);
    assert_eq!(res2.tiles_decoded, 0);
    assert_eq!(canvas, frame);

    // 3. Small partial-damage edit via streaming Write / Read API.
    for y in 40..64 {
        for x in 80..120 {
            let off = (y * w + x) * 4;
            frame[off] = 0x10;
            frame[off + 1] = 0xD0;
            frame[off + 2] = 0x40;
            frame[off + 3] = 0xC0;
        }
    }
    let damage = [DamageRect::new(80, 40, 40, 24)];
    let mut wire3 = Vec::new();
    let hdr3 = enc
        .encode_frame_into(
            &frame,
            spec,
            &EncodeOptions::new().with_frame_seq(3).with_damage(&damage),
            &mut wire3,
        )
        .unwrap();
    assert!(hdr3.incremental);
    assert!(hdr3.tile_rects.len() <= 2);

    let mut reader = Cursor::new(wire3);
    let res3 = dec
        .decode_frame_from(&mut reader, &mut canvas, w * 4)
        .unwrap();
    assert!(res3.header.incremental);
    assert_eq!(res3.header.frame_seq, 3);
    assert_eq!(canvas, frame);

    // 4. Forced keyframe after reset reproduces exact pixels on a clean canvas.
    enc.reset_state();
    let wire4 = enc
        .encode_keyframe(&frame, spec, &EncodeOptions::new().with_frame_seq(4))
        .unwrap();
    let mut fresh_canvas = vec![0u8; w * h * 4];
    let res4 = dec.decode_frame(&wire4, &mut fresh_canvas, w * 4).unwrap();
    assert!(!res4.header.incremental);
    assert_eq!(fresh_canvas, frame);
}

#[cfg(all(feature = "encode", feature = "decode", feature = "jpeg"))]
#[test]
#[cfg_attr(miri, ignore)]
fn standalone_encoder_decoder_hybrid_roundtrip() {
    let workers = NonZeroUsize::new(2).unwrap();
    let mut enc = Encoder::new(workers).unwrap();
    let mut dec = Decoder::new(workers).unwrap();

    let w = 256usize;
    let h = 256usize;
    let spec = FrameSpec::tight(w as u32, h as u32, BufferFormat::Xrgb8888).unwrap();
    // Smooth photographic gradient (no wrap discontinuities) so hybrid mode engages TurboJPEG.
    let mut frame = vec![0u8; w * h * 4];
    for y in 0..h {
        for x in 0..w {
            let off = (y * w + x) * 4;
            let fx = x as f64 / w as f64;
            let fy = y as f64 / h as f64;
            frame[off] = (30.0 + 180.0 * fx + 25.0 * (fy * std::f64::consts::TAU).sin())
                .clamp(0.0, 255.0) as u8;
            frame[off + 1] = (40.0 + 160.0 * fy + 30.0 * (fx * std::f64::consts::TAU).cos())
                .clamp(0.0, 255.0) as u8;
            frame[off + 2] =
                (120.0 + 110.0 * ((fx + fy) * std::f64::consts::PI).sin()).clamp(0.0, 255.0) as u8;
            frame[off + 3] = 0xFF;
        }
    }

    let mode = CompressionMode::Hybrid {
        quality: JpegQuality::new(90).unwrap(),
        subsamp: JpegSubsamp::Sub444,
    };
    let wire = enc
        .encode_frame(&frame, spec, &EncodeOptions::new().with_mode(mode))
        .unwrap();
    let mut out = vec![0u8; w * h * 4];
    let res = dec.decode_frame(&wire, &mut out, w * 4).unwrap();
    assert!(!res.header.incremental);
    assert!(res.tiles_decoded >= 1);

    // Every pixel must have opaque alpha and high RGB PSNR.
    let mut sse = 0u64;
    for (a, b) in frame
        .as_chunks::<4>()
        .0
        .iter()
        .zip(out.as_chunks::<4>().0.iter())
    {
        assert_eq!(b[3], 0xFF);
        for c in 0..3 {
            let d = i32::from(a[c]) - i32::from(b[c]);
            sse += (d * d) as u64;
        }
    }
    let mse = sse as f64 / (w * h * 3) as f64;
    let psnr = if mse == 0.0 {
        f64::INFINITY
    } else {
        10.0 * (255.0 * 255.0 / mse).log10()
    };
    assert!(psnr > 38.0, "unexpectedly low hybrid PSNR: {psnr:.2} dB");
}

#[cfg(all(feature = "encode", feature = "decode"))]
#[test]
#[cfg_attr(miri, ignore)]
fn standalone_encoder_and_decoder_reject_short_buffers() {
    let workers = NonZeroUsize::new(1).unwrap();
    let mut enc = Encoder::new(workers).unwrap();
    let mut dec = Decoder::new(workers).unwrap();
    let spec = FrameSpec::tight(32, 32, BufferFormat::Xrgb8888).unwrap();

    assert!(
        enc.encode_frame(&[0u8; 64], spec, &EncodeOptions::new())
            .is_err()
    );

    let valid = vec![0xFFu8; 32 * 32 * 4];
    let wire = enc
        .encode_frame(&valid, spec, &EncodeOptions::new())
        .unwrap();
    let mut too_small = vec![0u8; 128];
    assert!(dec.decode_frame(&wire, &mut too_small, 32 * 4).is_err());
    let mut ok_buf = vec![0u8; 32 * 32 * 4];
    assert!(dec.decode_frame(&wire, &mut ok_buf, 16).is_err());
}

#[cfg(all(feature = "encode", not(feature = "jpeg")))]
#[test]
#[cfg_attr(miri, ignore)]
fn standalone_encoder_rejects_hybrid_without_jpeg_feature() {
    let mut enc = crate::codec::Encoder::new(std::num::NonZeroUsize::new(1).unwrap()).unwrap();
    let spec =
        crate::format::FrameSpec::tight(32, 32, crate::format::BufferFormat::Xrgb8888).unwrap();
    let frame = vec![0xFFu8; 32 * 32 * 4];
    let opts = crate::format::EncodeOptions::new()
        .with_mode(crate::format::CompressionMode::hybrid_default());
    assert!(enc.encode_frame(&frame, spec, &opts).is_err());
}

#[cfg(all(
    feature = "decode",
    not(feature = "jpeg"),
    not(feature = "pure-rust-decode")
))]
#[test]
#[cfg_attr(miri, ignore)]
fn standalone_decoder_rejects_jpeg_payload_without_jpeg_feature() {
    use crate::format::AlphaChannel;
    use crate::format::BufferFormat;
    use crate::format::BufferMetadata;
    use crate::format::CompressedTile;
    use crate::format::JpegQuality;
    use crate::format::LeafPayload;
    use crate::format::RawBufferHeader;
    use crate::format::StreamingCompressedTiles;
    use crate::format::TilePayload;
    use crate::format::TileRect;

    let (tx, rx) = crossbeam_channel::bounded(1);
    tx.send(CompressedTile {
        tile_idx: 0,
        cache_put: None,
        payload: TilePayload::Leaf(LeafPayload::Jpeg {
            quality: JpegQuality::DEFAULT,
            data: vec![0xFF, 0xD8, 0xFF, 0xD9],
            alpha: AlphaChannel::Omitted,
        }),
    })
    .unwrap();
    drop(tx);

    let stream = StreamingCompressedTiles {
        header: RawBufferHeader {
            frame_seq: 1,
            client: 0,
            surface: 0,
            metadata: BufferMetadata {
                width: 16,
                height: 16,
                stride: 64,
                format: BufferFormat::Xrgb8888,
            },
            incremental: false,
            copy_rects: Vec::new(),
            reset_tile_cache: None,
            cache_seq: 0,
            tile_rects: vec![TileRect {
                x: 0,
                y: 0,
                w: 16,
                h: 16,
            }],
        },
        tiles: rx,
    };
    let mut wire = Vec::new();
    stream.framed_write(&mut wire).unwrap();

    let mut dec = crate::codec::Decoder::new(std::num::NonZeroUsize::new(1).unwrap()).unwrap();
    let mut out = vec![0u8; 16 * 16 * 4];
    assert!(dec.decode_frame(&wire, &mut out, 64).is_err());
}

#[cfg(feature = "pure-rust-decode")]
fn raw_block_zstd(src: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.len() + 16);
    out.extend_from_slice(&0xFD2F_B528u32.to_le_bytes());
    let len = src.len();
    if len <= 255 {
        out.push(0x20); // Single_Segment = 1, FCS = 1B
        out.push(len as u8);
    } else if len <= 65_791 {
        out.push(0x60); // Single_Segment = 1, FCS = 2B
        out.extend_from_slice(&((len - 256) as u16).to_le_bytes());
    } else {
        out.push(0xA0); // Single_Segment = 1, FCS = 4B
        out.extend_from_slice(&(len as u32).to_le_bytes());
    }
    if src.is_empty() {
        out.extend_from_slice(&[0x01, 0x00, 0x00]);
    } else {
        let mut off = 0usize;
        for chunk in src.chunks(128 * 1024) {
            off += chunk.len();
            let last = u32::from(off == len);
            let hdr = ((chunk.len() as u32) << 3) | last;
            out.extend_from_slice(&hdr.to_le_bytes()[..3]);
            out.extend_from_slice(chunk);
        }
    }
    out
}

#[cfg(feature = "pure-rust-decode")]
#[test]
fn pure_rust_decoder_decodes_solid_palette_aos_split_copy_rect_and_tile_cache() {
    use std::num::NonZeroUsize;

    use crate::codec::Decoder;
    use crate::format::AlphaChannel;
    use crate::format::BufferFormat;
    use crate::format::BufferMetadata;
    use crate::format::CacheHitRef;
    use crate::format::CacheHitRegion;
    use crate::format::CachePut;
    use crate::format::CompressedTile;
    use crate::format::CopyRect;
    use crate::format::EncodedBytes;
    use crate::format::LeafPayload;
    use crate::format::RawBufferHeader;
    use crate::format::StreamingCompressedTiles;
    use crate::format::SubTile;
    use crate::format::TileCacheConfig;
    use crate::format::TilePayload;
    use crate::format::TileRect;

    let encode_stream = |header: RawBufferHeader, tiles: Vec<CompressedTile>| -> Vec<u8> {
        let (tx, rx) = crossbeam_channel::bounded(tiles.len().max(1));
        for tile in tiles {
            tx.send(tile).unwrap();
        }
        drop(tx);
        let mut wire = Vec::new();
        StreamingCompressedTiles { header, tiles: rx }
            .framed_write(&mut wire)
            .unwrap();
        wire
    };

    // 144x144 is splittable along the 128px sub-tile boundary (q0=128x128,
    // q1=16x128, q2=128x16, q3=16x16) while staying compact under Miri.
    let w = 144usize;
    let h = 144usize;
    let stride = w * 4;
    let cache_cfg = TileCacheConfig {
        l2_budget_bytes: 1024 * 1024,
        max_slots: 64,
    };
    let mut dec =
        Decoder::with_pure_rust_tile_cache(NonZeroUsize::new(1).unwrap(), 1024 * 1024, cache_cfg)
            .unwrap();

    let q0 = TileRect {
        x: 0,
        y: 0,
        w: 128,
        h: 128,
    };
    let q1 = TileRect {
        x: 128,
        y: 0,
        w: 16,
        h: 128,
    };
    let q2 = TileRect {
        x: 0,
        y: 128,
        w: 128,
        h: 16,
    };
    let q3 = TileRect {
        x: 128,
        y: 128,
        w: 16,
        h: 16,
    };

    // Palette 2-color opaque: 16*128 = 2048 px -> 256 bytes (1 bpp).
    let pal_colors = vec![10u8, 20, 30, 40, 50, 60];
    let pal_indices: Vec<u8> = (0..256)
        .map(|i| if i % 2 == 0 { 0xAA } else { 0x55 })
        .collect();

    // AosZstd with predictor=None (0) for all 16 rows -> 4 predictor bytes.
    // SubGreen(B-G, G, R-G) with G=100, B=120 => B-G=20, R=80 => R-G=236 (wrapping).
    let mut bgr_q2 = Vec::with_capacity(128 * 16 * 3);
    let mut alpha_filt_q2 = Vec::with_capacity(128 * 16);
    for ry in 0..16u8 {
        for rx in 0..128u8 {
            bgr_q2.extend_from_slice(&[20u8, 100, 236]);
            // Row 0 uses Sub1 inverse, rows >0 use Up inverse; zero deltas keep constant 0x80.
            let delta = if ry == 0 && rx == 0 { 0x80 } else { 0 };
            alpha_filt_q2.push(delta);
        }
    }
    let bgr_q3 = [0u8, 42, 0].repeat(16 * 16);

    let f1 = encode_stream(
        RawBufferHeader {
            frame_seq: 1,
            client: 1,
            surface: 1,
            metadata: BufferMetadata {
                width: w as i32,
                height: h as i32,
                stride: stride as i32,
                format: BufferFormat::Argb8888,
            },
            incremental: false,
            copy_rects: Vec::new(),
            reset_tile_cache: Some(cache_cfg),
            cache_seq: 1,
            tile_rects: vec![TileRect {
                x: 0,
                y: 0,
                w: w as u32,
                h: h as u32,
            }],
        },
        vec![CompressedTile {
            tile_idx: 0,
            cache_put: Some(CachePut {
                slot_id: 0,
                admit_main: false,
            }),
            payload: TilePayload::Split(vec![
                SubTile {
                    rect: q0,
                    payload: LeafPayload::Solid([1, 2, 3, 255]),
                },
                SubTile {
                    rect: q1,
                    payload: LeafPayload::Palette {
                        has_alpha: false,
                        palette: pal_colors,
                        data: EncodedBytes::Zstd(raw_block_zstd(&pal_indices)),
                    },
                },
                SubTile {
                    rect: q2,
                    payload: LeafPayload::AosZstd {
                        predictors: vec![0; 4],
                        color: EncodedBytes::Zstd(raw_block_zstd(&bgr_q2)),
                        alpha: AlphaChannel::Zstd(raw_block_zstd(&alpha_filt_q2)),
                    },
                },
                SubTile {
                    rect: q3,
                    payload: LeafPayload::AosZstd {
                        predictors: vec![0; 4],
                        color: EncodedBytes::Uncompressed(bgr_q3),
                        alpha: AlphaChannel::Constant(0x40),
                    },
                },
            ]),
        }],
    );

    let mut frame1_px = vec![0u8; w * h * 4];
    dec.decode_frame(&f1, &mut frame1_px, stride).unwrap();
    // Spot-check all 4 quadrants.
    assert_eq!(&frame1_px[0..4], &[1, 2, 3, 255]);
    assert_eq!(&frame1_px[128 * 4..128 * 4 + 4], &[10, 20, 30, 255]);
    assert_eq!(&frame1_px[129 * 4..129 * 4 + 4], &[40, 50, 60, 255]);
    let q2_off = 128 * stride;
    assert_eq!(&frame1_px[q2_off..q2_off + 4], &[120, 100, 80, 0x80]);
    let q3_off = 128 * stride + 128 * 4;
    assert_eq!(&frame1_px[q3_off..q3_off + 4], &[42, 42, 42, 0x40]);

    // Frame 2: CacheHit referencing slot 0 into a wiped buffer -> bit-exact match.
    let f2 = encode_stream(
        RawBufferHeader {
            frame_seq: 2,
            client: 1,
            surface: 1,
            metadata: BufferMetadata {
                width: w as i32,
                height: h as i32,
                stride: stride as i32,
                format: BufferFormat::Argb8888,
            },
            incremental: false,
            copy_rects: Vec::new(),
            reset_tile_cache: None,
            cache_seq: 2,
            tile_rects: vec![TileRect {
                x: 0,
                y: 0,
                w: w as u32,
                h: h as u32,
            }],
        },
        vec![CompressedTile {
            tile_idx: 0,
            cache_put: None,
            payload: TilePayload::CacheHit(CacheHitRef {
                slot_id: 0,
                region: CacheHitRegion::Full,
            }),
        }],
    );
    let mut frame2_px = vec![0xEEu8; w * h * 4];
    dec.decode_frame(&f2, &mut frame2_px, stride).unwrap();
    assert_eq!(frame2_px, frame1_px);

    // Frame 3: Incremental CopyRect shifting rows 0..16 down to rows 128..144.
    let f3 = encode_stream(
        RawBufferHeader {
            frame_seq: 3,
            client: 1,
            surface: 1,
            metadata: BufferMetadata {
                width: w as i32,
                height: h as i32,
                stride: stride as i32,
                format: BufferFormat::Argb8888,
            },
            incremental: true,
            copy_rects: vec![CopyRect {
                src_x: 0,
                src_y: 0,
                dst_x: 0,
                dst_y: 128,
                w: w as u32,
                h: 16,
            }],
            reset_tile_cache: None,
            cache_seq: 0,
            tile_rects: Vec::new(),
        },
        Vec::new(),
    );
    dec.decode_frame(&f3, &mut frame2_px, stride).unwrap();
    assert_eq!(
        &frame2_px[128 * stride..144 * stride],
        &frame1_px[0..16 * stride]
    );
}

#[cfg(feature = "pure-rust-decode")]
#[test]
fn pure_rust_decoder_rejects_malformed_zstd_and_jpeg() {
    use crate::format::JpegQuality;
    use crate::pure_rust_decode::PureRustJpegDecompressor;
    use crate::pure_rust_decode::PureRustZstdDecompressor;

    let mut zstd = PureRustZstdDecompressor::new();
    let mut dst = vec![0u8; 16];
    let valid = raw_block_zstd(&[7u8; 16]);
    zstd.decompress_exact(&valid, &mut dst).unwrap();
    assert_eq!(dst, [7u8; 16]);

    // Trailing garbage after a valid frame must fail.
    let mut with_trailing = valid.clone();
    with_trailing.push(0x00);
    assert!(zstd.decompress_exact(&with_trailing, &mut dst).is_err());

    // Wrong expected length must fail.
    let mut too_short = vec![0u8; 8];
    assert!(zstd.decompress_exact(&valid, &mut too_short).is_err());
    let mut too_long = vec![0u8; 32];
    assert!(zstd.decompress_exact(&valid, &mut too_long).is_err());

    // Corrupted magic must fail.
    assert!(
        zstd.decompress_exact(&[0xDE, 0xAD, 0xBE, 0xEF, 0x00], &mut dst)
            .is_err()
    );

    let mut jpeg = PureRustJpegDecompressor::new();
    let mut px = vec![0u8; 16 * 16 * 4];
    // Missing SOI.
    assert!(
        jpeg.decompress_bgra_into_slice(
            &[0x00, 0x00, 0x00, 0x00],
            JpegQuality::DEFAULT,
            16,
            16,
            &mut px
        )
        .is_err()
    );
    // Progressive SOF2 rejected.
    let prog_sof2 = [
        0xFF, 0xD8, 0xFF, 0xC2, 0x00, 0x11, 0x08, 0x00, 0x10, 0x00, 0x10, 0x03, 1, 0x11, 0, 2,
        0x11, 1, 3, 0x11, 1, 0xFF, 0xD9,
    ];
    assert!(
        jpeg.decompress_bgra_into_slice(&prog_sof2, JpegQuality::DEFAULT, 16, 16, &mut px)
            .is_err()
    );
    // Wrong dimensions in SOF0 rejected.
    let wrong_dim = [
        0xFF, 0xD8, 0xFF, 0xC0, 0x00, 0x11, 0x08, 0x00, 0x08, 0x00, 0x10, 0x03, 1, 0x11, 0, 2,
        0x11, 1, 3, 0x11, 1, 0xFF, 0xD9,
    ];
    assert!(
        jpeg.decompress_bgra_into_slice(&wrong_dim, JpegQuality::DEFAULT, 16, 16, &mut px)
            .is_err()
    );
    // Out-of-range quantization table index (>1) rejected.
    let bad_qtable = [
        0xFF, 0xD8, 0xFF, 0xC0, 0x00, 0x11, 0x08, 0x00, 0x10, 0x00, 0x10, 0x03, 1, 0x11, 2, 2,
        0x11, 1, 3, 0x11, 1, 0xFF, 0xD9,
    ];
    assert!(
        jpeg.decompress_bgra_into_slice(&bad_qtable, JpegQuality::DEFAULT, 16, 16, &mut px)
            .is_err()
    );
}

#[cfg(all(
    feature = "encode",
    feature = "decode",
    feature = "jpeg",
    feature = "pure-rust-decode"
))]
#[test]
#[cfg_attr(miri, ignore)]
fn pure_rust_decoder_matches_native_encoder_all_modes_cache_scroll_and_hybrid() {
    use std::num::NonZeroUsize;

    use crate::codec::Decoder;
    use crate::codec::Encoder;
    use crate::format::BufferFormat;
    use crate::format::CompressionMode;
    use crate::format::EncodeOptions;
    use crate::format::FrameSpec;
    use crate::format::JpegQuality;
    use crate::format::JpegSubsamp;
    use crate::format::TileCacheConfig;

    // 512x256 mixed frame:
    // - Top-left 128x128: solid fill
    // - Top-right of tile 0 (128x128): 4-color crisp UI text/stripes (Palette)
    // - Bottom half of tile 0 (256x128): smooth photographic gradient + noise (Hybrid JPEG / AosZstd)
    // - Tile 1 (256x256): rich photographic noise + varying alpha on Argb8888
    let w = 512usize;
    let h = 256usize;
    let stride = w * 4;
    let make_mixed_frame = |alpha_var: bool, shift_y: usize| -> Vec<u8> {
        let mut buf = vec![0u8; w * h * 4];
        for y in 0..h {
            let sy = (y + shift_y) % h;
            for x in 0..w {
                let off = y * stride + x * 4;
                let (b, g, r, a) = if x < 128 && sy < 128 {
                    (0x20, 0x40, 0x60, 0xFF)
                } else if x < 256 && sy < 128 {
                    let stripe = ((x / 4) ^ (sy / 8)) & 3;
                    match stripe {
                        0 => (0xFF, 0xFF, 0xFF, 0xFF),
                        1 => (0x10, 0x10, 0x10, 0xFF),
                        2 => (0xE0, 0x40, 0x20, 0xFF),
                        _ => (0x20, 0x80, 0xD0, 0xFF),
                    }
                } else {
                    let h1 = (x.wrapping_mul(37) ^ sy.wrapping_mul(73)).wrapping_mul(17);
                    let b = ((x * 2 + sy + (h1 & 15)) & 0xFF) as u8;
                    let g = ((sy * 3 + x / 2 + ((h1 >> 4) & 15)) & 0xFF) as u8;
                    let r = (((x + sy * 2) + ((h1 >> 8) & 15)) & 0xFF) as u8;
                    let a = if alpha_var {
                        ((x + sy * 3) & 0xFF) as u8
                    } else {
                        0xFF
                    };
                    (b, g, r, a)
                };
                buf[off] = b;
                buf[off + 1] = g;
                buf[off + 2] = r;
                buf[off + 3] = a;
            }
        }
        buf
    };

    // 1. Lossless + tile cache + scroll CopyRect + resize -> BIT-EXACT parity.
    for format in [BufferFormat::Xrgb8888, BufferFormat::Argb8888] {
        let spec = FrameSpec::tight(w as u32, h as u32, format).unwrap();
        let cache_cfg = TileCacheConfig {
            l2_budget_bytes: 16 * 1024 * 1024,
            max_slots: 1024,
        };
        let mut enc = Encoder::with_tile_cache(NonZeroUsize::new(2).unwrap(), cache_cfg).unwrap();
        let mut native_dec =
            Decoder::with_tile_cache(NonZeroUsize::new(2).unwrap(), 16 * 1024 * 1024, cache_cfg)
                .unwrap();
        let mut pure_dec = Decoder::with_pure_rust_tile_cache(
            NonZeroUsize::new(2).unwrap(),
            16 * 1024 * 1024,
            cache_cfg,
        )
        .unwrap();

        let f0 = make_mixed_frame(format.has_alpha(), 0);
        let f1 = make_mixed_frame(format.has_alpha(), 32); // triggers vertical scroll CopyRect
        let f2 = f0.clone(); // triggers tile cache hits back to f0

        let mut native_out = vec![0u8; w * h * 4];
        let mut pure_out = vec![0u8; w * h * 4];
        for (seq, frame) in [f0, f1, f2].into_iter().enumerate() {
            let opts = EncodeOptions::new()
                .with_frame_seq((seq + 1) as u64)
                .with_mode(CompressionMode::Lossless);
            let wire = enc.encode_frame(&frame, spec, &opts).unwrap();
            native_dec
                .decode_frame(&wire, &mut native_out, stride)
                .unwrap();
            pure_dec.decode_frame(&wire, &mut pure_out, stride).unwrap();
            assert_eq!(
                pure_out, native_out,
                "lossless parity failed on frame {seq} ({format:?})"
            );
            if format.has_alpha() {
                assert_eq!(pure_out, frame);
            }
        }
    }

    // 2. Hybrid JPEG across all subsampling modes, multiple qualities, opaque
    //    Xrgb8888, and translucent Argb8888 (including Split quadrant tiles!).
    for format in [BufferFormat::Xrgb8888, BufferFormat::Argb8888] {
        let spec = FrameSpec::tight(w as u32, h as u32, format).unwrap();
        let frame = make_mixed_frame(format.has_alpha(), 0);
        for subsamp in [
            JpegSubsamp::Sub444,
            JpegSubsamp::Sub422,
            JpegSubsamp::Sub420,
        ] {
            for q in [50u8, 75, 90, 95, 100] {
                let mut enc = Encoder::new(NonZeroUsize::new(2).unwrap()).unwrap();
                let mut native_dec = Decoder::new(NonZeroUsize::new(2).unwrap()).unwrap();
                let mut pure_dec = Decoder::new_pure_rust(NonZeroUsize::new(2).unwrap()).unwrap();
                let opts = EncodeOptions::new().with_mode(CompressionMode::Hybrid {
                    quality: JpegQuality::new(q).unwrap(),
                    subsamp,
                });
                let wire = enc.encode_frame(&frame, spec, &opts).unwrap();
                let mut native_out = vec![0u8; w * h * 4];
                let mut pure_out = vec![0u8; w * h * 4];
                native_dec
                    .decode_frame(&wire, &mut native_out, stride)
                    .unwrap();
                pure_dec.decode_frame(&wire, &mut pure_out, stride).unwrap();

                let mut max_rgb_diff = 0u8;
                let mut rgb_diff_sum = 0u64;
                for px in 0..(w * h) {
                    let off = px * 4;
                    for c in 0..3 {
                        let d = native_out[off + c].abs_diff(pure_out[off + c]);
                        max_rgb_diff = max_rgb_diff.max(d);
                        rgb_diff_sum += u64::from(d);
                    }
                    // Alpha must be bit-exact (0xFF on Xrgb8888, lossless alpha plane on Argb8888).
                    assert_eq!(
                        pure_out[off + 3],
                        native_out[off + 3],
                        "alpha mismatch at pixel {px} ({format:?}, {subsamp:?}, q={q})"
                    );
                }
                let mean_rgb_diff = rgb_diff_sum as f64 / (w * h * 3) as f64;
                assert!(
                    max_rgb_diff <= 6 && mean_rgb_diff < 1.0,
                    "JPEG RGB diff max={max_rgb_diff} mean={mean_rgb_diff:.3} too large for {format:?} {subsamp:?} q={q}"
                );
            }
        }
    }
}

#[cfg(all(
    feature = "encode",
    feature = "decode",
    feature = "jpeg",
    feature = "pure-rust-decode"
))]
#[test]
#[cfg_attr(miri, ignore)]
fn pure_rust_jpeg_matches_libjpeg_turbo_with_and_without_optimize_coding() {
    use std::num::NonZeroUsize;
    use std::sync::Mutex;

    use crate::format::JpegQuality;
    use crate::format::JpegSubsamp;
    use crate::pure_rust_decode::PureRustJpegDecompressor;
    use crate::sharding_compression::ShardingCompressor;
    use crate::sharding_compression::ShardingDecompressor;

    let mut comp = ShardingCompressor::new(NonZeroUsize::new(1).unwrap(), 1).unwrap();
    let mut decomp = ShardingDecompressor::new(NonZeroUsize::new(1).unwrap()).unwrap();
    let mut pure = PureRustJpegDecompressor::new();

    for (tw, th) in [(17usize, 19usize), (64, 64), (128, 96)] {
        let mut src = vec![0u8; tw * th * 4];
        for y in 0..th {
            for x in 0..tw {
                let off = (y * tw + x) * 4;
                src[off] = ((x * 5 + y * 3) & 0xFF) as u8;
                src[off + 1] = ((x * 2 + y * 7) & 0xFF) as u8;
                src[off + 2] = ((x * 11 + y) & 0xFF) as u8;
                src[off + 3] = 0xAA;
            }
        }
        for optimize_coding in [false, true] {
            for subsamp in [
                JpegSubsamp::Sub444,
                JpegSubsamp::Sub422,
                JpegSubsamp::Sub420,
            ] {
                let q = JpegQuality::new(85).unwrap();
                let jpeg_bytes_cell = Mutex::new(Vec::new());
                comp.pool.execute(1, |state| {
                    state.jpeg_pixels.clear();
                    state.jpeg_pixels.extend_from_slice(&src);
                    let encoded = state
                        .compress_jpeg_from_scratch(tw, th, q, subsamp, optimize_coding)
                        .unwrap();
                    *jpeg_bytes_cell.lock().unwrap() = encoded;
                });
                let jpeg_bytes = jpeg_bytes_cell.into_inner().unwrap();

                let native_out_cell = Mutex::new(vec![0u8; tw * th * 4]);
                decomp.pool.execute(1, |state| {
                    state
                        .decompress_jpeg_to_scratch(&jpeg_bytes, q, tw, th)
                        .unwrap();
                    native_out_cell
                        .lock()
                        .unwrap()
                        .copy_from_slice(&state.jpeg_pixels[..tw * th * 4]);
                });
                let native_out = native_out_cell.into_inner().unwrap();

                let mut pure_out = vec![0u8; tw * th * 4];
                pure.decompress_bgra_into_slice(&jpeg_bytes, q, tw, th, &mut pure_out)
                    .unwrap();

                let mut max_rgb_diff = 0u8;
                for px in 0..(tw * th) {
                    let off = px * 4;
                    assert_eq!(pure_out[off + 3], 0xFF);
                    for c in 0..3 {
                        max_rgb_diff =
                            max_rgb_diff.max(native_out[off + c].abs_diff(pure_out[off + c]));
                    }
                }
                assert!(
                    max_rgb_diff <= 3,
                    "max RGB diff {max_rgb_diff} exceeded tolerance for {tw}x{th} {subsamp:?} opt={optimize_coding}"
                );
            }
        }
    }
}

#[test]
fn video_mode_is_distinct_opt_in_from_default_lossless() {
    use crate::format::CompressionMode;

    assert_eq!(CompressionMode::default(), CompressionMode::Lossless);
    assert_ne!(CompressionMode::Video, CompressionMode::Lossless);
}

#[cfg(all(feature = "encode", feature = "decode"))]
#[test]
#[cfg_attr(miri, ignore)]
fn video_mode_encodes_losslessly_identical_to_lossless_in_speshka() {
    use crate::format::CompressionMode;

    let spec = FrameSpec::tight(96, 64, BufferFormat::Argb8888).unwrap();
    let mut pixels = vec![0u8; 96 * 64 * 4];
    for y in 0..64 {
        for x in 0..96 {
            let off = (y * 96 + x) * 4;
            pixels[off] = ((x * 5 + y * 3) & 0xFF) as u8;
            pixels[off + 1] = ((x * 7 + y * 11) & 0xFF) as u8;
            pixels[off + 2] = ((x ^ y) & 0xFF) as u8;
            pixels[off + 3] = if x < 16 { 0x80 } else { 0xFF };
        }
    }

    let workers = NonZeroUsize::MIN;
    let cache_cfg = TileCacheConfig::from_l2_bytes(4 * 1024 * 1024);
    let mut enc_lossless = Encoder::with_tile_cache(workers, cache_cfg).unwrap();
    let mut enc_video = Encoder::with_tile_cache(workers, cache_cfg).unwrap();

    let mut wire_lossless = Vec::new();
    let mut wire_video = Vec::new();
    enc_lossless
        .encode_frame_into(
            &pixels,
            spec,
            &EncodeOptions::new()
                .with_mode(CompressionMode::Lossless)
                .with_frame_seq(1),
            &mut wire_lossless,
        )
        .unwrap();
    enc_video
        .encode_frame_into(
            &pixels,
            spec,
            &EncodeOptions::new()
                .with_mode(CompressionMode::Video)
                .with_frame_seq(1),
            &mut wire_video,
        )
        .unwrap();
    assert_eq!(wire_video, wire_lossless);

    let mut decoder = Decoder::with_tile_cache(workers, 4 * 1024 * 1024, cache_cfg).unwrap();
    let mut out = vec![0u8; pixels.len()];
    decoder.decode_frame(&wire_video, &mut out, 96 * 4).unwrap();
    assert_eq!(out, pixels);
}

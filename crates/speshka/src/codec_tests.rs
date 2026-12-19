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

#[cfg(all(feature = "decode", not(feature = "jpeg")))]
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
            dict_ops: Vec::new(),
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

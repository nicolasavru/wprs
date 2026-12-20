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

use zstd::bulk::Compressor;
use zstd::zstd_safe;

use super::*;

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
fn test_video_frame_framing_roundtrip_and_bounds() {
    for codec in [VideoCodec::Av1, VideoCodec::H264, VideoCodec::H265] {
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
                        codec,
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
fn test_shared_frame_header_prefix_and_raw_header_validate() {
    let metadata = BufferMetadata {
        width: 640,
        height: 480,
        stride: 640 * 4 + 16,
        format: BufferFormat::Argb8888,
    };
    let raw_hdr = RawBufferHeader {
        frame_seq: 0x0102_0304_0506_0708,
        client: 0x1112_1314_1516_1718,
        surface: 0x2122_2324_2526_2728,
        metadata,
        incremental: true,
        copy_rects: Vec::new(),
        reset_tile_cache: None,
        dict_ops: Vec::new(),
        cache_seq: 0,
        tile_rects: Vec::new(),
    };
    let video_frame = VideoFrame {
        frame_seq: raw_hdr.frame_seq,
        client: raw_hdr.client_id(),
        surface: raw_hdr.surface_id(),
        metadata,
        codec: VideoCodec::Av1,
        color_space: VideoColorSpace::Bt709Full,
        dst_x: 0,
        dst_y: 0,
        dst_width: 640,
        dst_height: 480,
        encoded_width: 640,
        encoded_height: 480,
        is_keyframe: true,
        capture_ts_us: 0,
        payload: vec![0xAA, 0xBB],
    };

    let mut raw_wire = Vec::new();
    raw_hdr.framed_write(&mut raw_wire).unwrap();
    let mut video_wire = Vec::new();
    video_frame.framed_write(&mut video_wire).unwrap();

    // Shared 37-byte big-endian prefix must be bit-for-bit identical.
    assert_eq!(&raw_wire[..37], &video_wire[..37]);
    let mut expected_prefix = Vec::new();
    expected_prefix.extend_from_slice(&raw_hdr.frame_seq.to_be_bytes());
    expected_prefix.extend_from_slice(&raw_hdr.client.to_be_bytes());
    expected_prefix.extend_from_slice(&raw_hdr.surface.to_be_bytes());
    expected_prefix.extend_from_slice(&metadata.width.to_be_bytes());
    expected_prefix.extend_from_slice(&metadata.height.to_be_bytes());
    expected_prefix.extend_from_slice(&metadata.stride.to_be_bytes());
    expected_prefix.push(u8::from(metadata.format));
    assert_eq!(&raw_wire[..37], expected_prefix.as_slice());

    // `RawBufferHeader::framed_write` rejects invalid metadata, OOB tile rects,
    // oversized tile rects, and excessive tile counts without writing bytes.
    let bad_headers = [
        RawBufferHeader {
            metadata: BufferMetadata {
                width: 0,
                ..metadata
            },
            ..raw_hdr.clone()
        },
        RawBufferHeader {
            tile_rects: vec![TileRect {
                x: 600,
                y: 0,
                w: 41,
                h: 16,
            }],
            ..raw_hdr.clone()
        },
        RawBufferHeader {
            tile_rects: vec![TileRect {
                x: 0,
                y: 0,
                w: 257,
                h: 256,
            }],
            ..raw_hdr.clone()
        },
        RawBufferHeader {
            metadata: BufferMetadata {
                width: 2,
                height: 2,
                stride: 8,
                format: BufferFormat::Xrgb8888,
            },
            tile_rects: vec![
                TileRect {
                    x: 0,
                    y: 0,
                    w: 1,
                    h: 1,
                };
                5
            ],
            ..raw_hdr
        },
    ];
    for bad in bad_headers {
        assert!(bad.validate().is_err());
        let mut out = Vec::new();
        assert!(bad.framed_write(&mut out).is_err());
        assert!(out.is_empty());
    }
}

#[test]
fn test_vec_u8_and_object_bound_invariants() {
    assert!(
        speshka::format::zstd_compress_bound(MAX_OBJECT_UNCOMPRESSED_BYTES)
            <= MAX_OBJECT_COMPRESSED_BYTES,
        "MAX_OBJECT_COMPRESSED_BYTES ({MAX_OBJECT_COMPRESSED_BYTES}) must cover zstd compress_bound({MAX_OBJECT_UNCOMPRESSED_BYTES}) ({})",
        speshka::format::zstd_compress_bound(MAX_OBJECT_UNCOMPRESSED_BYTES)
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
    truncated_video[40..44].copy_from_slice(&0u32.to_be_bytes());
    truncated_video[44..48].copy_from_slice(&0u32.to_be_bytes());
    truncated_video[48..52].copy_from_slice(&640u32.to_be_bytes());
    truncated_video[52..56].copy_from_slice(&360u32.to_be_bytes());
    truncated_video[56..60].copy_from_slice(&640u32.to_be_bytes());
    truncated_video[60..64].copy_from_slice(&360u32.to_be_bytes());
    truncated_video[64..72].copy_from_slice(&0u64.to_be_bytes());
    truncated_video[72..76].copy_from_slice(&(MAX_VIDEO_FRAME_PAYLOAD_BYTES as u32).to_be_bytes());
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
fn test_compression_mode_rkyv_bytecheck_and_serde() {
    use crate::serialization::Event;

    // `rkyv` bytecheck rejects tampered out-of-range quality bytes on the wire.
    let sentinel_q = 73u8;
    let mode = CompressionMode::Hybrid {
        quality: JpegQuality::new(sentinel_q).unwrap(),
        subsamp: JpegSubsamp::Sub420,
    };
    let event = Event::SetCompressionMode(mode);
    let mut bytes = rkyv::to_bytes::<rancor::Error>(&event).unwrap();
    let decoded: Event = rkyv::from_bytes::<_, rancor::Error>(&bytes).unwrap();
    assert_eq!(decoded, event);

    let video_event = Event::SetCompressionMode(CompressionMode::Video);
    let video_bytes = rkyv::to_bytes::<rancor::Error>(&video_event).unwrap();
    let decoded_video: Event = rkyv::from_bytes::<_, rancor::Error>(&video_bytes).unwrap();
    assert_eq!(decoded_video, video_event);

    let q_idx = bytes
        .iter()
        .position(|&b| b == sentinel_q)
        .expect("serialized Event::SetCompressionMode(Hybrid) must contain quality byte");
    for valid_q in [MIN_JPEG_QUALITY, 50, MAX_JPEG_QUALITY] {
        bytes[q_idx] = valid_q;
        let roundtrip: Event = rkyv::from_bytes::<_, rancor::Error>(&bytes).unwrap();
        assert_eq!(
            roundtrip,
            Event::SetCompressionMode(CompressionMode::Hybrid {
                quality: JpegQuality::new(valid_q).unwrap(),
                subsamp: JpegSubsamp::Sub420,
            })
        );
    }
    for bad_q in [0u8, MAX_JPEG_QUALITY + 1, 255] {
        bytes[q_idx] = bad_q;
        assert!(
            rkyv::from_bytes::<Event, rancor::Error>(&bytes).is_err(),
            "rkyv bytecheck must reject invalid JPEG quality {bad_q}"
        );
    }

    // `serde` helpers round-trip JSON and RON (including `IMPLICIT_SOME` and omitted `Option`).
    #[derive(Debug, Eq, PartialEq, serde_derive::Deserialize, serde_derive::Serialize)]
    struct SerdeProbe {
        #[serde(with = "serde_jpeg_quality")]
        quality: JpegQuality,
        #[serde(default, with = "serde_opt_jpeg_quality")]
        opt_quality: Option<JpegQuality>,
        #[serde(with = "serde_jpeg_subsamp")]
        subsamp: JpegSubsamp,
        #[serde(default, with = "serde_opt_jpeg_subsamp")]
        opt_subsamp: Option<JpegSubsamp>,
        #[serde(with = "serde_compression_mode")]
        mode: CompressionMode,
    }

    let sample = SerdeProbe {
        quality: JpegQuality::new(82).unwrap(),
        opt_quality: Some(JpegQuality::new(75).unwrap()),
        subsamp: JpegSubsamp::Sub422,
        opt_subsamp: Some(JpegSubsamp::Sub420),
        mode,
    };
    let json = serde_json::to_string(&sample).unwrap();
    assert_eq!(serde_json::from_str::<SerdeProbe>(&json).unwrap(), sample);

    let ron_opts =
        ron::Options::default().with_default_extension(ron::extensions::Extensions::IMPLICIT_SOME);
    let from_ron: SerdeProbe = ron_opts
        .from_str("(quality: 82, opt_quality: 75, subsamp: Sub422, opt_subsamp: Sub420, mode: Hybrid(quality: 73, subsamp: Sub420))")
        .unwrap();
    assert_eq!(from_ron, sample);

    let omitted: SerdeProbe = ron_opts
        .from_str("(quality: 90, subsamp: Sub444, mode: Lossless)")
        .unwrap();
    assert_eq!(omitted.opt_quality, None);
    assert_eq!(omitted.opt_subsamp, None);
    assert_eq!(omitted.mode, CompressionMode::Lossless);

    let video_ron: SerdeProbe = ron_opts
        .from_str("(quality: 90, subsamp: Sub444, mode: Video)")
        .unwrap();
    assert_eq!(video_ron.mode, CompressionMode::Video);
    let video_json = serde_json::to_string(&video_ron).unwrap();
    assert_eq!(
        serde_json::from_str::<SerdeProbe>(&video_json).unwrap(),
        video_ron
    );
}

#[test]
fn test_video_enum_discriminants_and_invalid_tags() {
    for (variant, expected, name) in [
        (VideoCodec::Av1, 1u8, "av1"),
        (VideoCodec::H264, 2, "h264"),
        (VideoCodec::H265, 3, "h265"),
    ] {
        assert_eq!(u8::from(variant), expected);
        assert_eq!(VideoCodec::try_from(expected).unwrap(), variant);
        assert_eq!(variant.as_str(), name);
    }
    for bad in [0u8, 4, 255] {
        assert!(VideoCodec::try_from(bad).is_err());
    }

    for (variant, expected) in [
        (VideoColorSpace::Bt709Limited, 0u8),
        (VideoColorSpace::Bt709Full, 1),
    ] {
        assert_eq!(u8::from(variant), expected);
        assert_eq!(VideoColorSpace::try_from(expected).unwrap(), variant);
    }
    for bad in [2u8, 128, 255] {
        assert!(VideoColorSpace::try_from(bad).is_err());
    }
}

#[test]
fn test_peek_object_payload_len_uncompressed_zstd_and_errors() {
    // Uncompressed payload: 5-byte prefix + body.
    let mut raw = Vec::new();
    raw.extend_from_slice(&12u32.to_be_bytes());
    raw.push(u8::from(CompressionTag::Uncompressed));
    raw.extend_from_slice(&[0xAB; 12]);
    for prefix_len in 0..raw.len() {
        assert_eq!(peek_object_payload_len(&raw[..prefix_len]).unwrap(), None);
    }
    assert_eq!(peek_object_payload_len(&raw).unwrap(), Some(raw.len()));
    raw.extend_from_slice(&[1, 2, 3]);
    assert_eq!(peek_object_payload_len(&raw).unwrap(), Some(17));

    // Zstd payload: 9-byte prefix + compressed bytes.
    let mut zstd_wire = Vec::new();
    zstd_wire.extend_from_slice(&8192u32.to_be_bytes());
    zstd_wire.push(u8::from(CompressionTag::Zstd));
    zstd_wire.extend_from_slice(&20u32.to_be_bytes());
    zstd_wire.extend_from_slice(&[0xCD; 20]);
    for prefix_len in 0..zstd_wire.len() {
        assert_eq!(
            peek_object_payload_len(&zstd_wire[..prefix_len]).unwrap(),
            None
        );
    }
    assert_eq!(
        peek_object_payload_len(&zstd_wire).unwrap(),
        Some(zstd_wire.len())
    );

    // Invalid compression tag fails immediately at 5 bytes.
    let mut bad_tag = 4u32.to_be_bytes().to_vec();
    bad_tag.push(99);
    assert!(peek_object_payload_len(&bad_tag).is_err());

    // Oversized uncompressed payload fails immediately at 5 bytes.
    let mut big_raw = ((MAX_RAW_OBJECT_BYTES + 1) as u32).to_be_bytes().to_vec();
    big_raw.push(u8::from(CompressionTag::Uncompressed));
    assert!(peek_object_payload_len(&big_raw).is_err());

    // Oversized zstd uncompressed_size fails at 5 bytes; oversized compressed_len fails at 9 bytes.
    let mut big_uncomp = ((MAX_OBJECT_UNCOMPRESSED_BYTES + 1) as u32)
        .to_be_bytes()
        .to_vec();
    big_uncomp.push(u8::from(CompressionTag::Zstd));
    assert!(peek_object_payload_len(&big_uncomp).is_err());

    let mut big_comp = 8192u32.to_be_bytes().to_vec();
    big_comp.push(u8::from(CompressionTag::Zstd));
    big_comp.extend_from_slice(&((MAX_OBJECT_COMPRESSED_BYTES + 1) as u32).to_be_bytes());
    assert!(peek_object_payload_len(&big_comp).is_err());
}

// Upstream `rkyv 0.8`'s `Verify::verify(&self)` on `ArchivedVec` dereferences
// `RelPtr` outside `&self`'s Stacked Borrows tag; run under Tree Borrows via
// `-Zmiri-tree-borrows` + `--cfg miri_tree_borrows`.
#[test]
#[cfg_attr(all(miri, not(miri_tree_borrows)), ignore)]
fn test_archived_request_transport_lane_matches_request_lane() {
    use crate::serialization::ArchivedRequest;
    use crate::serialization::Request;
    use crate::serialization::Serializable;
    use crate::serialization::archived_request_transport_lane;
    use crate::serialization::serialize_object_into;
    use crate::serialization::wayland;
    use crate::serialization::xdg_shell;
    use crate::transport::TransportLane;

    let samples: Vec<Request> = vec![
        Request::HeartbeatAck {
            seq: 1,
            uplink_congested: false,
        },
        Request::CursorImage(wayland::CursorImage {
            serial: Some(2),
            seq: 1,
            status: wayland::CursorImageStatus::Hidden,
        }),
        Request::CursorImage(wayland::CursorImage {
            serial: Some(3),
            seq: 2,
            status: wayland::CursorImageStatus::Named(wayland::CursorShape::Pointer),
        }),
        Request::Toplevel(xdg_shell::ToplevelRequest {
            surface: wayland::ClientSurface {
                client: ClientId(1),
                surface: WlSurfaceId(2),
            },
            payload: xdg_shell::ToplevelRequestPayload::Move(xdg_shell::Move { serial: 7 }),
        }),
        Request::TextInput(wayland::TextInputRequest::Deactivate {
            id: wayland::TextInputId(1),
        }),
        Request::InitialSyncComplete,
        Request::ServerInfo {
            request_id: 9,
            payload_json: "{}".to_string(),
        },
        Request::Selection(wayland::SelectionMessage::Offer {
            kind: wayland::SelectionKind::Clipboard,
            selection_id: wayland::SelectionId(1),
            serial: None,
            mime_types: vec!["text/plain".to_string()],
        }),
        Request::Selection(wayland::SelectionMessage::Data {
            transfer_id: wayland::TransferId(2),
            chunk: wayland::DataToTransfer {
                data: vec![0x42; 16],
                eof: true,
            },
        }),
        Request::LoopbackData {
            conn_id: 4,
            data: vec![0x55; 64],
        },
        Request::LoopbackClose {
            conn_id: 4,
            write_eof: true,
        },
    ];

    for req in &samples {
        let bytes = serialize_object_into(req, AlignedVec::new()).unwrap();
        let archived = rkyv::access::<ArchivedRequest, rancor::Error>(&bytes).unwrap();
        assert_eq!(
            archived_request_transport_lane(archived),
            req.transport_lane(),
            "lane mismatch for {req:?}"
        );
    }
    assert_eq!(samples[0].transport_lane(), TransportLane::Interactive);
    assert_eq!(samples[5].transport_lane(), TransportLane::Primary);
    assert_eq!(samples[8].transport_lane(), TransportLane::Bulk);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_peek_request_transport_lane_uncompressed_and_zstd() {
    use crate::serialization::Request;
    use crate::serialization::Serializable;
    use crate::serialization::peek_request_transport_lane;
    use crate::serialization::serialize_object_into;
    use crate::transport::TransportLane;

    let mut comp = ObjectCompressor::new(1).unwrap();
    let mut decomp = ObjectDecompressor::new().unwrap();

    // Small uncompressed Interactive request.
    let interactive = Request::HeartbeatAck {
        seq: 42,
        uplink_congested: false,
    };
    let raw_bytes = serialize_object_into(&interactive, AlignedVec::new()).unwrap();
    let mut wire = Vec::new();
    comp.write_framed(&raw_bytes, &mut wire).unwrap();
    assert_eq!(wire[4], u8::from(CompressionTag::Uncompressed));
    assert_eq!(
        peek_request_transport_lane(&mut decomp, &wire).unwrap(),
        TransportLane::Interactive
    );

    // Large zstd-compressed Bulk request (> MAX_RAW_OBJECT_BYTES).
    let bulk = Request::LoopbackData {
        conn_id: 7,
        data: vec![0xAB; 8192],
    };
    let bulk_bytes = serialize_object_into(&bulk, AlignedVec::new()).unwrap();
    wire.clear();
    comp.write_framed(&bulk_bytes, &mut wire).unwrap();
    assert_eq!(wire[4], u8::from(CompressionTag::Zstd));
    assert_eq!(
        peek_request_transport_lane(&mut decomp, &wire).unwrap(),
        bulk.transport_lane()
    );
    assert_eq!(bulk.transport_lane(), TransportLane::Bulk);

    // Large zstd-compressed Primary request.
    let primary = Request::ServerInfo {
        request_id: 99,
        payload_json: "x".repeat(8192),
    };
    let primary_bytes = serialize_object_into(&primary, AlignedVec::new()).unwrap();
    wire.clear();
    comp.write_framed(&primary_bytes, &mut wire).unwrap();
    assert_eq!(wire[4], u8::from(CompressionTag::Zstd));
    assert_eq!(
        peek_request_transport_lane(&mut decomp, &wire).unwrap(),
        TransportLane::Primary
    );

    // Trailing bytes must fail loudly.
    wire.push(0);
    assert!(peek_request_transport_lane(&mut decomp, &wire).is_err());
}

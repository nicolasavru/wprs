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

use std::fs;
use std::fs::File;
use std::io::BufReader;
use std::io::Cursor;
use std::num::NonZeroUsize;
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;

use crate::buffer_pointer::BufferPointer;
use crate::filtering;
use crate::filtering::ServerTileCache;
use crate::filtering::ShadowBuffer;
use crate::serialization::ClientId;
use crate::serialization::CompressionMode;
use crate::serialization::VideoCodec;
use crate::serialization::VideoColorSpace;
use crate::serialization::VideoFrame;
use crate::serialization::framing::AlphaChannel;
use crate::serialization::framing::CacheHitRef;
use crate::serialization::framing::CacheHitRegion;
use crate::serialization::framing::CachePut;
use crate::serialization::framing::CompressedTile;
use crate::serialization::framing::CopyRect;
use crate::serialization::framing::EncodedBytes;
use crate::serialization::framing::JpegSubsamp;
use crate::serialization::framing::LeafPayload;
use crate::serialization::framing::RawBufferHeader;
use crate::serialization::framing::SubTile;
use crate::serialization::framing::TileCacheConfig;
use crate::serialization::framing::TilePayload;
use crate::serialization::framing::TileRect;
use crate::serialization::wayland::BufferFormat;
use crate::serialization::wayland::BufferMetadata;
use crate::serialization::wayland::WlSurfaceId;
use crate::sharding_compression::ShardingCompressor;
#[cfg(feature = "av1")]
use crate::video::svt_av1::Av1Encoder;
#[cfg(feature = "av1")]
use crate::video::svt_av1::Av1EncoderConfig;
use crate::wire_trace::MAX_HEADER_STRING_BYTES;
use crate::wire_trace::MAX_RECORD_PAYLOAD_BYTES;
use crate::wire_trace::RecordKind;
use crate::wire_trace::ReencodeConfig;
use crate::wire_trace::ReplayConfig;
use crate::wire_trace::ReplayedFrameKind;
use crate::wire_trace::WIRE_TRACE_MAGIC;
use crate::wire_trace::WIRE_TRACE_VERSION;
use crate::wire_trace::WireTraceHeader;
use crate::wire_trace::WireTraceReader;
use crate::wire_trace::WireTraceRecord;
use crate::wire_trace::WireTraceRecorder;
use crate::wire_trace::WireTraceReplayer;
use crate::wire_trace::WireTraceWriter;
use crate::wire_trace::decode_surface_seed_bgra;
use crate::wire_trace::encode_surface_seed_bgra;
use crate::wire_trace::fnv1a_64;
use crate::wire_trace::inspect_trace;
use crate::wire_trace::pack_bgra_rows;
use crate::wire_trace::reencode_trace;
use crate::wire_trace::tile_frame_wire_bytes;
use crate::wire_trace::validate_record_wire_path;

fn sample_header() -> WireTraceHeader {
    WireTraceHeader {
        version: WIRE_TRACE_VERSION,
        flags: 0,
        start_unix_ns: 1_700_000_000_123_456_789,
        tile_cache_l1_bytes: 32 * 1024 * 1024,
        tile_cache_l2_config: TileCacheConfig::from_l2_bytes(16 * 1024 * 1024),
        schema_hash: "0123456789abcdef".to_string(),
        build_version: "0.1.0".to_string(),
        simd_tier: "avx2+aes".to_string(),
    }
}

fn unique_temp_path(stem: &str) -> PathBuf {
    static NEXT_ID: AtomicU64 = AtomicU64::new(1);
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "wprs_wire_trace_{stem}_{}_{id}.wprst",
        std::process::id(),
    ))
}

fn make_textured_frame(width: usize, height: usize, seed: u8) -> Vec<u8> {
    let mut out = vec![0u8; width * height * 4];
    for y in 0..height {
        for x in 0..width {
            let off = (y * width + x) * 4;
            let h = (x
                .wrapping_mul(374_761_393)
                .wrapping_add(y.wrapping_mul(668_265_263))
                .wrapping_add(usize::from(seed).wrapping_mul(144_269_504)))
                ^ (y.wrapping_mul(17));
            if (x / 128 + y / 128) % 2 == 0 {
                // Smooth unique-per-row gradient tile (> 256 unique colors).
                out[off] = ((x + y * 3 + usize::from(seed) * 17) & 0xFF) as u8;
                out[off + 1] = ((y * 5 + x / 2 + usize::from(seed) * 29) & 0xFF) as u8;
                out[off + 2] = (((x ^ (y * 7)) + usize::from(seed) * 41) & 0xFF) as u8;
                out[off + 3] = 0xFF;
            } else {
                // Non-periodic pseudo-random UI/text-like rows so scroll probe
                // uniquely identifies vertical displacement.
                let v = (((h >> 8) ^ (h >> 16)) & 0xFF) as u8;
                out[off] = v;
                out[off + 1] = v.wrapping_add((y & 0x7F) as u8);
                out[off + 2] = 255u8.wrapping_sub(v);
                out[off + 3] = 0xFF;
            }
        }
    }
    out
}

fn encode_full_record(
    timestamp_ns: u64,
    client: ClientId,
    surface: WlSurfaceId,
    metadata: BufferMetadata,
    pixels: &[u8],
    shadow: &mut ShadowBuffer,
    server_cache: &mut ServerTileCache,
    compressor: &mut ShardingCompressor,
) -> WireTraceRecord {
    let mut stream_opt = None;
    filtering::filter_and_compress_full_streaming(
        BufferPointer::from_slice(pixels),
        client,
        surface,
        metadata,
        CompressionMode::Lossless,
        Some(shadow),
        Some(server_cache),
        compressor,
        |stream| stream_opt = Some(stream),
    );
    let stream = stream_opt.expect("full encode must produce stream");
    let tiles: Vec<CompressedTile> = stream.tiles.into_iter().collect();
    let wire_bytes = tile_frame_wire_bytes(&stream.header, &tiles);
    WireTraceRecord::TileFrame {
        timestamp_ns,
        wire_bytes,
        header: stream.header,
        tiles,
    }
}

fn encode_incremental_record(
    timestamp_ns: u64,
    client: ClientId,
    surface: WlSurfaceId,
    metadata: BufferMetadata,
    pixels: &[u8],
    shadow: &mut ShadowBuffer,
    server_cache: &mut ServerTileCache,
    compressor: &mut ShardingCompressor,
) -> Option<WireTraceRecord> {
    let mut stream_opt = None;
    let inc = filtering::filter_and_compress_incremental_streaming(
        BufferPointer::from_slice(pixels),
        client,
        surface,
        metadata,
        CompressionMode::Lossless,
        None,
        shadow,
        Some(server_cache),
        compressor,
        |stream| stream_opt = Some(stream),
    );
    if inc.is_unchanged() {
        return None;
    }
    let stream = stream_opt.expect("changed incremental encode must produce stream");
    let tiles: Vec<CompressedTile> = stream.tiles.into_iter().collect();
    let wire_bytes = tile_frame_wire_bytes(&stream.header, &tiles);
    Some(WireTraceRecord::TileFrame {
        timestamp_ns,
        wire_bytes,
        header: stream.header,
        tiles,
    })
}

#[test]
fn header_roundtrip_and_bounds_rejection() {
    let hdr = sample_header();
    let mut buf = Vec::new();
    let written = hdr.write_to(&mut buf).unwrap();
    assert_eq!(written as usize, buf.len());
    assert!(buf.starts_with(&WIRE_TRACE_MAGIC));

    let parsed = WireTraceHeader::read_from(&mut Cursor::new(&buf)).unwrap();
    assert_eq!(parsed, hdr);

    // Corrupt magic.
    let mut bad_magic = buf.clone();
    bad_magic[0] = b'X';
    assert!(WireTraceHeader::read_from(&mut Cursor::new(&bad_magic)).is_err());

    // Unsupported version.
    let mut bad_ver = buf.clone();
    bad_ver[8..12].copy_from_slice(&99u32.to_le_bytes());
    assert!(WireTraceHeader::read_from(&mut Cursor::new(&bad_ver)).is_err());

    // Unsupported flags.
    let mut bad_flags = buf.clone();
    bad_flags[12..16].copy_from_slice(&1u32.to_le_bytes());
    assert!(WireTraceHeader::read_from(&mut Cursor::new(&bad_flags)).is_err());

    // Invalid TileCacheConfig (0 budget with non-zero max_slots).
    let mut bad_cfg = buf.clone();
    let cfg_off = 8 + 4 + 4 + 8 + 8;
    bad_cfg[cfg_off..cfg_off + 4].copy_from_slice(&0u32.to_be_bytes());
    bad_cfg[cfg_off + 4..cfg_off + 8].copy_from_slice(&64u32.to_be_bytes());
    assert!(WireTraceHeader::read_from(&mut Cursor::new(&bad_cfg)).is_err());

    // Oversized header string (> MAX_HEADER_STRING_BYTES) rejected on write and read.
    let mut over_hdr = hdr.clone();
    over_hdr.schema_hash = "a".repeat(MAX_HEADER_STRING_BYTES + 1);
    assert!(over_hdr.write_to(&mut Vec::new()).is_err());

    let mut bad_str_len = buf.clone();
    let str_off = cfg_off + TileCacheConfig::WIRE_LEN;
    bad_str_len[str_off..str_off + 2]
        .copy_from_slice(&((MAX_HEADER_STRING_BYTES + 1) as u16).to_le_bytes());
    assert!(WireTraceHeader::read_from(&mut Cursor::new(&bad_str_len)).is_err());

    // Invalid UTF-8 in header string.
    let mut bad_utf8 = buf.clone();
    bad_utf8[str_off + 2] = 0xFF;
    assert!(WireTraceHeader::read_from(&mut Cursor::new(&bad_utf8)).is_err());

    // Truncated header.
    assert!(WireTraceHeader::read_from(&mut Cursor::new(&buf[..10])).is_err());
    assert!(WireTraceHeader::read_from(&mut Cursor::new(&buf[..buf.len() - 1])).is_err());
}

#[test]
fn all_five_record_kinds_roundtrip_and_exact_eof() {
    let hdr = sample_header();
    let meta = BufferMetadata {
        width: 144,
        height: 8,
        stride: 144 * 4,
        format: BufferFormat::Argb8888,
    };
    let tile_rects = vec![
        TileRect {
            x: 0,
            y: 0,
            w: 8,
            h: 4,
        },
        TileRect {
            x: 8,
            y: 0,
            w: 136,
            h: 4,
        },
        TileRect {
            x: 0,
            y: 4,
            w: 136,
            h: 4,
        },
        TileRect {
            x: 136,
            y: 4,
            w: 8,
            h: 4,
        },
    ];
    let frame_header = RawBufferHeader {
        client: ClientId(7),
        surface: WlSurfaceId(11),
        frame_seq: 42,
        metadata: meta,
        incremental: false,
        cache_seq: 3,
        reset_tile_cache: Some(TileCacheConfig::from_l2_bytes(4 * 1024 * 1024)),
        dict_ops: Vec::new(),
        copy_rects: Vec::new(),
        tile_rects,
    };
    let tiles = vec![
        CompressedTile {
            tile_idx: 0,
            cache_put: None,
            payload: TilePayload::Leaf(LeafPayload::Solid([10, 20, 30, 255])),
        },
        CompressedTile {
            tile_idx: 1,
            cache_put: Some(CachePut::small(1)),
            payload: TilePayload::Leaf(LeafPayload::Palette {
                has_alpha: true,
                palette: vec![1, 2, 3, 255, 4, 5, 6, 200],
                // 136 * 4 = 544 pixels at 1 bpp = 68 bytes.
                data: EncodedBytes::Uncompressed(vec![0u8; 68]),
            }),
        },
        CompressedTile {
            tile_idx: 2,
            cache_put: None,
            payload: TilePayload::Split(vec![
                SubTile {
                    rect: TileRect {
                        x: 0,
                        y: 4,
                        w: 128,
                        h: 4,
                    },
                    payload: LeafPayload::AosZstd {
                        predictors: vec![0u8; 1],
                        // 128 * 4 = 512 pixels * 3 B = 1536 bytes.
                        color: EncodedBytes::Uncompressed(vec![9u8; 512 * 3]),
                        alpha: AlphaChannel::Constant(255),
                    },
                },
                SubTile {
                    rect: TileRect {
                        x: 128,
                        y: 4,
                        w: 8,
                        h: 4,
                    },
                    payload: LeafPayload::Jpeg {
                        quality: 90,
                        data: vec![0xFF, 0xD8, 0xFF, 0xD9],
                        alpha: AlphaChannel::Omitted,
                    },
                },
            ]),
        },
        CompressedTile {
            tile_idx: 3,
            cache_put: None,
            payload: TilePayload::CacheHit(CacheHitRef {
                slot_id: 1,
                region: CacheHitRegion::Full,
            }),
        },
    ];
    let tile_wire_bytes = tile_frame_wire_bytes(&frame_header, &tiles);

    let inc_header = RawBufferHeader {
        client: ClientId(7),
        surface: WlSurfaceId(11),
        frame_seq: 43,
        metadata: meta,
        incremental: true,
        cache_seq: 4,
        reset_tile_cache: None,
        dict_ops: Vec::new(),
        copy_rects: vec![CopyRect {
            src_x: 0,
            src_y: 0,
            dst_x: 0,
            dst_y: 4,
            w: 8,
            h: 4,
        }],
        tile_rects: vec![TileRect {
            x: 0,
            y: 0,
            w: 8,
            h: 4,
        }],
    };
    let inc_tiles = vec![CompressedTile {
        tile_idx: 0,
        cache_put: None,
        payload: TilePayload::Leaf(LeafPayload::Solid([1, 2, 3, 200])),
    }];
    let inc_wire_bytes = tile_frame_wire_bytes(&inc_header, &inc_tiles);

    let video = VideoFrame {
        frame_seq: 44,
        client: ClientId(7),
        surface: WlSurfaceId(12),
        metadata: BufferMetadata {
            width: 64,
            height: 64,
            stride: 64 * 4,
            format: BufferFormat::Xrgb8888,
        },
        codec: VideoCodec::Av1,
        color_space: VideoColorSpace::Bt709Full,
        dst_x: 0,
        dst_y: 0,
        dst_width: 64,
        dst_height: 64,
        encoded_width: 64,
        encoded_height: 64,
        is_keyframe: true,
        capture_ts_us: 0,
        payload: vec![0x12, 0x00, 0x0A, 0x05],
    };
    let video_wire_bytes = video.wire_bytes();

    let records = vec![
        WireTraceRecord::SurfaceSeed {
            timestamp_ns: 100,
            client: ClientId(7),
            surface: WlSurfaceId(11),
            metadata: meta,
            zstd_bgra: vec![0x28, 0xB5, 0x2F, 0xFD, 0x01, 0x02],
        },
        WireTraceRecord::TileFrame {
            timestamp_ns: 200,
            wire_bytes: tile_wire_bytes,
            header: frame_header,
            tiles,
        },
        WireTraceRecord::TileFrame {
            timestamp_ns: 300,
            wire_bytes: inc_wire_bytes,
            header: inc_header,
            tiles: inc_tiles,
        },
        WireTraceRecord::VideoFrame {
            timestamp_ns: 400,
            wire_bytes: video_wire_bytes,
            frame: video,
        },
        WireTraceRecord::ResetTileCache { timestamp_ns: 500 },
        WireTraceRecord::SurfaceDestroyed {
            timestamp_ns: 600,
            client: ClientId(7),
            surface: WlSurfaceId(11),
        },
    ];

    let mut raw = Vec::new();
    let mut writer = WireTraceWriter::new(&mut raw, &hdr).unwrap();
    for rec in &records {
        writer.write_record(rec).unwrap();
    }
    writer.flush().unwrap();
    assert_eq!(writer.bytes_written() as usize, raw.len());

    let mut reader = WireTraceReader::new(Cursor::new(&raw)).unwrap();
    assert_eq!(reader.header(), &hdr);
    for expected in &records {
        let got = reader
            .next_record()
            .unwrap()
            .expect("expected trace record");
        assert_eq!(&got, expected);
    }
    // Exact EOF at record boundary returns Ok(None) cleanly and repeatably.
    assert_eq!(reader.next_record().unwrap(), None);
    assert_eq!(reader.next_record().unwrap(), None);

    // Inspect without pixel decode counts every record kind and tile kind.
    let mut inspect_reader = WireTraceReader::new(Cursor::new(&raw)).unwrap();
    let report = inspect_trace(&mut inspect_reader, false).unwrap();
    assert_eq!(report.tile_frames, 2);
    assert_eq!(report.video_frames, 1);
    assert_eq!(report.surface_seeds, 1);
    assert_eq!(report.cache_resets, 1);
    assert_eq!(report.surfaces_destroyed, 1);
    assert_eq!(report.per_tile_counts.solid, 2);
    assert_eq!(report.per_tile_counts.palette, 1);
    assert_eq!(report.per_tile_counts.aos_zstd, 1);
    assert_eq!(report.per_tile_counts.jpeg, 1);
    assert_eq!(report.per_tile_counts.cache_hit, 1);
    assert_eq!(report.per_tile_counts.copy_rect, 1);
    assert_eq!(report.per_tile_counts.av1, 1);
    assert!(!report.truncated_tail);
}

#[test]
fn record_bounds_and_corruption_rejection() {
    let hdr = sample_header();
    let mut base = Vec::new();
    let mut writer = WireTraceWriter::new(&mut base, &hdr).unwrap();
    writer
        .write_record(&WireTraceRecord::ResetTileCache { timestamp_ns: 10 })
        .unwrap();
    let header_len = hdr.write_to(&mut Vec::new()).unwrap() as usize;

    // Unknown record kind.
    let mut bad_kind = base[..header_len].to_vec();
    bad_kind.push(99);
    bad_kind.extend_from_slice(&0u64.to_le_bytes());
    bad_kind.extend_from_slice(&0u32.to_le_bytes());
    let mut r = WireTraceReader::new(Cursor::new(&bad_kind)).unwrap();
    assert!(r.next_record().is_err());

    // Truncated record header (only 5 bytes after header).
    let mut trunc_hdr = base[..header_len].to_vec();
    trunc_hdr.extend_from_slice(&[u8::from(RecordKind::ResetTileCache), 1, 2, 3, 4]);
    let mut r = WireTraceReader::new(Cursor::new(&trunc_hdr)).unwrap();
    assert!(r.next_record().is_err());

    // Oversized payload_len (> MAX_RECORD_PAYLOAD_BYTES).
    let mut over_len = base[..header_len].to_vec();
    over_len.push(u8::from(RecordKind::ResetTileCache));
    over_len.extend_from_slice(&0u64.to_le_bytes());
    over_len.extend_from_slice(&((MAX_RECORD_PAYLOAD_BYTES as u32) + 1).to_le_bytes());
    let mut r = WireTraceReader::new(Cursor::new(&over_len)).unwrap();
    assert!(r.next_record().is_err());

    // Truncated payload (claims 16 bytes, supplies 4).
    let mut trunc_payload = base[..header_len].to_vec();
    trunc_payload.push(u8::from(RecordKind::SurfaceDestroyed));
    trunc_payload.extend_from_slice(&5u64.to_le_bytes());
    trunc_payload.extend_from_slice(&16u32.to_le_bytes());
    trunc_payload.extend_from_slice(&[0u8; 4]);
    let mut r = WireTraceReader::new(Cursor::new(&trunc_payload)).unwrap();
    assert!(r.next_record().is_err());

    // Inspect with tolerant_eof=true recovers prefix before truncated tail.
    let mut with_tail = base.clone();
    with_tail.push(u8::from(RecordKind::SurfaceDestroyed));
    with_tail.extend_from_slice(&99u64.to_le_bytes());
    with_tail.extend_from_slice(&16u32.to_le_bytes());
    with_tail.extend_from_slice(&[1, 2, 3]);
    let mut r_strict = WireTraceReader::new(Cursor::new(&with_tail)).unwrap();
    assert!(inspect_trace(&mut r_strict, false).is_err());
    let mut r_tol = WireTraceReader::new(Cursor::new(&with_tail)).unwrap();
    let rep = inspect_trace(&mut r_tol, true).unwrap();
    assert_eq!(rep.cache_resets, 1);
    assert!(rep.truncated_tail);
    assert!(rep.tail_error.is_some());

    // ResetTileCache with non-zero payload length rejected.
    let mut bad_reset = base[..header_len].to_vec();
    bad_reset.push(u8::from(RecordKind::ResetTileCache));
    bad_reset.extend_from_slice(&1u64.to_le_bytes());
    bad_reset.extend_from_slice(&2u32.to_le_bytes());
    bad_reset.extend_from_slice(&[0, 0]);
    let mut r = WireTraceReader::new(Cursor::new(&bad_reset)).unwrap();
    assert!(r.next_record().is_err());

    // SurfaceDestroyed with wrong payload length rejected.
    let mut bad_destroy = base[..header_len].to_vec();
    bad_destroy.push(u8::from(RecordKind::SurfaceDestroyed));
    bad_destroy.extend_from_slice(&1u64.to_le_bytes());
    bad_destroy.extend_from_slice(&8u32.to_le_bytes());
    bad_destroy.extend_from_slice(&[0u8; 8]);
    let mut r = WireTraceReader::new(Cursor::new(&bad_destroy)).unwrap();
    assert!(r.next_record().is_err());

    // Non-packed SurfaceSeed metadata rejected on write.
    let mut bad_seed_out = Vec::new();
    let mut w = WireTraceWriter::new(&mut bad_seed_out, &hdr).unwrap();
    let res = w.write_record(&WireTraceRecord::SurfaceSeed {
        timestamp_ns: 1,
        client: ClientId(1),
        surface: WlSurfaceId(1),
        metadata: BufferMetadata {
            width: 4,
            height: 4,
            stride: 32,
            format: BufferFormat::Argb8888,
        },
        zstd_bgra: vec![1, 2, 3],
    });
    assert!(res.is_err());
}

#[test]
fn pack_bgra_rows_hash_and_path_validation() {
    // 2x2 frame with stride 16 (8 visible bytes + 8 padding bytes per row).
    let src = [
        1, 2, 3, 4, 5, 6, 7, 8, 99, 99, 99, 99, 99, 99, 99, 99, // row 0
        9, 10, 11, 12, 13, 14, 15, 16, 88, 88, 88, 88, 88, 88, 88, 88, // row 1
    ];
    let packed = pack_bgra_rows(&src, 16, 2, 2).unwrap();
    assert_eq!(
        packed,
        vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
    );
    assert_eq!(fnv1a_64(&packed), fnv1a_64(&packed));
    assert_ne!(fnv1a_64(&packed), fnv1a_64(&src));

    assert!(pack_bgra_rows(&src, 4, 2, 2).is_err());
    assert!(pack_bgra_rows(&src[..10], 16, 2, 2).is_err());

    assert!(validate_record_wire_path(std::path::Path::new("/tmp/a.wprst")).is_ok());
    assert!(validate_record_wire_path(std::path::Path::new("")).is_err());
    assert!(validate_record_wire_path(std::path::Path::new("   ")).is_err());
    assert!(validate_record_wire_path(std::path::Path::new("bad\0path")).is_err());
}

#[test]
#[cfg_attr(miri, ignore)]
fn recorder_background_writer_permissions_and_flush() {
    let path = unique_temp_path("rec");
    // Pre-create with overly permissive 0o644 to verify WireTraceRecorder
    // tightens existing files to 0o600 too.
    fs::write(&path, b"stale").unwrap();
    #[cfg(unix)]
    fs::set_permissions(&path, fs::Permissions::from_mode(0o644)).unwrap();

    let hdr = WireTraceHeader::for_current_process(
        16 * 1024 * 1024,
        TileCacheConfig::from_l2_bytes(8 * 1024 * 1024),
    );
    let recorder = WireTraceRecorder::start(&path, &hdr).unwrap();

    #[cfg(unix)]
    {
        let mode = fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "wire trace file must have 0600 permissions");
    }

    let meta = BufferMetadata {
        width: 16,
        height: 16,
        stride: 16 * 4,
        format: BufferFormat::Xrgb8888,
    };
    let seed_bgra = make_textured_frame(16, 16, 5);
    assert!(recorder.try_record_uncompressed_seed(
        10,
        ClientId(1),
        WlSurfaceId(2),
        meta,
        seed_bgra.clone(),
    ));
    assert!(recorder.try_record(WireTraceRecord::ResetTileCache { timestamp_ns: 20 }));
    assert!(recorder.try_record(WireTraceRecord::SurfaceDestroyed {
        timestamp_ns: 30,
        client: ClientId(1),
        surface: WlSurfaceId(2),
    }));

    let final_status = recorder.stop();
    assert!(!final_status.active);
    assert_eq!(final_status.dropped_frames, 0);
    assert_eq!(final_status.last_error, None);
    assert!(final_status.bytes_written > 0);

    let mut reader = WireTraceReader::new(BufReader::new(File::open(&path).unwrap())).unwrap();
    assert_eq!(reader.header(), &hdr);

    let rec1 = reader.next_record().unwrap().unwrap();
    match rec1 {
        WireTraceRecord::SurfaceSeed {
            client,
            surface,
            metadata,
            zstd_bgra,
            ..
        } => {
            assert_eq!(client, ClientId(1));
            assert_eq!(surface, WlSurfaceId(2));
            assert_eq!(metadata, meta);
            let decoded = decode_surface_seed_bgra(&zstd_bgra, seed_bgra.len()).unwrap();
            assert_eq!(decoded, seed_bgra);
        },
        other => panic!("expected SurfaceSeed, got {other:?}"),
    }
    assert!(matches!(
        reader.next_record().unwrap().unwrap(),
        WireTraceRecord::ResetTileCache { timestamp_ns: 20 }
    ));
    assert!(matches!(
        reader.next_record().unwrap().unwrap(),
        WireTraceRecord::SurfaceDestroyed {
            timestamp_ns: 30,
            client: ClientId(1),
            surface: WlSurfaceId(2),
        }
    ));
    assert_eq!(reader.next_record().unwrap(), None);

    let _ = fs::remove_file(&path);
}

#[test]
#[cfg_attr(miri, ignore)]
fn replayer_lockstep_tile_cache_copyrect_seed_reset_and_destroy() {
    let width = 512usize;
    let height = 512usize;
    let meta = BufferMetadata {
        width: width as i32,
        height: height as i32,
        stride: (width * 4) as i32,
        format: BufferFormat::Xrgb8888,
    };
    let l2_cfg = TileCacheConfig::from_l2_bytes(16 * 1024 * 1024);
    let hdr = WireTraceHeader::for_current_process(16 * 1024 * 1024, l2_cfg);

    let mut comp = ShardingCompressor::new(NonZeroUsize::new(2).unwrap(), 1).unwrap();
    let mut server_cache = ServerTileCache::with_config(l2_cfg);
    let mut shadow_s1 = ShadowBuffer::new();
    let mut shadow_s2 = ShadowBuffer::new();

    // Frame 0 on surface 1: full textured frame.
    let f0 = make_textured_frame(width, height, 1);
    // Frame 1 on surface 1: vertical scroll by 32 px + new bottom band (exercises CopyRect!).
    let mut f1 = vec![0u8; width * height * 4];
    let shift = 32 * width * 4;
    f1[..f0.len() - shift].copy_from_slice(&f0[shift..]);
    let bottom = make_textured_frame(width, 32, 99);
    f1[f0.len() - shift..].copy_from_slice(&bottom);
    // Frame 2 on surface 1: back to f0 (exercises tile-cache CacheHit!).
    let f2 = f0.clone();

    // Surface 2 starts mid-session from a SurfaceSeed, then gets an incremental delta.
    let s2_seed = make_textured_frame(width, height, 42);
    let mut s2_f1 = s2_seed.clone();
    for y in 0..32 {
        for x in 0..64 {
            let off = (y * width + x) * 4;
            s2_f1[off..off + 4].copy_from_slice(&[10, 200, 40, 255]);
        }
    }

    let r0 = encode_full_record(
        1_000_000,
        ClientId(1),
        WlSurfaceId(1),
        meta,
        &f0,
        &mut shadow_s1,
        &mut server_cache,
        &mut comp,
    );
    let r1 = encode_incremental_record(
        2_000_000,
        ClientId(1),
        WlSurfaceId(1),
        meta,
        &f1,
        &mut shadow_s1,
        &mut server_cache,
        &mut comp,
    )
    .expect("scrolled frame must be non-empty");
    let r2 = encode_incremental_record(
        3_000_000,
        ClientId(1),
        WlSurfaceId(1),
        meta,
        &f2,
        &mut shadow_s1,
        &mut server_cache,
        &mut comp,
    )
    .expect("tab-switch-back frame must be non-empty");

    // Seed shadow_s2 without emitting a full wire frame, then encode incremental delta.
    let _snap = filtering::snapshot_full_frame(
        BufferPointer::from_slice(&s2_seed),
        meta,
        CompressionMode::Lossless,
        &mut shadow_s2,
        None,
        &mut comp,
    );
    let r_seed = WireTraceRecord::SurfaceSeed {
        timestamp_ns: 4_000_000,
        client: ClientId(1),
        surface: WlSurfaceId(2),
        metadata: meta,
        zstd_bgra: encode_surface_seed_bgra(&s2_seed).unwrap(),
    };
    let r_s2_inc = encode_incremental_record(
        4_500_000,
        ClientId(1),
        WlSurfaceId(2),
        meta,
        &s2_f1,
        &mut shadow_s2,
        &mut server_cache,
        &mut comp,
    )
    .expect("s2 incremental delta must be non-empty");

    // Simulate disconnect/cache reset followed by a fresh full frame and teardown.
    server_cache.reset_for_peer();
    let r_reset = WireTraceRecord::ResetTileCache {
        timestamp_ns: 5_000_000,
    };
    let f3 = make_textured_frame(width, height, 77);
    let r3 = encode_full_record(
        6_000_000,
        ClientId(1),
        WlSurfaceId(1),
        meta,
        &f3,
        &mut shadow_s1,
        &mut server_cache,
        &mut comp,
    );
    let r_destroy_1 = WireTraceRecord::SurfaceDestroyed {
        timestamp_ns: 7_000_000,
        client: ClientId(1),
        surface: WlSurfaceId(1),
    };
    let r_destroy_2 = WireTraceRecord::SurfaceDestroyed {
        timestamp_ns: 7_100_000,
        client: ClientId(1),
        surface: WlSurfaceId(2),
    };

    let mut raw = Vec::new();
    let mut writer = WireTraceWriter::new(&mut raw, &hdr).unwrap();
    for rec in [
        r0,
        r1,
        r2,
        r_seed,
        r_s2_inc,
        r_reset,
        r3,
        r_destroy_1,
        r_destroy_2,
    ] {
        writer.write_record(&rec).unwrap();
    }
    writer.flush().unwrap();

    // Replay and verify exact bit-for-bit pixel match on every frame.
    let expected = [
        (WlSurfaceId(1), ReplayedFrameKind::TileFull, f0.as_slice()),
        (
            WlSurfaceId(1),
            ReplayedFrameKind::TileIncremental,
            f1.as_slice(),
        ),
        (
            WlSurfaceId(1),
            ReplayedFrameKind::TileIncremental,
            f2.as_slice(),
        ),
        (
            WlSurfaceId(2),
            ReplayedFrameKind::TileIncremental,
            s2_f1.as_slice(),
        ),
        (WlSurfaceId(1), ReplayedFrameKind::TileFull, f3.as_slice()),
    ];

    let mut reader = WireTraceReader::new(Cursor::new(&raw)).unwrap();
    let mut replayer = WireTraceReplayer::new(
        reader.header().clone(),
        ReplayConfig {
            threads: Some(2),
            tile_cache_l1_bytes: Some(8 * 1024 * 1024),
        },
    )
    .unwrap();
    let mut seen = 0usize;
    let stats = replayer
        .replay_frames(&mut reader, |frame| {
            let (exp_surf, exp_kind, exp_px) = expected[seen];
            assert_eq!(frame.index, seen as u64);
            assert_eq!(frame.surface, exp_surf);
            assert_eq!(frame.kind, exp_kind);
            assert_eq!(frame.pixels, exp_px);
            assert_eq!(frame.frame_hash, fnv1a_64(exp_px));
            seen += 1;
            Ok(())
        })
        .unwrap();
    assert_eq!(seen, expected.len());
    assert_eq!(stats.tile_frames, 5);
    assert_eq!(stats.surface_seeds, 1);
    assert_eq!(stats.cache_resets, 1);
    assert_eq!(stats.surfaces_destroyed, 2);
    assert!(
        stats.per_tile_counts.copy_rect > 0,
        "expected CopyRect on vertical scroll"
    );
    assert!(
        stats.per_tile_counts.cache_hit > 0,
        "expected CacheHit when restoring earlier frame"
    );

    // Offline A/B re-encode: Lossless must achieve 100% pixel-hash parity.
    let mut reenc_reader = WireTraceReader::new(Cursor::new(&raw)).unwrap();
    let lossless_report = reencode_trace(
        &mut reenc_reader,
        ReencodeConfig {
            mode: CompressionMode::Lossless,
            tile_cache_l2_config: l2_cfg,
            tile_cache_l1_bytes: Some(8 * 1024 * 1024),
            threads: Some(2),
        },
    )
    .unwrap();
    assert_eq!(lossless_report.frames, 5);
    assert!(lossless_report.lossless_parity_ok);
    assert!(lossless_report.recorded_total_bytes > 0);
    assert!(lossless_report.reencoded_total_bytes > 0);
    assert!(lossless_report.tile_cache_hits > 0);

    // Offline A/B re-encode under Hybrid with disabled L2 cache runs cleanly.
    let mut hybrid_reader = WireTraceReader::new(Cursor::new(&raw)).unwrap();
    let hybrid_report = reencode_trace(
        &mut hybrid_reader,
        ReencodeConfig {
            mode: CompressionMode::Hybrid {
                quality: 80,
                subsamp: JpegSubsamp::Sub420,
            },
            tile_cache_l2_config: TileCacheConfig::DISABLED,
            tile_cache_l1_bytes: None,
            threads: Some(2),
        },
    )
    .unwrap();
    assert_eq!(hybrid_report.frames, 5);
    assert_eq!(hybrid_report.tile_cache_hits, 0);
    assert_eq!(hybrid_report.tile_cache_puts, 0);
    assert_eq!(hybrid_report.tile_cache_l2_budget_bytes, 0);
}

#[test]
#[cfg_attr(miri, ignore)]
fn video_frame_replay_handles_av1_feature_gate() {
    let hdr = sample_header();
    let meta = BufferMetadata {
        width: 128,
        height: 128,
        stride: 128 * 4,
        format: BufferFormat::Xrgb8888,
    };

    #[cfg(feature = "av1")]
    let payload = {
        let mut enc = Av1Encoder::new(Av1EncoderConfig {
            width: 128,
            height: 128,
            fps_num: 30,
            fps_den: 1,
            target_bitrate_kbps: 1000,
            preset: 11,
            max_threads: 2,
            color_space: VideoColorSpace::Bt709Full,
        })
        .unwrap();
        let src = make_textured_frame(128, 128, 15);
        enc.encode_bgra(&src, 128 * 4, true, 1000).unwrap().data
    };
    #[cfg(not(feature = "av1"))]
    let payload = vec![0x12, 0x00, 0x0A, 0x05];

    let frame = VideoFrame {
        frame_seq: 1,
        client: ClientId(1),
        surface: WlSurfaceId(9),
        metadata: meta,
        codec: VideoCodec::Av1,
        color_space: VideoColorSpace::Bt709Full,
        dst_x: 0,
        dst_y: 0,
        dst_width: 128,
        dst_height: 128,
        encoded_width: 128,
        encoded_height: 128,
        is_keyframe: true,
        capture_ts_us: 0,
        payload,
    };
    let wire_bytes = frame.wire_bytes();

    let mut raw = Vec::new();
    let mut writer = WireTraceWriter::new(&mut raw, &hdr).unwrap();
    writer
        .write_record(&WireTraceRecord::VideoFrame {
            timestamp_ns: 1234,
            wire_bytes,
            frame,
        })
        .unwrap();
    writer.flush().unwrap();

    let mut reader = WireTraceReader::new(Cursor::new(&raw)).unwrap();
    let mut replayer = WireTraceReplayer::new(
        reader.header().clone(),
        ReplayConfig {
            threads: Some(1),
            tile_cache_l1_bytes: None,
        },
    )
    .unwrap();

    #[cfg(feature = "av1")]
    {
        let mut count = 0u64;
        let stats = replayer
            .replay_frames(&mut reader, |rf| {
                assert_eq!(rf.kind, ReplayedFrameKind::Video);
                assert_eq!(rf.pixels.len(), 128 * 128 * 4);
                count += 1;
                Ok(())
            })
            .unwrap();
        assert_eq!(count, 1);
        assert_eq!(stats.video_frames, 1);
        assert_eq!(stats.per_tile_counts.av1, 1);
    }

    #[cfg(not(feature = "av1"))]
    {
        let err = replayer.replay_frames(&mut reader, |_| Ok(())).unwrap_err();
        let msg = format!("{err:#}");
        assert!(
            msg.contains("av1"),
            "expected clear av1 feature error, got: {msg}"
        );
    }
}

#[test]
#[cfg(unix)]
#[cfg_attr(miri, ignore)]
fn recorder_rejects_symlinks_and_non_regular_files() {
    use std::os::unix::fs::OpenOptionsExt;
    use std::os::unix::fs::symlink;

    let hdr = sample_header();

    // 1. Existing target file behind a symlink must be rejected without
    //    clobbering the target.
    let target = unique_temp_path("symlink_target");
    let link = unique_temp_path("symlink_existing");
    let _ = fs::remove_file(&target);
    let _ = fs::remove_file(&link);
    fs::write(&target, b"preserve-me").unwrap();
    symlink(&target, &link).unwrap();
    let err = WireTraceRecorder::start(&link, &hdr).err();
    assert!(
        err.is_some(),
        "WireTraceRecorder::start must reject existing symlink"
    );
    assert_eq!(
        fs::read(&target).unwrap(),
        b"preserve-me",
        "symlink target must not be truncated or overwritten"
    );
    let _ = fs::remove_file(&link);
    let _ = fs::remove_file(&target);

    // 2. Dangling symlink must be rejected without creating its target.
    let missing_target = unique_temp_path("dangling_target");
    let dangling_link = unique_temp_path("symlink_dangling");
    let _ = fs::remove_file(&missing_target);
    let _ = fs::remove_file(&dangling_link);
    symlink(&missing_target, &dangling_link).unwrap();
    let err = WireTraceRecorder::start(&dangling_link, &hdr).err();
    assert!(
        err.is_some(),
        "WireTraceRecorder::start must reject dangling symlink"
    );
    assert!(
        !missing_target.exists(),
        "dangling symlink target must not be created"
    );
    let _ = fs::remove_file(&dangling_link);

    // 3. FIFO (named pipe) must fail immediately without blocking, both with
    //    no reader (ENXIO via O_NONBLOCK) and with an open reader (!is_file()).
    let fifo = unique_temp_path("fifo");
    let _ = fs::remove_file(&fifo);
    nix::unistd::mkfifo(&fifo, nix::sys::stat::Mode::S_IRWXU).unwrap();
    assert!(
        WireTraceRecorder::start(&fifo, &hdr).is_err(),
        "WireTraceRecorder::start must reject FIFO without reader"
    );
    let _reader_fd = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(nix::libc::O_NONBLOCK)
        .open(&fifo)
        .unwrap();
    let err_with_reader = WireTraceRecorder::start(&fifo, &hdr).err();
    assert!(
        err_with_reader.is_some(),
        "WireTraceRecorder::start must reject FIFO even when a reader is open"
    );
    let _ = fs::remove_file(&fifo);
}

#[test]
fn roundtrip_and_inspect_post_6c_codecs() {
    use crate::serialization::framing::BandDictKind;
    use crate::serialization::framing::BandDictMeta;
    use crate::serialization::framing::BandDictOp;

    let hdr = sample_header();
    let meta = BufferMetadata {
        width: 200,
        height: 32,
        stride: 200 * 4,
        format: BufferFormat::Xrgb8888,
    };
    let rect_brep = TileRect {
        x: 0,
        y: 0,
        w: 32,
        h: 32,
    };
    let rect_dict = TileRect {
        x: 32,
        y: 0,
        w: 32,
        h: 32,
    };
    let rect_split = TileRect {
        x: 64,
        y: 0,
        w: 136,
        h: 32,
    };
    let sub_rans = TileRect {
        x: 64,
        y: 0,
        w: 128,
        h: 32,
    };
    let sub_solid = TileRect {
        x: 192,
        y: 0,
        w: 8,
        h: 32,
    };

    let frame_header = RawBufferHeader {
        client: ClientId(2),
        surface: WlSurfaceId(5),
        frame_seq: 1,
        metadata: meta,
        incremental: false,
        cache_seq: 1,
        reset_tile_cache: Some(TileCacheConfig::DEFAULT),
        dict_ops: vec![BandDictOp::Define {
            dict_id: 7,
            kind: BandDictKind::RawContent,
            meta: BandDictMeta {
                dict_bg: [10, 20, 30],
                dict_pad_h: 0,
            },
            data: EncodedBytes::Uncompressed(vec![0u8; 64]),
        }],
        copy_rects: Vec::new(),
        tile_rects: vec![rect_brep, rect_dict, rect_split],
    };
    let tiles = vec![
        CompressedTile {
            tile_idx: 0,
            cache_put: None,
            payload: TilePayload::Leaf(LeafPayload::BandRepRow {
                dict_id: 0,
                is_rep: vec![0xFE, 0xFF, 0xFF, 0xFF],
                fallback_bg: None,
                color: EncodedBytes::Uncompressed(vec![1u8; 32 * 3]),
                alpha: AlphaChannel::Omitted,
            }),
        },
        CompressedTile {
            tile_idx: 1,
            cache_put: None,
            payload: TilePayload::Leaf(LeafPayload::BandRepRow {
                dict_id: 7,
                is_rep: vec![0xFE, 0xFF, 0xFF, 0xFF],
                fallback_bg: None,
                color: EncodedBytes::Uncompressed(vec![0u8; 32 * 3]),
                alpha: AlphaChannel::Omitted,
            }),
        },
        CompressedTile {
            tile_idx: 2,
            cache_put: None,
            payload: TilePayload::Split(vec![
                SubTile {
                    rect: sub_rans,
                    payload: LeafPayload::StripRans {
                        data: vec![0x11, 0x22, 0x33, 0x44],
                        alpha: AlphaChannel::Omitted,
                    },
                },
                SubTile {
                    rect: sub_solid,
                    payload: LeafPayload::Solid([1, 2, 3, 255]),
                },
            ]),
        },
    ];
    let wire_bytes = tile_frame_wire_bytes(&frame_header, &tiles);
    let rec = WireTraceRecord::TileFrame {
        timestamp_ns: 100,
        wire_bytes,
        header: frame_header,
        tiles,
    };

    let mut raw = Vec::new();
    let mut writer = WireTraceWriter::new(&mut raw, &hdr).unwrap();
    writer.write_record(&rec).unwrap();
    writer.flush().unwrap();

    let mut reader = WireTraceReader::new(Cursor::new(&raw)).unwrap();
    assert_eq!(reader.next_record().unwrap(), Some(rec));
    assert_eq!(reader.next_record().unwrap(), None);

    let mut inspect_reader = WireTraceReader::new(Cursor::new(&raw)).unwrap();
    let report = inspect_trace(&mut inspect_reader, false).unwrap();
    assert_eq!(report.tile_frames, 1);
    assert_eq!(report.per_tile_counts.band_reprow, 1);
    assert_eq!(report.per_tile_counts.band_reprow_dict, 1);
    assert_eq!(report.per_tile_counts.strip_rans, 1);
    assert_eq!(report.per_tile_counts.solid, 1);
    assert!(report.per_tile_wire_bytes.band_reprow > 0);
    assert!(report.per_tile_wire_bytes.band_reprow_dict > 0);
    assert!(report.per_tile_wire_bytes.strip_rans > 0);
}

#[test]
#[cfg_attr(miri, ignore)]
fn replayer_decodes_post_6c_codecs_bit_exact() {
    use crate::serialization::framing::BandDictKind;
    use crate::serialization::framing::BandDictMeta;
    use crate::serialization::framing::BandDictOp;

    let l2_cfg = TileCacheConfig::from_l2_bytes(16 * 1024 * 1024);
    let hdr = WireTraceHeader::for_current_process(16 * 1024 * 1024, l2_cfg);

    // Frame 0: explicit BandRepRow (dict_id=0) + BandRepRowDict (dict_id=7)
    // exercising header.dict_ops wire serialization and lockstep replay.
    let meta_dict = BufferMetadata {
        width: 8,
        height: 4,
        stride: 8 * 4,
        format: BufferFormat::Xrgb8888,
    };
    let dict_bg = [10u8, 20, 30];
    let header0 = RawBufferHeader {
        client: ClientId(1),
        surface: WlSurfaceId(1),
        frame_seq: 1,
        metadata: meta_dict,
        incremental: false,
        cache_seq: 1,
        reset_tile_cache: Some(l2_cfg),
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
        tile_rects: vec![
            TileRect {
                x: 0,
                y: 0,
                w: 4,
                h: 4,
            },
            TileRect {
                x: 4,
                y: 0,
                w: 4,
                h: 4,
            },
        ],
    };
    // SubGreen(B-G, G, R-G) for constant pixel (B=30, G=20, R=10) -> (10, 20, 246).
    let mut tmpl = Vec::with_capacity(4 * 3);
    for _ in 0..4 {
        tmpl.extend_from_slice(&[10, 20, 246]);
    }
    let tiles0 = vec![
        CompressedTile {
            tile_idx: 0,
            cache_put: None,
            payload: TilePayload::Leaf(LeafPayload::BandRepRow {
                dict_id: 0,
                is_rep: vec![0b0000_1110],
                fallback_bg: None,
                color: EncodedBytes::Uncompressed(tmpl),
                alpha: AlphaChannel::Omitted,
            }),
        },
        CompressedTile {
            tile_idx: 1,
            cache_put: None,
            payload: TilePayload::Leaf(LeafPayload::BandRepRow {
                dict_id: 7,
                is_rep: vec![0b0000_1110],
                fallback_bg: None,
                color: EncodedBytes::Uncompressed(vec![0u8; 4 * 3]),
                alpha: AlphaChannel::Omitted,
            }),
        },
    ];
    let rec0 = WireTraceRecord::TileFrame {
        timestamp_ns: 100,
        wire_bytes: tile_frame_wire_bytes(&header0, &tiles0),
        header: header0,
        tiles: tiles0,
    };

    // Frame 1 on surface 2: smooth continuous-tone 256x256 gradient encoded
    // through real `snapshot_full_frame` so `StripRans` is emitted and replayed
    // bit-identically.
    let (gw, gh) = (256usize, 256usize);
    let mut grad = vec![0u8; gw * gh * 4];
    let mut rng: u64 = 0x9E37_79B9_7F4A_7C15;
    for y in 0..gh {
        for x in 0..gw {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let n = (rng >> 32) as u32;
            let g = ((x * 2 + y * 3 + ((n & 7) as usize)) & 0xFF) as u8;
            let b =
                g.wrapping_add((((x as isize - y as isize) >> 2) + ((n >> 8) & 3) as isize) as u8);
            let r = g.wrapping_sub((((x + y) >> 3) as u8).wrapping_add(((n >> 12) & 3) as u8));
            let off = (y * gw + x) * 4;
            grad[off..off + 4].copy_from_slice(&[b, g, r, 0xFF]);
        }
    }
    let meta_grad = BufferMetadata {
        width: gw as i32,
        height: gh as i32,
        stride: (gw * 4) as i32,
        format: BufferFormat::Xrgb8888,
    };
    let mut comp = ShardingCompressor::new(NonZeroUsize::new(2).unwrap(), 1).unwrap();
    let mut server_cache = ServerTileCache::with_config(l2_cfg);
    let mut shadow_grad = ShadowBuffer::new();
    let snap = filtering::snapshot_full_frame(
        BufferPointer::from_slice(&grad),
        meta_grad,
        CompressionMode::Lossless,
        &mut shadow_grad,
        Some(&server_cache),
        &mut comp,
    );
    let (header1, mut prepared1) = filtering::finalize_full_frame(
        snap,
        ClientId(1),
        WlSurfaceId(2),
        Some(&shadow_grad),
        Some(&mut server_cache),
    );
    prepared1.set_strip_rans(true);
    let (tx1, rx1) = crossbeam_channel::unbounded();
    filtering::encode_prepared_frame(
        prepared1,
        &mut shadow_grad,
        Some(&mut server_cache),
        &mut comp,
        tx1,
    );
    let tiles1: Vec<CompressedTile> = rx1.try_iter().collect();
    let rec1 = WireTraceRecord::TileFrame {
        timestamp_ns: 200,
        wire_bytes: tile_frame_wire_bytes(&header1, &tiles1),
        header: header1,
        tiles: tiles1,
    };

    let mut raw = Vec::new();
    let mut writer = WireTraceWriter::new(&mut raw, &hdr).unwrap();
    writer.write_record(&rec0).unwrap();
    writer.write_record(&rec1).unwrap();
    writer.flush().unwrap();

    let mut reader = WireTraceReader::new(Cursor::new(&raw)).unwrap();
    let mut replayer = WireTraceReplayer::new(
        reader.header().clone(),
        ReplayConfig {
            threads: Some(2),
            tile_cache_l1_bytes: None,
        },
    )
    .unwrap();
    let mut outputs = Vec::new();
    let stats = replayer
        .replay_frames(&mut reader, |rf| {
            outputs.push(rf.pixels.to_vec());
            Ok(())
        })
        .unwrap();
    assert_eq!(outputs.len(), 2);
    // Left half of frame 0: (30, 20, 10, 255); right half: dict_bg (10, 20, 30, 255).
    for y in 0..4 {
        for x in 0..4 {
            let off = (y * 8 + x) * 4;
            assert_eq!(&outputs[0][off..off + 4], &[30, 20, 10, 255]);
        }
        for x in 4..8 {
            let off = (y * 8 + x) * 4;
            assert_eq!(&outputs[0][off..off + 4], &[10, 20, 30, 255]);
        }
    }
    assert_eq!(outputs[1], grad);
    assert_eq!(stats.per_tile_counts.band_reprow, 1);
    assert_eq!(stats.per_tile_counts.band_reprow_dict, 1);
    assert!(
        stats.per_tile_counts.strip_rans > 0,
        "expected StripRans tiles on smooth continuous-tone gradient"
    );
}

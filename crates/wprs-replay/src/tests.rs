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

use std::io::Cursor;
use std::num::NonZeroUsize;

use speshka::buffer_pointer::BufferPointer;
use speshka::filtering;
use speshka::filtering::ServerTileCache;
use speshka::filtering::ShadowBuffer;
use speshka::sharding_compression::ShardingCompressor;
#[cfg(not(feature = "av1"))]
use wprs_proto::serialization::VideoCodec;
#[cfg(not(feature = "av1"))]
use wprs_proto::serialization::VideoColorSpace;
#[cfg(not(feature = "av1"))]
use wprs_proto::serialization::VideoFrame;
use wprs_proto::serialization::framing::CompressedTile;
use wprs_proto::serialization::framing::JpegQuality;
use wprs_proto::serialization::framing::JpegSubsamp;
use wprs_proto::serialization::framing::TileCacheConfig;
use wprs_proto::serialization::wayland::BufferFormat;
use wprs_proto::serialization::wayland::BufferMetadata;
#[cfg(not(feature = "av1"))]
use wprs_proto::wire_trace::WIRE_TRACE_VERSION;
use wprs_proto::wire_trace::WireTraceHeader;
use wprs_proto::wire_trace::WireTraceReader;
use wprs_proto::wire_trace::WireTraceRecord;
use wprs_proto::wire_trace::WireTraceWriter;
use wprs_proto::wire_trace::encode_surface_seed_bgra;
use wprs_proto::wire_trace::fnv1a_64;
use wprs_proto::wire_trace::tile_frame_wire_bytes;

use super::*;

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
                out[off] = ((x + y * 3 + usize::from(seed) * 17) & 0xFF) as u8;
                out[off + 1] = ((y * 5 + x / 2 + usize::from(seed) * 29) & 0xFF) as u8;
                out[off + 2] = (((x ^ (y * 7)) + usize::from(seed) * 41) & 0xFF) as u8;
                out[off + 3] = 0xFF;
            } else {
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
        client.0,
        surface.0,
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
        client.0,
        surface.0,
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

    let f0 = make_textured_frame(width, height, 1);
    let mut f1 = vec![0u8; width * height * 4];
    let shift = 32 * width * 4;
    f1[..f0.len() - shift].copy_from_slice(&f0[shift..]);
    let bottom = make_textured_frame(width, 32, 99);
    f1[f0.len() - shift..].copy_from_slice(&bottom);
    let f2 = f0.clone();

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

    let mut hybrid_reader = WireTraceReader::new(Cursor::new(&raw)).unwrap();
    let hybrid_report = reencode_trace(
        &mut hybrid_reader,
        ReencodeConfig {
            mode: CompressionMode::Hybrid {
                quality: JpegQuality::new(80).unwrap(),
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

#[cfg(not(feature = "av1"))]
#[test]
#[cfg_attr(miri, ignore)]
fn video_frame_replay_rejects_when_av1_disabled() {
    let hdr = WireTraceHeader {
        version: WIRE_TRACE_VERSION,
        flags: 0,
        start_unix_ns: 1_700_000_000_123_456_789,
        tile_cache_l1_bytes: 32 * 1024 * 1024,
        tile_cache_l2_config: TileCacheConfig::from_l2_bytes(16 * 1024 * 1024),
        schema_hash: "0123456789abcdef".to_string(),
        build_version: "0.1.0".to_string(),
        simd_tier: "avx2+aes".to_string(),
    };
    let meta = BufferMetadata {
        width: 128,
        height: 128,
        stride: 128 * 4,
        format: BufferFormat::Xrgb8888,
    };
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
        payload: vec![0x12, 0x00, 0x0A, 0x05],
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
    let err = replayer.replay_frames(&mut reader, |_| Ok(())).unwrap_err();
    let msg = format!("{err:#}");
    assert!(
        msg.contains("av1"),
        "expected clear `av1` feature hint, got: {msg}"
    );
}

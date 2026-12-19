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
use std::io::BufWriter;
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;

use speshka::buffer_pointer::BufferPointer;
use speshka::filtering;
use speshka::filtering::ServerTileCache;
use speshka::filtering::ShadowBuffer;
use speshka::sharding_compression::ShardingCompressor;
use wprs_protocol::args::CompressionKind;
use wprs_protocol::args::JpegQuality;
use wprs_protocol::args::TileCacheL1MiB;
use wprs_protocol::args::TileCacheL2MiB;
use wprs_protocol::serialization::CompressionMode;
use wprs_protocol::serialization::framing::CompressedTile;
use wprs_protocol::serialization::framing::JpegSubsamp;
use wprs_protocol::serialization::framing::TileCacheConfig;
use wprs_protocol::serialization::wayland::BufferFormat;
use wprs_protocol::serialization::wayland::BufferMetadata;
use wprs_protocol::serialization::wayland::WlSurfaceId;
use wprs_protocol::wire_trace;
use wprs_protocol::wire_trace::WireTraceHeader;
use wprs_protocol::wire_trace::WireTraceRecord;
use wprs_protocol::wire_trace::WireTraceWriter;

use super::DecodeArgs;
use super::ExportArgs;
use super::ExportManifest;
use super::InspectArgs;
use super::ReencodeArgs;
use super::ReplayCli;
use super::parse_cli_args_from;
use super::run_decode;
use super::run_export;
use super::run_inspect;
use super::run_reencode;

fn unique_temp_dir(stem: &str) -> PathBuf {
    static NEXT_ID: AtomicU64 = AtomicU64::new(1);
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "wprs_replay_test_{stem}_{}_{id}",
        std::process::id(),
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn make_frame(width: usize, height: usize, bias: u8) -> Vec<u8> {
    let mut out = vec![0u8; width * height * 4];
    for y in 0..height {
        for x in 0..width {
            let off = (y * width + x) * 4;
            out[off] = (x as u8).wrapping_add(bias);
            out[off + 1] = (y as u8).wrapping_add(bias.wrapping_mul(3));
            out[off + 2] = ((x + y) as u8).wrapping_add(bias);
            out[off + 3] = 0xFF;
        }
    }
    out
}

fn write_sample_trace(path: &std::path::Path) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let width = 64usize;
    let height = 64usize;
    let meta = BufferMetadata {
        width: width as i32,
        height: height as i32,
        stride: (width * 4) as i32,
        format: BufferFormat::Xrgb8888,
    };
    let l2_cfg = TileCacheConfig::from_l2_bytes(8 * 1024 * 1024);
    let hdr = WireTraceHeader::for_current_process(8 * 1024 * 1024, l2_cfg);

    let mut comp = ShardingCompressor::new(NonZeroUsize::new(1).unwrap(), 1).unwrap();
    let mut cache = ServerTileCache::with_config(l2_cfg);
    let mut shadow1 = ShadowBuffer::new();
    let mut shadow2 = ShadowBuffer::new();

    let f0 = make_frame(width, height, 10);
    let f1 = make_frame(width, height, 40);
    let f2 = make_frame(width, height, 90);

    let encode_full = |ts: u64,
                       sid: WlSurfaceId,
                       px: &[u8],
                       sh: &mut ShadowBuffer,
                       cache: &mut ServerTileCache,
                       comp: &mut ShardingCompressor| {
        let mut stream_opt = None;
        filtering::filter_and_compress_full_streaming(
            BufferPointer::from_slice(px),
            1,
            sid.0,
            meta,
            CompressionMode::Lossless,
            Some(sh),
            Some(cache),
            comp,
            |s| stream_opt = Some(s),
        );
        let s = stream_opt.unwrap();
        let tiles: Vec<CompressedTile> = s.tiles.into_iter().collect();
        let wb = wire_trace::tile_frame_wire_bytes(&s.header, &tiles);
        WireTraceRecord::TileFrame {
            timestamp_ns: ts,
            wire_bytes: wb,
            header: s.header,
            tiles,
        }
    };

    let rec0 = encode_full(
        1_000_000,
        WlSurfaceId(10),
        &f0,
        &mut shadow1,
        &mut cache,
        &mut comp,
    );
    let mut stream_inc = None;
    let inc = filtering::filter_and_compress_incremental_streaming(
        BufferPointer::from_slice(&f1),
        1,
        10,
        meta,
        CompressionMode::Lossless,
        None,
        &mut shadow1,
        Some(&mut cache),
        &mut comp,
        |s| stream_inc = Some(s),
    );
    assert!(!inc.is_unchanged());
    let s1 = stream_inc.unwrap();
    let tiles1: Vec<CompressedTile> = s1.tiles.into_iter().collect();
    let rec1 = WireTraceRecord::TileFrame {
        timestamp_ns: 2_000_000,
        wire_bytes: wire_trace::tile_frame_wire_bytes(&s1.header, &tiles1),
        header: s1.header,
        tiles: tiles1,
    };
    let rec2 = encode_full(
        3_000_000,
        WlSurfaceId(20),
        &f2,
        &mut shadow2,
        &mut cache,
        &mut comp,
    );

    let file = File::create(path).unwrap();
    let mut writer = WireTraceWriter::new(BufWriter::new(file), &hdr).unwrap();
    writer.write_record(&rec0).unwrap();
    writer.write_record(&rec1).unwrap();
    writer.write_record(&rec2).unwrap();
    writer.flush().unwrap();

    (f0, f1, f2)
}

#[test]
fn cli_parsing_all_subcommands_and_validation() {
    assert_eq!(
        parse_cli_args_from(["--build-info"]).unwrap(),
        ReplayCli::BuildInfo,
    );

    assert_eq!(
        parse_cli_args_from(["inspect", "--json", "--tolerant", "cap.wprst"]).unwrap(),
        ReplayCli::Inspect(InspectArgs {
            trace: PathBuf::from("cap.wprst"),
            tolerant: true,
            json: true,
        }),
    );

    assert_eq!(
        parse_cli_args_from([
            "decode",
            "--threads",
            "4",
            "--tile-cache-l1-mib",
            "16",
            "--iterations",
            "3",
            "--json",
            "cap.wprst",
        ])
        .unwrap(),
        ReplayCli::Decode(DecodeArgs {
            trace: PathBuf::from("cap.wprst"),
            threads: Some(4),
            tile_cache_l1_mib: Some(TileCacheL1MiB::new(16).unwrap()),
            iterations: 3,
            json: true,
        }),
    );

    assert_eq!(
        parse_cli_args_from([
            "reencode",
            "--mode",
            "hybrid",
            "--quality",
            "85",
            "--subsamp",
            "420",
            "--tile-cache-l2-mib",
            "32",
            "--threads",
            "2",
            "--json",
            "cap.wprst",
        ])
        .unwrap(),
        ReplayCli::Reencode(ReencodeArgs {
            trace: PathBuf::from("cap.wprst"),
            mode: CompressionKind::Hybrid,
            quality: JpegQuality::new(85).unwrap(),
            subsamp: JpegSubsamp::Sub420,
            tile_cache_l2_mib: Some(TileCacheL2MiB::new(32).unwrap()),
            threads: Some(2),
            json: true,
        }),
    );

    assert_eq!(
        parse_cli_args_from([
            "export",
            "--output-dir",
            "/tmp/out",
            "--surface",
            "42",
            "--max-frames",
            "10",
            "cap.wprst",
        ])
        .unwrap(),
        ReplayCli::Export(ExportArgs {
            trace: PathBuf::from("cap.wprst"),
            output_dir: PathBuf::from("/tmp/out"),
            surface: Some(42),
            max_frames: Some(10),
        }),
    );

    // Zero values rejected cleanly.
    assert!(parse_cli_args_from(["decode", "--threads", "0", "cap.wprst"]).is_err());
    assert!(parse_cli_args_from(["decode", "--iterations", "0", "cap.wprst"]).is_err());
    assert!(
        parse_cli_args_from([
            "export",
            "--output-dir",
            "/tmp/o",
            "--max-frames",
            "0",
            "cap.wprst"
        ])
        .is_err()
    );
    assert!(parse_cli_args_from(["reencode", "--mode", "bogus", "cap.wprst"]).is_err());
    assert!(parse_cli_args_from(["reencode", "--subsamp", "411", "cap.wprst"]).is_err());
}

#[test]
#[cfg_attr(miri, ignore)]
fn subcommands_end_to_end_inspect_decode_reencode_and_export() {
    let dir = unique_temp_dir("e2e");
    let trace_path = dir.join("sample.wprst");
    let (f0, f1, f2) = write_sample_trace(&trace_path);

    // 1. inspect
    let inspect_rep = run_inspect(&InspectArgs {
        trace: trace_path.clone(),
        tolerant: false,
        json: true,
    })
    .unwrap();
    assert_eq!(inspect_rep.tile_frames, 3);
    assert_eq!(inspect_rep.surfaces.len(), 2);
    assert_eq!(inspect_rep.surfaces[0].surface_id, 10);
    assert_eq!(inspect_rep.surfaces[0].tile_frames, 2);
    assert_eq!(inspect_rep.surfaces[1].surface_id, 20);
    assert_eq!(inspect_rep.surfaces[1].tile_frames, 1);

    // 2. decode (2 iterations verifies deterministic hash check)
    let decode_rep = run_decode(&DecodeArgs {
        trace: trace_path.clone(),
        threads: Some(1),
        tile_cache_l1_mib: Some(TileCacheL1MiB::new(8).unwrap()),
        iterations: 2,
        json: true,
    })
    .unwrap();
    assert_eq!(decode_rep.iterations, 2);
    assert_eq!(decode_rep.per_iteration_decode_ms.len(), 2);
    assert_eq!(decode_rep.stats.tile_frames, 3);

    // 3. reencode (lossless parity + hybrid)
    let reenc_lossless = run_reencode(&ReencodeArgs {
        trace: trace_path.clone(),
        mode: CompressionKind::Lossless,
        quality: JpegQuality::default(),
        subsamp: JpegSubsamp::default(),
        tile_cache_l2_mib: Some(TileCacheL2MiB::new(8).unwrap()),
        threads: Some(1),
        json: true,
    })
    .unwrap();
    assert_eq!(reenc_lossless.frames, 3);
    assert!(reenc_lossless.lossless_parity_ok);

    let reenc_hybrid = run_reencode(&ReencodeArgs {
        trace: trace_path.clone(),
        mode: CompressionKind::Hybrid,
        quality: JpegQuality::new(85).unwrap(),
        subsamp: JpegSubsamp::Sub420,
        tile_cache_l2_mib: Some(TileCacheL2MiB::new(0).unwrap()),
        threads: Some(1),
        json: true,
    })
    .unwrap();
    assert_eq!(reenc_hybrid.frames, 3);
    assert_eq!(reenc_hybrid.tile_cache_l2_budget_bytes, 0);

    // 4. export all frames -> exact pixel match & valid manifest.json
    let export_all_dir = dir.join("export_all");
    let manifest = run_export(&ExportArgs {
        trace: trace_path.clone(),
        output_dir: export_all_dir.clone(),
        surface: None,
        max_frames: None,
    })
    .unwrap();
    assert_eq!(manifest.frames_exported, 3);
    let parsed_manifest: ExportManifest =
        serde_json::from_str(&fs::read_to_string(export_all_dir.join("manifest.json")).unwrap())
            .unwrap();
    assert_eq!(parsed_manifest, manifest);
    assert_eq!(
        fs::read(export_all_dir.join(&manifest.frames[0].file)).unwrap(),
        f0
    );
    assert_eq!(
        fs::read(export_all_dir.join(&manifest.frames[1].file)).unwrap(),
        f1
    );
    assert_eq!(
        fs::read(export_all_dir.join(&manifest.frames[2].file)).unwrap(),
        f2
    );
    assert_eq!(manifest.frames[0].frame_hash, wire_trace::fnv1a_64(&f0));

    // 5. export filtered by --surface and --max-frames
    let export_filtered_dir = dir.join("export_filtered");
    let filtered = run_export(&ExportArgs {
        trace: trace_path,
        output_dir: export_filtered_dir.clone(),
        surface: Some(10),
        max_frames: Some(1),
    })
    .unwrap();
    assert_eq!(filtered.frames_exported, 1);
    assert_eq!(filtered.frames[0].surface_id, 10);
    assert_eq!(
        fs::read(export_filtered_dir.join(&filtered.frames[0].file)).unwrap(),
        f0
    );

    let _ = fs::remove_dir_all(&dir);
}

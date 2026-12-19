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

//! Offline `.wprst` wire-stream trace inspector, lockstep replayer, codec/cache
//! A/B re-encoder, and raw BGRA frame exporter.

#[cfg(test)]
use std::ffi::OsStr;
use std::fs;
use std::fs::File;
use std::io::BufReader;
use std::io::Write;
use std::path::Path;
use std::path::PathBuf;
use std::str::FromStr;

use bpaf::OptionParser;
use bpaf::Parser;
use wprs_protocol::args::CompressionKind;
use wprs_protocol::args::JpegQuality;
use wprs_protocol::args::TileCacheL1MiB;
use wprs_protocol::args::TileCacheL2MiB;
use wprs_protocol::control_server::BuildInfo;
use wprs_protocol::prelude::*;
use wprs_protocol::serialization::CompressionMode;
use wprs_protocol::serialization::framing::JpegSubsamp;
use wprs_protocol::serialization::framing::TileCacheConfig;
use wprs_protocol::serialization::wayland::BufferFormat;
use wprs_protocol::wire_trace;
use wprs_protocol::wire_trace::TileKindMetrics;
use wprs_protocol::wire_trace::TraceInspectReport;
use wprs_protocol::wire_trace::WireTraceHeaderSummary;
use wprs_protocol::wire_trace::WireTraceReader;
use wprs_replay::ReencodeConfig;
use wprs_replay::ReencodeReport;
use wprs_replay::ReplayConfig;
use wprs_replay::ReplayStats;
use wprs_replay::ReplayedFrameKind;
use wprs_replay::WireTraceReplayer;

#[derive(Debug, Clone, Eq, PartialEq)]
struct InspectArgs {
    trace: PathBuf,
    tolerant: bool,
    json: bool,
}

#[derive(Debug, Clone, Eq, PartialEq)]
struct DecodeArgs {
    trace: PathBuf,
    threads: Option<usize>,
    tile_cache_l1_mib: Option<TileCacheL1MiB>,
    iterations: usize,
    json: bool,
}

#[derive(Debug, Clone, Eq, PartialEq)]
struct ReencodeArgs {
    trace: PathBuf,
    mode: CompressionKind,
    quality: JpegQuality,
    subsamp: JpegSubsamp,
    tile_cache_l2_mib: Option<TileCacheL2MiB>,
    threads: Option<usize>,
    json: bool,
}

#[derive(Debug, Clone, Eq, PartialEq)]
struct ExportArgs {
    trace: PathBuf,
    output_dir: PathBuf,
    surface: Option<u64>,
    max_frames: Option<u64>,
}

#[derive(Debug, Clone, Eq, PartialEq)]
enum ReplayCli {
    BuildInfo,
    Inspect(InspectArgs),
    Decode(DecodeArgs),
    Reencode(ReencodeArgs),
    Export(ExportArgs),
}

#[derive(Debug, Clone, PartialEq, serde_derive::Deserialize, serde_derive::Serialize)]
struct DecodeCommandReport {
    iterations: usize,
    min_decode_ms: f64,
    median_decode_ms: f64,
    mean_decode_ms: f64,
    per_iteration_decode_ms: Vec<f64>,
    stats: ReplayStats,
}

#[derive(Debug, Clone, Eq, PartialEq, serde_derive::Deserialize, serde_derive::Serialize)]
struct ExportedFrameEntry {
    frame_index: u64,
    timestamp_ns: u64,
    client_id: u64,
    surface_id: u64,
    width: i32,
    height: i32,
    stride: i32,
    format: String,
    kind: ReplayedFrameKind,
    wire_bytes: u64,
    frame_hash: u64,
    frame_hash_hex: String,
    file: String,
}

#[derive(Debug, Clone, Eq, PartialEq, serde_derive::Deserialize, serde_derive::Serialize)]
struct ExportManifest {
    header: WireTraceHeaderSummary,
    frames_exported: u64,
    frames: Vec<ExportedFrameEntry>,
}

fn parse_positive_usize(flag: &'static str, raw: &str) -> Result<usize> {
    let val: usize = raw.parse().with_context(loc!(), || {
        format!("Invalid {flag} {raw:?}: expected a positive integer.")
    })?;
    if val == 0 {
        bail!("Invalid {flag}: expected a value >= 1.");
    }
    Ok(val)
}

fn parse_positive_u64(flag: &'static str, raw: &str) -> Result<u64> {
    let val: u64 = raw.parse().with_context(loc!(), || {
        format!("Invalid {flag} {raw:?}: expected a positive integer.")
    })?;
    if val == 0 {
        bail!("Invalid {flag}: expected a value >= 1.");
    }
    Ok(val)
}

fn inspect_parser() -> impl Parser<ReplayCli> {
    let tolerant = bpaf::long("tolerant")
        .help("Stop cleanly on a truncated trailing record instead of returning an error.")
        .switch();
    let json = bpaf::long("json")
        .help("Emit machine-readable JSON output.")
        .switch();
    let trace = bpaf::positional::<PathBuf>("TRACE").help("Path to a .wprst wire trace file.");
    bpaf::construct!(InspectArgs {
        tolerant,
        json,
        trace,
    })
    .map(ReplayCli::Inspect)
    .to_options()
    .descr("Inspect .wprst header, surface summaries, and per-tile codec distribution without decoding pixels.")
    .command("inspect")
}

fn decode_parser() -> impl Parser<ReplayCli> {
    let threads = bpaf::long("threads")
        .argument::<String>("N")
        .help("Override ShardingDecompressor worker thread count.")
        .parse(|raw| parse_positive_usize("--threads", &raw))
        .optional();
    let tile_cache_l1_mib = bpaf::long("tile-cache-l1-mib")
        .argument::<String>("MIB")
        .help("Override ClientTileCache L1 decoded pixel budget in MiB.")
        .parse(|raw| TileCacheL1MiB::from_str(&raw))
        .optional();
    let iterations = bpaf::long("iterations")
        .argument::<String>("K")
        .help("Number of full replay iterations to benchmark (default: 1).")
        .parse(|raw| parse_positive_usize("--iterations", &raw))
        .fallback(1);
    let json = bpaf::long("json")
        .help("Emit machine-readable JSON output.")
        .switch();
    let trace = bpaf::positional::<PathBuf>("TRACE").help("Path to a .wprst wire trace file.");
    bpaf::construct!(DecodeArgs {
        threads,
        tile_cache_l1_mib,
        iterations,
        json,
        trace,
    })
    .map(ReplayCli::Decode)
    .to_options()
    .descr("Replay a .wprst trace through the real tile/AV1 decoder and S3-FIFO tile cache.")
    .command("decode")
}

fn reencode_parser() -> impl Parser<ReplayCli> {
    let mode = bpaf::long("mode")
        .argument::<String>("MODE")
        .help("Target compression mode: lossless or hybrid (default: lossless).")
        .parse(|raw| CompressionKind::from_str(&raw))
        .fallback(CompressionKind::Lossless);
    let quality = bpaf::long("quality")
        .argument::<String>("Q")
        .help("Hybrid JPEG quality 1..=100 (used when --mode hybrid, default: 95).")
        .parse(|raw| JpegQuality::from_str(&raw))
        .fallback(JpegQuality::default());
    let subsamp = bpaf::long("subsamp")
        .argument::<String>("SUBSAMP")
        .help("Hybrid JPEG chroma subsampling: 444, 422, or 420 (used when --mode hybrid, default: 444).")
        .parse(|raw| JpegSubsamp::from_str(&raw))
        .fallback(JpegSubsamp::default());
    let tile_cache_l2_mib = bpaf::long("tile-cache-l2-mib")
        .argument::<String>("MIB")
        .help("Override ServerTileCache/ClientTileCache L2 budget in MiB (0 disables cache).")
        .parse(|raw| TileCacheL2MiB::from_str(&raw))
        .optional();
    let threads = bpaf::long("threads")
        .argument::<String>("N")
        .help("Override encoder/decoder worker thread count.")
        .parse(|raw| parse_positive_usize("--threads", &raw))
        .optional();
    let json = bpaf::long("json")
        .help("Emit machine-readable JSON output.")
        .switch();
    let trace = bpaf::positional::<PathBuf>("TRACE").help("Path to a .wprst wire trace file.");
    bpaf::construct!(ReencodeArgs {
        mode,
        quality,
        subsamp,
        tile_cache_l2_mib,
        threads,
        json,
        trace,
    })
    .map(ReplayCli::Reencode)
    .to_options()
    .descr("Reconstruct raw frames from a .wprst trace and re-encode them A/B under custom codec/cache settings.")
    .command("reencode")
}

fn export_parser() -> impl Parser<ReplayCli> {
    let output_dir = bpaf::long("output-dir")
        .argument::<PathBuf>("DIR")
        .help("Directory where packed .bgra frames and manifest.json will be written.");
    let surface = bpaf::long("surface")
        .argument::<u64>("ID")
        .help("Only export frames belonging to this remote wl_surface ID.")
        .optional();
    let max_frames = bpaf::long("max-frames")
        .argument::<String>("N")
        .help("Stop after exporting at most N frames.")
        .parse(|raw| parse_positive_u64("--max-frames", &raw))
        .optional();
    let trace = bpaf::positional::<PathBuf>("TRACE").help("Path to a .wprst wire trace file.");
    bpaf::construct!(ExportArgs {
        output_dir,
        surface,
        max_frames,
        trace,
    })
    .map(ReplayCli::Export)
    .to_options()
    .descr("Decode a .wprst trace and export tightly packed BGRA frames plus manifest.json.")
    .command("export")
}

fn cli_parser() -> OptionParser<ReplayCli> {
    let build_info = bpaf::long("build-info")
        .help(
            "Print build version, schema hash, SIMD tier, and compiled features as JSON and exit.",
        )
        .req_flag(ReplayCli::BuildInfo);
    let inspect = inspect_parser();
    let decode = decode_parser();
    let reencode = reencode_parser();
    let export = export_parser();
    bpaf::construct!([build_info, inspect, decode, reencode, export])
        .to_options()
        .descr("Offline wire-stream trace inspector, lockstep replayer, A/B re-encoder, and frame exporter for wprs.")
}

#[cfg(test)]
fn parse_cli_args_from<I, S>(argv: I) -> std::result::Result<ReplayCli, bpaf::ParseFailure>
where
    I: IntoIterator<Item = S>,
    S: AsRef<OsStr>,
{
    let owned: Vec<std::ffi::OsString> = argv
        .into_iter()
        .map(|s| s.as_ref().to_os_string())
        .collect();
    let refs: Vec<&OsStr> = owned.iter().map(std::ffi::OsString::as_os_str).collect();
    cli_parser().run_inner(refs.as_slice())
}

fn open_trace_reader(path: &Path) -> Result<WireTraceReader<BufReader<File>>> {
    let file = File::open(path)
        .with_context(loc!(), || format!("Failed to open wire trace {:?}.", path))?;
    WireTraceReader::new(BufReader::new(file)).with_context(loc!(), || {
        format!("Failed to read wire trace header from {:?}.", path)
    })
}

fn format_tile_metrics_line(
    label: &str,
    counts: &TileKindMetrics,
    bytes: &TileKindMetrics,
) -> String {
    format!(
        "{label}: solid={} ({} B) palette={} ({} B) aos_zstd={} ({} B) band_reprow={} ({} B) band_reprow_dict={} ({} B) strip_rans={} ({} B) jpeg={} ({} B) cache_hit={} ({} B) copy_rect={} ({} B) av1={} ({} B)",
        counts.solid,
        bytes.solid,
        counts.palette,
        bytes.palette,
        counts.aos_zstd,
        bytes.aos_zstd,
        counts.band_reprow,
        bytes.band_reprow,
        counts.band_reprow_dict,
        bytes.band_reprow_dict,
        counts.strip_rans,
        bytes.strip_rans,
        counts.jpeg,
        bytes.jpeg,
        counts.cache_hit,
        bytes.cache_hit,
        counts.copy_rect,
        bytes.copy_rect,
        counts.av1,
        bytes.av1,
    )
}

fn run_inspect(args: &InspectArgs) -> Result<TraceInspectReport> {
    let mut reader = open_trace_reader(&args.trace)?;
    wire_trace::inspect_trace(&mut reader, args.tolerant)
}

fn print_inspect_human(report: &TraceInspectReport) {
    println!(
        "Trace v{} build={} schema={} simd={}",
        report.header.version,
        report.header.build_version,
        report.header.schema_hash,
        report.header.simd_tier,
    );
    println!(
        "Cache config: L1={} B, L2={} B (max_slots={})",
        report.header.tile_cache_l1_bytes,
        report.header.tile_cache_l2_budget_bytes,
        report.header.tile_cache_l2_max_slots,
    );
    println!(
        "Records: total={} tile_frames={} video_frames={} seeds={} resets={} destroyed={} duration={:.2} ms wire_bytes={}",
        report.total_records,
        report.tile_frames,
        report.video_frames,
        report.surface_seeds,
        report.cache_resets,
        report.surfaces_destroyed,
        report.duration_ms,
        report.total_wire_bytes,
    );
    println!(
        "{}",
        format_tile_metrics_line(
            "Tiles",
            &report.per_tile_counts,
            &report.per_tile_wire_bytes
        )
    );
    for s in &report.surfaces {
        let size = match s.last_size {
            Some([w, h]) => format!("{w}x{h}"),
            None => "-".to_string(),
        };
        println!(
            "  surface client={} id={} size={} tile_frames={} video_frames={} seeds={} wire_bytes={}",
            s.client_id,
            s.surface_id,
            size,
            s.tile_frames,
            s.video_frames,
            s.surface_seeds,
            s.wire_bytes,
        );
    }
    if report.truncated_tail {
        println!(
            "Warning: truncated tail ({})",
            report.tail_error.as_deref().unwrap_or("unknown error")
        );
    }
}

fn run_decode(args: &DecodeArgs) -> Result<DecodeCommandReport> {
    let replay_cfg = ReplayConfig {
        threads: args.threads,
        tile_cache_l1_bytes: args.tile_cache_l1_mib.map(TileCacheL1MiB::bytes),
    };
    let mut times_ms = Vec::with_capacity(args.iterations);
    let mut reference_stats: Option<ReplayStats> = None;

    for iter in 0..args.iterations {
        let mut reader = open_trace_reader(&args.trace)?;
        let header = reader.header().clone();
        let mut replayer = WireTraceReplayer::new(header, replay_cfg.clone())?;
        let stats = replayer.replay_frames(&mut reader, |_| Ok(()))?;
        times_ms.push(stats.total_decode_ms);
        if let Some(prev) = &reference_stats {
            if stats.final_hash != prev.final_hash {
                bail!(
                    "Non-deterministic replay hash on iteration {}: {:016x} != {:016x}.",
                    iter + 1,
                    stats.final_hash,
                    prev.final_hash
                );
            }
        } else {
            reference_stats = Some(stats);
        }
    }

    let mut sorted = times_ms.clone();
    sorted.sort_by(f64::total_cmp);
    let min_decode_ms = sorted[0];
    let median_decode_ms = if sorted.len().is_multiple_of(2) {
        let mid = sorted.len() / 2;
        (sorted[mid - 1] + sorted[mid]) * 0.5
    } else {
        sorted[sorted.len() / 2]
    };
    let mean_decode_ms = times_ms.iter().sum::<f64>() / (times_ms.len() as f64);
    let stats = reference_stats.expect("iterations >= 1 guarantees at least one run");

    Ok(DecodeCommandReport {
        iterations: args.iterations,
        min_decode_ms,
        median_decode_ms,
        mean_decode_ms,
        per_iteration_decode_ms: times_ms,
        stats,
    })
}

fn print_decode_human(report: &DecodeCommandReport) {
    let s = &report.stats;
    let total_frames = s.tile_frames + s.video_frames;
    let ms_per_frame = if total_frames > 0 {
        report.median_decode_ms / (total_frames as f64)
    } else {
        0.0
    };
    println!(
        "Decoded {} frames ({} tile, {} video; {} seeds, {} resets, {} destroyed) in {} iter(s)",
        total_frames,
        s.tile_frames,
        s.video_frames,
        s.surface_seeds,
        s.cache_resets,
        s.surfaces_destroyed,
        report.iterations,
    );
    println!(
        "Timing: min={:.3} ms median={:.3} ms mean={:.3} ms ({:.3} ms/f) wire_bytes={} hash={:016x}",
        report.min_decode_ms,
        report.median_decode_ms,
        report.mean_decode_ms,
        ms_per_frame,
        s.total_wire_bytes,
        s.final_hash,
    );
    println!(
        "{}",
        format_tile_metrics_line("Tiles", &s.per_tile_counts, &s.per_tile_wire_bytes)
    );
    println!(
        "Tile cache: enabled={} L1={}/{} B ({} entries) L2={}/{} B ({}/{} entries, small={} main={})",
        s.tile_cache_summary.enabled,
        s.tile_cache_summary.l1_bytes,
        s.tile_cache_summary.l1_budget_bytes,
        s.tile_cache_summary.l1_entries,
        s.tile_cache_summary.l2_bytes,
        s.tile_cache_summary.l2_budget_bytes,
        s.tile_cache_summary.l2_entries,
        s.tile_cache_summary.l2_max_entries,
        s.tile_cache_summary.small_entries,
        s.tile_cache_summary.main_entries,
    );
}

fn run_reencode(args: &ReencodeArgs) -> Result<ReencodeReport> {
    let mut reader = open_trace_reader(&args.trace)?;
    let mode = match args.mode {
        CompressionKind::Lossless => CompressionMode::Lossless,
        CompressionKind::Hybrid => CompressionMode::Hybrid {
            quality: args.quality,
            subsamp: args.subsamp,
        },
        CompressionKind::Video => CompressionMode::Video,
    };
    let tile_cache_l2_config = match args.tile_cache_l2_mib {
        Some(mib) => TileCacheConfig::from_l2_bytes(mib.bytes()),
        None => reader.header().tile_cache_l2_config,
    };
    let cfg = ReencodeConfig {
        mode,
        tile_cache_l2_config,
        tile_cache_l1_bytes: None,
        threads: args.threads,
    };
    wprs_replay::reencode_trace(&mut reader, cfg)
}

fn print_reencode_human(report: &ReencodeReport) {
    println!(
        "Reencoded {} frames ({} unchanged) mode={:?} L2={} B (max_slots={})",
        report.frames,
        report.unchanged_frames,
        report.mode,
        report.tile_cache_l2_budget_bytes,
        report.tile_cache_l2_max_slots,
    );
    println!(
        "Wire bytes/frame: recorded={:.1} B/f reencoded={:.1} B/f delta={:+.2}% (total {} -> {} B)",
        report.recorded_bytes_per_frame,
        report.reencoded_bytes_per_frame,
        report.delta_pct,
        report.recorded_total_bytes,
        report.reencoded_total_bytes,
    );
    println!(
        "Timing: enc={:.3} ms/f dec={:.3} ms/f lossless_parity_ok={}",
        report.enc_ms_per_frame, report.dec_ms_per_frame, report.lossless_parity_ok,
    );
    println!(
        "Tile cache: hits={} misses={} puts={} evictions={}",
        report.tile_cache_hits,
        report.tile_cache_misses,
        report.tile_cache_puts,
        report.tile_cache_evictions,
    );
}

fn format_buffer_format_name(format: BufferFormat) -> &'static str {
    match format {
        BufferFormat::Argb8888 => "argb8888",
        BufferFormat::Xrgb8888 => "xrgb8888",
    }
}

fn run_export(args: &ExportArgs) -> Result<ExportManifest> {
    fs::create_dir_all(&args.output_dir).with_context(loc!(), || {
        format!(
            "Failed to create export output directory {:?}.",
            args.output_dir
        )
    })?;
    let mut reader = open_trace_reader(&args.trace)?;
    let header = reader.header().clone();
    let header_summary = WireTraceHeaderSummary::from(&header);
    let mut replayer = WireTraceReplayer::new(header, ReplayConfig::default())?;
    let mut entries = Vec::new();

    while let Some(record) = reader.next_record().location(loc!())? {
        if let Some(max) = args.max_frames
            && (entries.len() as u64) >= max
        {
            break;
        }
        replayer.replay_record(record, &mut |frame| {
            if let Some(filter_surface) = args.surface
                && frame.surface.0 != filter_surface
            {
                return Ok(());
            }
            if let Some(max) = args.max_frames
                && (entries.len() as u64) >= max
            {
                return Ok(());
            }
            let file_name = format!(
                "frame_{:06}_c{}_s{}_{}x{}.bgra",
                frame.index,
                frame.client.0,
                frame.surface.0,
                frame.metadata.width,
                frame.metadata.height,
            );
            let file_path = args.output_dir.join(&file_name);
            let mut out = File::create(&file_path).with_context(loc!(), || {
                format!("Failed to create exported frame {:?}.", file_path)
            })?;
            out.write_all(frame.pixels).location(loc!())?;
            entries.push(ExportedFrameEntry {
                frame_index: frame.index,
                timestamp_ns: frame.timestamp_ns,
                client_id: frame.client.0,
                surface_id: frame.surface.0,
                width: frame.metadata.width,
                height: frame.metadata.height,
                stride: frame.metadata.stride,
                format: format_buffer_format_name(frame.metadata.format).to_string(),
                kind: frame.kind,
                wire_bytes: frame.wire_bytes,
                frame_hash: frame.frame_hash,
                frame_hash_hex: format!("{:016x}", frame.frame_hash),
                file: file_name,
            });
            Ok(())
        })?;
    }

    let manifest = ExportManifest {
        header: header_summary,
        frames_exported: entries.len() as u64,
        frames: entries,
    };
    let manifest_path = args.output_dir.join("manifest.json");
    let encoded = serde_json::to_string_pretty(&manifest)
        .context(loc!(), "Failed to serialize export manifest.json.")?;
    fs::write(&manifest_path, encoded).with_context(loc!(), || {
        format!("Failed to write export manifest {:?}.", manifest_path)
    })?;
    Ok(manifest)
}

fn main() -> Result<()> {
    match cli_parser().run() {
        ReplayCli::BuildInfo => {
            let encoded = serde_json::to_string(&BuildInfo::current())
                .context(loc!(), "Failed to serialize build info as JSON.")?;
            println!("{encoded}");
            Ok(())
        },
        ReplayCli::Inspect(args) => {
            let report = run_inspect(&args)?;
            if args.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&report)
                        .context(loc!(), "Failed to serialize inspect report.")?
                );
            } else {
                print_inspect_human(&report);
            }
            Ok(())
        },
        ReplayCli::Decode(args) => {
            let report = run_decode(&args)?;
            if args.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&report)
                        .context(loc!(), "Failed to serialize decode report.")?
                );
            } else {
                print_decode_human(&report);
            }
            Ok(())
        },
        ReplayCli::Reencode(args) => {
            let report = run_reencode(&args)?;
            if args.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&report)
                        .context(loc!(), "Failed to serialize reencode report.")?
                );
            } else {
                print_reencode_human(&report);
            }
            Ok(())
        },
        ReplayCli::Export(args) => {
            let manifest = run_export(&args)?;
            println!(
                "Exported {} frame(s) and manifest.json to {}",
                manifest.frames_exported,
                args.output_dir.display(),
            );
            Ok(())
        },
    }
}

#[cfg(test)]
mod tests;

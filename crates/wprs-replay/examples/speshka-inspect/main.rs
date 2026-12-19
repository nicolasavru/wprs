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

//! Offline codec inspector for `wprs` tile compression.
//!
//! Encodes and decodes standalone `.png` files, sorted `.png` directories
//! (independently or as a single `--sequence` surface), and recorded `.wprst`
//! wire-stream traces under configurable `lossless` or `hybrid` codec and tile
//! cache settings. Reports exact per-tile-mode counts and wire bytes (`Solid`,
//! `Palette 1/2/4/8bpp`, `AosZstd`, `BandRepRow`, `BandRepRowDict`,
//! `StripRans`, `JPEG`, `CacheHit`, `CopyRect`), encode and
//! decode timings, compression ratios, RGB PSNR, 8x8 BT.709 luma SSIM, and
//! maximum per-channel error (`MaxE`), and optionally renders color-coded
//! tile-mode overlay PNGs and 10x amplified error-diff PNGs.

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::collections::HashSet;
#[cfg(test)]
use std::ffi::OsStr;
use std::fs;
use std::fs::File;
use std::io::BufReader;
use std::io::BufWriter;
use std::io::Read;
use std::num::NonZeroUsize;
use std::path::Path;
use std::path::PathBuf;
use std::str::FromStr;
use std::time::Instant;

use bpaf::OptionParser;
use bpaf::Parser;
use png::BitDepth;
use png::ColorType;
use png::Decoder;
use png::Encoder;
use png::Transformations;
use serde_derive::Deserialize;
use serde_derive::Serialize;
use speshka::buffer_pointer::BufferPointer;
use speshka::filtering;
use speshka::filtering::ClientTileCache;
use speshka::filtering::ServerTileCache;
use speshka::filtering::ShadowBuffer;
use speshka::sharding_compression::ShardingCompressor;
use speshka::sharding_compression::ShardingDecompressor;
use speshka::sharding_compression::default_worker_count;
use speshka::vec4u8::Vec4u8;
use wprs_protocol::args::CompressionKind;
use wprs_protocol::args::JpegQuality;
use wprs_protocol::args::TileCacheL2MiB;
use wprs_protocol::prelude::*;
use wprs_protocol::serialization::ClientId;
use wprs_protocol::serialization::CompressionMode;
use wprs_protocol::serialization::framing::CompressedTile;
use wprs_protocol::serialization::framing::CopyRect;
use wprs_protocol::serialization::framing::DEFAULT_TILE_CACHE_L1_MIB;
use wprs_protocol::serialization::framing::JpegSubsamp;
use wprs_protocol::serialization::framing::LeafPayload;
use wprs_protocol::serialization::framing::RawBufferHeader;
use wprs_protocol::serialization::framing::SUBTILE_RECT_WIRE_LEN;
use wprs_protocol::serialization::framing::TileCacheConfig;
use wprs_protocol::serialization::framing::TilePayload;
use wprs_protocol::serialization::framing::TileRect;
use wprs_protocol::serialization::wayland::BufferFormat;
use wprs_protocol::serialization::wayland::BufferMetadata;
use wprs_protocol::serialization::wayland::ClientSurface;
use wprs_protocol::serialization::wayland::WlSurfaceId;
use wprs_protocol::wire_trace;
use wprs_protocol::wire_trace::WIRE_TRACE_MAGIC;
use wprs_protocol::wire_trace::WireTraceReader;
use wprs_protocol::wire_trace::WireTraceRecord;
use wprs_replay::ReplayConfig;
use wprs_replay::WireTraceReplayer;

#[derive(Debug, Clone, Eq, PartialEq)]
struct InspectArgs {
    mode: CompressionKind,
    quality: JpegQuality,
    subsamp: JpegSubsamp,
    tile_cache_l2_mib: Option<TileCacheL2MiB>,
    sequence: bool,
    threads: Option<usize>,
    iterations: usize,
    overlay_out: Option<PathBuf>,
    diff_out: Option<PathBuf>,
    json: bool,
    inputs: Vec<PathBuf>,
}

impl InspectArgs {
    fn compression_mode(&self) -> CompressionMode {
        match self.mode {
            CompressionKind::Lossless => CompressionMode::Lossless,
            CompressionKind::Hybrid => CompressionMode::Hybrid {
                quality: self.quality,
                subsamp: self.subsamp,
            },
            CompressionKind::Video => CompressionMode::Video,
        }
    }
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

fn cli_parser() -> OptionParser<InspectArgs> {
    let mode = bpaf::long("mode")
        .argument::<String>("MODE")
        .help("Compression mode: lossless or hybrid (default: lossless).")
        .parse(|raw| CompressionKind::from_str(&raw))
        .fallback(CompressionKind::Lossless);
    let quality = bpaf::long("quality")
        .argument::<String>("Q")
        .help("Hybrid JPEG quality 1..=100 (used when --mode hybrid, default: 91).")
        .parse(|raw| JpegQuality::from_str(&raw))
        .fallback(JpegQuality::default());
    let subsamp = bpaf::long("subsamp")
        .argument::<String>("SUBSAMP")
        .help("Hybrid JPEG chroma subsampling: 444, 422, or 420 (default: 444).")
        .parse(|raw| JpegSubsamp::from_str(&raw))
        .fallback(JpegSubsamp::default());
    let tile_cache_l2_mib = bpaf::long("tile-cache-l2-mib")
        .argument::<String>("N")
        .help(
            "Tile cache L2 budget in MiB (default: 0 for standalone PNGs, 256 for --sequence, \
             or trace header config for .wprst).",
        )
        .parse(|raw| TileCacheL2MiB::from_str(&raw))
        .optional();
    let sequence = bpaf::long("sequence")
        .help(
            "Treat PNG inputs as sequential frames of one surface sharing ShadowBuffer and \
             ServerTileCache.",
        )
        .switch();
    let threads = bpaf::long("threads")
        .argument::<String>("N")
        .help("Override encoder/decoder worker thread count (>= 1).")
        .parse(|raw| parse_positive_usize("--threads", &raw))
        .optional();
    let iterations = bpaf::long("iterations")
        .argument::<String>("K")
        .help("Number of encode+decode timing iterations per input (default: 1, reports median).")
        .parse(|raw| parse_positive_usize("--iterations", &raw))
        .fallback(1);
    let overlay_out = bpaf::long("overlay-out")
        .argument::<PathBuf>("PATH")
        .help(
            "Write color-coded translucent tile-mode overlay PNG (file when 1 frame ends in \
             .png, otherwise output directory).",
        )
        .optional();
    let diff_out = bpaf::long("diff-out")
        .argument::<PathBuf>("PATH")
        .help(
            "Write 10x amplified absolute error-diff PNG (file when 1 frame ends in .png, \
             otherwise output directory).",
        )
        .optional();
    let json = bpaf::long("json")
        .help("Emit machine-readable JSON report.")
        .switch();
    let inputs = bpaf::positional::<PathBuf>("INPUT")
        .help("One or more .png files, directories of .png files, or .wprst wire traces.")
        .some("At least one input .png file, directory, or .wprst wire trace is required.");

    bpaf::construct!(InspectArgs {
        mode,
        quality,
        subsamp,
        tile_cache_l2_mib,
        sequence,
        threads,
        iterations,
        overlay_out,
        diff_out,
        json,
        inputs,
    })
    .to_options()
    .descr(
        "Offline codec inspector for wprs: inspect per-tile modes, wire bytes, timing, \
         PSNR/SSIM/MaxE, tile overlays, and 10x error-diff PNGs.",
    )
}

#[cfg(test)]
fn parse_cli_args_from<I, S>(argv: I) -> std::result::Result<InspectArgs, bpaf::ParseFailure>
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

#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
enum TileMode {
    Solid,
    Palette1bpp,
    Palette2bpp,
    Palette4bpp,
    Palette8bpp,
    AosZstd,
    BandRepRow,
    BandRepRowDict,
    StripRans,
    Jpeg,
    CacheHit,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
struct OverlaySpan {
    rect: TileRect,
    mode: TileMode,
}

#[derive(Debug, Copy, Clone, Default, Eq, PartialEq, Deserialize, Serialize)]
struct TileModeMetrics {
    solid: u64,
    palette_1bpp: u64,
    palette_2bpp: u64,
    palette_4bpp: u64,
    palette_8bpp: u64,
    aos_zstd: u64,
    band_reprow: u64,
    band_reprow_dict: u64,
    strip_rans: u64,
    jpeg: u64,
    cache_hit: u64,
    copy_rect: u64,
}

impl TileModeMetrics {
    fn add_mode(&mut self, mode: TileMode, value: u64) {
        match mode {
            TileMode::Solid => self.solid += value,
            TileMode::Palette1bpp => self.palette_1bpp += value,
            TileMode::Palette2bpp => self.palette_2bpp += value,
            TileMode::Palette4bpp => self.palette_4bpp += value,
            TileMode::Palette8bpp => self.palette_8bpp += value,
            TileMode::AosZstd => self.aos_zstd += value,
            TileMode::BandRepRow => self.band_reprow += value,
            TileMode::BandRepRowDict => self.band_reprow_dict += value,
            TileMode::StripRans => self.strip_rans += value,
            TileMode::Jpeg => self.jpeg += value,
            TileMode::CacheHit => self.cache_hit += value,
        }
    }

    fn accumulate_from(&mut self, other: &Self) {
        self.solid += other.solid;
        self.palette_1bpp += other.palette_1bpp;
        self.palette_2bpp += other.palette_2bpp;
        self.palette_4bpp += other.palette_4bpp;
        self.palette_8bpp += other.palette_8bpp;
        self.aos_zstd += other.aos_zstd;
        self.band_reprow += other.band_reprow;
        self.band_reprow_dict += other.band_reprow_dict;
        self.strip_rans += other.strip_rans;
        self.jpeg += other.jpeg;
        self.cache_hit += other.cache_hit;
        self.copy_rect += other.copy_rect;
    }
}

/// Classifies a `LeafPayload::Palette` into its exact bit-packing tier
/// (`1/2/4/8bpp`), matching `filtering::palette::parse_palette_header` and
/// `decode_palette_tile`.
#[inline]
const fn classify_palette_bpp(has_alpha: bool, palette_len: usize) -> TileMode {
    let entry_bytes = if has_alpha { 4 } else { 3 };
    let n_colors = palette_len / entry_bytes;
    if n_colors <= 2 {
        TileMode::Palette1bpp
    } else if n_colors <= 4 {
        TileMode::Palette2bpp
    } else if n_colors <= 16 {
        TileMode::Palette4bpp
    } else {
        TileMode::Palette8bpp
    }
}

#[inline]
fn leaf_tile_mode(leaf: &LeafPayload) -> TileMode {
    match leaf {
        LeafPayload::Solid(_) => TileMode::Solid,
        LeafPayload::Palette {
            has_alpha, palette, ..
        } => classify_palette_bpp(*has_alpha, palette.len()),
        LeafPayload::AosZstd { .. } => TileMode::AosZstd,
        LeafPayload::BandRepRow { dict_id: 0, .. } => TileMode::BandRepRow,
        LeafPayload::BandRepRow { .. } => TileMode::BandRepRowDict,
        LeafPayload::StripRans { .. } => TileMode::StripRans,
        LeafPayload::Jpeg { .. } => TileMode::Jpeg,
    }
}

/// Computes exact per-mode tile counts and wire bytes (expanding
/// [`TilePayload::Split`] into individual sub-tiles) and optionally collects
/// frame-space [`OverlaySpan`]s for overlay rendering.
fn analyze_tile_frame(
    header: &RawBufferHeader,
    tiles: &[CompressedTile],
    collect_spans: bool,
) -> (TileModeMetrics, TileModeMetrics, Vec<OverlaySpan>) {
    const COPY_RECT_WIRE_BYTES: u64 = 24;
    const SUB_TILE_PREFIX_BYTES: u64 = SUBTILE_RECT_WIRE_LEN as u64 + 1;

    let mut counts = TileModeMetrics::default();
    let mut wire_bytes = TileModeMetrics::default();
    let mut spans = if collect_spans {
        Vec::with_capacity(tiles.len())
    } else {
        Vec::new()
    };

    let copy_cnt = header.copy_rects.len() as u64;
    counts.copy_rect += copy_cnt;
    wire_bytes.copy_rect += copy_cnt * COPY_RECT_WIRE_BYTES;

    for tile in tiles {
        let tile_rect = header.tile_rects.get(tile.tile_idx as usize).copied();
        match &tile.payload {
            TilePayload::CacheHit(_) => {
                counts.add_mode(TileMode::CacheHit, 1);
                wire_bytes.add_mode(TileMode::CacheHit, filtering::tile_wire_bytes(tile));
                if collect_spans && let Some(rect) = tile_rect {
                    spans.push(OverlaySpan {
                        rect,
                        mode: TileMode::CacheHit,
                    });
                }
            },
            TilePayload::Leaf(leaf) => {
                let mode = leaf_tile_mode(leaf);
                counts.add_mode(mode, 1);
                wire_bytes.add_mode(mode, filtering::tile_wire_bytes(tile));
                if collect_spans && let Some(rect) = tile_rect {
                    spans.push(OverlaySpan { rect, mode });
                }
            },
            TilePayload::Split(subs) => {
                for sub in subs {
                    let mode = leaf_tile_mode(&sub.payload);
                    let sub_bytes = SUB_TILE_PREFIX_BYTES
                        + filtering::leaf_payload_wire_body_bytes(&sub.payload);
                    counts.add_mode(mode, 1);
                    wire_bytes.add_mode(mode, sub_bytes);
                    if collect_spans {
                        spans.push(OverlaySpan {
                            rect: sub.rect,
                            mode,
                        });
                    }
                }
            },
        }
    }

    (counts, wire_bytes, spans)
}

#[derive(Debug, Copy, Clone, PartialEq)]
struct QualityMetrics {
    sse_rgb: u64,
    rgb_samples: u64,
    /// RGB PSNR in dB, or `None` when RGB channels are bit-exact (`inf`).
    psnr_db: Option<f64>,
    /// 8x8 block BT.709 luma SSIM (`1.0` when bit-exact).
    ssim: f64,
    /// Maximum per-channel absolute error across B, G, R (plus A for `Argb8888`).
    max_error: u8,
}

fn compute_luma_block_ssim(
    src: &[u8],
    src_stride: usize,
    dst: &[u8],
    dst_stride: usize,
    x0: usize,
    y0: usize,
    bw: usize,
    bh: usize,
) -> f64 {
    const C1: f64 = (0.01 * 255.0) * (0.01 * 255.0);
    const C2: f64 = (0.03 * 255.0) * (0.03 * 255.0);

    let mut sum_x = 0.0f64;
    let mut sum_y = 0.0f64;
    let mut sum_xx = 0.0f64;
    let mut sum_yy = 0.0f64;
    let mut sum_xy = 0.0f64;

    for dy in 0..bh {
        let s_off = (y0 + dy) * src_stride + x0 * 4;
        let d_off = (y0 + dy) * dst_stride + x0 * 4;
        for dx in 0..bw {
            let so = s_off + dx * 4;
            let doff = d_off + dx * 4;
            let lx = 0.0722 * f64::from(src[so])
                + 0.7152 * f64::from(src[so + 1])
                + 0.2126 * f64::from(src[so + 2]);
            let ly = 0.0722 * f64::from(dst[doff])
                + 0.7152 * f64::from(dst[doff + 1])
                + 0.2126 * f64::from(dst[doff + 2]);
            sum_x += lx;
            sum_y += ly;
            sum_xx += lx * lx;
            sum_yy += ly * ly;
            sum_xy += lx * ly;
        }
    }

    let n = (bw * bh) as f64;
    let mu_x = sum_x / n;
    let mu_y = sum_y / n;
    let var_x = (sum_xx / n - mu_x * mu_x).max(0.0);
    let var_y = (sum_yy / n - mu_y * mu_y).max(0.0);
    let cov_xy = sum_xy / n - mu_x * mu_y;
    let num = (2.0 * mu_x * mu_y + C1) * (2.0 * cov_xy + C2);
    let den = (mu_x * mu_x + mu_y * mu_y + C1) * (var_x + var_y + C2);
    num / den
}

/// Computes RGB PSNR (dB), 8x8 block BT.709 luma SSIM (falling back to a single
/// `width x height` block when `width < 8 || height < 8`), and `MaxE` across B,
/// G, R (plus A for [`BufferFormat::Argb8888`]).
fn compute_quality_metrics(
    src: &[u8],
    src_stride: usize,
    dst: &[u8],
    dst_stride: usize,
    width: usize,
    height: usize,
    format: BufferFormat,
) -> QualityMetrics {
    if width == 0 || height == 0 {
        return QualityMetrics {
            sse_rgb: 0,
            rgb_samples: 0,
            psnr_db: None,
            ssim: 1.0,
            max_error: 0,
        };
    }

    let row_bytes = width.checked_mul(4).expect("quality row bytes overflow");
    assert!(
        src_stride >= row_bytes,
        "src_stride ({src_stride}) < row_bytes ({row_bytes})"
    );
    assert!(
        dst_stride >= row_bytes,
        "dst_stride ({dst_stride}) < row_bytes ({row_bytes})"
    );
    assert!(
        src.len() >= (height - 1) * src_stride + row_bytes,
        "src buffer too short for {width}x{height}"
    );
    assert!(
        dst.len() >= (height - 1) * dst_stride + row_bytes,
        "dst buffer too short for {width}x{height}"
    );

    let check_alpha = format == BufferFormat::Argb8888;
    let mut sse_rgb: u64 = 0;
    let mut max_error: u8 = 0;

    for y in 0..height {
        let s_row = &src[y * src_stride..y * src_stride + row_bytes];
        let d_row = &dst[y * dst_stride..y * dst_stride + row_bytes];
        for (sp, dp) in s_row
            .as_chunks::<4>()
            .0
            .iter()
            .zip(d_row.as_chunks::<4>().0)
        {
            let db = sp[0].abs_diff(dp[0]);
            let dg = sp[1].abs_diff(dp[1]);
            let dr = sp[2].abs_diff(dp[2]);
            let mut px_max = db.max(dg).max(dr);
            if check_alpha {
                px_max = px_max.max(sp[3].abs_diff(dp[3]));
            }
            max_error = max_error.max(px_max);
            let db_u = u64::from(db);
            let dg_u = u64::from(dg);
            let dr_u = u64::from(dr);
            sse_rgb += db_u * db_u + dg_u * dg_u + dr_u * dr_u;
        }
    }

    let rgb_samples = (width as u64) * (height as u64) * 3;
    if sse_rgb == 0 {
        return QualityMetrics {
            sse_rgb: 0,
            rgb_samples,
            psnr_db: None,
            ssim: 1.0,
            max_error,
        };
    }

    let mse = (sse_rgb as f64) / (rgb_samples as f64);
    let psnr_db = Some(10.0 * ((255.0 * 255.0) / mse).log10());

    let blocks_x = width / 8;
    let blocks_y = height / 8;
    let ssim = if blocks_x == 0 || blocks_y == 0 {
        compute_luma_block_ssim(src, src_stride, dst, dst_stride, 0, 0, width, height)
    } else {
        let mut ssim_sum = 0.0f64;
        for by in 0..blocks_y {
            let y0 = by * 8;
            for bx in 0..blocks_x {
                let x0 = bx * 8;
                ssim_sum += compute_luma_block_ssim(src, src_stride, dst, dst_stride, x0, y0, 8, 8);
            }
        }
        ssim_sum / ((blocks_x * blocks_y) as f64)
    };

    QualityMetrics {
        sse_rgb,
        rgb_samples,
        psnr_db,
        ssim,
        max_error,
    }
}

/// Returns the high-contrast `[R, G, B]` tint color for `mode`.
#[inline]
const fn overlay_tint_rgb(mode: TileMode) -> [u8; 3] {
    match mode {
        // Cyan / teal
        TileMode::Solid => [0, 195, 195],
        // Mint / bright green
        TileMode::Palette1bpp => [60, 245, 175],
        // Lime green
        TileMode::Palette2bpp => [130, 235, 50],
        // Emerald green
        TileMode::Palette4bpp => [20, 180, 75],
        // Olive / chartreuse green
        TileMode::Palette8bpp => [155, 165, 20],
        // Blue
        TileMode::AosZstd => [45, 130, 255],
        // Orchid / magenta
        TileMode::BandRepRow => [220, 75, 225],
        // Indigo / lavender-blue
        TileMode::BandRepRowDict => [130, 95, 255],
        // Coral red
        TileMode::StripRans => [240, 70, 95],
        // Warm orange / amber
        TileMode::Jpeg => [255, 145, 25],
        // Yellow / gold
        TileMode::CacheHit => [245, 210, 30],
    }
}

/// Bright aqua `[R, G, B]` outline color for `CopyRect` destinations.
const COPY_RECT_OUTLINE_RGB: [u8; 3] = [80, 255, 245];

#[inline]
const fn div_255_rounded(x: u32) -> u8 {
    ((x + 127) / 255) as u8
}

#[inline]
const fn dim_bgra_to_rgba(bgra: [u8; 4], has_alpha: bool) -> [u8; 4] {
    // 140 / 255 ~= 54.9% brightness for unchanged static background pixels.
    const UNCHANGED_DIM_NUM: u32 = 140;
    let a = if has_alpha { bgra[3] } else { 0xFF };
    [
        div_255_rounded(bgra[2] as u32 * UNCHANGED_DIM_NUM),
        div_255_rounded(bgra[1] as u32 * UNCHANGED_DIM_NUM),
        div_255_rounded(bgra[0] as u32 * UNCHANGED_DIM_NUM),
        a,
    ]
}

#[inline]
const fn passthrough_bgra_to_rgba(bgra: [u8; 4], has_alpha: bool) -> [u8; 4] {
    let a = if has_alpha { bgra[3] } else { 0xFF };
    [bgra[2], bgra[1], bgra[0], a]
}

/// Straight-alpha Porter-Duff `tint OVER src` producing straight RGBA8.
///
/// Reduces directly to `(src * (255 - tint_alpha) + tint * tint_alpha) / 255`
/// on opaque pixels while keeping tile tints and borders clearly visible over
/// transparent `Argb8888` regions.
#[inline]
const fn tint_bgra_to_rgba(
    bgra: [u8; 4],
    tint_rgb: [u8; 3],
    tint_alpha: u32,
    has_alpha: bool,
) -> [u8; 4] {
    let inv_alpha = 255 - tint_alpha;
    let sr = bgra[2] as u32;
    let sg = bgra[1] as u32;
    let sb = bgra[0] as u32;
    let tr = tint_rgb[0] as u32;
    let tg = tint_rgb[1] as u32;
    let tb = tint_rgb[2] as u32;

    let sa = if has_alpha { bgra[3] as u32 } else { 255 };
    if sa == 255 {
        return [
            div_255_rounded(sr * inv_alpha + tr * tint_alpha),
            div_255_rounded(sg * inv_alpha + tg * tint_alpha),
            div_255_rounded(sb * inv_alpha + tb * tint_alpha),
            0xFF,
        ];
    }

    let out_a = tint_alpha + div_255_rounded(sa * inv_alpha) as u32;
    if out_a == 0 {
        return [0, 0, 0, 0];
    }
    let denom = out_a * 255;
    let half = denom / 2;
    let sa_inv = sa * inv_alpha;
    let ta_255 = tint_alpha * 255;
    [
        ((tr * ta_255 + sr * sa_inv + half) / denom) as u8,
        ((tg * ta_255 + sg * sa_inv + half) / denom) as u8,
        ((tb * ta_255 + sb * sa_inv + half) / denom) as u8,
        out_a as u8,
    ]
}

struct ClippedRect {
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
    raw_x1: usize,
    raw_y1: usize,
}

fn clip_rect(x: u32, y: u32, w: u32, h: u32, width: usize, height: usize) -> Option<ClippedRect> {
    if w == 0 || h == 0 {
        return None;
    }
    let x0 = x as usize;
    let y0 = y as usize;
    if x0 >= width || y0 >= height {
        return None;
    }
    let raw_x1 = x0.saturating_add(w as usize);
    let raw_y1 = y0.saturating_add(h as usize);
    let x1 = raw_x1.min(width);
    let y1 = raw_y1.min(height);
    if x0 >= x1 || y0 >= y1 {
        return None;
    }
    Some(ClippedRect {
        x0,
        y0,
        x1,
        y1,
        raw_x1,
        raw_y1,
    })
}

/// Renders a color-coded translucent tile-mode overlay in straight RGBA8.
///
/// - Pass 1 dims all unchanged pixels to ~55% brightness.
/// - Pass 2 restores `CopyRect` destinations un-dimmed with a 2-px aqua outline.
/// - Pass 3 paints each [`OverlaySpan`] directly from clean `bgra` pixels
///   (never compounding on Pass 1/2) with a ~30% translucent fill and an 80%
///   1-px tile/sub-tile border.
fn render_overlay_rgba(
    bgra: &[u8],
    src_stride: usize,
    width: usize,
    height: usize,
    format: BufferFormat,
    spans: &[OverlaySpan],
    copy_rects: &[CopyRect],
) -> Vec<u8> {
    const TILE_FILL_ALPHA: u32 = 77;
    const TILE_BORDER_ALPHA: u32 = 204;
    const COPY_RECT_BORDER_ALPHA: u32 = 230;
    const COPY_RECT_BORDER_PX: usize = 2;

    if width == 0 || height == 0 {
        return Vec::new();
    }

    let row_bytes = width.checked_mul(4).expect("overlay row bytes overflow");
    assert!(
        src_stride >= row_bytes,
        "src_stride ({src_stride}) < row_bytes ({row_bytes})"
    );
    assert!(
        bgra.len() >= (height - 1) * src_stride + row_bytes,
        "bgra buffer too short for {width}x{height}"
    );

    let total_bytes = height
        .checked_mul(row_bytes)
        .expect("overlay total bytes overflow");
    let mut dst = vec![0u8; total_bytes];
    let has_alpha = format == BufferFormat::Argb8888;

    // Pass 1: dim all pixels as unchanged background.
    for y in 0..height {
        let (src_px, _) = bgra[y * src_stride..y * src_stride + row_bytes].as_chunks::<4>();
        let (dst_px, _) = dst[y * row_bytes..(y + 1) * row_bytes].as_chunks_mut::<4>();
        for (&sp, out) in src_px.iter().zip(dst_px) {
            *out = dim_bgra_to_rgba(sp, has_alpha);
        }
    }

    // Pass 2: restore CopyRect destinations un-dimmed with a 2-px aqua outline.
    for cr in copy_rects {
        let Some(rect) = clip_rect(cr.dst_x, cr.dst_y, cr.w, cr.h, width, height) else {
            continue;
        };
        let left_end = rect.x0.saturating_add(COPY_RECT_BORDER_PX);
        let top_end = rect.y0.saturating_add(COPY_RECT_BORDER_PX);
        for y in rect.y0..rect.y1 {
            let y_on_border = y < top_end || y.saturating_add(COPY_RECT_BORDER_PX) >= rect.raw_y1;
            let (src_px, _) =
                bgra[y * src_stride + rect.x0 * 4..y * src_stride + rect.x1 * 4].as_chunks::<4>();
            let (dst_px, _) =
                dst[y * row_bytes + rect.x0 * 4..y * row_bytes + rect.x1 * 4].as_chunks_mut::<4>();
            if y_on_border {
                for (&sp, out) in src_px.iter().zip(dst_px) {
                    *out = tint_bgra_to_rgba(
                        sp,
                        COPY_RECT_OUTLINE_RGB,
                        COPY_RECT_BORDER_ALPHA,
                        has_alpha,
                    );
                }
            } else {
                for (dx, (&sp, out)) in src_px.iter().zip(dst_px).enumerate() {
                    let x = rect.x0 + dx;
                    let on_border =
                        x < left_end || x.saturating_add(COPY_RECT_BORDER_PX) >= rect.raw_x1;
                    *out = if on_border {
                        tint_bgra_to_rgba(
                            sp,
                            COPY_RECT_OUTLINE_RGB,
                            COPY_RECT_BORDER_ALPHA,
                            has_alpha,
                        )
                    } else {
                        passthrough_bgra_to_rgba(sp, has_alpha)
                    };
                }
            }
        }
    }

    // Pass 3: paint each tile/sub-tile span cleanly from un-dimmed `bgra`.
    for span in spans {
        let Some(rect) = clip_rect(
            span.rect.x,
            span.rect.y,
            span.rect.w,
            span.rect.h,
            width,
            height,
        ) else {
            continue;
        };
        let tint_rgb = overlay_tint_rgb(span.mode);
        for y in rect.y0..rect.y1 {
            let y_on_border = y == rect.y0 || y.saturating_add(1) == rect.raw_y1;
            let (src_px, _) =
                bgra[y * src_stride + rect.x0 * 4..y * src_stride + rect.x1 * 4].as_chunks::<4>();
            let (dst_px, _) =
                dst[y * row_bytes + rect.x0 * 4..y * row_bytes + rect.x1 * 4].as_chunks_mut::<4>();
            if y_on_border {
                for (&sp, out) in src_px.iter().zip(dst_px) {
                    *out = tint_bgra_to_rgba(sp, tint_rgb, TILE_BORDER_ALPHA, has_alpha);
                }
            } else {
                for (dx, (&sp, out)) in src_px.iter().zip(dst_px).enumerate() {
                    let x = rect.x0 + dx;
                    let alpha = if x == rect.x0 || x.saturating_add(1) == rect.raw_x1 {
                        TILE_BORDER_ALPHA
                    } else {
                        TILE_FILL_ALPHA
                    };
                    *out = tint_bgra_to_rgba(sp, tint_rgb, alpha, has_alpha);
                }
            }
        }
    }

    dst
}

/// Renders a 10x amplified absolute per-channel error-diff image in opaque
/// straight RGBA8 (`[0, 0, 0, 255]` where bit-exact).
fn render_error_diff_rgba(
    src_bgra: &[u8],
    src_stride: usize,
    dec_bgra: &[u8],
    dec_stride: usize,
    width: usize,
    height: usize,
    format: BufferFormat,
) -> Vec<u8> {
    const ERROR_GAIN: u8 = 10;

    if width == 0 || height == 0 {
        return Vec::new();
    }

    let row_bytes = width.checked_mul(4).expect("diff row bytes overflow");
    assert!(
        src_stride >= row_bytes,
        "src_stride ({src_stride}) < row_bytes ({row_bytes})"
    );
    assert!(
        dec_stride >= row_bytes,
        "dec_stride ({dec_stride}) < row_bytes ({row_bytes})"
    );
    assert!(
        src_bgra.len() >= (height - 1) * src_stride + row_bytes,
        "src_bgra buffer too short for {width}x{height}"
    );
    assert!(
        dec_bgra.len() >= (height - 1) * dec_stride + row_bytes,
        "dec_bgra buffer too short for {width}x{height}"
    );

    let total_bytes = height
        .checked_mul(row_bytes)
        .expect("diff total bytes overflow");
    let mut dst = vec![0u8; total_bytes];
    let check_alpha = format == BufferFormat::Argb8888;

    for y in 0..height {
        let (src_px, _) = src_bgra[y * src_stride..y * src_stride + row_bytes].as_chunks::<4>();
        let (dec_px, _) = dec_bgra[y * dec_stride..y * dec_stride + row_bytes].as_chunks::<4>();
        let (dst_px, _) = dst[y * row_bytes..(y + 1) * row_bytes].as_chunks_mut::<4>();
        for ((&sp, &dp), out) in src_px.iter().zip(dec_px).zip(dst_px) {
            let mut er = sp[2].abs_diff(dp[2]).saturating_mul(ERROR_GAIN);
            let mut eg = sp[1].abs_diff(dp[1]).saturating_mul(ERROR_GAIN);
            let mut eb = sp[0].abs_diff(dp[0]).saturating_mul(ERROR_GAIN);
            if check_alpha {
                let ea = sp[3].abs_diff(dp[3]).saturating_mul(ERROR_GAIN);
                if ea > 0 {
                    er = er.max(ea);
                    eg = eg.max(ea);
                    eb = eb.max(ea);
                }
            }
            *out = [er, eg, eb, 0xFF];
        }
    }

    dst
}

fn write_rgba_png(path: &Path, width: u32, height: u32, rgba: &[u8]) -> Result<()> {
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(4))
        .context(loc!(), "PNG output byte size overflow.")?;
    if rgba.len() != expected {
        bail!(
            "RGBA pixel buffer length {} != expected {expected} for {width}x{height}.",
            rgba.len()
        );
    }
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).with_context(loc!(), || {
            format!("Failed to create PNG output directory {:?}.", parent)
        })?;
    }
    let file = File::create(path)
        .with_context(loc!(), || format!("Failed to create PNG file {:?}.", path))?;
    let mut encoder = Encoder::new(BufWriter::new(file), width, height);
    encoder.set_color(ColorType::Rgba);
    encoder.set_depth(BitDepth::Eight);
    let mut writer = encoder.write_header().with_context(loc!(), || {
        format!("Failed to write PNG header to {:?}.", path)
    })?;
    writer.write_image_data(rgba).with_context(loc!(), || {
        format!("Failed to write PNG image data to {:?}.", path)
    })?;
    writer.finish().with_context(loc!(), || {
        format!("Failed to finish PNG stream for {:?}.", path)
    })?;
    Ok(())
}

fn has_extension_ci(path: &Path, expected: &str) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case(expected))
}

fn is_wire_trace_file(path: &Path) -> Result<bool> {
    if has_extension_ci(path, "wprst") {
        return Ok(true);
    }
    let mut file = File::open(path)
        .with_context(loc!(), || format!("Failed to open input file {:?}.", path))?;
    let mut magic = [0u8; WIRE_TRACE_MAGIC.len()];
    let mut filled = 0usize;
    while filled < magic.len() {
        let n = file.read(&mut magic[filled..]).with_context(loc!(), || {
            format!("Failed to read header bytes from {:?}.", path)
        })?;
        if n == 0 {
            return Ok(false);
        }
        filled += n;
    }
    Ok(magic == WIRE_TRACE_MAGIC)
}

fn collect_dir_pngs_recursive(
    root: &Path,
    dir: &Path,
    out: &mut Vec<(String, PathBuf)>,
) -> Result<()> {
    let entries = fs::read_dir(dir)
        .with_context(loc!(), || format!("Failed to read directory {:?}.", dir))?;
    for entry_res in entries {
        let entry = entry_res.with_context(loc!(), || {
            format!("Failed to read directory entry under {:?}.", dir)
        })?;
        let path = entry.path();
        let file_type = entry
            .file_type()
            .with_context(loc!(), || format!("Failed to stat {:?}.", path))?;
        if file_type.is_dir() {
            collect_dir_pngs_recursive(root, &path, out)?;
        } else if (file_type.is_file() || (file_type.is_symlink() && path.is_file()))
            && has_extension_ci(&path, "png")
        {
            let rel = path.strip_prefix(root).unwrap_or(&path);
            let label = rel.to_string_lossy().replace('\\', "/");
            out.push((label, path));
        }
    }
    Ok(())
}

fn collect_dir_pngs(dir: &Path) -> Result<Vec<(String, PathBuf)>> {
    let mut found = Vec::new();
    collect_dir_pngs_recursive(dir, dir, &mut found)?;
    found.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    if found.is_empty() {
        bail!("Directory {:?} contains no .png files.", dir);
    }
    Ok(found)
}

fn sanitize_stem(raw: &str) -> String {
    let trimmed = raw
        .strip_suffix(".png")
        .or_else(|| raw.strip_suffix(".PNG"))
        .unwrap_or(raw);
    let sanitized: String = trimmed
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
                c
            } else {
                '_'
            }
        })
        .collect();
    let trimmed_dots = sanitized.trim_matches(['.', '_']);
    if trimmed_dots.is_empty() {
        "frame".to_string()
    } else {
        trimmed_dots.to_string()
    }
}

struct LoadedFrame {
    label: String,
    file_stem: String,
    source: String,
    metadata: BufferMetadata,
    bgra: Vec<Vec4u8>,
}

/// Decodes any valid PNG (1/2/4/8/16-bit, grayscale, indexed, RGB, or RGBA)
/// into tightly packed BGRA matching `benches/image_compression/corpus.rs`
/// (`Argb8888` iff any pixel has `alpha != 0xFF`, else `Xrgb8888`).
fn load_png_frame(path: &Path, label: String, file_stem: String) -> Result<LoadedFrame> {
    let file =
        File::open(path).with_context(loc!(), || format!("Failed to open PNG {:?}.", path))?;
    let mut decoder = Decoder::new(BufReader::new(file));
    decoder.set_transformations(
        Transformations::EXPAND | Transformations::STRIP_16 | Transformations::ALPHA,
    );
    let mut reader = decoder
        .read_info()
        .with_context(loc!(), || format!("Failed to parse PNG info {:?}.", path))?;
    let buf_size = reader.output_buffer_size().with_context(loc!(), || {
        format!("PNG {:?} exceeds output buffer size limits.", path)
    })?;
    let mut raw_buf = vec![0u8; buf_size];
    let info = reader
        .next_frame(&mut raw_buf)
        .with_context(loc!(), || format!("Failed to decode PNG frame {:?}.", path))?;
    if info.bit_depth != BitDepth::Eight {
        bail!("PNG {:?} did not normalize to 8-bit samples.", path);
    }
    if info.width == 0 || info.height == 0 {
        bail!("PNG {:?} has zero dimensions.", path);
    }

    let width = info.width as usize;
    let height = info.height as usize;
    let width_i32 =
        i32::try_from(width).with_context(loc!(), || format!("PNG {:?} width overflow.", path))?;
    let height_i32 = i32::try_from(height)
        .with_context(loc!(), || format!("PNG {:?} height overflow.", path))?;
    let stride_i32 = width_i32
        .checked_mul(4)
        .with_context(loc!(), || format!("PNG {:?} stride overflow.", path))?;

    let raw = &raw_buf[..info.buffer_size()];
    let pixel_count = width
        .checked_mul(height)
        .with_context(loc!(), || format!("PNG {:?} pixel count overflow.", path))?;
    let mut bgra = Vec::with_capacity(pixel_count);
    let mut has_translucent = false;

    match info.color_type {
        ColorType::Rgba => {
            for px in raw.as_chunks::<4>().0 {
                if px[3] != 0xFF {
                    has_translucent = true;
                }
                bgra.push(Vec4u8(px[2], px[1], px[0], px[3]));
            }
        },
        ColorType::Rgb => {
            for px in raw.as_chunks::<3>().0 {
                bgra.push(Vec4u8(px[2], px[1], px[0], 0xFF));
            }
        },
        ColorType::GrayscaleAlpha => {
            for px in raw.as_chunks::<2>().0 {
                if px[1] != 0xFF {
                    has_translucent = true;
                }
                bgra.push(Vec4u8(px[0], px[0], px[0], px[1]));
            }
        },
        ColorType::Grayscale => {
            for &g in raw {
                bgra.push(Vec4u8(g, g, g, 0xFF));
            }
        },
        ColorType::Indexed => {
            unreachable!("PNG indexed images are expanded by Transformations::EXPAND | ALPHA.");
        },
    }

    if bgra.len() != pixel_count {
        bail!(
            "Decoded PNG {:?} pixel count {} != expected {pixel_count}.",
            path,
            bgra.len()
        );
    }

    let format = if has_translucent {
        BufferFormat::Argb8888
    } else {
        BufferFormat::Xrgb8888
    };
    let metadata = BufferMetadata {
        width: width_i32,
        height: height_i32,
        stride: stride_i32,
        format,
    };
    metadata.validate().with_context(loc!(), || {
        format!("PNG {:?} failed BufferMetadata validation.", path)
    })?;

    Ok(LoadedFrame {
        label,
        file_stem,
        source: path.display().to_string(),
        metadata,
        bgra,
    })
}

enum ResolvedInput {
    Png {
        path: PathBuf,
        label: String,
        file_stem: String,
    },
    WireTrace {
        path: PathBuf,
    },
}

fn resolve_inputs(inputs: &[PathBuf]) -> Result<Vec<ResolvedInput>> {
    let mut resolved = Vec::new();
    for path in inputs {
        if !path.exists() {
            bail!("Input path {:?} does not exist.", path);
        }
        if path.is_dir() {
            let pngs = collect_dir_pngs(path)?;
            for (rel_label, png_path) in pngs {
                let stem = sanitize_stem(&rel_label);
                resolved.push(ResolvedInput::Png {
                    path: png_path,
                    label: rel_label,
                    file_stem: stem,
                });
            }
        } else if path.is_file() {
            if is_wire_trace_file(path)? {
                resolved.push(ResolvedInput::WireTrace { path: path.clone() });
            } else {
                let name = path
                    .file_name()
                    .with_context(loc!(), || {
                        format!("Input path {:?} has no file name.", path)
                    })?
                    .to_string_lossy()
                    .into_owned();
                let stem = sanitize_stem(&name);
                resolved.push(ResolvedInput::Png {
                    path: path.clone(),
                    label: name,
                    file_stem: stem,
                });
            }
        } else {
            bail!(
                "Input path {:?} is neither a regular file nor a directory.",
                path
            );
        }
    }
    Ok(resolved)
}

fn open_trace_reader(path: &Path) -> Result<WireTraceReader<BufReader<File>>> {
    let file = File::open(path)
        .with_context(loc!(), || format!("Failed to open wire trace {:?}.", path))?;
    WireTraceReader::new(BufReader::new(file)).with_context(loc!(), || {
        format!("Failed to read wire trace header from {:?}.", path)
    })
}

fn count_planned_frames(resolved: &[ResolvedInput]) -> Result<usize> {
    let mut total = 0usize;
    for item in resolved {
        match item {
            ResolvedInput::Png { .. } => total += 1,
            ResolvedInput::WireTrace { path } => {
                let mut reader = open_trace_reader(path)?;
                let report = wire_trace::inspect_trace(&mut reader, false)?;
                let frames = usize::try_from(report.tile_frames + report.video_frames)
                    .context(loc!(), "Wire trace frame count exceeds usize::MAX.")?;
                total += frames;
            },
        }
    }
    Ok(total)
}

struct OutputSlot {
    root: PathBuf,
    single_file: bool,
    suffix: &'static str,
    used_stems: HashSet<String>,
}

impl OutputSlot {
    fn with_dir_flag(
        root: PathBuf,
        total_frames: usize,
        is_existing_dir: bool,
        suffix: &'static str,
    ) -> Self {
        let single_file = total_frames == 1 && has_extension_ci(&root, "png") && !is_existing_dir;
        Self {
            root,
            single_file,
            suffix,
            used_stems: HashSet::new(),
        }
    }

    fn new(root: PathBuf, total_frames: usize, suffix: &'static str) -> Self {
        let is_existing_dir = root.is_dir();
        Self::with_dir_flag(root, total_frames, is_existing_dir, suffix)
    }

    fn next_path(&mut self, file_stem: &str, frame_index: usize) -> PathBuf {
        if self.single_file {
            return self.root.clone();
        }
        let base = sanitize_stem(file_stem);
        let unique = if self.used_stems.insert(base.clone()) {
            base
        } else {
            let disambiguated = format!("{base}_f{frame_index:04}");
            self.used_stems.insert(disambiguated.clone());
            disambiguated
        };
        self.root.join(format!("{unique}_{}.png", self.suffix))
    }
}

struct OutputPlanner {
    overlay: Option<OutputSlot>,
    diff: Option<OutputSlot>,
    next_frame_index: usize,
}

impl OutputPlanner {
    fn new(
        overlay_out: Option<&Path>,
        diff_out: Option<&Path>,
        resolved: &[ResolvedInput],
    ) -> Result<Self> {
        let need_exact_count = [overlay_out, diff_out]
            .into_iter()
            .flatten()
            .any(|p| has_extension_ci(p, "png") && !p.is_dir());
        let total_frames = if need_exact_count {
            count_planned_frames(resolved)?
        } else {
            0
        };
        Ok(Self {
            overlay: overlay_out.map(|p| OutputSlot::new(p.to_path_buf(), total_frames, "overlay")),
            diff: diff_out.map(|p| OutputSlot::new(p.to_path_buf(), total_frames, "diff")),
            next_frame_index: 0,
        })
    }

    const fn wants_overlay(&self) -> bool {
        self.overlay.is_some()
    }

    const fn wants_diff(&self) -> bool {
        self.diff.is_some()
    }

    fn write_frame_outputs(
        &mut self,
        file_stem: &str,
        src_bgra: &[u8],
        dec_bgra: &[u8],
        width: usize,
        height: usize,
        format: BufferFormat,
        spans: &[OverlaySpan],
        copy_rects: &[CopyRect],
    ) -> Result<(Option<PathBuf>, Option<PathBuf>)> {
        let frame_idx = self.next_frame_index;
        self.next_frame_index += 1;
        let stride = width * 4;
        let w32 = u32::try_from(width).context(loc!(), "Frame width exceeds u32::MAX.")?;
        let h32 = u32::try_from(height).context(loc!(), "Frame height exceeds u32::MAX.")?;

        let overlay_path = if let Some(slot) = self.overlay.as_mut() {
            let path = slot.next_path(file_stem, frame_idx);
            let rgba =
                render_overlay_rgba(dec_bgra, stride, width, height, format, spans, copy_rects);
            write_rgba_png(&path, w32, h32, &rgba)?;
            Some(path)
        } else {
            None
        };

        let diff_path = if let Some(slot) = self.diff.as_mut() {
            let path = slot.next_path(file_stem, frame_idx);
            let rgba =
                render_error_diff_rgba(src_bgra, stride, dec_bgra, stride, width, height, format);
            write_rgba_png(&path, w32, h32, &rgba)?;
            Some(path)
        } else {
            None
        };

        Ok((overlay_path, diff_path))
    }
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
struct FrameReport {
    label: String,
    source: String,
    width: u32,
    height: u32,
    format: String,
    incremental: bool,
    unchanged: bool,
    raw_bytes: u64,
    wire_bytes: u64,
    /// Raw-to-wire compression ratio, or `None` when `wire_bytes == 0`.
    compression_ratio: Option<f64>,
    enc_ms: f64,
    dec_ms: f64,
    /// RGB PSNR in dB, or `None` when RGB channels are bit-exact (`inf`).
    psnr_db: Option<f64>,
    ssim: f64,
    max_error: u8,
    tile_counts: TileModeMetrics,
    tile_wire_bytes: TileModeMetrics,
    #[serde(skip_serializing_if = "Option::is_none")]
    overlay_path: Option<PathBuf>,
    #[serde(skip_serializing_if = "Option::is_none")]
    diff_path: Option<PathBuf>,
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
struct AggregateReport {
    frame_count: usize,
    unchanged_frames: usize,
    total_raw_bytes: u64,
    total_wire_bytes: u64,
    raw_bytes_per_frame: f64,
    wire_bytes_per_frame: f64,
    /// Aggregate raw-to-wire ratio, or `None` when `total_wire_bytes == 0`.
    compression_ratio: Option<f64>,
    enc_ms_per_frame: f64,
    dec_ms_per_frame: f64,
    /// Pooled RGB PSNR in dB across all frames, or `None` when bit-exact (`inf`).
    psnr_db: Option<f64>,
    ssim: f64,
    max_error: u8,
    tile_counts: TileModeMetrics,
    tile_wire_bytes: TileModeMetrics,
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
struct InspectReport {
    #[serde(with = "wprs_protocol::serialization::framing::serde_compression_mode")]
    mode: CompressionMode,
    sequence: bool,
    iterations: usize,
    threads: usize,
    tile_cache_l2_mib: Option<u32>,
    frames: Vec<FrameReport>,
    totals: AggregateReport,
}

struct FrameRunAccum {
    report: FrameReport,
    sse_rgb: u64,
    rgb_samples: u64,
    pixel_count: u64,
}

fn format_buffer_format(format: BufferFormat) -> &'static str {
    match format {
        BufferFormat::Argb8888 => "argb8888",
        BufferFormat::Xrgb8888 => "xrgb8888",
    }
}

fn format_buffer_format_short(format: &str) -> &str {
    match format {
        "argb8888" => "ARGB",
        "xrgb8888" => "XRGB",
        other => other,
    }
}

fn median_ms(samples: &[f64]) -> f64 {
    assert!(!samples.is_empty(), "timing sample list must be non-empty");
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    let mid = sorted.len() / 2;
    if sorted.len().is_multiple_of(2) {
        (sorted[mid - 1] + sorted[mid]) * 0.5
    } else {
        sorted[mid]
    }
}

fn resolve_worker_threads(threads: Option<usize>) -> Result<NonZeroUsize> {
    match threads {
        Some(0) => bail!("Thread count must be >= 1."),
        Some(n) => Ok(NonZeroUsize::new(n).expect("checked > 0")),
        None => Ok(default_worker_count()),
    }
}

fn default_l1_bytes(l2_cfg: TileCacheConfig) -> usize {
    if l2_cfg.is_enabled() {
        (DEFAULT_TILE_CACHE_L1_MIB as usize) * 1024 * 1024
    } else {
        0
    }
}

struct DecodedCanvas {
    metadata: BufferMetadata,
    pixels: Vec<Vec4u8>,
}

fn decode_tile_frame_into(
    hdr: &RawBufferHeader,
    tiles: &[CompressedTile],
    decompressor: &mut ShardingDecompressor,
    client_cache: Option<&mut ClientTileCache>,
    canvas: &mut DecodedCanvas,
    metadata: BufferMetadata,
) -> Result<f64> {
    let width = metadata.width as usize;
    let height = metadata.height as usize;
    let packed_stride = width * 4;
    let pixel_count = width * height;
    let is_incremental = hdr.incremental || !hdr.copy_rects.is_empty();
    if !is_incremental {
        if canvas.pixels.len() != pixel_count {
            canvas.pixels.resize(pixel_count, Vec4u8(0, 0, 0, 0));
        }
        canvas.metadata = metadata;
    }

    let dec_start = Instant::now();
    let dst_bytes: &mut [u8] = bytemuck::cast_slice_mut(&mut canvas.pixels);
    if is_incremental && !hdr.copy_rects.is_empty() {
        filtering::apply_copy_rects_in_place_parallel(
            dst_bytes,
            packed_stride,
            &hdr.copy_rects,
            decompressor,
        );
    }
    filtering::decompress_and_unfilter_tiles_with_stride(
        hdr,
        tiles,
        decompressor,
        dst_bytes,
        packed_stride,
        client_cache,
    )
    .location(loc!())?;
    Ok(dec_start.elapsed().as_secs_f64() * 1000.0)
}

fn build_frame_accum(
    label: String,
    file_stem: &str,
    source: String,
    metadata: BufferMetadata,
    src_bgra: &[u8],
    dec_bgra: &[u8],
    encoded: Option<(&RawBufferHeader, &[CompressedTile])>,
    enc_ms: f64,
    dec_ms: f64,
    planner: &mut OutputPlanner,
) -> Result<FrameRunAccum> {
    let width = metadata.width as usize;
    let height = metadata.height as usize;
    let stride = width * 4;
    let raw_bytes = (width as u64) * (height as u64) * 4;
    let want_spans = planner.wants_overlay();

    let (incremental, unchanged, wire_bytes, tile_counts, tile_wire_bytes, spans, copy_rects) =
        match encoded {
            Some((hdr, tiles)) => {
                let wb = wire_trace::tile_frame_wire_bytes(hdr, tiles);
                let (counts, bytes, spans) = analyze_tile_frame(hdr, tiles, want_spans);
                (
                    hdr.incremental || !hdr.copy_rects.is_empty(),
                    false,
                    wb,
                    counts,
                    bytes,
                    spans,
                    hdr.copy_rects.as_slice(),
                )
            },
            None => (
                true,
                true,
                0,
                TileModeMetrics::default(),
                TileModeMetrics::default(),
                Vec::new(),
                &[][..],
            ),
        };

    let quality = compute_quality_metrics(
        src_bgra,
        stride,
        dec_bgra,
        stride,
        width,
        height,
        metadata.format,
    );
    let (overlay_path, diff_path) = if planner.wants_overlay() || planner.wants_diff() {
        planner.write_frame_outputs(
            file_stem,
            src_bgra,
            dec_bgra,
            width,
            height,
            metadata.format,
            &spans,
            copy_rects,
        )?
    } else {
        (None, None)
    };

    let compression_ratio = if wire_bytes > 0 {
        Some((raw_bytes as f64) / (wire_bytes as f64))
    } else {
        None
    };

    Ok(FrameRunAccum {
        report: FrameReport {
            label,
            source,
            width: metadata.width as u32,
            height: metadata.height as u32,
            format: format_buffer_format(metadata.format).to_string(),
            incremental,
            unchanged,
            raw_bytes,
            wire_bytes,
            compression_ratio,
            enc_ms,
            dec_ms,
            psnr_db: quality.psnr_db,
            ssim: quality.ssim,
            max_error: quality.max_error,
            tile_counts,
            tile_wire_bytes,
            overlay_path,
            diff_path,
        },
        sse_rgb: quality.sse_rgb,
        rgb_samples: quality.rgb_samples,
        pixel_count: (width as u64) * (height as u64),
    })
}

fn inspect_standalone_png(
    frame: &LoadedFrame,
    mode: CompressionMode,
    l2_cfg: TileCacheConfig,
    iterations: usize,
    compressor: &mut ShardingCompressor,
    decompressor: &mut ShardingDecompressor,
    planner: &mut OutputPlanner,
) -> Result<FrameRunAccum> {
    const STANDALONE_CLIENT: ClientId = ClientId(1);
    const STANDALONE_SURFACE: WlSurfaceId = WlSurfaceId(1);

    let src_bytes: &[u8] = bytemuck::cast_slice(&frame.bgra);
    let pixel_count = (frame.metadata.width as usize) * (frame.metadata.height as usize);
    let cache_enabled = l2_cfg.is_enabled();
    let l1_bytes = default_l1_bytes(l2_cfg);

    let mut enc_samples = Vec::with_capacity(iterations);
    let mut dec_samples = Vec::with_capacity(iterations);
    let mut final_encoded: Option<(RawBufferHeader, Vec<CompressedTile>)> = None;
    let mut canvas = DecodedCanvas {
        metadata: frame.metadata,
        pixels: vec![Vec4u8(0, 0, 0, 0); pixel_count],
    };

    for iter in 0..iterations {
        let mut server_cache = ServerTileCache::with_config(l2_cfg);
        let mut client_cache = ClientTileCache::with_budgets(l1_bytes, l2_cfg);

        let enc_start = Instant::now();
        let mut stream_opt = None;
        filtering::filter_and_compress_full_streaming(
            BufferPointer::from_slice(src_bytes),
            STANDALONE_CLIENT.0,
            STANDALONE_SURFACE.0,
            frame.metadata,
            mode,
            None,
            cache_enabled.then_some(&mut server_cache),
            compressor,
            |stream| {
                stream_opt = Some(stream);
            },
        );
        let stream = stream_opt.expect("full streaming encode must emit a tile stream");
        let tiles: Vec<CompressedTile> = stream.tiles.into_iter().collect();
        let hdr = stream.header;
        enc_samples.push(enc_start.elapsed().as_secs_f64() * 1000.0);

        let dec_ms = decode_tile_frame_into(
            &hdr,
            &tiles,
            decompressor,
            cache_enabled.then_some(&mut client_cache),
            &mut canvas,
            frame.metadata,
        )?;
        dec_samples.push(dec_ms);

        if iter + 1 == iterations {
            final_encoded = Some((hdr, tiles));
        }
    }

    let (hdr, tiles) = final_encoded.expect("iterations >= 1 produces final encoded frame");
    build_frame_accum(
        frame.label.clone(),
        &frame.file_stem,
        frame.source.clone(),
        frame.metadata,
        src_bytes,
        bytemuck::cast_slice(&canvas.pixels),
        Some((&hdr, &tiles)),
        median_ms(&enc_samples),
        median_ms(&dec_samples),
        planner,
    )
}

fn inspect_png_sequence(
    frames: &[LoadedFrame],
    mode: CompressionMode,
    l2_cfg: TileCacheConfig,
    iterations: usize,
    compressor: &mut ShardingCompressor,
    decompressor: &mut ShardingDecompressor,
    planner: &mut OutputPlanner,
) -> Result<Vec<FrameRunAccum>> {
    const SEQ_CLIENT: ClientId = ClientId(1);
    const SEQ_SURFACE: WlSurfaceId = WlSurfaceId(1);

    let cache_enabled = l2_cfg.is_enabled();
    let l1_bytes = default_l1_bytes(l2_cfg);
    let mut enc_samples: Vec<Vec<f64>> = (0..frames.len())
        .map(|_| Vec::with_capacity(iterations))
        .collect();
    let mut dec_samples: Vec<Vec<f64>> = (0..frames.len())
        .map(|_| Vec::with_capacity(iterations))
        .collect();
    let mut results = Vec::with_capacity(frames.len());

    for iter in 0..iterations {
        let mut server_cache = ServerTileCache::with_config(l2_cfg);
        let mut client_cache = ClientTileCache::with_budgets(l1_bytes, l2_cfg);
        let mut shadow_state: Option<(BufferMetadata, ShadowBuffer)> = None;
        let mut canvas: Option<DecodedCanvas> = None;

        for (idx, frame) in frames.iter().enumerate() {
            let src_bytes: &[u8] = bytemuck::cast_slice(&frame.bgra);
            let bp = BufferPointer::from_slice(src_bytes);
            let mut stream_opt = None;

            let enc_start = Instant::now();
            let reuse_shadow = shadow_state
                .as_ref()
                .is_some_and(|(meta, _)| *meta == frame.metadata);
            if reuse_shadow {
                let (_, shadow) = shadow_state
                    .as_mut()
                    .expect("checked shadow presence above");
                let _inc = filtering::filter_and_compress_incremental_streaming(
                    bp,
                    SEQ_CLIENT.0,
                    SEQ_SURFACE.0,
                    frame.metadata,
                    mode,
                    None,
                    shadow,
                    cache_enabled.then_some(&mut server_cache),
                    compressor,
                    |stream| {
                        stream_opt = Some(stream);
                    },
                );
            } else {
                let mut shadow = ShadowBuffer::new();
                filtering::filter_and_compress_full_streaming(
                    bp,
                    SEQ_CLIENT.0,
                    SEQ_SURFACE.0,
                    frame.metadata,
                    mode,
                    Some(&mut shadow),
                    cache_enabled.then_some(&mut server_cache),
                    compressor,
                    |stream| {
                        stream_opt = Some(stream);
                    },
                );
                shadow_state = Some((frame.metadata, shadow));
            }
            let encoded_opt = stream_opt.map(|stream| {
                let tiles: Vec<CompressedTile> = stream.tiles.into_iter().collect();
                (stream.header, tiles)
            });
            enc_samples[idx].push(enc_start.elapsed().as_secs_f64() * 1000.0);

            let pixel_count = (frame.metadata.width as usize) * (frame.metadata.height as usize);
            let active_canvas = canvas.get_or_insert_with(|| DecodedCanvas {
                metadata: frame.metadata,
                pixels: vec![Vec4u8(0, 0, 0, 0); pixel_count],
            });
            let dec_ms = match &encoded_opt {
                Some((hdr, tiles)) => decode_tile_frame_into(
                    hdr,
                    tiles,
                    decompressor,
                    cache_enabled.then_some(&mut client_cache),
                    active_canvas,
                    frame.metadata,
                )?,
                None => 0.0,
            };
            dec_samples[idx].push(dec_ms);

            if iter + 1 == iterations {
                let enc_ref = encoded_opt
                    .as_ref()
                    .map(|(hdr, tiles)| (hdr, tiles.as_slice()));
                results.push(build_frame_accum(
                    frame.label.clone(),
                    &frame.file_stem,
                    frame.source.clone(),
                    frame.metadata,
                    src_bytes,
                    bytemuck::cast_slice(&active_canvas.pixels),
                    enc_ref,
                    median_ms(&enc_samples[idx]),
                    median_ms(&dec_samples[idx]),
                    planner,
                )?);
            }
        }
    }

    Ok(results)
}

fn inspect_wire_trace(
    path: &Path,
    prefix_stem: Option<&str>,
    mode: CompressionMode,
    l2_override: Option<TileCacheL2MiB>,
    threads: NonZeroUsize,
    iterations: usize,
    compressor: &mut ShardingCompressor,
    decompressor: &mut ShardingDecompressor,
    planner: &mut OutputPlanner,
) -> Result<Vec<FrameRunAccum>> {
    let source = path.display().to_string();
    let mut enc_samples: Vec<Vec<f64>> = Vec::new();
    let mut dec_samples: Vec<Vec<f64>> = Vec::new();
    let mut results = Vec::new();

    for iter in 0..iterations {
        let mut reader = open_trace_reader(path)?;
        let trace_header = reader.header().clone();
        let l2_cfg = match l2_override {
            Some(mib) => TileCacheConfig::from_l2_bytes(mib.bytes()),
            None => trace_header.tile_cache_l2_config,
        };
        l2_cfg.validate().location(loc!())?;
        let cache_enabled = l2_cfg.is_enabled();
        let l1_bytes = usize::try_from(trace_header.tile_cache_l1_bytes).unwrap_or(usize::MAX);

        let mut replayer = WireTraceReplayer::new(
            trace_header,
            ReplayConfig {
                threads: Some(threads.get()),
                tile_cache_l1_bytes: None,
            },
        )?;
        let mut server_cache = ServerTileCache::with_config(l2_cfg);
        let mut client_cache = ClientTileCache::with_budgets(l1_bytes, l2_cfg);
        let mut shadows: HashMap<ClientSurface, (BufferMetadata, ShadowBuffer)> = HashMap::new();
        let mut decoded_canvases: HashMap<ClientSurface, DecodedCanvas> = HashMap::new();
        let mut frame_idx = 0usize;

        while let Some(record) = reader.next_record().location(loc!())? {
            match &record {
                WireTraceRecord::SurfaceDestroyed {
                    client, surface, ..
                } => {
                    let key = ClientSurface {
                        client: *client,
                        surface: *surface,
                    };
                    shadows.remove(&key);
                    decoded_canvases.remove(&key);
                    replayer.replay_record(record, &mut |_| Ok(()))?;
                    continue;
                },
                WireTraceRecord::ResetTileCache { .. } => {
                    server_cache.clear();
                    client_cache.clear();
                    replayer.replay_record(record, &mut |_| Ok(()))?;
                    continue;
                },
                WireTraceRecord::SurfaceSeed {
                    client,
                    surface,
                    metadata,
                    zstd_bgra,
                    ..
                } => {
                    let total_pixels = metadata.validate().location(loc!())?;
                    let expected_bytes = total_pixels
                        .checked_mul(4)
                        .context(loc!(), "SurfaceSeed byte size overflow.")?;
                    let raw = wire_trace::decode_surface_seed_bgra(zstd_bgra, expected_bytes)?;
                    let key = ClientSurface {
                        client: *client,
                        surface: *surface,
                    };
                    let mut shadow = ShadowBuffer::new();
                    let _snapshot = filtering::snapshot_full_frame(
                        BufferPointer::from_slice(&raw),
                        *metadata,
                        mode,
                        &mut shadow,
                        None,
                        compressor,
                    );
                    shadows.insert(key, (*metadata, shadow));

                    let mut pixels = vec![Vec4u8(0, 0, 0, 0); total_pixels];
                    bytemuck::cast_slice_mut::<Vec4u8, u8>(&mut pixels).copy_from_slice(&raw);
                    decoded_canvases.insert(
                        key,
                        DecodedCanvas {
                            metadata: *metadata,
                            pixels,
                        },
                    );
                    replayer.replay_record(record, &mut |_| Ok(()))?;
                    continue;
                },
                WireTraceRecord::TileFrame { .. } | WireTraceRecord::VideoFrame { .. } => {},
            }

            replayer.replay_record(record, &mut |frame| {
                let key = ClientSurface {
                    client: frame.client,
                    surface: frame.surface,
                };
                let bp = BufferPointer::from_slice(frame.pixels);
                let mut stream_opt = None;

                let enc_start = Instant::now();
                let reuse_shadow = shadows
                    .get(&key)
                    .is_some_and(|(meta, _)| *meta == frame.metadata);
                if reuse_shadow {
                    let (_, shadow) = shadows
                        .get_mut(&key)
                        .expect("checked shadow presence above");
                    let _inc = filtering::filter_and_compress_incremental_streaming(
                        bp,
                        frame.client.0,
                        frame.surface.0,
                        frame.metadata,
                        mode,
                        None,
                        shadow,
                        cache_enabled.then_some(&mut server_cache),
                        compressor,
                        |stream| {
                            stream_opt = Some(stream);
                        },
                    );
                } else {
                    let mut shadow = ShadowBuffer::new();
                    filtering::filter_and_compress_full_streaming(
                        bp,
                        frame.client.0,
                        frame.surface.0,
                        frame.metadata,
                        mode,
                        Some(&mut shadow),
                        cache_enabled.then_some(&mut server_cache),
                        compressor,
                        |stream| {
                            stream_opt = Some(stream);
                        },
                    );
                    shadows.insert(key, (frame.metadata, shadow));
                }
                let encoded_opt = stream_opt.map(|stream| {
                    let tiles: Vec<CompressedTile> = stream.tiles.into_iter().collect();
                    (stream.header, tiles)
                });
                let enc_ms = enc_start.elapsed().as_secs_f64() * 1000.0;

                let pixel_count =
                    (frame.metadata.width as usize) * (frame.metadata.height as usize);
                let canvas = decoded_canvases
                    .entry(key)
                    .or_insert_with(|| DecodedCanvas {
                        metadata: frame.metadata,
                        pixels: vec![Vec4u8(0, 0, 0, 0); pixel_count],
                    });
                let dec_ms = match &encoded_opt {
                    Some((hdr, tiles)) => decode_tile_frame_into(
                        hdr,
                        tiles,
                        decompressor,
                        cache_enabled.then_some(&mut client_cache),
                        canvas,
                        frame.metadata,
                    )?,
                    None => 0.0,
                };

                if iter == 0 {
                    enc_samples.push(Vec::with_capacity(iterations));
                    dec_samples.push(Vec::with_capacity(iterations));
                }
                enc_samples[frame_idx].push(enc_ms);
                dec_samples[frame_idx].push(dec_ms);

                if iter + 1 == iterations {
                    let base_label = format!(
                        "frame_{:06}_c{}_s{}",
                        frame.index, frame.client.0, frame.surface.0
                    );
                    let (label, file_stem) = match prefix_stem {
                        Some(prefix) => (
                            format!("{prefix}:{base_label}"),
                            format!("{prefix}_{base_label}"),
                        ),
                        None => (base_label.clone(), base_label),
                    };
                    let enc_ref = encoded_opt
                        .as_ref()
                        .map(|(hdr, tiles)| (hdr, tiles.as_slice()));
                    results.push(build_frame_accum(
                        label,
                        &file_stem,
                        source.clone(),
                        frame.metadata,
                        frame.pixels,
                        bytemuck::cast_slice(&canvas.pixels),
                        enc_ref,
                        median_ms(&enc_samples[frame_idx]),
                        median_ms(&dec_samples[frame_idx]),
                        planner,
                    )?);
                }

                frame_idx += 1;
                Ok(())
            })?;
        }
    }

    Ok(results)
}

fn aggregate_reports(frames: &[FrameRunAccum]) -> AggregateReport {
    let frame_count = frames.len();
    let mut unchanged_frames = 0usize;
    let mut total_raw_bytes = 0u64;
    let mut total_wire_bytes = 0u64;
    let mut total_enc_ms = 0.0f64;
    let mut total_dec_ms = 0.0f64;
    let mut total_sse_rgb = 0u64;
    let mut total_rgb_samples = 0u64;
    let mut weighted_ssim_sum = 0.0f64;
    let mut total_pixels = 0u64;
    let mut max_error = 0u8;
    let mut tile_counts = TileModeMetrics::default();
    let mut tile_wire_bytes = TileModeMetrics::default();

    for f in frames {
        if f.report.unchanged {
            unchanged_frames += 1;
        }
        total_raw_bytes += f.report.raw_bytes;
        total_wire_bytes += f.report.wire_bytes;
        total_enc_ms += f.report.enc_ms;
        total_dec_ms += f.report.dec_ms;
        total_sse_rgb += f.sse_rgb;
        total_rgb_samples += f.rgb_samples;
        weighted_ssim_sum += f.report.ssim * (f.pixel_count as f64);
        total_pixels += f.pixel_count;
        max_error = max_error.max(f.report.max_error);
        tile_counts.accumulate_from(&f.report.tile_counts);
        tile_wire_bytes.accumulate_from(&f.report.tile_wire_bytes);
    }

    let (raw_bytes_per_frame, wire_bytes_per_frame, enc_ms_per_frame, dec_ms_per_frame) =
        if frame_count > 0 {
            let n = frame_count as f64;
            (
                (total_raw_bytes as f64) / n,
                (total_wire_bytes as f64) / n,
                total_enc_ms / n,
                total_dec_ms / n,
            )
        } else {
            (0.0, 0.0, 0.0, 0.0)
        };

    let compression_ratio = if total_wire_bytes > 0 {
        Some((total_raw_bytes as f64) / (total_wire_bytes as f64))
    } else {
        None
    };

    let psnr_db = if total_sse_rgb == 0 || total_rgb_samples == 0 {
        None
    } else {
        let mse = (total_sse_rgb as f64) / (total_rgb_samples as f64);
        Some(10.0 * ((255.0 * 255.0) / mse).log10())
    };

    let ssim = if total_pixels > 0 {
        weighted_ssim_sum / (total_pixels as f64)
    } else {
        1.0
    };

    AggregateReport {
        frame_count,
        unchanged_frames,
        total_raw_bytes,
        total_wire_bytes,
        raw_bytes_per_frame,
        wire_bytes_per_frame,
        compression_ratio,
        enc_ms_per_frame,
        dec_ms_per_frame,
        psnr_db,
        ssim,
        max_error,
        tile_counts,
        tile_wire_bytes,
    }
}

fn run_inspect(args: &InspectArgs) -> Result<InspectReport> {
    if args.iterations == 0 {
        bail!("Invalid --iterations: expected a value >= 1.");
    }
    let threads = resolve_worker_threads(args.threads)?;
    let mode = args.compression_mode();
    let resolved = resolve_inputs(&args.inputs)?;
    let mut planner = OutputPlanner::new(
        args.overlay_out.as_deref(),
        args.diff_out.as_deref(),
        &resolved,
    )?;

    let mut compressor = ShardingCompressor::new(threads, 1).location(loc!())?;
    let mut decompressor = ShardingDecompressor::new(threads).location(loc!())?;
    let trace_count = resolved
        .iter()
        .filter(|r| matches!(r, ResolvedInput::WireTrace { .. }))
        .count();

    let mut accums = Vec::new();
    if args.sequence {
        let mut seq_frames = Vec::new();
        let mut trace_paths = Vec::new();
        for item in &resolved {
            match item {
                ResolvedInput::Png {
                    path,
                    label,
                    file_stem,
                } => {
                    seq_frames.push(load_png_frame(path, label.clone(), file_stem.clone())?);
                },
                ResolvedInput::WireTrace { path } => {
                    trace_paths.push(path);
                },
            }
        }
        if !seq_frames.is_empty() {
            let l2_cfg = match args.tile_cache_l2_mib {
                Some(mib) => TileCacheConfig::from_l2_bytes(mib.bytes()),
                None => TileCacheConfig::DEFAULT,
            };
            let seq_accums = inspect_png_sequence(
                &seq_frames,
                mode,
                l2_cfg,
                args.iterations,
                &mut compressor,
                &mut decompressor,
                &mut planner,
            )?;
            accums.extend(seq_accums);
        }
        for path in trace_paths {
            let prefix = if trace_count > 1 || !seq_frames.is_empty() {
                path.file_stem()
                    .map(|s| sanitize_stem(&s.to_string_lossy()))
            } else {
                None
            };
            let trace_accums = inspect_wire_trace(
                path,
                prefix.as_deref(),
                mode,
                args.tile_cache_l2_mib,
                threads,
                args.iterations,
                &mut compressor,
                &mut decompressor,
                &mut planner,
            )?;
            accums.extend(trace_accums);
        }
    } else {
        let standalone_l2_cfg = match args.tile_cache_l2_mib {
            Some(mib) => TileCacheConfig::from_l2_bytes(mib.bytes()),
            None => TileCacheConfig::DISABLED,
        };
        let multi_inputs = resolved.len() > 1;
        for item in &resolved {
            match item {
                ResolvedInput::Png {
                    path,
                    label,
                    file_stem,
                } => {
                    let frame = load_png_frame(path, label.clone(), file_stem.clone())?;
                    accums.push(inspect_standalone_png(
                        &frame,
                        mode,
                        standalone_l2_cfg,
                        args.iterations,
                        &mut compressor,
                        &mut decompressor,
                        &mut planner,
                    )?);
                },
                ResolvedInput::WireTrace { path } => {
                    let prefix = if multi_inputs {
                        path.file_stem()
                            .map(|s| sanitize_stem(&s.to_string_lossy()))
                    } else {
                        None
                    };
                    let trace_accums = inspect_wire_trace(
                        path,
                        prefix.as_deref(),
                        mode,
                        args.tile_cache_l2_mib,
                        threads,
                        args.iterations,
                        &mut compressor,
                        &mut decompressor,
                        &mut planner,
                    )?;
                    accums.extend(trace_accums);
                },
            }
        }
    }

    let totals = aggregate_reports(&accums);
    let frames = accums.into_iter().map(|a| a.report).collect();

    Ok(InspectReport {
        mode,
        sequence: args.sequence,
        iterations: args.iterations,
        threads: threads.get(),
        tile_cache_l2_mib: args.tile_cache_l2_mib.map(TileCacheL2MiB::get),
        frames,
        totals,
    })
}

fn format_mode(mode: CompressionMode) -> String {
    match mode {
        CompressionMode::Lossless => "lossless".to_string(),
        CompressionMode::Hybrid { quality, subsamp } => {
            format!("hybrid(q={quality}, {subsamp})")
        },
        CompressionMode::Video => "av1".to_string(),
    }
}

fn format_psnr(psnr_db: Option<f64>) -> String {
    match psnr_db {
        Some(db) => format!("{db:.2}"),
        None => "inf".to_string(),
    }
}

fn format_ratio(ratio: Option<f64>) -> String {
    match ratio {
        Some(r) => format!("{r:.2}x"),
        None => "inf".to_string(),
    }
}

fn format_mode_inline(counts: &TileModeMetrics, bytes: &TileModeMetrics) -> String {
    format!(
        "solid={} ({} B) pal1={} ({} B) pal2={} ({} B) pal4={} ({} B) pal8={} ({} B) \
         aos={} ({} B) brep={} ({} B) bdict={} ({} B) rans={} ({} B) \
         jpeg={} ({} B) hit={} ({} B) copy={} ({} B)",
        counts.solid,
        bytes.solid,
        counts.palette_1bpp,
        bytes.palette_1bpp,
        counts.palette_2bpp,
        bytes.palette_2bpp,
        counts.palette_4bpp,
        bytes.palette_4bpp,
        counts.palette_8bpp,
        bytes.palette_8bpp,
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
    )
}

fn print_human_report(report: &InspectReport) {
    let t = &report.totals;
    let l2_str = match report.tile_cache_l2_mib {
        Some(mib) => format!("{mib} MiB"),
        None => "auto".to_string(),
    };
    println!(
        "speshka-inspect: mode={} sequence={} l2_cache={} threads={} iterations={} frames={} ({} unchanged)",
        format_mode(report.mode),
        report.sequence,
        l2_str,
        report.threads,
        report.iterations,
        t.frame_count,
        t.unchanged_frames,
    );

    if !report.frames.is_empty() {
        println!();
        println!(
            "{:<32} {:>10} {:>4} {:>9} {:>9} {:>11} {:>11} {:>9} {:>8} {:>7} {:>5}",
            "Frame",
            "Size",
            "Fmt",
            "enc ms/f",
            "dec ms/f",
            "raw B/f",
            "wire B/f",
            "ratio",
            "PSNR",
            "SSIM",
            "MaxE",
        );
        println!("{}", "-".repeat(126));
        for f in &report.frames {
            let size = format!("{}x{}", f.width, f.height);
            println!(
                "{:<32} {:>10} {:>4} {:>9.3} {:>9.3} {:>11} {:>11} {:>9} {:>8} {:>7.4} {:>5}",
                f.label,
                size,
                format_buffer_format_short(&f.format),
                f.enc_ms,
                f.dec_ms,
                f.raw_bytes,
                f.wire_bytes,
                format_ratio(f.compression_ratio),
                format_psnr(f.psnr_db),
                f.ssim,
                f.max_error,
            );
            println!(
                "  tiles: {}",
                format_mode_inline(&f.tile_counts, &f.tile_wire_bytes),
            );
            if let Some(path) = &f.overlay_path {
                println!("  overlay: {}", path.display());
            }
            if let Some(path) = &f.diff_path {
                println!("  diff:    {}", path.display());
            }
        }
    }

    println!();
    println!(
        "Totals ({} frame(s), {} unchanged):",
        t.frame_count, t.unchanged_frames
    );
    println!(
        "  Timing:  enc={:.3} ms/f  dec={:.3} ms/f",
        t.enc_ms_per_frame, t.dec_ms_per_frame
    );
    println!(
        "  Size:    raw={:.1} B/f ({} B total)  wire={:.1} B/f ({} B total)  ratio={}",
        t.raw_bytes_per_frame,
        t.total_raw_bytes,
        t.wire_bytes_per_frame,
        t.total_wire_bytes,
        format_ratio(t.compression_ratio),
    );
    println!(
        "  Quality: PSNR={} dB  SSIM={:.4}  MaxE={}",
        format_psnr(t.psnr_db),
        t.ssim,
        t.max_error,
    );
    println!();
    println!(
        "  {:<14} {:>10} {:>14} {:>8}",
        "Tile Mode", "Count", "Wire Bytes", "Share"
    );
    println!("  {}", "-".repeat(50));
    let rows = [
        ("Solid", t.tile_counts.solid, t.tile_wire_bytes.solid),
        (
            "Palette 1bpp",
            t.tile_counts.palette_1bpp,
            t.tile_wire_bytes.palette_1bpp,
        ),
        (
            "Palette 2bpp",
            t.tile_counts.palette_2bpp,
            t.tile_wire_bytes.palette_2bpp,
        ),
        (
            "Palette 4bpp",
            t.tile_counts.palette_4bpp,
            t.tile_wire_bytes.palette_4bpp,
        ),
        (
            "Palette 8bpp",
            t.tile_counts.palette_8bpp,
            t.tile_wire_bytes.palette_8bpp,
        ),
        (
            "AosZstd",
            t.tile_counts.aos_zstd,
            t.tile_wire_bytes.aos_zstd,
        ),
        (
            "BandRepRow",
            t.tile_counts.band_reprow,
            t.tile_wire_bytes.band_reprow,
        ),
        (
            "BandRepRowDict",
            t.tile_counts.band_reprow_dict,
            t.tile_wire_bytes.band_reprow_dict,
        ),
        (
            "StripRans",
            t.tile_counts.strip_rans,
            t.tile_wire_bytes.strip_rans,
        ),
        ("JPEG", t.tile_counts.jpeg, t.tile_wire_bytes.jpeg),
        (
            "CacheHit",
            t.tile_counts.cache_hit,
            t.tile_wire_bytes.cache_hit,
        ),
        (
            "CopyRect",
            t.tile_counts.copy_rect,
            t.tile_wire_bytes.copy_rect,
        ),
    ];
    let denom = t.total_wire_bytes.max(1) as f64;
    for (name, count, wire) in rows {
        let share_pct = if t.total_wire_bytes > 0 {
            (wire as f64) * 100.0 / denom
        } else {
            0.0
        };
        println!("  {name:<14} {count:>10} {wire:>14} {share_pct:>7.1}%");
    }
}

fn main() -> Result<()> {
    let args = cli_parser().run();
    let report = run_inspect(&args)?;
    if args.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&report)
                .context(loc!(), "Failed to serialize inspection report as JSON.")?
        );
    } else {
        print_human_report(&report);
    }
    Ok(())
}

#[cfg(test)]
mod tests;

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

//! Offline `.wprst` wire-stream trace replayer and codec/tile-cache A/B
//! re-encoder.

use std::collections::HashMap;
use std::io::Read;
use std::time::Duration;
use std::time::Instant;

use speshka::buffer_pointer::BufferPointer;
use speshka::filtering;
use speshka::filtering::ClientTileCache;
use speshka::filtering::ServerTileCache;
use speshka::filtering::ShadowBuffer;
use speshka::sharding_compression::ShardingCompressor;
use speshka::sharding_compression::ShardingDecompressor;
use speshka::sharding_compression::default_worker_count;
use speshka::vec4u8::Vec4u8;
use wprs_protocol::control_server::BuildInfo;
use wprs_protocol::control_server::ClientTileCacheSummary;
use wprs_protocol::prelude::*;
use wprs_protocol::serialization::ClientId;
use wprs_protocol::serialization::CompressionMode;
#[cfg(feature = "av1")]
use wprs_protocol::serialization::VideoCodec;
use wprs_protocol::serialization::framing::CompressedTile;
use wprs_protocol::serialization::framing::LeafPayload;
use wprs_protocol::serialization::framing::RawBufferHeaderExt;
use wprs_protocol::serialization::framing::TileCacheConfig;
use wprs_protocol::serialization::framing::TilePayload;
use wprs_protocol::serialization::wayland::BufferMetadata;
use wprs_protocol::serialization::wayland::ClientSurface;
use wprs_protocol::serialization::wayland::WlSurfaceId;
pub use wprs_protocol::wire_trace;
use wprs_protocol::wire_trace::TileKindMetrics;
use wprs_protocol::wire_trace::WireTraceHeader;
use wprs_protocol::wire_trace::WireTraceReader;
use wprs_protocol::wire_trace::WireTraceRecord;
use wprs_protocol::wire_trace::accumulate_tile_frame_metrics;
use wprs_protocol::wire_trace::combine_hash;
use wprs_protocol::wire_trace::decode_surface_seed_bgra;
use wprs_protocol::wire_trace::fnv1a_64;
use wprs_protocol::wire_trace::tile_frame_wire_bytes;
use wprs_protocol::wire_trace::validate_seed_metadata;
#[cfg(feature = "av1")]
use wprsc::video::rav1d_dec::Av1Decoder;

/// Returns [`BuildInfo`] enriched with `wprs-replay`'s compiled features.
pub fn build_info() -> BuildInfo {
    let mut info = BuildInfo::current();
    for (name, enabled) in [
        ("av1", cfg!(feature = "av1")),
        ("rav1d-asm", cfg!(feature = "rav1d-asm")),
    ] {
        if enabled && !info.features.iter().any(|existing| existing == name) {
            info.features.push(name.to_string());
        }
    }
    info.features.sort_unstable();
    info
}

/// Classification of one frame emitted by [`WireTraceReplayer`].
#[derive(Debug, Copy, Clone, Eq, PartialEq, serde_derive::Deserialize, serde_derive::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ReplayedFrameKind {
    TileFull,
    TileIncremental,
    Video,
}

/// Borrowed view of one reconstructed packed BGRA frame yielded during offline
/// trace replay.
#[derive(Debug)]
pub struct ReplayedFrame<'a> {
    pub index: u64,
    pub timestamp_ns: u64,
    pub client: ClientId,
    pub surface: WlSurfaceId,
    pub metadata: BufferMetadata,
    pub wire_bytes: u64,
    pub kind: ReplayedFrameKind,
    pub pixels: &'a [u8],
    pub frame_hash: u64,
}

/// Aggregate statistics returned by [`WireTraceReplayer::replay_frames`].
#[derive(Debug, Clone, PartialEq, serde_derive::Deserialize, serde_derive::Serialize)]
pub struct ReplayStats {
    pub tile_frames: u64,
    pub video_frames: u64,
    pub surface_seeds: u64,
    pub cache_resets: u64,
    pub surfaces_destroyed: u64,
    pub total_wire_bytes: u64,
    pub total_decode_ms: f64,
    pub per_tile_counts: TileKindMetrics,
    pub per_tile_wire_bytes: TileKindMetrics,
    pub final_hash: u64,
    pub tile_cache_summary: ClientTileCacheSummary,
}

impl Default for ReplayStats {
    fn default() -> Self {
        Self {
            tile_frames: 0,
            video_frames: 0,
            surface_seeds: 0,
            cache_resets: 0,
            surfaces_destroyed: 0,
            total_wire_bytes: 0,
            total_decode_ms: 0.0,
            per_tile_counts: TileKindMetrics::default(),
            per_tile_wire_bytes: TileKindMetrics::default(),
            final_hash: 0xcbf2_9ce4_8422_2325,
            tile_cache_summary: ClientTileCacheSummary::default(),
        }
    }
}

/// Runtime options for [`WireTraceReplayer`].
#[derive(Debug, Clone, Default)]
pub struct ReplayConfig {
    pub threads: Option<usize>,
    pub tile_cache_l1_bytes: Option<usize>,
}

struct ReplayedCanvas {
    metadata: BufferMetadata,
    pixels: Vec<Vec4u8>,
}

fn snapshot_client_tile_cache(cache: &ClientTileCache) -> ClientTileCacheSummary {
    let active_l2 = cache.active_l2();
    ClientTileCacheSummary {
        enabled: active_l2.is_enabled(),
        l1_entries: cache.l1_occupied_slots(),
        l1_bytes: cache.l1_used_bytes(),
        l1_budget_bytes: cache.configured_l1_bytes(),
        l2_entries: cache.occupied_slots(),
        l2_max_entries: active_l2.max_slots as usize,
        l2_bytes: cache.used_bytes(),
        l2_budget_bytes: active_l2.l2_budget_bytes as usize,
        small_entries: cache.small_slots(),
        main_entries: cache.main_slots(),
        resumed: false,
        last_applied_seq: 0,
    }
}

fn resolve_worker_threads(threads: Option<usize>) -> Result<std::num::NonZeroUsize> {
    match threads {
        Some(0) => bail!("Thread count must be >= 1."),
        Some(n) => Ok(std::num::NonZeroUsize::new(n).expect("checked > 0")),
        None => Ok(default_worker_count()),
    }
}

fn update_final_hash(
    final_hash: &mut u64,
    client: ClientId,
    surface: WlSurfaceId,
    metadata: BufferMetadata,
    frame_hash: u64,
) {
    let mut h = *final_hash;
    h = combine_hash(h, client.0);
    h = combine_hash(h, surface.0);
    h = combine_hash(h, metadata.width as u64);
    h = combine_hash(h, metadata.height as u64);
    h = combine_hash(h, frame_hash);
    *final_hash = h;
}

/// Offline lockstep decoder and frame-reconstruction engine for `.wprst`
/// wire-stream traces. Requires zero Wayland or compositor runtime.
pub struct WireTraceReplayer {
    header: WireTraceHeader,
    decompressor: ShardingDecompressor,
    tile_cache: ClientTileCache,
    canvases: HashMap<ClientSurface, ReplayedCanvas>,
    #[cfg(feature = "av1")]
    video_decoders: HashMap<ClientSurface, (u32, u32, Av1Decoder)>,
    frame_index: u64,
    decode_elapsed: Duration,
    stats: ReplayStats,
}

impl WireTraceReplayer {
    /// Initializes a replayer configured from `header` and optional `config`
    /// overrides (worker thread count and L1 decoded tile-cache budget).
    pub fn new(header: WireTraceHeader, config: ReplayConfig) -> Result<Self> {
        let threads = resolve_worker_threads(config.threads)?;
        let l1_bytes = config
            .tile_cache_l1_bytes
            .unwrap_or_else(|| usize::try_from(header.tile_cache_l1_bytes).unwrap_or(usize::MAX));
        let tile_cache = ClientTileCache::with_budgets(l1_bytes, header.tile_cache_l2_config);
        let decompressor = ShardingDecompressor::new(threads).location(loc!())?;
        Ok(Self {
            header,
            decompressor,
            tile_cache,
            canvases: HashMap::new(),
            #[cfg(feature = "av1")]
            video_decoders: HashMap::new(),
            frame_index: 0,
            decode_elapsed: Duration::ZERO,
            stats: ReplayStats::default(),
        })
    }

    /// Returns the trace header this replayer was initialized with.
    #[inline]
    pub const fn header(&self) -> &WireTraceHeader {
        &self.header
    }

    /// Applies one [`WireTraceRecord`] to the replayer's canvases, tile cache,
    /// and video decoders, invoking `on_frame` whenever a frame is produced.
    pub fn replay_record<F>(&mut self, record: WireTraceRecord, on_frame: &mut F) -> Result<()>
    where
        F: FnMut(ReplayedFrame<'_>) -> Result<()>,
    {
        match record {
            WireTraceRecord::SurfaceSeed {
                client,
                surface,
                metadata,
                zstd_bgra,
                ..
            } => {
                let expected_bytes = validate_seed_metadata(metadata)?;
                let raw = decode_surface_seed_bgra(&zstd_bgra, expected_bytes)?;
                let mut pixels = vec![Vec4u8(0, 0, 0, 0); expected_bytes / 4];
                bytemuck::cast_slice_mut::<Vec4u8, u8>(&mut pixels).copy_from_slice(&raw);
                let key = ClientSurface { client, surface };
                self.canvases
                    .insert(key, ReplayedCanvas { metadata, pixels });
                self.stats.surface_seeds += 1;
            },
            WireTraceRecord::ResetTileCache { .. } => {
                self.tile_cache.clear();
                self.stats.cache_resets += 1;
            },
            WireTraceRecord::SurfaceDestroyed {
                client, surface, ..
            } => {
                let key = ClientSurface { client, surface };
                self.canvases.remove(&key);
                #[cfg(feature = "av1")]
                self.video_decoders.remove(&key);
                self.stats.surfaces_destroyed += 1;
            },
            WireTraceRecord::TileFrame {
                timestamp_ns,
                wire_bytes,
                header,
                tiles,
            } => {
                filtering::validate_raw_buffer_header(&header).location(loc!())?;
                let width = header.metadata.width as usize;
                let height = header.metadata.height as usize;
                let packed_stride = width * 4;
                let packed_meta = BufferMetadata {
                    width: header.metadata.width,
                    height: header.metadata.height,
                    stride: packed_stride as i32,
                    format: header.metadata.format,
                };
                let client_id = header.client_id();
                let surface_id = header.surface_id();
                let key = ClientSurface {
                    client: client_id,
                    surface: surface_id,
                };
                let is_incremental = header.incremental || !header.copy_rects.is_empty();
                let pixel_count = width * height;

                let canvas = if is_incremental {
                    let Some(existing) = self.canvases.get_mut(&key) else {
                        bail!(
                            "Incremental TileFrame for client={} surface={} arrived without a prior full frame or SurfaceSeed.",
                            header.client,
                            header.surface
                        );
                    };
                    if existing.metadata.width != packed_meta.width
                        || existing.metadata.height != packed_meta.height
                        || existing.metadata.format != packed_meta.format
                    {
                        bail!(
                            "Incremental TileFrame metadata mismatch for client={} surface={}: canvas {:?} vs frame {:?}.",
                            header.client,
                            header.surface,
                            existing.metadata,
                            packed_meta
                        );
                    }
                    existing
                } else {
                    let entry = self.canvases.entry(key).or_insert_with(|| ReplayedCanvas {
                        metadata: packed_meta,
                        pixels: vec![Vec4u8(0, 0, 0, 0); pixel_count],
                    });
                    if entry.pixels.len() != pixel_count {
                        entry.pixels.resize(pixel_count, Vec4u8(0, 0, 0, 0));
                    }
                    entry.metadata = packed_meta;
                    entry
                };

                let start = Instant::now();
                let dst_bytes: &mut [u8] = bytemuck::cast_slice_mut(&mut canvas.pixels);
                if is_incremental && !header.copy_rects.is_empty() {
                    filtering::apply_copy_rects_in_place_parallel(
                        dst_bytes,
                        packed_stride,
                        &header.copy_rects,
                        &mut self.decompressor,
                    );
                }
                filtering::decompress_and_unfilter_tiles_with_stride(
                    &header,
                    &tiles,
                    &mut self.decompressor,
                    dst_bytes,
                    packed_stride,
                    Some(&mut self.tile_cache),
                )
                .location(loc!())?;
                self.decode_elapsed += start.elapsed();

                self.stats.tile_frames += 1;
                self.stats.total_wire_bytes += wire_bytes;
                accumulate_tile_frame_metrics(
                    &header,
                    &tiles,
                    &mut self.stats.per_tile_counts,
                    &mut self.stats.per_tile_wire_bytes,
                );

                let pixels: &[u8] = bytemuck::cast_slice(&canvas.pixels);
                let frame_hash = fnv1a_64(pixels);
                update_final_hash(
                    &mut self.stats.final_hash,
                    client_id,
                    surface_id,
                    packed_meta,
                    frame_hash,
                );
                let index = self.frame_index;
                self.frame_index += 1;
                on_frame(ReplayedFrame {
                    index,
                    timestamp_ns,
                    client: client_id,
                    surface: surface_id,
                    metadata: packed_meta,
                    wire_bytes,
                    kind: if is_incremental {
                        ReplayedFrameKind::TileIncremental
                    } else {
                        ReplayedFrameKind::TileFull
                    },
                    pixels,
                    frame_hash,
                })?;
            },
            WireTraceRecord::VideoFrame {
                timestamp_ns,
                wire_bytes,
                frame,
            } => {
                #[cfg(not(feature = "av1"))]
                {
                    let _ = (timestamp_ns, wire_bytes, frame);
                    bail!(
                        "Wire trace contains AV1 VideoFrame records; rebuild with the `av1` Cargo feature enabled to replay them."
                    );
                }
                #[cfg(feature = "av1")]
                {
                    frame.validate().location(loc!())?;
                    let display_w = frame.metadata.width as u32;
                    let display_h = frame.metadata.height as u32;
                    let packed_stride = (display_w as usize) * 4;
                    let packed_meta = BufferMetadata {
                        width: frame.metadata.width,
                        height: frame.metadata.height,
                        stride: packed_stride as i32,
                        format: frame.metadata.format,
                    };
                    let pixel_count = (display_w as usize) * (display_h as usize);
                    let dst_rect = frame.dst_rect();
                    let is_full = frame.is_full_surface();
                    let key = ClientSurface {
                        client: frame.client,
                        surface: frame.surface,
                    };
                    let canvas = if is_full {
                        let entry = self.canvases.entry(key).or_insert_with(|| ReplayedCanvas {
                            metadata: packed_meta,
                            pixels: vec![Vec4u8(0, 0, 0, 0); pixel_count],
                        });
                        if entry.pixels.len() != pixel_count {
                            entry.pixels.resize(pixel_count, Vec4u8(0, 0, 0, 0));
                        }
                        entry.metadata = packed_meta;
                        entry
                    } else {
                        let Some(existing) = self.canvases.get_mut(&key) else {
                            bail!(
                                "Sub-rect VideoFrame for client={} surface={} arrived without a prior full frame or SurfaceSeed.",
                                frame.client.0,
                                frame.surface.0
                            );
                        };
                        if existing.metadata.width != packed_meta.width
                            || existing.metadata.height != packed_meta.height
                            || existing.metadata.format != packed_meta.format
                        {
                            bail!(
                                "Sub-rect VideoFrame metadata mismatch for client={} surface={}: canvas {:?} vs frame {:?}.",
                                frame.client.0,
                                frame.surface.0,
                                existing.metadata,
                                packed_meta
                            );
                        }
                        existing
                    };

                    let start = Instant::now();
                    let dst_bytes: &mut [u8] = bytemuck::cast_slice_mut(&mut canvas.pixels);
                    let offset = (dst_rect.y as usize) * packed_stride + (dst_rect.x as usize) * 4;
                    match frame.codec {
                        VideoCodec::Av1 => {
                            let needs_new =
                                self.video_decoders.get(&key).is_none_or(|&(ew, eh, _)| {
                                    ew != frame.encoded_width || eh != frame.encoded_height
                                });
                            if needs_new {
                                let n_threads = self.decompressor.parallelism().min(4) as u32;
                                let decoder = Av1Decoder::new(n_threads).location(loc!())?;
                                self.video_decoders.insert(
                                    key,
                                    (frame.encoded_width, frame.encoded_height, decoder),
                                );
                            }
                            let (_, _, decoder) = self
                                .video_decoders
                                .get_mut(&key)
                                .expect("video decoder inserted above");
                            if let Err(err) = decoder.decode_to_bgra(
                                frame.payload,
                                frame.encoded_width,
                                frame.encoded_height,
                                frame.color_space,
                                &mut dst_bytes[offset..],
                                packed_stride,
                                dst_rect.w,
                                dst_rect.h,
                            ) {
                                self.video_decoders.remove(&key);
                                return Err(err).location(loc!());
                            }
                        },
                        VideoCodec::H264 | VideoCodec::H265 => {
                            bail!(
                                "Wire trace contains {:?} VideoFrame records, which are not supported by wprs-replay.",
                                frame.codec
                            );
                        },
                    }
                    self.decode_elapsed += start.elapsed();

                    self.stats.video_frames += 1;
                    self.stats.total_wire_bytes += wire_bytes;
                    self.stats.per_tile_counts.av1 += 1;
                    self.stats.per_tile_wire_bytes.av1 += wire_bytes;

                    let pixels: &[u8] = bytemuck::cast_slice(&canvas.pixels);
                    let frame_hash = fnv1a_64(pixels);
                    update_final_hash(
                        &mut self.stats.final_hash,
                        frame.client,
                        frame.surface,
                        packed_meta,
                        frame_hash,
                    );
                    let index = self.frame_index;
                    self.frame_index += 1;
                    on_frame(ReplayedFrame {
                        index,
                        timestamp_ns,
                        client: frame.client,
                        surface: frame.surface,
                        metadata: packed_meta,
                        wire_bytes,
                        kind: ReplayedFrameKind::Video,
                        pixels,
                        frame_hash,
                    })?;
                }
            },
        }
        Ok(())
    }

    /// Finalizes and returns the accumulated [`ReplayStats`] snapshot.
    pub fn finish_stats(&mut self) -> ReplayStats {
        self.stats.total_decode_ms = self.decode_elapsed.as_secs_f64() * 1000.0;
        self.stats.tile_cache_summary = snapshot_client_tile_cache(&self.tile_cache);
        self.stats.clone()
    }

    /// Replays all remaining records from `reader`, invoking `on_frame` for
    /// each reconstructed frame and returning aggregate [`ReplayStats`].
    #[instrument(skip_all, level = "debug")]
    pub fn replay_frames<R: Read, F>(
        &mut self,
        reader: &mut WireTraceReader<R>,
        mut on_frame: F,
    ) -> Result<ReplayStats>
    where
        F: FnMut(ReplayedFrame<'_>) -> Result<()>,
    {
        while let Some(record) = reader.next_record().location(loc!())? {
            self.replay_record(record, &mut on_frame)?;
        }
        Ok(self.finish_stats())
    }
}

/// Configuration for [`reencode_trace`] offline codec / tile-cache A/B
/// benchmarking.
#[derive(Debug, Clone)]
pub struct ReencodeConfig {
    pub mode: CompressionMode,
    pub tile_cache_l2_config: TileCacheConfig,
    pub tile_cache_l1_bytes: Option<usize>,
    pub threads: Option<usize>,
}

/// Side-by-side comparison report produced by [`reencode_trace`].
#[derive(Debug, Clone, PartialEq, serde_derive::Deserialize, serde_derive::Serialize)]
pub struct ReencodeReport {
    pub frames: u64,
    pub unchanged_frames: u64,
    pub recorded_total_bytes: u64,
    pub reencoded_total_bytes: u64,
    pub recorded_bytes_per_frame: f64,
    pub reencoded_bytes_per_frame: f64,
    pub delta_pct: f64,
    pub enc_ms_per_frame: f64,
    pub dec_ms_per_frame: f64,
    pub tile_cache_hits: u64,
    pub tile_cache_misses: u64,
    pub tile_cache_puts: u64,
    pub tile_cache_evictions: u64,
    pub lossless_parity_ok: bool,
    #[serde(with = "wprs_protocol::serialization::framing::serde_compression_mode")]
    pub mode: CompressionMode,
    pub tile_cache_l2_budget_bytes: u32,
    pub tile_cache_l2_max_slots: u32,
}

fn is_solid_only_tile(tile: &CompressedTile) -> bool {
    matches!(tile.payload, TilePayload::Leaf(LeafPayload::Solid(_)))
}

/// Reconstructs the exact raw frame sequence per surface from `reader`,
/// re-encodes each surface sequence through `ShardingCompressor` +
/// `ShadowBuffer` + `ServerTileCache` under `config`, decodes back through
/// `ShardingDecompressor` + `ClientTileCache` to check pixel-hash parity, and
/// reports side-by-side size, timing, and tile-cache metrics.
#[instrument(skip_all, level = "debug")]
pub fn reencode_trace<R: Read>(
    reader: &mut WireTraceReader<R>,
    config: ReencodeConfig,
) -> Result<ReencodeReport> {
    config.tile_cache_l2_config.validate().location(loc!())?;
    let threads = resolve_worker_threads(config.threads)?;
    let trace_header = reader.header().clone();
    let l1_bytes = config
        .tile_cache_l1_bytes
        .unwrap_or_else(|| usize::try_from(trace_header.tile_cache_l1_bytes).unwrap_or(usize::MAX));

    let mut replayer = WireTraceReplayer::new(
        trace_header,
        ReplayConfig {
            threads: Some(threads.get()),
            tile_cache_l1_bytes: config.tile_cache_l1_bytes,
        },
    )?;

    let mut compressor = ShardingCompressor::new(threads, 1).location(loc!())?;
    let mut reencode_decompressor = ShardingDecompressor::new(threads).location(loc!())?;
    let cache_enabled = config.tile_cache_l2_config.is_enabled();
    let mut server_cache = ServerTileCache::with_config(config.tile_cache_l2_config);
    let mut client_cache = ClientTileCache::with_budgets(l1_bytes, config.tile_cache_l2_config);
    let mut shadows: HashMap<ClientSurface, (BufferMetadata, ShadowBuffer)> = HashMap::new();
    let mut decoded_canvases: HashMap<ClientSurface, ReplayedCanvas> = HashMap::new();

    let mut frames = 0u64;
    let mut unchanged_frames = 0u64;
    let mut recorded_total_bytes = 0u64;
    let mut reencoded_total_bytes = 0u64;
    let mut enc_elapsed = Duration::ZERO;
    let mut dec_elapsed = Duration::ZERO;
    let mut tile_cache_hits = 0u64;
    let mut tile_cache_misses = 0u64;
    let mut tile_cache_puts = 0u64;
    let mut total_evictions = 0u64;
    let mut lossless_parity_ok = true;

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
                total_evictions += server_cache.evictions();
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
                let expected_bytes = validate_seed_metadata(*metadata)?;
                let raw = decode_surface_seed_bgra(zstd_bgra, expected_bytes)?;
                let key = ClientSurface {
                    client: *client,
                    surface: *surface,
                };
                let mut shadow = ShadowBuffer::new();
                let bp = BufferPointer::from_slice(&raw);
                let _snapshot = filtering::snapshot_full_frame(
                    bp,
                    *metadata,
                    config.mode,
                    &mut shadow,
                    None,
                    &mut compressor,
                );
                shadows.insert(key, (*metadata, shadow));

                let mut pixels = vec![Vec4u8(0, 0, 0, 0); expected_bytes / 4];
                bytemuck::cast_slice_mut::<Vec4u8, u8>(&mut pixels).copy_from_slice(&raw);
                decoded_canvases.insert(
                    key,
                    ReplayedCanvas {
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
            frames += 1;
            recorded_total_bytes += frame.wire_bytes;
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
                let inc = filtering::filter_and_compress_incremental_streaming(
                    bp,
                    frame.client.0,
                    frame.surface.0,
                    frame.metadata,
                    config.mode,
                    None,
                    shadow,
                    cache_enabled.then_some(&mut server_cache),
                    &mut compressor,
                    |stream| {
                        stream_opt = Some(stream);
                    },
                );
                if inc.is_unchanged() {
                    unchanged_frames += 1;
                }
            } else {
                let mut shadow = ShadowBuffer::new();
                filtering::filter_and_compress_full_streaming(
                    bp,
                    frame.client.0,
                    frame.surface.0,
                    frame.metadata,
                    config.mode,
                    Some(&mut shadow),
                    cache_enabled.then_some(&mut server_cache),
                    &mut compressor,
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
            enc_elapsed += enc_start.elapsed();

            if let Some((hdr, tiles)) = encoded_opt {
                reencoded_total_bytes += tile_frame_wire_bytes(&hdr, &tiles);
                for tile in &tiles {
                    if matches!(tile.payload, TilePayload::CacheHit(_)) {
                        tile_cache_hits += 1;
                    } else if tile.cache_put.is_some() {
                        tile_cache_puts += 1;
                        tile_cache_misses += 1;
                    } else if !is_solid_only_tile(tile) {
                        tile_cache_misses += 1;
                    }
                }

                let width = frame.metadata.width as usize;
                let height = frame.metadata.height as usize;
                let packed_stride = width * 4;
                let pixel_count = width * height;
                let is_incremental = hdr.incremental || !hdr.copy_rects.is_empty();
                let canvas = decoded_canvases
                    .entry(key)
                    .or_insert_with(|| ReplayedCanvas {
                        metadata: frame.metadata,
                        pixels: vec![Vec4u8(0, 0, 0, 0); pixel_count],
                    });
                if !is_incremental {
                    if canvas.pixels.len() != pixel_count {
                        canvas.pixels.resize(pixel_count, Vec4u8(0, 0, 0, 0));
                    }
                    canvas.metadata = frame.metadata;
                }

                let dec_start = Instant::now();
                let dst_bytes: &mut [u8] = bytemuck::cast_slice_mut(&mut canvas.pixels);
                if is_incremental && !hdr.copy_rects.is_empty() {
                    filtering::apply_copy_rects_in_place_parallel(
                        dst_bytes,
                        packed_stride,
                        &hdr.copy_rects,
                        &mut reencode_decompressor,
                    );
                }
                filtering::decompress_and_unfilter_tiles_with_stride(
                    &hdr,
                    &tiles,
                    &mut reencode_decompressor,
                    dst_bytes,
                    packed_stride,
                    cache_enabled.then_some(&mut client_cache),
                )
                .location(loc!())?;
                dec_elapsed += dec_start.elapsed();

                let decoded_hash = fnv1a_64(bytemuck::cast_slice(&canvas.pixels));
                if decoded_hash != frame.frame_hash {
                    lossless_parity_ok = false;
                }
            } else if let Some(canvas) = decoded_canvases.get(&key) {
                let decoded_hash = fnv1a_64(bytemuck::cast_slice(&canvas.pixels));
                if decoded_hash != frame.frame_hash {
                    lossless_parity_ok = false;
                }
            }
            Ok(())
        })?;
    }

    total_evictions += server_cache.evictions();
    let (recorded_bpf, reencoded_bpf, enc_ms_pf, dec_ms_pf) = if frames > 0 {
        let f = frames as f64;
        (
            recorded_total_bytes as f64 / f,
            reencoded_total_bytes as f64 / f,
            enc_elapsed.as_secs_f64() * 1000.0 / f,
            dec_elapsed.as_secs_f64() * 1000.0 / f,
        )
    } else {
        (0.0, 0.0, 0.0, 0.0)
    };
    let delta_pct = if recorded_total_bytes > 0 {
        ((reencoded_total_bytes as f64 - recorded_total_bytes as f64) / recorded_total_bytes as f64)
            * 100.0
    } else {
        0.0
    };

    Ok(ReencodeReport {
        frames,
        unchanged_frames,
        recorded_total_bytes,
        reencoded_total_bytes,
        recorded_bytes_per_frame: recorded_bpf,
        reencoded_bytes_per_frame: reencoded_bpf,
        delta_pct,
        enc_ms_per_frame: enc_ms_pf,
        dec_ms_per_frame: dec_ms_pf,
        tile_cache_hits,
        tile_cache_misses,
        tile_cache_puts,
        tile_cache_evictions: total_evictions,
        lossless_parity_ok,
        mode: config.mode,
        tile_cache_l2_budget_bytes: config.tile_cache_l2_config.l2_budget_bytes,
        tile_cache_l2_max_slots: config.tile_cache_l2_config.max_slots,
    })
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;

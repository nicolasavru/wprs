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

//! Dedicated off-main-thread Phase-B frame encode coordinator for `wprsd`.
//!
//! Temporarily takes exclusive ownership of `(ShardingCompressor,
//! ServerTileCache, SyncedSurfaceBuffer)` (plus any per-surface [`Av1Encoder`]
//! on video-mode frames) from `WprsServerState` after Phase-A `wl_shm`
//! snapshotting completes on the main thread, so heavy tile or AV1 encoding
//! never stalls `wprsd`'s Wayland `calloop` thread while preserving exact wire
//! commit ordering and connection-wide `ServerTileCache` lockstep.

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::Condvar;
use std::sync::Mutex;
use std::thread;
use std::time::Duration;
use std::time::Instant;

use crossbeam_channel::Receiver;
use crossbeam_channel::Sender;
use smithay::reexports::calloop::channel;
use smithay::reexports::calloop::channel::Channel;
use speshka::filtering;
use speshka::filtering::PreparedFrame;
use speshka::filtering::ServerTileCache;
use speshka::sharding_compression::ShardingCompressor;
use wprs_protocol::prelude::*;
#[cfg(feature = "av1")]
use wprs_protocol::serialization::ClientId;
#[cfg(feature = "av1")]
use wprs_protocol::serialization::VideoCodec;
#[cfg(feature = "av1")]
use wprs_protocol::serialization::VideoColorSpace;
#[cfg(feature = "av1")]
use wprs_protocol::serialization::VideoFrame;
use wprs_protocol::serialization::framing::CompressedTile;
use wprs_protocol::serialization::framing::CompressionMode;
use wprs_protocol::serialization::framing::CopyRect;
#[cfg(any(feature = "av1", feature = "vulkan"))]
use wprs_protocol::serialization::framing::SUBTILE_H;
#[cfg(any(feature = "av1", feature = "vulkan"))]
use wprs_protocol::serialization::framing::SUBTILE_W;
use wprs_protocol::serialization::framing::TileRect;
#[cfg(any(feature = "av1", feature = "vulkan"))]
use wprs_protocol::serialization::wayland::ContentType;
use wprs_protocol::serialization::wayland::WlSurfaceId;

use crate::server::SyncedSurfaceBuffer;
#[cfg(feature = "av1")]
use crate::video::box_downscale_2x_bgra;
#[cfg(any(feature = "av1", feature = "vulkan"))]
use crate::video::motion::MotionProbeSnapshot;
#[cfg(any(feature = "av1", feature = "vulkan"))]
use crate::video::motion::MotionSummary;
#[cfg(any(feature = "av1", feature = "vulkan"))]
use crate::video::motion::estimate_coherent_translation;
#[cfg(feature = "av1")]
use crate::video::svt_av1::Av1Encoder;
#[cfg(feature = "av1")]
use crate::video::svt_av1::Av1EncoderConfig;
#[cfg(feature = "av1")]
use crate::video::tracker::VideoRect;

#[cfg(any(feature = "av1", feature = "vulkan"))]
fn collect_dirty_grid_tiles(rects: &[TileRect]) -> Vec<(u16, u16)> {
    let mut coords = Vec::new();
    for &rect in rects {
        let tx0 = (rect.x as usize) / SUBTILE_W;
        let ty0 = (rect.y as usize) / SUBTILE_H;
        let tx1 = ((rect.x + rect.w) as usize).div_ceil(SUBTILE_W);
        let ty1 = ((rect.y + rect.h) as usize).div_ceil(SUBTILE_H);
        for ty in ty0..ty1 {
            for tx in tx0..tx1 {
                coords.push((tx as u16, ty as u16));
            }
        }
    }
    coords.sort_unstable();
    coords.dedup();
    coords
}

/// Disjoint `speshka` tile batch piggybacked behind a sub-rect `VideoFrame`
/// inside the same Phase-B encode job (`Item 6`).
#[cfg(feature = "av1")]
pub(crate) struct VideoOutsideTilesJob {
    pub(crate) frame_seq: u64,
    pub(crate) header_wire_bytes: u64,
    pub(crate) tier0_mode: Option<CompressionMode>,
    pub(crate) track_lossy: bool,
    pub(crate) clear_rects: Vec<TileRect>,
    pub(crate) prepared: PreparedFrame,
    pub(crate) tiles_tx: Sender<CompressedTile>,
}

/// Completed wire accounting for a piggybacked [`VideoOutsideTilesJob`].
#[cfg(feature = "av1")]
pub(crate) struct VideoOutsideTilesDone {
    pub(crate) frame_seq: u64,
    pub(crate) wire_bytes: u64,
    pub(crate) cache_hits: u32,
    pub(crate) cache_puts: u32,
}

/// Codec-specific Phase-B payload for an [`EncodeJob`].
pub(crate) enum EncodeJobKind {
    Tiles {
        header_wire_bytes: u64,
        tier0_mode: Option<CompressionMode>,
        track_lossy: bool,
        #[cfg(any(feature = "av1", feature = "vulkan"))]
        had_copy_rects: bool,
        #[cfg(any(feature = "av1", feature = "vulkan"))]
        content_type: ContentType,
        #[cfg(any(feature = "av1", feature = "vulkan"))]
        compute_motion_probe: bool,
        #[cfg(any(feature = "av1", feature = "vulkan"))]
        motion_probe_prev: Option<MotionProbeSnapshot>,
        #[cfg(any(feature = "av1", feature = "vulkan"))]
        motion_hint: Option<(i32, i32)>,
        #[cfg(any(feature = "av1", feature = "vulkan"))]
        min_dirty_pct: u8,
        #[cfg(any(feature = "av1", feature = "vulkan"))]
        min_photo_pct: u8,
        copy_rects: Vec<CopyRect>,
        clear_rects: Vec<TileRect>,
        prepared: PreparedFrame,
        tiles_tx: Sender<CompressedTile>,
    },
    #[cfg(feature = "av1")]
    Video {
        client: ClientId,
        color_space: VideoColorSpace,
        dst_rect: VideoRect,
        encoded_width: u32,
        encoded_height: u32,
        fps_num: u32,
        target_bitrate_kbps: u32,
        force_keyframe: bool,
        capture_ts_us: u64,
        preset: i8,
        max_encoder_threads: usize,
        encoder: Option<Av1Encoder>,
        video_tx: Sender<Option<VideoFrame>>,
        outside_tiles: Option<VideoOutsideTilesJob>,
    },
}

/// One Phase-B encode job sent from `wprsd`'s main `calloop` thread to
/// `"wprsd-encode"`.
pub(crate) struct EncodeJob {
    pub(crate) surface_id: WlSurfaceId,
    pub(crate) generation: u64,
    pub(crate) frame_seq: u64,
    pub(crate) degraded_tick: u16,
    #[cfg(feature = "vulkan")]
    pub(crate) is_dmabuf_surface: bool,
    pub(crate) compressor: ShardingCompressor,
    pub(crate) tile_cache: ServerTileCache,
    pub(crate) synced: SyncedSurfaceBuffer,
    pub(crate) kind: EncodeJobKind,
    #[cfg(test)]
    pub(crate) test_hook: Option<Box<dyn FnOnce() + Send>>,
}

/// Codec-specific completion payload returned in [`EncodeJobDone`].
pub(crate) enum EncodeJobOutcome {
    Tiles {
        #[cfg(any(feature = "av1", feature = "vulkan"))]
        is_hybrid_frame: bool,
        #[cfg(any(feature = "av1", feature = "vulkan"))]
        dirty_pixels: u64,
        #[cfg(any(feature = "av1", feature = "vulkan"))]
        photo_pixels: u64,
        #[cfg(any(feature = "av1", feature = "vulkan"))]
        dirty_photo_tiles: Vec<(u16, u16)>,
        #[cfg(any(feature = "av1", feature = "vulkan"))]
        had_copy_rects: bool,
        #[cfg(any(feature = "av1", feature = "vulkan"))]
        has_translucent_alpha: bool,
        #[cfg(any(feature = "av1", feature = "vulkan"))]
        content_type: ContentType,
        #[cfg(any(feature = "av1", feature = "vulkan"))]
        motion_summary: Option<MotionSummary>,
        #[cfg(any(feature = "av1", feature = "vulkan"))]
        next_motion_probe: Option<MotionProbeSnapshot>,
        cache_hits: u32,
        cache_misses: u32,
        cache_puts: u32,
    },
    #[cfg(feature = "av1")]
    Video {
        dst_rect: VideoRect,
        encoder: Option<Av1Encoder>,
        encode_duration: Duration,
        failed: bool,
        outside_result: Option<VideoOutsideTilesDone>,
    },
}

/// Completed Phase-B encode state returned from `"wprsd-encode"` to `wprsd`'s
/// main `calloop` thread.
pub(crate) struct EncodeJobDone {
    pub(crate) surface_id: WlSurfaceId,
    pub(crate) generation: u64,
    pub(crate) frame_seq: u64,
    #[cfg(feature = "vulkan")]
    pub(crate) is_dmabuf_surface: bool,
    pub(crate) wire_bytes: u64,
    pub(crate) dirty_pixels: u64,
    pub(crate) encode_duration: Duration,
    pub(crate) encode_done_at: Instant,
    pub(crate) disconnected: bool,
    pub(crate) compressor: ShardingCompressor,
    pub(crate) tile_cache: ServerTileCache,
    pub(crate) synced: SyncedSurfaceBuffer,
    pub(crate) outcome: EncodeJobOutcome,
}

#[instrument(
    skip_all,
    fields(
        surface = job.surface_id.0,
        generation = job.generation,
        frame_seq = job.frame_seq,
    ),
    level = "debug"
)]
fn run_encode_job(
    mut job: EncodeJob,
    #[cfg(feature = "av1")] downscale_scratch: &mut Vec<u8>,
) -> EncodeJobDone {
    #[cfg(test)]
    if let Some(hook) = job.test_hook.take() {
        hook();
    }

    let width = job.synced.metadata.width as u32;
    let height = job.synced.metadata.height as u32;

    match job.kind {
        EncodeJobKind::Tiles {
            header_wire_bytes,
            tier0_mode,
            track_lossy,
            #[cfg(any(feature = "av1", feature = "vulkan"))]
            had_copy_rects,
            #[cfg(any(feature = "av1", feature = "vulkan"))]
            content_type,
            #[cfg(any(feature = "av1", feature = "vulkan"))]
            compute_motion_probe,
            #[cfg(any(feature = "av1", feature = "vulkan"))]
            motion_probe_prev,
            #[cfg(any(feature = "av1", feature = "vulkan"))]
            motion_hint,
            #[cfg(any(feature = "av1", feature = "vulkan"))]
            min_dirty_pct,
            #[cfg(any(feature = "av1", feature = "vulkan"))]
            min_photo_pct,
            copy_rects,
            clear_rects,
            mut prepared,
            tiles_tx,
        } => {
            let is_incremental = prepared.is_incremental();
            let dither_suppressed_rects = prepared.take_dither_suppressed_rects();
            #[cfg(any(feature = "av1", feature = "vulkan"))]
            let is_hybrid_frame = tier0_mode.is_some();
            #[cfg(any(feature = "av1", feature = "vulkan"))]
            let is_tagged_video_or_game =
                matches!(content_type, ContentType::Video | ContentType::Game);
            #[cfg(any(feature = "av1", feature = "vulkan"))]
            let video_content_dirty_tiles = if is_hybrid_frame && is_tagged_video_or_game {
                collect_dirty_grid_tiles(prepared.tile_rects())
            } else {
                Vec::new()
            };
            let encode_started_at = Instant::now();
            let stats = filtering::encode_prepared_frame_with_stats(
                prepared,
                &mut job.synced.shadow,
                Some(&mut job.tile_cache),
                &mut job.compressor,
                tiles_tx,
                tier0_mode,
                track_lossy,
            );
            let encode_done_at = Instant::now();
            let encode_duration = encode_done_at.saturating_duration_since(encode_started_at);
            #[cfg(any(feature = "av1", feature = "vulkan"))]
            let dirty_photo_tiles = if !is_hybrid_frame || stats.disconnected {
                Vec::new()
            } else if is_tagged_video_or_game && !stats.has_translucent_alpha {
                video_content_dirty_tiles
            } else {
                stats.dirty_photo_tiles
            };
            #[cfg(any(feature = "av1", feature = "vulkan"))]
            let (motion_summary, next_motion_probe) = if compute_motion_probe
                && is_hybrid_frame
                && !had_copy_rects
                && !is_tagged_video_or_game
                && !stats.disconnected
                && !job.synced.shadow.is_compressed()
            {
                let total_px = u64::from(width).saturating_mul(u64::from(height));
                let dirty_pct = stats.dirty_pixels.saturating_mul(100) / total_px.max(1);
                let photo_pct = stats
                    .photo_pixels
                    .saturating_mul(100)
                    .checked_div(stats.dirty_pixels)
                    .unwrap_or(0);
                let is_candidate = (dirty_pct >= u64::from(min_dirty_pct)
                    && photo_pct >= u64::from(min_photo_pct))
                    || !dirty_photo_tiles.is_empty();
                if is_candidate {
                    let raw = job.synced.shadow.pixels();
                    let stride = job.synced.metadata.stride as usize;
                    let summary = motion_probe_prev.as_ref().map(|prev| {
                        estimate_coherent_translation(prev, raw, stride, width, height, motion_hint)
                    });
                    let next = MotionProbeSnapshot::capture(raw, stride, width, height);
                    (summary, Some(next))
                } else {
                    (None, None)
                }
            } else {
                (None, None)
            };

            if !is_incremental {
                job.synced.degraded_quads.clear();
            } else if !copy_rects.is_empty() {
                job.synced
                    .degraded_quads
                    .apply_copy_rects(width, height, &copy_rects);
            }
            if track_lossy {
                for (rect, mask) in stats.tile_lossy_masks {
                    job.synced.degraded_quads.apply_tile_mask(
                        width,
                        height,
                        rect,
                        mask,
                        job.degraded_tick,
                    );
                }
            } else if !clear_rects.is_empty() {
                for rect in clear_rects {
                    job.synced.degraded_quads.apply_tile_mask(
                        width,
                        height,
                        rect,
                        0,
                        job.degraded_tick,
                    );
                }
            }
            for rect in dither_suppressed_rects {
                job.synced.degraded_quads.mark_dither_suppressed(
                    width,
                    height,
                    rect,
                    job.degraded_tick,
                );
            }

            let wire_bytes = header_wire_bytes.saturating_add(stats.tiles_wire_bytes);

            EncodeJobDone {
                surface_id: job.surface_id,
                generation: job.generation,
                frame_seq: job.frame_seq,
                #[cfg(feature = "vulkan")]
                is_dmabuf_surface: job.is_dmabuf_surface,
                wire_bytes,
                dirty_pixels: stats.dirty_pixels,
                encode_duration,
                encode_done_at,
                disconnected: stats.disconnected,
                compressor: job.compressor,
                tile_cache: job.tile_cache,
                synced: job.synced,
                outcome: EncodeJobOutcome::Tiles {
                    #[cfg(any(feature = "av1", feature = "vulkan"))]
                    is_hybrid_frame,
                    #[cfg(any(feature = "av1", feature = "vulkan"))]
                    dirty_pixels: stats.dirty_pixels,
                    #[cfg(any(feature = "av1", feature = "vulkan"))]
                    photo_pixels: stats.photo_pixels,
                    #[cfg(any(feature = "av1", feature = "vulkan"))]
                    dirty_photo_tiles,
                    #[cfg(any(feature = "av1", feature = "vulkan"))]
                    had_copy_rects,
                    #[cfg(any(feature = "av1", feature = "vulkan"))]
                    has_translucent_alpha: stats.has_translucent_alpha,
                    #[cfg(any(feature = "av1", feature = "vulkan"))]
                    content_type,
                    #[cfg(any(feature = "av1", feature = "vulkan"))]
                    motion_summary,
                    #[cfg(any(feature = "av1", feature = "vulkan"))]
                    next_motion_probe,
                    cache_hits: stats.cache_hits,
                    cache_misses: stats.cache_misses,
                    cache_puts: stats.cache_puts,
                },
            }
        },
        #[cfg(feature = "av1")]
        EncodeJobKind::Video {
            client,
            color_space,
            dst_rect,
            encoded_width,
            encoded_height,
            fps_num,
            target_bitrate_kbps,
            mut force_keyframe,
            capture_ts_us,
            preset,
            max_encoder_threads,
            mut encoder,
            video_tx,
            outside_tiles,
        } => {
            let encode_started_at = Instant::now();
            let cfg = Av1EncoderConfig {
                width: encoded_width,
                height: encoded_height,
                fps_num: fps_num.max(1),
                fps_den: 1,
                target_bitrate_kbps,
                preset,
                max_threads: max_encoder_threads,
                color_space,
            };

            let enc_res = match encoder.take() {
                Some(existing) if existing.matches_config(&cfg) => Ok(existing),
                _ => {
                    force_keyframe = true;
                    Av1Encoder::new(cfg)
                },
            };

            let (wire_bytes, returned_encoder, failed) = match enc_res {
                Ok(mut enc) => {
                    let metadata = job.synced.metadata;
                    let raw = job.synced.shadow.pixels();
                    let stride = metadata.stride as usize;
                    assert!(
                        dst_rect.fits_within(width, height),
                        "AV1 video dst_rect {dst_rect:?} exceeds surface {width}x{height}."
                    );
                    let offset = (dst_rect.y as usize) * stride + (dst_rect.x as usize) * 4;
                    let sub_raw = &raw[offset..];
                    let pkt_res =
                        if encoded_width == dst_rect.width && encoded_height == dst_rect.height {
                            enc.encode_bgra_with_params(
                                sub_raw,
                                stride,
                                force_keyframe,
                                target_bitrate_kbps,
                                cfg.fps_num,
                                cfg.fps_den,
                                cfg.preset,
                            )
                        } else {
                            let (dw, dh) = box_downscale_2x_bgra(
                                sub_raw,
                                stride,
                                dst_rect.width,
                                dst_rect.height,
                                downscale_scratch,
                            );
                            assert_eq!((dw, dh), (encoded_width, encoded_height));
                            enc.encode_bgra_with_params(
                                downscale_scratch,
                                (encoded_width as usize) * 4,
                                force_keyframe,
                                target_bitrate_kbps,
                                cfg.fps_num,
                                cfg.fps_den,
                                cfg.preset,
                            )
                        };
                    match pkt_res {
                        Ok(pkt) => {
                            let frame = VideoFrame {
                                frame_seq: job.frame_seq,
                                client,
                                surface: job.surface_id,
                                metadata,
                                codec: VideoCodec::Av1,
                                color_space,
                                dst_x: dst_rect.x,
                                dst_y: dst_rect.y,
                                dst_width: dst_rect.width,
                                dst_height: dst_rect.height,
                                encoded_width,
                                encoded_height,
                                is_keyframe: pkt.is_keyframe,
                                capture_ts_us,
                                payload: pkt.data,
                            };
                            let wire_bytes = frame.wire_bytes();
                            let _ = video_tx.send(Some(frame));
                            (wire_bytes, Some(enc), false)
                        },
                        Err(err) => {
                            warn!(
                                "AV1 video encode failed for surface {:?}: {err:#}",
                                job.surface_id
                            );
                            let _ = video_tx.send(None);
                            (0, None, true)
                        },
                    }
                },
                Err(err) => {
                    warn!(
                        "AV1 encoder init failed for surface {:?}: {err:#}",
                        job.surface_id
                    );
                    let _ = video_tx.send(None);
                    (0, None, true)
                },
            };

            let encode_done_at = Instant::now();
            let encode_duration = encode_done_at.saturating_duration_since(encode_started_at);
            if dst_rect.is_full_surface(width, height) {
                job.synced.degraded_quads.clear();
            } else if !job.synced.degraded_quads.is_empty() {
                let tx0 = (dst_rect.x as usize) / SUBTILE_W;
                let ty0 = (dst_rect.y as usize) / SUBTILE_H;
                let tx1 = ((dst_rect.x + dst_rect.width) as usize).div_ceil(SUBTILE_W);
                let ty1 = ((dst_rect.y + dst_rect.height) as usize).div_ceil(SUBTILE_H);
                for ty in ty0..ty1 {
                    let y = (ty * SUBTILE_H) as u32;
                    let h = (height - y).min(SUBTILE_H as u32);
                    for tx in tx0..tx1 {
                        let x = (tx * SUBTILE_W) as u32;
                        let w = (width - x).min(SUBTILE_W as u32);
                        job.synced.degraded_quads.apply_tile_mask(
                            width,
                            height,
                            TileRect { x, y, w, h },
                            0,
                            job.degraded_tick,
                        );
                    }
                }
            }

            let outside_result = outside_tiles.map(|outside| {
                let out_stats = filtering::encode_prepared_frame_with_stats(
                    outside.prepared,
                    &mut job.synced.shadow,
                    Some(&mut job.tile_cache),
                    &mut job.compressor,
                    outside.tiles_tx,
                    outside.tier0_mode,
                    outside.track_lossy,
                );
                if outside.track_lossy {
                    for (rect, mask) in out_stats.tile_lossy_masks {
                        job.synced.degraded_quads.apply_tile_mask(
                            width,
                            height,
                            rect,
                            mask,
                            job.degraded_tick,
                        );
                    }
                } else if !outside.clear_rects.is_empty() {
                    for rect in outside.clear_rects {
                        job.synced.degraded_quads.apply_tile_mask(
                            width,
                            height,
                            rect,
                            0,
                            job.degraded_tick,
                        );
                    }
                }
                VideoOutsideTilesDone {
                    frame_seq: outside.frame_seq,
                    wire_bytes: outside
                        .header_wire_bytes
                        .saturating_add(out_stats.tiles_wire_bytes),
                    cache_hits: out_stats.cache_hits,
                    cache_puts: out_stats.cache_puts,
                }
            });

            EncodeJobDone {
                surface_id: job.surface_id,
                generation: job.generation,
                frame_seq: job.frame_seq,
                #[cfg(feature = "vulkan")]
                is_dmabuf_surface: job.is_dmabuf_surface,
                wire_bytes,
                dirty_pixels: if failed { 0 } else { dst_rect.area_px() },
                encode_duration,
                encode_done_at,
                disconnected: false,
                compressor: job.compressor,
                tile_cache: job.tile_cache,
                synced: job.synced,
                outcome: EncodeJobOutcome::Video {
                    dst_rect,
                    encoder: returned_encoder,
                    encode_duration,
                    failed,
                    outside_result,
                },
            }
        },
    }
}

struct EncodeDoneState {
    queue: VecDeque<EncodeJobDone>,
    closed: bool,
}

fn encode_worker_loop(
    cmd_rx: Receiver<EncodeJob>,
    done_state: Arc<(Mutex<EncodeDoneState>, Condvar)>,
    wake_tx: channel::Sender<()>,
) {
    #[cfg(feature = "av1")]
    let mut downscale_scratch = Vec::new();
    while let Ok(job) = cmd_rx.recv() {
        let done = run_encode_job(
            job,
            #[cfg(feature = "av1")]
            &mut downscale_scratch,
        );
        {
            let mut guard = done_state.0.lock().unwrap();
            guard.queue.push_back(done);
            done_state.1.notify_all();
        }
        if wake_tx.send(()).is_err() {
            break;
        }
    }
    let mut guard = done_state.0.lock().unwrap();
    guard.closed = true;
    done_state.1.notify_all();
}

pub(crate) struct EncodePipeline {
    cmd_tx: Option<Sender<EncodeJob>>,
    done: Arc<(Mutex<EncodeDoneState>, Condvar)>,
    worker: Option<thread::JoinHandle<()>>,
}

impl EncodePipeline {
    pub(crate) fn new() -> Result<(Self, Channel<()>)> {
        let (cmd_tx, cmd_rx) = crossbeam_channel::unbounded();
        let (wake_tx, wake_rx) = channel::channel();
        let done = Arc::new((
            Mutex::new(EncodeDoneState {
                queue: VecDeque::new(),
                closed: false,
            }),
            Condvar::new(),
        ));
        let done_worker = Arc::clone(&done);
        let worker = thread::Builder::new()
            .name("wprsd-encode".to_string())
            .spawn(move || {
                encode_worker_loop(cmd_rx, done_worker, wake_tx);
            })
            .context(loc!(), "failed to spawn wprsd-encode worker thread")?;

        Ok((
            Self {
                cmd_tx: Some(cmd_tx),
                done,
                worker: Some(worker),
            },
            wake_rx,
        ))
    }

    pub(crate) fn enqueue(&self, job: EncodeJob) -> Result<()> {
        self.cmd_tx
            .as_ref()
            .context(loc!(), "encode worker command channel closed")?
            .send(job)
            .map_err(|_| anyhow!("wprsd-encode worker thread exited unexpectedly"))
            .location(loc!())
    }

    pub(crate) fn try_pop_done(&self) -> Option<EncodeJobDone> {
        self.done.0.lock().unwrap().queue.pop_front()
    }

    pub(crate) fn wait_next_done(&self) -> Option<EncodeJobDone> {
        let (lock, cvar) = &*self.done;
        let mut guard = lock.lock().unwrap();
        while guard.queue.is_empty() && !guard.closed {
            guard = cvar.wait(guard).unwrap();
        }
        guard.queue.pop_front()
    }
}

impl Drop for EncodePipeline {
    fn drop(&mut self) {
        drop(self.cmd_tx.take());
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

#[cfg(test)]
#[path = "encode_worker_tests.rs"]
mod tests;

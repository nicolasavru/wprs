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

use std::thread;
#[cfg(feature = "av1")]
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
use wprs_proto::prelude::*;
#[cfg(feature = "av1")]
use wprs_proto::serialization::ClientId;
#[cfg(feature = "av1")]
use wprs_proto::serialization::VideoCodec;
#[cfg(feature = "av1")]
use wprs_proto::serialization::VideoColorSpace;
#[cfg(feature = "av1")]
use wprs_proto::serialization::VideoFrame;
use wprs_proto::serialization::framing::CompressedTile;
use wprs_proto::serialization::framing::CompressionMode;
use wprs_proto::serialization::framing::CopyRect;
#[cfg(any(feature = "av1", feature = "vulkan"))]
use wprs_proto::serialization::framing::SUBTILE_H;
#[cfg(any(feature = "av1", feature = "vulkan"))]
use wprs_proto::serialization::framing::SUBTILE_W;
use wprs_proto::serialization::framing::TileRect;
#[cfg(any(feature = "av1", feature = "vulkan"))]
use wprs_proto::serialization::wayland::ContentType;
use wprs_proto::serialization::wayland::WlSurfaceId;

use crate::server::SyncedSurfaceBuffer;
#[cfg(feature = "av1")]
use crate::video::box_downscale_2x_bgra;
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
        preset: i8,
        max_encoder_threads: usize,
        encoder: Option<Av1Encoder>,
        video_tx: Sender<Option<VideoFrame>>,
    },
}

/// One Phase-B encode job sent from `wprsd`'s main `calloop` thread to
/// `"wprsd-encode"`.
pub(crate) struct EncodeJob {
    pub(crate) surface_id: WlSurfaceId,
    pub(crate) generation: u64,
    pub(crate) frame_seq: u64,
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
        disconnected: bool,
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
    pub(crate) encode_done_at: Instant,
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
            copy_rects,
            clear_rects,
            prepared,
            tiles_tx,
        } => {
            let is_incremental = prepared.is_incremental();
            #[cfg(any(feature = "av1", feature = "vulkan"))]
            let is_hybrid_frame = tier0_mode.is_some();
            #[cfg(any(feature = "av1", feature = "vulkan"))]
            let video_content_dirty_tiles = if is_hybrid_frame && content_type == ContentType::Video
            {
                collect_dirty_grid_tiles(prepared.tile_rects())
            } else {
                Vec::new()
            };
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
            #[cfg(any(feature = "av1", feature = "vulkan"))]
            let dirty_photo_tiles = if !is_hybrid_frame || stats.disconnected {
                Vec::new()
            } else if content_type == ContentType::Video && !stats.has_translucent_alpha {
                video_content_dirty_tiles
            } else {
                stats.dirty_photo_tiles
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
                    job.synced
                        .degraded_quads
                        .apply_tile_mask(width, height, rect, mask);
                }
            } else if !clear_rects.is_empty() {
                for rect in clear_rects {
                    job.synced
                        .degraded_quads
                        .apply_tile_mask(width, height, rect, 0);
                }
            }

            let wire_bytes = header_wire_bytes.saturating_add(stats.tiles_wire_bytes);

            EncodeJobDone {
                surface_id: job.surface_id,
                generation: job.generation,
                frame_seq: job.frame_seq,
                #[cfg(feature = "vulkan")]
                is_dmabuf_surface: job.is_dmabuf_surface,
                wire_bytes,
                encode_done_at,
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
                    disconnected: stats.disconnected,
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
            preset,
            max_encoder_threads,
            mut encoder,
            video_tx,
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
                            enc.encode_bgra(sub_raw, stride, force_keyframe, target_bitrate_kbps)
                        } else {
                            let (dw, dh) = box_downscale_2x_bgra(
                                sub_raw,
                                stride,
                                dst_rect.width,
                                dst_rect.height,
                                downscale_scratch,
                            );
                            assert_eq!((dw, dh), (encoded_width, encoded_height));
                            enc.encode_bgra(
                                downscale_scratch,
                                (encoded_width as usize) * 4,
                                force_keyframe,
                                target_bitrate_kbps,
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
                        );
                    }
                }
            }

            EncodeJobDone {
                surface_id: job.surface_id,
                generation: job.generation,
                frame_seq: job.frame_seq,
                #[cfg(feature = "vulkan")]
                is_dmabuf_surface: job.is_dmabuf_surface,
                wire_bytes,
                encode_done_at,
                compressor: job.compressor,
                tile_cache: job.tile_cache,
                synced: job.synced,
                outcome: EncodeJobOutcome::Video {
                    dst_rect,
                    encoder: returned_encoder,
                    encode_duration,
                    failed,
                },
            }
        },
    }
}

fn encode_worker_loop(cmd_rx: Receiver<EncodeJob>, result_tx: channel::Sender<EncodeJobDone>) {
    #[cfg(feature = "av1")]
    let mut downscale_scratch = Vec::new();
    while let Ok(job) = cmd_rx.recv() {
        let done = run_encode_job(
            job,
            #[cfg(feature = "av1")]
            &mut downscale_scratch,
        );
        if result_tx.send(done).is_err() {
            break;
        }
    }
}

pub(crate) struct EncodePipeline {
    cmd_tx: Option<Sender<EncodeJob>>,
    worker: Option<thread::JoinHandle<()>>,
}

impl EncodePipeline {
    pub(crate) fn new() -> Result<(Self, Channel<EncodeJobDone>)> {
        let (cmd_tx, cmd_rx) = crossbeam_channel::unbounded();
        let (result_tx, result_rx) = channel::channel();
        let worker = thread::Builder::new()
            .name("wprsd-encode".to_string())
            .spawn(move || {
                encode_worker_loop(cmd_rx, result_tx);
            })
            .context(loc!(), "failed to spawn wprsd-encode worker thread")?;

        Ok((
            Self {
                cmd_tx: Some(cmd_tx),
                worker: Some(worker),
            },
            result_rx,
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

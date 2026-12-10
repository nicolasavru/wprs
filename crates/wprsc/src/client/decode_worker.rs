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

//! Dedicated off-main-thread frame decode worker for `wprsc`.
//!
//! Owns the client's [`ShmSlotPool`], [`ShardingDecompressor`], and
//! [`filtering::ClientTileCache`] exclusively so slow tile arrivals or heavy
//! frame decodes never stall `wprsc`'s main Wayland `calloop` thread while
//! preserving strict wire commit order and connection-wide tile-cache lockstep.

#[cfg(any(feature = "av1", all(target_os = "linux", feature = "vulkan")))]
use std::collections::HashMap;
use std::collections::HashSet;
use std::collections::VecDeque;
use std::path::Path;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;
use std::thread;
use std::time::Instant;

use calloop::channel;
use calloop::channel::Channel;
use crossbeam_channel::Receiver;
use crossbeam_channel::RecvTimeoutError;
use crossbeam_channel::Sender;
use speshka::filtering;
#[cfg(feature = "av1")]
use speshka::filtering::TileOverlayKind;
#[cfg(feature = "av1")]
use speshka::filtering::TileOverlaySpan;
use speshka::filtering::ValidatedTileStream;
use speshka::sharding_compression::ShardingDecompressor;
#[cfg(feature = "av1")]
use speshka::sharding_compression::default_worker_count;
use speshka::vec4u8::Vec4u8;
use wprs_proto::control_server::ClientTileCacheSummary;
use wprs_proto::control_server::WireRecordStatus;
use wprs_proto::prelude::*;
use wprs_proto::serialization::ClientId;
use wprs_proto::serialization::RecvType;
use wprs_proto::serialization::Request;
use wprs_proto::serialization::VideoCodec;
use wprs_proto::serialization::VideoFrame;
use wprs_proto::serialization::framing::CompressedTileStream;
use wprs_proto::serialization::framing::RawBufferHeader;
use wprs_proto::serialization::framing::RawBufferHeaderExt;
#[cfg(any(feature = "av1", all(target_os = "linux", feature = "vulkan")))]
use wprs_proto::serialization::framing::TileRect;
use wprs_proto::serialization::wayland::BufferFormat;
use wprs_proto::serialization::wayland::BufferMetadata;
use wprs_proto::serialization::wayland::ClientSurface;
use wprs_proto::serialization::wayland::WlSurfaceId;
use wprs_proto::wire_trace;
use wprs_proto::wire_trace::WireRecordStatusHandle;
use wprs_proto::wire_trace::WireTraceHeader;
use wprs_proto::wire_trace::WireTraceRecord;
use wprs_proto::wire_trace::WireTraceRecorder;

use crate::client::RemoteBuffer;
use crate::client::RemoteBufferState;
use crate::client::debug_overlay;
use crate::client::shm_pool::ShmBuffer;
use crate::client::shm_pool::ShmSlotPool;
use crate::client_utils::DecodedDamage;
use crate::proto_conv::IntoSctk;
#[cfg(feature = "av1")]
use crate::video::rav1d_dec::Av1Decoder;
#[cfg(all(target_os = "linux", feature = "vulkan"))]
use crate::video::vulkan_decode::HwDecodedVideoFrame;
#[cfg(all(target_os = "linux", feature = "vulkan"))]
use crate::video::vulkan_decode::VideoDecoderSessionKey;
#[cfg(all(target_os = "linux", feature = "vulkan"))]
use crate::video::vulkan_decode::VulkanVideoDecodeContext;
#[cfg(all(target_os = "linux", feature = "vulkan"))]
use crate::video::vulkan_decode::VulkanVideoDecoderSession;

pub(crate) enum DecodedFramePayload {
    Shm(RemoteBuffer),
    #[cfg(all(target_os = "linux", feature = "vulkan"))]
    HwVideo {
        preserved_shm: Option<RemoteBuffer>,
        frame: HwDecodedVideoFrame,
    },
}

pub(crate) struct DecodedFrame {
    pub(crate) payload: DecodedFramePayload,
    pub(crate) damage: DecodedDamage,
}

#[cfg(test)]
impl DecodedFrame {
    pub(crate) fn shm_buffer(&self) -> &RemoteBuffer {
        match &self.payload {
            DecodedFramePayload::Shm(buf) => buf,
            #[cfg(all(target_os = "linux", feature = "vulkan"))]
            DecodedFramePayload::HwVideo { .. } => {
                panic!("Expected SHM DecodedFramePayload in test.")
            },
        }
    }

    pub(crate) fn into_shm_buffer(self) -> RemoteBuffer {
        match self.payload {
            DecodedFramePayload::Shm(buf) => buf,
            #[cfg(all(target_os = "linux", feature = "vulkan"))]
            DecodedFramePayload::HwVideo { .. } => {
                panic!("Expected SHM DecodedFramePayload in test.")
            },
        }
    }
}

/// How a decoded frame affected `wprsc`'s connection-wide L2 tile cache state.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) enum TileCacheDecodeOutcome {
    /// Frame did not interact with the L2 tile cache (e.g. cache disabled or
    /// AV1 video frame).
    Unchanged,
    /// Frame cleanly applied to the L2 tile cache at `seq`. `reset_applied` is
    /// `true` when the header carried an in-band `reset_tile_cache`.
    Applied { seq: u64, reset_applied: bool },
    /// Frame failed after potentially mutating or missing an L2 tile-cache
    /// update; cache must not be resumed until a clean reset or clear occurs.
    Dirty,
}

/// Completed frame-decode outcome returned from the `"wprsc-decode"` worker to
/// `wprsc`'s main `calloop` thread.
pub struct DecodeResult {
    pub(crate) session_gen: u64,
    pub(crate) client_id: ClientId,
    pub(crate) surface_id: WlSurfaceId,
    pub(crate) frame_seq: u64,
    pub(crate) outcome: Result<DecodedFrame>,
    pub(crate) cache_outcome: TileCacheDecodeOutcome,
    /// True when a `speshka` frame was non-disjoint with (or superseded) any
    /// active video decoder on this surface so the main thread should tear down
    /// any live hardware video subsurface atomically on commit.
    pub(crate) evicted_video: bool,
}

enum DecodeCommand {
    DecodeFrame {
        session_gen: u64,
        client_id: ClientId,
        surface_id: WlSurfaceId,
        frame_seq: u64,
        buffer_stream: CompressedTileStream,
        prev_buffer: Option<RemoteBuffer>,
        overlay_eligible: bool,
    },
    DecodeVideoFrame {
        session_gen: u64,
        client_id: ClientId,
        surface_id: WlSurfaceId,
        frame_seq: u64,
        video_frame: VideoFrame,
        prev_buffer: Option<RemoteBuffer>,
        overlay_eligible: bool,
        hw_decode_eligible: bool,
    },
    SetDebugOverlay(bool),
    RefreshDebugOverlay {
        buffers: Vec<(ClientSurface, RemoteBuffer, bool)>,
        reply_tx: Sender<Vec<(ClientSurface, RemoteBuffer, Result<bool>)>>,
    },
    FillSinglePixel {
        client_id: ClientId,
        surface_id: WlSurfaceId,
        bgra: [u8; 4],
        format: BufferFormat,
        prev_buffer: Option<(BufferFormat, [u8; 4], ShmBuffer)>,
        reply_tx: Sender<Result<ShmBuffer>>,
    },
    DropVideoDecoder {
        client_id: ClientId,
        surface_id: WlSurfaceId,
    },
    DropClientVideoDecoders {
        client_id: ClientId,
    },
    ClearTileCache,
    ClearVideoDecoders,
    StartWireRecord {
        path: PathBuf,
        reply_tx: Sender<Result<WireRecordStatus>>,
    },
    StopWireRecord {
        reply_tx: Sender<Result<WireRecordStatus>>,
    },
    RecordSurfaceDestroyed {
        client_id: ClientId,
        surface_id: WlSurfaceId,
    },
    RecordClientSurfacesDestroyed {
        client_id: ClientId,
        surface_ids: Vec<WlSurfaceId>,
    },
    /// Wakes an indefinitely parked worker to recompute SHM pool reclamation deadlines.
    CheckReclaim,
    #[cfg(test)]
    Inspect(Box<dyn FnOnce(&mut ShmSlotPool, &mut filtering::ClientTileCache) + Send>),
}

struct ActiveWireRecorder {
    recorder: WireTraceRecorder,
    seeded_surfaces: HashSet<ClientSurface>,
    video_synced_surfaces: HashSet<ClientSurface>,
}

impl ActiveWireRecorder {
    fn new(recorder: WireTraceRecorder) -> Self {
        Self {
            recorder,
            seeded_surfaces: HashSet::new(),
            video_synced_surfaces: HashSet::new(),
        }
    }
}

fn snapshot_packed_clean_bgra(
    buffer: &RemoteBuffer,
    pool: &mut ShmSlotPool,
) -> Result<(BufferMetadata, Vec<u8>)> {
    let width = buffer.metadata.width as usize;
    let height = buffer.metadata.height as usize;
    let stride = buffer.active_buffer.stride() as usize;
    let packed = if let Some(clean) = buffer.clean_pixels.as_deref() {
        wire_trace::pack_bgra_rows(bytemuck::cast_slice(clean), stride, width, height)
            .location(loc!())?
    } else {
        let raw = pool
            .raw_data(&buffer.active_buffer)
            .context(loc!(), "active shm buffer missing from pool")?;
        wire_trace::pack_bgra_rows(raw, stride, width, height).location(loc!())?
    };
    let seed_meta = BufferMetadata {
        width: buffer.metadata.width,
        height: buffer.metadata.height,
        stride: (width * 4) as i32,
        format: buffer.metadata.format,
    };
    Ok((seed_meta, packed))
}

fn snapshot_active_buffer_clean_pixels(
    buffer: &RemoteBuffer,
    pool: &mut ShmSlotPool,
) -> Result<Vec<Vec4u8>> {
    let stride = buffer.active_buffer.stride() as usize;
    let stride_px = stride / 4;
    let height = buffer.metadata.height as usize;
    let byte_len = height * stride;
    let raw = pool
        .raw_data(&buffer.active_buffer)
        .context(loc!(), "active shm buffer missing from pool")?;
    if raw.len() < byte_len {
        bail!(
            "active shm buffer byte len {} < expected {byte_len}",
            raw.len()
        );
    }
    let mut clean = vec![Vec4u8(0, 0, 0, 0); height * stride_px];
    bytemuck::cast_slice_mut::<Vec4u8, u8>(&mut clean).copy_from_slice(&raw[..byte_len]);
    Ok(clean)
}

#[instrument(skip_all, fields(enable), level = "debug")]
fn refresh_buffer_debug_overlay(
    buffer: &mut RemoteBuffer,
    enable: bool,
    pool: &mut ShmSlotPool,
    decompressor: &mut ShardingDecompressor,
) -> Result<bool> {
    if enable {
        if buffer.clean_pixels.is_some() {
            return Ok(false);
        }
        let stride = buffer.active_buffer.stride() as usize;
        let stride_px = stride / 4;
        let width = buffer.metadata.width as usize;
        let height = buffer.metadata.height as usize;
        let clean = snapshot_active_buffer_clean_pixels(buffer, pool).location(loc!())?;
        let (canvas, canvas_stride) = buffer
            .canvas(None, &[], pool, decompressor)
            .location(loc!())?;
        assert_eq!(canvas_stride, stride);
        debug_overlay::render_debug_overlay(
            &clean,
            stride_px,
            canvas,
            canvas_stride,
            width,
            height,
            buffer.metadata.format,
            &[],
            &[],
        );
        buffer.clean_pixels = Some(clean);
        Ok(true)
    } else {
        if buffer.clean_pixels.is_none() {
            return Ok(false);
        }
        let (canvas, canvas_stride) = buffer
            .canvas(None, &[], pool, decompressor)
            .location(loc!())?;
        let clean = buffer
            .clean_pixels
            .take()
            .expect("checked clean_pixels.is_some() above");
        let clean_bytes: &[u8] = bytemuck::cast_slice(&clean);
        let byte_len = (buffer.metadata.height as usize) * canvas_stride;
        assert_eq!(clean_bytes.len(), byte_len);
        canvas[..byte_len].copy_from_slice(clean_bytes);
        // Drop any overlay-painted back buffer so future incremental frames can
        // never reuse tinted swapchain pixels.
        buffer.clear_back_buffer();
        Ok(true)
    }
}

#[instrument(
    skip_all,
    fields(
        client = buffer_stream.header.client,
        surface = buffer_stream.header.surface,
        frame_seq = buffer_stream.header.frame_seq,
        tiles = buffer_stream.header.tile_rects.len(),
        incremental = buffer_stream.header.incremental,
        overlay_enabled,
    ),
    level = "debug"
)]
fn decode_frame(
    buffer_stream: CompressedTileStream,
    prev_buffer: Option<RemoteBuffer>,
    pool: &mut ShmSlotPool,
    decompressor: &mut ShardingDecompressor,
    tile_cache: &mut filtering::ClientTileCache,
    overlay_enabled: bool,
    wire_recorder: Option<&mut ActiveWireRecorder>,
) -> Result<DecodedFrame> {
    if let Some(cfg) = buffer_stream.header.reset_tile_cache {
        tile_cache.reset_in_band(cfg).location(loc!())?;
    }
    let validated = ValidatedTileStream::new(buffer_stream).location(loc!())?;
    let metadata = validated.metadata();

    let (mut buffer, is_new_buffer) = match prev_buffer {
        Some(mut buffer) if buffer.metadata == metadata => {
            buffer.state = RemoteBufferState::Prepared;
            (buffer, false)
        },
        other => {
            if validated.incremental_tile_rects().is_some() || !validated.copy_rects().is_empty() {
                let prev_meta = other.as_ref().map(|b| b.metadata);
                drop(other);
                // Apply connection-wide tile cache updates (`reset` and
                // `CachePut` tiles) even when this surface cannot apply the
                // frame so other surfaces and already-pipelined frames stay in
                // exact lockstep with `wprsd`.
                filtering::decompress_cache_puts_only(validated, decompressor, tile_cache)
                    .log_and_ignore(loc!());
                bail!(
                    "received incremental tile update without a matching buffer ({prev_meta:?} -> {metadata:?})",
                );
            }
            drop(other);
            match RemoteBuffer::new(metadata, pool) {
                Ok(buffer) => (buffer, true),
                Err(err) => {
                    filtering::decompress_cache_puts_only(validated, decompressor, tile_cache)
                        .log_and_ignore(loc!());
                    return Err(err).location(loc!());
                },
            }
        },
    };

    let mut wire_capture = wire_recorder.filter(|rec| !rec.recorder.has_failed());
    let should_record = if let Some(rec) = wire_capture.as_mut() {
        if rec.recorder.awaiting_sync() {
            if validated.header().reset_tile_cache.is_some() {
                rec.recorder.set_awaiting_sync(false);
                true
            } else {
                false
            }
        } else {
            true
        }
    } else {
        false
    };

    let (rec_header, pending_seed) = if should_record {
        let header = validated.header().clone();
        let key = ClientSurface {
            client: header.client_id(),
            surface: header.surface_id(),
        };
        let is_incremental = header.incremental || !header.copy_rects.is_empty();
        let rec = wire_capture.as_ref().expect("checked should_record above");
        let seed = if is_incremental && !rec.seeded_surfaces.contains(&key) {
            Some(snapshot_packed_clean_bgra(&buffer, pool).location(loc!())?)
        } else {
            None
        };
        (Some(header), seed)
    } else {
        (None, None)
    };

    let record_completed =
        |rec_opt: Option<&mut ActiveWireRecorder>,
         header_opt: Option<wprs_proto::serialization::framing::RawBufferHeader>,
         seed_opt: Option<(BufferMetadata, Vec<u8>)>,
         tiles: Vec<wprs_proto::serialization::framing::CompressedTile>| {
            if let (Some(rec), Some(header)) = (rec_opt, header_opt) {
                let key = ClientSurface {
                    client: header.client_id(),
                    surface: header.surface_id(),
                };
                let ts = rec.recorder.elapsed_ns();
                let seed_ok = match seed_opt {
                    Some((seed_meta, packed_bgra)) => rec.recorder.try_record_uncompressed_seed(
                        ts,
                        header.client_id(),
                        header.surface_id(),
                        seed_meta,
                        packed_bgra,
                    ),
                    None => true,
                };
                let wire_bytes = wire_trace::tile_frame_wire_bytes(&header, &tiles);
                let frame_ok = rec.recorder.try_record(WireTraceRecord::TileFrame {
                    timestamp_ns: ts,
                    wire_bytes,
                    header,
                    tiles,
                });
                if seed_ok && frame_ok {
                    rec.seeded_surfaces.insert(key);
                }
                rec.video_synced_surfaces.remove(&key);
            }
        };

    if overlay_enabled {
        let stride = buffer.active_buffer.stride() as usize;
        let stride_px = stride / 4;
        let width = metadata.width as usize;
        let height = metadata.height as usize;
        let pixel_count = height * stride_px;
        let is_incremental =
            validated.incremental_tile_rects().is_some() || !validated.copy_rects().is_empty();

        if buffer.clean_pixels.is_none() {
            let clean = if is_incremental {
                match snapshot_active_buffer_clean_pixels(&buffer, pool) {
                    Ok(clean) => clean,
                    Err(err) => {
                        filtering::decompress_cache_puts_only(validated, decompressor, tile_cache)
                            .log_and_ignore(loc!());
                        return Err(err).location(loc!());
                    },
                }
            } else {
                vec![Vec4u8(0, 0, 0, 0); pixel_count]
            };
            buffer.clean_pixels = Some(clean);
        }

        let copy_rects = validated.copy_rects().to_vec();
        let clean = buffer
            .clean_pixels
            .as_mut()
            .expect("clean_pixels initialized above");
        assert_eq!(
            clean.len(),
            pixel_count,
            "clean_pixels length must match buffer stride * height",
        );
        let clean_bytes: &mut [u8] = bytemuck::cast_slice_mut(clean);
        if !copy_rects.is_empty() {
            filtering::apply_copy_rects_in_place_parallel(
                clean_bytes,
                stride,
                &copy_rects,
                decompressor,
            );
        }
        let capture = filtering::decompress_and_unfilter_streaming_with_stride_observed(
            validated,
            decompressor,
            clean_bytes,
            stride,
            Some(tile_cache),
            true,
            should_record,
        )
        .location(loc!())?;
        record_completed(
            wire_capture,
            rec_header,
            pending_seed,
            capture.recorded_tiles,
        );

        let (canvas, canvas_stride) = buffer
            .canvas(None, &[], pool, decompressor)
            .location(loc!())?;
        assert_eq!(canvas_stride, stride);
        debug_overlay::render_debug_overlay(
            buffer
                .clean_pixels
                .as_deref()
                .expect("clean_pixels initialized above"),
            stride_px,
            canvas,
            canvas_stride,
            width,
            height,
            metadata.format,
            &capture.overlay_spans,
            &copy_rects,
        );
        return Ok(DecodedFrame {
            payload: DecodedFramePayload::Shm(buffer),
            damage: DecodedDamage::full(),
        });
    }

    if buffer.clean_pixels.is_some() {
        let (canvas, canvas_stride) = match buffer.canvas(None, &[], pool, decompressor) {
            Ok(canvas) => canvas,
            Err(err) => {
                filtering::decompress_cache_puts_only(validated, decompressor, tile_cache)
                    .log_and_ignore(loc!());
                return Err(err).location(loc!());
            },
        };
        let clean = buffer
            .clean_pixels
            .take()
            .expect("checked clean_pixels.is_some() above");
        let is_incremental =
            validated.incremental_tile_rects().is_some() || !validated.copy_rects().is_empty();
        if is_incremental {
            let clean_bytes: &[u8] = bytemuck::cast_slice(&clean);
            let byte_len = (metadata.height as usize) * canvas_stride;
            assert_eq!(clean_bytes.len(), byte_len);
            canvas[..byte_len].copy_from_slice(clean_bytes);
            if !validated.copy_rects().is_empty() {
                filtering::apply_copy_rects_in_place_parallel(
                    canvas,
                    canvas_stride,
                    validated.copy_rects(),
                    decompressor,
                );
            }
        }
        if should_record {
            let capture = filtering::decompress_and_unfilter_streaming_with_stride_observed(
                validated,
                decompressor,
                canvas,
                canvas_stride,
                Some(tile_cache),
                false,
                true,
            )
            .location(loc!())?;
            record_completed(
                wire_capture,
                rec_header,
                pending_seed,
                capture.recorded_tiles,
            );
        } else {
            filtering::decompress_and_unfilter_streaming_with_stride(
                validated,
                decompressor,
                canvas,
                canvas_stride,
                Some(tile_cache),
            )
            .location(loc!())?;
        }
        buffer.clear_back_buffer();
        return Ok(DecodedFrame {
            payload: DecodedFramePayload::Shm(buffer),
            damage: DecodedDamage::full(),
        });
    }

    let (canvas, canvas_stride) = match buffer.canvas(
        validated.incremental_tile_rects(),
        validated.copy_rects(),
        pool,
        decompressor,
    ) {
        Ok(canvas) => canvas,
        Err(err) => {
            filtering::decompress_cache_puts_only(validated, decompressor, tile_cache)
                .log_and_ignore(loc!());
            return Err(err).location(loc!());
        },
    };

    let damage = match (!is_new_buffer)
        .then(|| validated.incremental_tile_rects())
        .flatten()
    {
        Some(tile_rects) => DecodedDamage::from_incremental(validated.copy_rects(), tile_rects),
        None => DecodedDamage::full(),
    };

    if should_record {
        let capture = filtering::decompress_and_unfilter_streaming_with_stride_observed(
            validated,
            decompressor,
            canvas,
            canvas_stride,
            Some(tile_cache),
            false,
            true,
        )
        .location(loc!())?;
        record_completed(
            wire_capture,
            rec_header,
            pending_seed,
            capture.recorded_tiles,
        );
    } else {
        filtering::decompress_and_unfilter_streaming_with_stride(
            validated,
            decompressor,
            canvas,
            canvas_stride,
            Some(tile_cache),
        )
        .location(loc!())?;
    }

    Ok(DecodedFrame {
        payload: DecodedFramePayload::Shm(buffer),
        damage,
    })
}

#[cfg(any(feature = "av1", all(target_os = "linux", feature = "vulkan")))]
#[inline]
fn tile_rects_intersect(a: TileRect, b: TileRect) -> bool {
    let ax2 = a.x.saturating_add(a.w);
    let ay2 = a.y.saturating_add(a.h);
    let bx2 = b.x.saturating_add(b.w);
    let by2 = b.y.saturating_add(b.h);
    a.x < bx2 && b.x < ax2 && a.y < by2 && b.y < ay2
}

#[cfg(feature = "av1")]
struct ActiveSurfaceVideoDecoder {
    encoded_width: u32,
    encoded_height: u32,
    last_dst_rect: TileRect,
    decoder: Av1Decoder,
}

#[cfg(any(feature = "av1", all(target_os = "linux", feature = "vulkan")))]
struct VideoDecoderMap {
    #[cfg(feature = "av1")]
    decoders: HashMap<ClientSurface, ActiveSurfaceVideoDecoder>,
    #[cfg(all(target_os = "linux", feature = "vulkan"))]
    hw_ctx: Option<VulkanVideoDecodeContext>,
    #[cfg(all(target_os = "linux", feature = "vulkan"))]
    hw_sessions: HashMap<ClientSurface, VulkanVideoDecoderSession>,
    #[cfg(all(target_os = "linux", feature = "vulkan"))]
    hw_codecs_snapshot: Arc<Mutex<Vec<String>>>,
}

#[cfg(any(feature = "av1", all(target_os = "linux", feature = "vulkan")))]
impl VideoDecoderMap {
    fn new(
        #[cfg(all(target_os = "linux", feature = "vulkan"))] hw_ctx: Option<
            VulkanVideoDecodeContext,
        >,
        #[cfg(all(target_os = "linux", feature = "vulkan"))] hw_codecs_snapshot: Arc<
            Mutex<Vec<String>>,
        >,
    ) -> Self {
        Self {
            #[cfg(feature = "av1")]
            decoders: HashMap::new(),
            #[cfg(all(target_os = "linux", feature = "vulkan"))]
            hw_ctx,
            #[cfg(all(target_os = "linux", feature = "vulkan"))]
            hw_sessions: HashMap::new(),
            #[cfg(all(target_os = "linux", feature = "vulkan"))]
            hw_codecs_snapshot,
        }
    }

    #[cfg(all(target_os = "linux", feature = "vulkan"))]
    fn supports_hw_codec(&self, codec: VideoCodec) -> bool {
        self.hw_ctx
            .as_ref()
            .is_some_and(|ctx| ctx.caps_for(codec).is_some())
    }

    #[cfg(all(target_os = "linux", feature = "vulkan"))]
    fn destroy_hw_session(&mut self, key: &ClientSurface) {
        if let Some(mut session) = self.hw_sessions.remove(key)
            && let Some(ctx) = self.hw_ctx.as_ref()
        {
            session.destroy(ctx);
        }
    }

    #[cfg(all(target_os = "linux", feature = "vulkan"))]
    fn clear_hw_sessions(&mut self) {
        if let Some(ctx) = self.hw_ctx.as_ref() {
            for (_, mut session) in self.hw_sessions.drain() {
                session.destroy(ctx);
            }
        } else {
            self.hw_sessions.clear();
        }
    }

    #[cfg(all(target_os = "linux", feature = "vulkan"))]
    fn disable_hw_context(&mut self) {
        self.clear_hw_sessions();
        self.hw_ctx = None;
        self.hw_codecs_snapshot.lock().unwrap().clear();
    }

    fn remove(&mut self, client: ClientId, surface: WlSurfaceId) {
        let key = ClientSurface { client, surface };
        #[cfg(feature = "av1")]
        self.decoders.remove(&key);
        #[cfg(all(target_os = "linux", feature = "vulkan"))]
        self.destroy_hw_session(&key);
    }

    /// Reclaims the per-surface video decoder unless `header` is a strictly
    /// disjoint incremental lossless overlay update outside the active video
    /// sub-rectangle (e.g., mixed-window UI chrome updating alongside an active
    /// video sub-rect). Returns `true` if a decoder was evicted or none was
    /// active.
    fn evict_for_speshka_header(
        &mut self,
        client: ClientId,
        surface: WlSurfaceId,
        header: &RawBufferHeader,
    ) -> bool {
        let key = ClientSurface { client, surface };
        let mut active_rect: Option<TileRect> = None;
        #[cfg(all(target_os = "linux", feature = "vulkan"))]
        if let Some(session) = self.hw_sessions.get(&key) {
            active_rect = Some(session.last_dst_rect);
        }
        #[cfg(feature = "av1")]
        if active_rect.is_none()
            && let Some(active) = self.decoders.get(&key)
        {
            active_rect = Some(active.last_dst_rect);
        }
        let Some(last_dst_rect) = active_rect else {
            return true;
        };
        let disjoint_overlay = header.incremental
            && header.copy_rects.is_empty()
            && !header.tile_rects.is_empty()
            && header
                .tile_rects
                .iter()
                .all(|&rect| !tile_rects_intersect(rect, last_dst_rect));
        if disjoint_overlay {
            false
        } else {
            #[cfg(feature = "av1")]
            self.decoders.remove(&key);
            #[cfg(all(target_os = "linux", feature = "vulkan"))]
            self.destroy_hw_session(&key);
            true
        }
    }

    fn drop_client(&mut self, client: ClientId) {
        #[cfg(feature = "av1")]
        self.decoders.retain(|cs, _| cs.client != client);
        #[cfg(all(target_os = "linux", feature = "vulkan"))]
        {
            let keys: Vec<ClientSurface> = self
                .hw_sessions
                .keys()
                .copied()
                .filter(|cs| cs.client == client)
                .collect();
            for key in keys {
                self.destroy_hw_session(&key);
            }
        }
    }

    fn clear(&mut self) {
        #[cfg(feature = "av1")]
        self.decoders.clear();
        #[cfg(all(target_os = "linux", feature = "vulkan"))]
        self.clear_hw_sessions();
    }
}

#[cfg(any(feature = "av1", all(target_os = "linux", feature = "vulkan")))]
impl Drop for VideoDecoderMap {
    fn drop(&mut self) {
        #[cfg(all(target_os = "linux", feature = "vulkan"))]
        self.clear_hw_sessions();
    }
}

#[cfg(not(any(feature = "av1", all(target_os = "linux", feature = "vulkan"))))]
struct VideoDecoderMap;

#[cfg(not(any(feature = "av1", all(target_os = "linux", feature = "vulkan"))))]
impl VideoDecoderMap {
    fn new() -> Self {
        Self
    }

    fn remove(&mut self, _client: ClientId, _surface: WlSurfaceId) {}

    fn evict_for_speshka_header(
        &mut self,
        _client: ClientId,
        _surface: WlSurfaceId,
        _header: &RawBufferHeader,
    ) -> bool {
        true
    }

    fn drop_client(&mut self, _client: ClientId) {}

    fn clear(&mut self) {}
}

#[cfg(all(target_os = "linux", feature = "vulkan"))]
fn try_decode_video_frame_hw(
    video_frame: &VideoFrame,
    key: ClientSurface,
    video_decoders: &mut VideoDecoderMap,
) -> Result<HwDecodedVideoFrame> {
    let session_key = VideoDecoderSessionKey {
        codec: video_frame.codec,
        encoded_width: video_frame.encoded_width,
        encoded_height: video_frame.encoded_height,
    };
    let needs_new = video_decoders
        .hw_sessions
        .get(&key)
        .is_none_or(|s| s.key != session_key || s.poisoned);
    if needs_new {
        video_decoders.destroy_hw_session(&key);
        let ctx = video_decoders
            .hw_ctx
            .as_ref()
            .context(loc!(), "Vulkan Video decode context unavailable.")?;
        let session = VulkanVideoDecoderSession::new(ctx, session_key, video_frame.dst_rect())
            .location(loc!())?;
        video_decoders.hw_sessions.insert(key, session);
    }
    #[cfg(feature = "av1")]
    video_decoders.decoders.remove(&key);

    let decode_res = {
        let ctx = video_decoders
            .hw_ctx
            .as_ref()
            .context(loc!(), "Vulkan Video decode context unavailable.")?;
        let session = video_decoders
            .hw_sessions
            .get_mut(&key)
            .expect("hardware video session inserted above");
        let res = session.decode_frame(ctx, video_frame);
        let poisoned = session.poisoned;
        (res, poisoned)
    };
    match decode_res {
        (Ok(hw_frame), _) => Ok(hw_frame),
        (Err(err), poisoned) => {
            video_decoders.destroy_hw_session(&key);
            if poisoned {
                error!(
                    ?err,
                    "Vulkan Video hardware decode session poisoned; disabling hardware video decode for this client session."
                );
                video_decoders.disable_hw_context();
            }
            Err(err)
        },
    }
}

#[instrument(
    skip_all,
    fields(
        client = video_frame.client.0,
        surface = video_frame.surface.0,
        frame_seq = video_frame.frame_seq,
        dst_x = video_frame.dst_x,
        dst_y = video_frame.dst_y,
        dst_w = video_frame.dst_width,
        dst_h = video_frame.dst_height,
        encoded_w = video_frame.encoded_width,
        encoded_h = video_frame.encoded_height,
        payload_len = video_frame.payload.len(),
        overlay_enabled,
        hw_decode_eligible,
    ),
    level = "debug"
)]
#[allow(unused_variables)]
fn decode_video_frame(
    video_frame: &VideoFrame,
    prev_buffer: Option<RemoteBuffer>,
    pool: &mut ShmSlotPool,
    decompressor: &mut ShardingDecompressor,
    video_decoders: &mut VideoDecoderMap,
    overlay_enabled: bool,
    hw_decode_eligible: bool,
) -> Result<DecodedFrame> {
    video_frame.validate().location(loc!())?;
    let key = ClientSurface {
        client: video_frame.client,
        surface: video_frame.surface,
    };
    let metadata = video_frame.metadata;
    let dst_rect = video_frame.dst_rect();
    let is_full = video_frame.is_full_surface();

    #[cfg(all(target_os = "linux", feature = "vulkan"))]
    {
        let prefer_cpu_for_overlay =
            overlay_enabled && cfg!(feature = "av1") && video_frame.codec == VideoCodec::Av1;
        if hw_decode_eligible
            && !prefer_cpu_for_overlay
            && video_decoders.supports_hw_codec(video_frame.codec)
        {
            if !is_full
                && !prev_buffer
                    .as_ref()
                    .is_some_and(|buf| buf.metadata == metadata)
            {
                let prev_meta = prev_buffer.as_ref().map(|b| b.metadata);
                drop(prev_buffer);
                bail!(
                    "received sub-rect video update without a matching buffer ({prev_meta:?} -> {metadata:?})",
                );
            }
            match try_decode_video_frame_hw(video_frame, key, video_decoders) {
                Ok(frame) => {
                    let preserved_shm = if is_full {
                        drop(prev_buffer);
                        None
                    } else {
                        prev_buffer
                    };
                    let damage = if is_full {
                        DecodedDamage::full()
                    } else {
                        DecodedDamage::from_incremental(&[], &[dst_rect])
                    };
                    return Ok(DecodedFrame {
                        payload: DecodedFramePayload::HwVideo {
                            preserved_shm,
                            frame,
                        },
                        damage,
                    });
                },
                Err(err) => {
                    if video_frame.codec == VideoCodec::Av1 && cfg!(feature = "av1") {
                        warn!(
                            ?err,
                            "Vulkan Video AV1 hardware decode failed; falling back to CPU rav1d."
                        );
                    } else {
                        return Err(err).location(loc!());
                    }
                },
            }
        }
    }

    #[cfg(feature = "av1")]
    {
        let display_w = metadata.width as u32;
        let display_h = metadata.height as u32;

        let mut buffer = match prev_buffer {
            Some(mut buffer) if buffer.metadata == metadata => {
                buffer.state = RemoteBufferState::Prepared;
                buffer
            },
            other => {
                if !is_full {
                    let prev_meta = other.as_ref().map(|b| b.metadata);
                    drop(other);
                    bail!(
                        "received sub-rect video update without a matching buffer ({prev_meta:?} -> {metadata:?})",
                    );
                }
                drop(other);
                RemoteBuffer::new(metadata, pool).location(loc!())?
            },
        };

        let decode_into = |dst_full: &mut [u8],
                           dst_stride: usize,
                           video_decoders: &mut VideoDecoderMap|
         -> Result<()> {
            let offset = (dst_rect.y as usize) * dst_stride + (dst_rect.x as usize) * 4;
            let decode_res = match video_frame.codec {
                VideoCodec::Av1 => {
                    let needs_new = video_decoders.decoders.get(&key).is_none_or(|active| {
                        active.encoded_width != video_frame.encoded_width
                            || active.encoded_height != video_frame.encoded_height
                    });
                    if needs_new {
                        let n_threads = default_worker_count().get().min(4) as u32;
                        let decoder = Av1Decoder::new(n_threads).location(loc!())?;
                        video_decoders.decoders.insert(
                            key,
                            ActiveSurfaceVideoDecoder {
                                encoded_width: video_frame.encoded_width,
                                encoded_height: video_frame.encoded_height,
                                last_dst_rect: dst_rect,
                                decoder,
                            },
                        );
                    }
                    let active = video_decoders
                        .decoders
                        .get_mut(&key)
                        .expect("video decoder inserted above");
                    active.last_dst_rect = dst_rect;
                    active.decoder.decode_to_bgra(
                        &video_frame.payload,
                        video_frame.encoded_width,
                        video_frame.encoded_height,
                        video_frame.color_space,
                        &mut dst_full[offset..],
                        dst_stride,
                        dst_rect.w,
                        dst_rect.h,
                    )
                },
                VideoCodec::H264 | VideoCodec::H265 => {
                    bail!(
                        "Received unnegotiated {:?} VideoFrame; this wprsc build only supports AV1 decoding on CPU.",
                        video_frame.codec
                    );
                },
            };
            if let Err(err) = decode_res {
                video_decoders.decoders.remove(&key);
                return Err(err).location(loc!());
            }
            Ok(())
        };

        if overlay_enabled {
            let stride = buffer.active_buffer.stride() as usize;
            let stride_px = stride / 4;
            let pixel_count = (display_h as usize) * stride_px;
            if buffer.clean_pixels.is_none() {
                let clean = if is_full {
                    vec![Vec4u8(0, 0, 0, 0); pixel_count]
                } else {
                    snapshot_active_buffer_clean_pixels(&buffer, pool).location(loc!())?
                };
                buffer.clean_pixels = Some(clean);
            }
            let clean = buffer
                .clean_pixels
                .as_mut()
                .expect("clean_pixels initialized above");
            assert_eq!(
                clean.len(),
                pixel_count,
                "clean_pixels length must match buffer stride * height",
            );
            decode_into(bytemuck::cast_slice_mut(clean), stride, video_decoders)?;

            let (canvas, canvas_stride) = buffer
                .canvas(None, &[], pool, decompressor)
                .location(loc!())?;
            assert_eq!(canvas_stride, stride);
            let av1_span = [TileOverlaySpan {
                rect: dst_rect,
                kind: TileOverlayKind::Av1,
            }];
            debug_overlay::render_debug_overlay(
                buffer
                    .clean_pixels
                    .as_deref()
                    .expect("clean_pixels initialized above"),
                stride_px,
                canvas,
                canvas_stride,
                display_w as usize,
                display_h as usize,
                metadata.format,
                &av1_span,
                &[],
            );
            return Ok(DecodedFrame {
                payload: DecodedFramePayload::Shm(buffer),
                damage: DecodedDamage::full(),
            });
        }

        if let Some(clean) = buffer.clean_pixels.take() {
            let (canvas, canvas_stride) = buffer
                .canvas(None, &[], pool, decompressor)
                .location(loc!())?;
            if !is_full {
                let clean_bytes: &[u8] = bytemuck::cast_slice(&clean);
                let byte_len = (display_h as usize) * canvas_stride;
                assert_eq!(clean_bytes.len(), byte_len);
                canvas[..byte_len].copy_from_slice(clean_bytes);
            }
            decode_into(canvas, canvas_stride, video_decoders)?;
            buffer.clear_back_buffer();
            return Ok(DecodedFrame {
                payload: DecodedFramePayload::Shm(buffer),
                damage: DecodedDamage::full(),
            });
        }

        if is_full {
            let (canvas, canvas_stride) = buffer
                .canvas(None, &[], pool, decompressor)
                .location(loc!())?;
            decode_into(canvas, canvas_stride, video_decoders)?;
            Ok(DecodedFrame {
                payload: DecodedFramePayload::Shm(buffer),
                damage: DecodedDamage::full(),
            })
        } else {
            let rects = [dst_rect];
            let (canvas, canvas_stride) = buffer
                .canvas(Some(&rects), &[], pool, decompressor)
                .location(loc!())?;
            decode_into(canvas, canvas_stride, video_decoders)?;
            Ok(DecodedFrame {
                payload: DecodedFramePayload::Shm(buffer),
                damage: DecodedDamage::from_incremental(&[], &rects),
            })
        }
    }

    #[cfg(not(feature = "av1"))]
    {
        match video_frame.codec {
            VideoCodec::Av1 => bail!(
                "Received unexpected AV1 VideoFrame, but this wprsc build does not include the `av1` feature (and hardware AV1 decode is unavailable)."
            ),
            VideoCodec::H264 | VideoCodec::H265 => bail!(
                "Received unnegotiated {:?} VideoFrame; hardware video decoding is unavailable.",
                video_frame.codec
            ),
        }
    }
}

#[instrument(skip_all, level = "debug")]
fn fill_single_pixel_shm_buffer(
    bgra: [u8; 4],
    format: BufferFormat,
    prev_buffer: Option<(BufferFormat, [u8; 4], ShmBuffer)>,
    pool: &mut ShmSlotPool,
) -> Result<ShmBuffer> {
    let (buf, needs_write) = match prev_buffer {
        Some((prev_format, prev_bgra, buf)) if prev_format == format && pool.is_released(&buf) => {
            (buf, prev_bgra != bgra)
        },
        other => {
            drop(other);
            let buf = pool
                .create_buffer(1, 1, 4, format.into_sctk())
                .location(loc!())?;
            (buf, true)
        },
    };
    if needs_write {
        let canvas = pool
            .canvas(&buf)
            .context(loc!(), "single-pixel shm buffer unexpectedly active")?;
        canvas[..4].copy_from_slice(&bgra);
    }
    Ok(buf)
}

fn snapshot_client_tile_cache(cache: &filtering::ClientTileCache) -> ClientTileCacheSummary {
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

#[allow(clippy::too_many_arguments)]
fn decode_worker_loop(
    cmd_rx: Receiver<DecodeCommand>,
    result_tx: channel::Sender<DecodeResult>,
    mut pool: ShmSlotPool,
    mut decompressor: ShardingDecompressor,
    mut tile_cache: filtering::ClientTileCache,
    tile_cache_snapshot: Arc<Mutex<ClientTileCacheSummary>>,
    mut debug_overlay: bool,
    mut active_recorder: Option<ActiveWireRecorder>,
    wire_record_slot: Arc<Mutex<Option<WireRecordStatusHandle>>>,
    wire_record_active: Arc<AtomicBool>,
    #[cfg(all(target_os = "linux", feature = "vulkan"))] hw_video_ctx: Option<
        VulkanVideoDecodeContext,
    >,
    #[cfg(all(target_os = "linux", feature = "vulkan"))] hw_codecs_snapshot: Arc<
        Mutex<Vec<String>>,
    >,
) {
    let mut video_decoders = VideoDecoderMap::new(
        #[cfg(all(target_os = "linux", feature = "vulkan"))]
        hw_video_ctx,
        #[cfg(all(target_os = "linux", feature = "vulkan"))]
        hw_codecs_snapshot,
    );
    loop {
        let cmd = match pool.next_reclaim_deadline() {
            None => match cmd_rx.recv() {
                Ok(cmd) => cmd,
                Err(_) => break,
            },
            Some(deadline) => match cmd_rx.recv_deadline(deadline) {
                Ok(cmd) => cmd,
                Err(RecvTimeoutError::Timeout) => {
                    pool.reclaim_step(Instant::now());
                    continue;
                },
                Err(RecvTimeoutError::Disconnected) => break,
            },
        };
        match cmd {
            DecodeCommand::DecodeFrame {
                session_gen,
                client_id,
                surface_id,
                frame_seq,
                buffer_stream,
                prev_buffer,
                overlay_eligible,
            } => {
                // Switching back to `speshka` reclaims the per-surface AV1
                // decoder immediately, while strictly disjoint incremental
                // lossless overlay tiles outside an active video sub-rect keep
                // the decoder alive for the next inter frame.
                let evicted_video = video_decoders.evict_for_speshka_header(
                    client_id,
                    surface_id,
                    &buffer_stream.header,
                );
                if evicted_video && let Some(rec) = active_recorder.as_mut() {
                    rec.video_synced_surfaces.remove(&ClientSurface {
                        client: client_id,
                        surface: surface_id,
                    });
                }
                let cache_seq = buffer_stream.header.cache_seq;
                let had_reset = buffer_stream.header.reset_tile_cache.is_some();
                let outcome = decode_frame(
                    buffer_stream,
                    prev_buffer,
                    &mut pool,
                    &mut decompressor,
                    &mut tile_cache,
                    debug_overlay && overlay_eligible,
                    active_recorder.as_mut(),
                );
                if outcome.is_err()
                    && let Some(rec) = active_recorder.as_mut()
                    && !rec.recorder.has_failed()
                    && tile_cache.occupied_slots() > 0
                {
                    // `wprsc` requests a resync on decode failure; wait for the
                    // resulting in-band `reset_tile_cache` so skipped cache-put
                    // frames cannot desync the offline trace.
                    rec.recorder.set_awaiting_sync(true);
                }
                if active_recorder
                    .as_ref()
                    .is_some_and(|rec| rec.recorder.has_failed())
                {
                    wire_record_active.store(false, Ordering::Release);
                }
                *tile_cache_snapshot.lock().unwrap() = snapshot_client_tile_cache(&tile_cache);
                let cache_outcome = match &outcome {
                    Ok(_) => {
                        if cache_seq != 0 || had_reset {
                            TileCacheDecodeOutcome::Applied {
                                seq: cache_seq,
                                reset_applied: had_reset,
                            }
                        } else {
                            TileCacheDecodeOutcome::Unchanged
                        }
                    },
                    Err(_) => {
                        if cache_seq != 0 || had_reset || tile_cache.active_l2().is_enabled() {
                            TileCacheDecodeOutcome::Dirty
                        } else {
                            TileCacheDecodeOutcome::Unchanged
                        }
                    },
                };
                if result_tx
                    .send(DecodeResult {
                        session_gen,
                        client_id,
                        surface_id,
                        frame_seq,
                        outcome,
                        cache_outcome,
                        evicted_video,
                    })
                    .is_err()
                {
                    break;
                }
            },
            DecodeCommand::DecodeVideoFrame {
                session_gen,
                client_id,
                surface_id,
                frame_seq,
                video_frame,
                prev_buffer,
                overlay_eligible,
                hw_decode_eligible,
            } => {
                let pending_seed = if let Some(rec) = active_recorder.as_ref()
                    && !rec.recorder.has_failed()
                    && !rec.recorder.awaiting_sync()
                    && !video_frame.is_full_surface()
                {
                    let key = ClientSurface {
                        client: client_id,
                        surface: surface_id,
                    };
                    if (video_frame.is_keyframe || rec.video_synced_surfaces.contains(&key))
                        && !rec.seeded_surfaces.contains(&key)
                        && let Some(prev) = prev_buffer.as_ref()
                        && prev.metadata == video_frame.metadata
                    {
                        snapshot_packed_clean_bgra(prev, &mut pool).ok()
                    } else {
                        None
                    }
                } else {
                    None
                };
                let outcome = decode_video_frame(
                    &video_frame,
                    prev_buffer,
                    &mut pool,
                    &mut decompressor,
                    &mut video_decoders,
                    debug_overlay && overlay_eligible,
                    hw_decode_eligible,
                );
                if outcome.is_ok()
                    && let Some(rec) = active_recorder.as_mut()
                    && !rec.recorder.has_failed()
                    && !rec.recorder.awaiting_sync()
                {
                    let key = ClientSurface {
                        client: client_id,
                        surface: surface_id,
                    };
                    if video_frame.is_keyframe || rec.video_synced_surfaces.contains(&key) {
                        let ts = rec.recorder.elapsed_ns();
                        let seed_ok = match pending_seed {
                            Some((seed_meta, packed_bgra)) => {
                                rec.recorder.try_record_uncompressed_seed(
                                    ts,
                                    client_id,
                                    surface_id,
                                    seed_meta,
                                    packed_bgra,
                                )
                            },
                            None => true,
                        };
                        let wire_bytes = video_frame.wire_bytes();
                        if seed_ok
                            && rec.recorder.try_record(WireTraceRecord::VideoFrame {
                                timestamp_ns: ts,
                                wire_bytes,
                                frame: video_frame,
                            })
                        {
                            rec.seeded_surfaces.insert(key);
                            rec.video_synced_surfaces.insert(key);
                        }
                    }
                }
                if active_recorder
                    .as_ref()
                    .is_some_and(|rec| rec.recorder.has_failed())
                {
                    wire_record_active.store(false, Ordering::Release);
                }
                if result_tx
                    .send(DecodeResult {
                        session_gen,
                        client_id,
                        surface_id,
                        frame_seq,
                        outcome,
                        cache_outcome: TileCacheDecodeOutcome::Unchanged,
                        evicted_video: false,
                    })
                    .is_err()
                {
                    break;
                }
            },
            DecodeCommand::SetDebugOverlay(enabled) => {
                debug_overlay = enabled;
            },
            DecodeCommand::RefreshDebugOverlay { buffers, reply_tx } => {
                let results = buffers
                    .into_iter()
                    .map(|(surface, mut buffer, enable)| {
                        let res = refresh_buffer_debug_overlay(
                            &mut buffer,
                            enable,
                            &mut pool,
                            &mut decompressor,
                        );
                        (surface, buffer, res)
                    })
                    .collect();
                let _ = reply_tx.send(results);
            },
            DecodeCommand::FillSinglePixel {
                client_id,
                surface_id,
                bgra,
                format,
                prev_buffer,
                reply_tx,
            } => {
                video_decoders.remove(client_id, surface_id);
                if let Some(rec) = active_recorder.as_mut() {
                    rec.video_synced_surfaces.remove(&ClientSurface {
                        client: client_id,
                        surface: surface_id,
                    });
                }
                let outcome = fill_single_pixel_shm_buffer(bgra, format, prev_buffer, &mut pool);
                let _ = reply_tx.send(outcome);
            },
            DecodeCommand::DropVideoDecoder {
                client_id,
                surface_id,
            } => {
                video_decoders.remove(client_id, surface_id);
                if let Some(rec) = active_recorder.as_mut() {
                    rec.video_synced_surfaces.remove(&ClientSurface {
                        client: client_id,
                        surface: surface_id,
                    });
                }
            },
            DecodeCommand::DropClientVideoDecoders { client_id } => {
                video_decoders.drop_client(client_id);
                if let Some(rec) = active_recorder.as_mut() {
                    rec.video_synced_surfaces
                        .retain(|cs| cs.client != client_id);
                }
            },
            DecodeCommand::ClearTileCache => {
                tile_cache.clear_and_trim();
                video_decoders.clear();
                if let Some(rec) = active_recorder.as_mut()
                    && !rec.recorder.has_failed()
                {
                    rec.recorder.set_awaiting_sync(false);
                    rec.video_synced_surfaces.clear();
                    let ts = rec.recorder.elapsed_ns();
                    rec.recorder
                        .try_record(WireTraceRecord::ResetTileCache { timestamp_ns: ts });
                }
                *tile_cache_snapshot.lock().unwrap() = snapshot_client_tile_cache(&tile_cache);
            },
            DecodeCommand::ClearVideoDecoders => {
                video_decoders.clear();
                if let Some(rec) = active_recorder.as_mut() {
                    rec.video_synced_surfaces.clear();
                }
            },
            DecodeCommand::StartWireRecord { path, reply_tx } => {
                let res = if active_recorder
                    .as_ref()
                    .is_some_and(|rec| !rec.recorder.has_failed())
                {
                    Err(anyhow!("Wire recording is already active."))
                } else {
                    // Drop any failed prior recorder before opening a fresh trace.
                    drop(active_recorder.take());
                    let header = WireTraceHeader::for_current_process(
                        tile_cache.configured_l1_bytes() as u64,
                        tile_cache.configured_l2(),
                    );
                    match WireTraceRecorder::start(&path, &header) {
                        Ok(recorder) => {
                            if tile_cache.occupied_slots() > 0 {
                                recorder.set_awaiting_sync(true);
                            }
                            let handle = recorder.status_handle();
                            let status = handle.status();
                            *wire_record_slot.lock().unwrap() = Some(handle);
                            wire_record_active.store(true, Ordering::Release);
                            active_recorder = Some(ActiveWireRecorder::new(recorder));
                            Ok(status)
                        },
                        Err(err) => Err(err),
                    }
                };
                // Control caller may time out before receiving the reply.
                let _ = reply_tx.send(res);
            },
            DecodeCommand::StopWireRecord { reply_tx } => {
                let res = match active_recorder.take() {
                    Some(active) => {
                        wire_record_active.store(false, Ordering::Release);
                        Ok(active.recorder.stop())
                    },
                    None => Err(anyhow!("Wire recording is not active.")),
                };
                // Control caller may time out before receiving the reply.
                let _ = reply_tx.send(res);
            },
            DecodeCommand::RecordSurfaceDestroyed {
                client_id,
                surface_id,
            } => {
                if let Some(rec) = active_recorder.as_mut()
                    && !rec.recorder.has_failed()
                {
                    let key = ClientSurface {
                        client: client_id,
                        surface: surface_id,
                    };
                    rec.seeded_surfaces.remove(&key);
                    rec.video_synced_surfaces.remove(&key);
                    let ts = rec.recorder.elapsed_ns();
                    rec.recorder.try_record(WireTraceRecord::SurfaceDestroyed {
                        timestamp_ns: ts,
                        client: client_id,
                        surface: surface_id,
                    });
                }
            },
            DecodeCommand::RecordClientSurfacesDestroyed {
                client_id,
                surface_ids,
            } => {
                if let Some(rec) = active_recorder.as_mut()
                    && !rec.recorder.has_failed()
                {
                    for surface_id in surface_ids {
                        let key = ClientSurface {
                            client: client_id,
                            surface: surface_id,
                        };
                        rec.seeded_surfaces.remove(&key);
                        rec.video_synced_surfaces.remove(&key);
                        let ts = rec.recorder.elapsed_ns();
                        rec.recorder.try_record(WireTraceRecord::SurfaceDestroyed {
                            timestamp_ns: ts,
                            client: client_id,
                            surface: surface_id,
                        });
                    }
                }
            },
            DecodeCommand::CheckReclaim => {},
            #[cfg(test)]
            DecodeCommand::Inspect(f) => {
                f(&mut pool, &mut tile_cache);
                *tile_cache_snapshot.lock().unwrap() = snapshot_client_tile_cache(&tile_cache);
            },
        }
    }
    if let Some(active) = active_recorder.take() {
        wire_record_active.store(false, Ordering::Release);
        let _ = active.recorder.stop();
    }
}

pub(crate) struct DecodePipeline {
    session_gen: u64,
    in_flight: bool,
    // Declared before `cmd_tx`/`result_rx`/`worker` and cleared first in
    // `Drop` so queued `RawBuffer` tile receivers drop before closing the
    // command channel and joining `"wprsc-decode"`.
    pending_ordered_requests: VecDeque<RecvType<Request>>,
    cmd_tx: Option<Arc<Sender<DecodeCommand>>>,
    result_rx: Option<Channel<DecodeResult>>,
    tile_cache_snapshot: Arc<Mutex<ClientTileCacheSummary>>,
    #[cfg(all(target_os = "linux", feature = "vulkan"))]
    hw_codecs_snapshot: Arc<Mutex<Vec<String>>>,
    wire_record_slot: Arc<Mutex<Option<WireRecordStatusHandle>>>,
    wire_record_active: Arc<AtomicBool>,
    worker: Option<thread::JoinHandle<()>>,
}

impl DecodePipeline {
    pub(crate) fn new(
        mut pool: ShmSlotPool,
        decompressor: ShardingDecompressor,
        tile_cache: filtering::ClientTileCache,
        debug_overlay: bool,
        record_wire: Option<&Path>,
        #[cfg(all(target_os = "linux", feature = "vulkan"))] hw_video_ctx: Option<
            VulkanVideoDecodeContext,
        >,
    ) -> Result<Self> {
        let initial_recorder = match record_wire {
            Some(path) => {
                let header = WireTraceHeader::for_current_process(
                    tile_cache.configured_l1_bytes() as u64,
                    tile_cache.configured_l2(),
                );
                let recorder = WireTraceRecorder::start(path, &header).location(loc!())?;
                Some(ActiveWireRecorder::new(recorder))
            },
            None => None,
        };
        let initial_handle = initial_recorder
            .as_ref()
            .map(|rec| rec.recorder.status_handle());
        let wire_record_slot = Arc::new(Mutex::new(initial_handle));
        let wire_record_active = Arc::new(AtomicBool::new(initial_recorder.is_some()));
        let worker_record_slot = Arc::clone(&wire_record_slot);
        let worker_record_active = Arc::clone(&wire_record_active);

        let tile_cache_snapshot = Arc::new(Mutex::new(snapshot_client_tile_cache(&tile_cache)));
        let worker_snapshot = Arc::clone(&tile_cache_snapshot);
        #[cfg(all(target_os = "linux", feature = "vulkan"))]
        let hw_codecs_snapshot = Arc::new(Mutex::new(
            hw_video_ctx
                .as_ref()
                .map(|ctx| {
                    ctx.supported_codecs()
                        .into_iter()
                        .map(|c| c.as_str().to_string())
                        .collect()
                })
                .unwrap_or_default(),
        ));
        #[cfg(all(target_os = "linux", feature = "vulkan"))]
        let worker_hw_codecs = Arc::clone(&hw_codecs_snapshot);
        let (cmd_tx, cmd_rx) = crossbeam_channel::unbounded();
        let cmd_tx = Arc::new(cmd_tx);
        let weak_cmd_tx = Arc::downgrade(&cmd_tx);
        pool.set_reclaim_notifier(Arc::new(move || {
            if let Some(tx) = weak_cmd_tx.upgrade() {
                // Worker exit closes `cmd_rx` during teardown; ignore disconnect.
                let _ = tx.send(DecodeCommand::CheckReclaim);
            }
        }));
        let (result_tx, result_rx) = channel::channel();
        let worker = thread::Builder::new()
            .name("wprsc-decode".to_string())
            .spawn(move || {
                decode_worker_loop(
                    cmd_rx,
                    result_tx,
                    pool,
                    decompressor,
                    tile_cache,
                    worker_snapshot,
                    debug_overlay,
                    initial_recorder,
                    worker_record_slot,
                    worker_record_active,
                    #[cfg(all(target_os = "linux", feature = "vulkan"))]
                    hw_video_ctx,
                    #[cfg(all(target_os = "linux", feature = "vulkan"))]
                    worker_hw_codecs,
                );
            })
            .context(loc!(), "failed to spawn wprsc-decode worker thread")?;

        Ok(Self {
            session_gen: 1,
            in_flight: false,
            pending_ordered_requests: VecDeque::new(),
            cmd_tx: Some(cmd_tx),
            result_rx: Some(result_rx),
            tile_cache_snapshot,
            #[cfg(all(target_os = "linux", feature = "vulkan"))]
            hw_codecs_snapshot,
            wire_record_slot,
            wire_record_active,
            worker: Some(worker),
        })
    }

    pub(crate) fn hw_video_decode_codecs(&self) -> Vec<String> {
        #[cfg(all(target_os = "linux", feature = "vulkan"))]
        {
            self.hw_codecs_snapshot.lock().unwrap().clone()
        }
        #[cfg(not(all(target_os = "linux", feature = "vulkan")))]
        {
            Vec::new()
        }
    }

    pub(crate) fn tile_cache_summary(&self) -> ClientTileCacheSummary {
        *self.tile_cache_snapshot.lock().unwrap()
    }

    pub(crate) fn wire_record_status(&self) -> Option<WireRecordStatus> {
        self.wire_record_slot
            .lock()
            .unwrap()
            .as_ref()
            .map(WireRecordStatusHandle::status)
    }

    pub(crate) fn is_wire_recording_active(&self) -> bool {
        self.wire_record_active.load(Ordering::Acquire)
    }

    pub(crate) fn start_wire_record(&self, path: PathBuf) -> Result<WireRecordStatus> {
        let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
        self.cmd_tx
            .as_ref()
            .context(loc!(), "decode worker command channel closed")?
            .send(DecodeCommand::StartWireRecord { path, reply_tx })
            .map_err(|_| anyhow!("wprsc-decode worker thread exited unexpectedly"))
            .location(loc!())?;
        reply_rx
            .recv()
            .map_err(|_| anyhow!("wprsc-decode worker exited before replying"))
            .location(loc!())?
    }

    pub(crate) fn stop_wire_record(&self) -> Result<WireRecordStatus> {
        let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
        self.cmd_tx
            .as_ref()
            .context(loc!(), "decode worker command channel closed")?
            .send(DecodeCommand::StopWireRecord { reply_tx })
            .map_err(|_| anyhow!("wprsc-decode worker thread exited unexpectedly"))
            .location(loc!())?;
        reply_rx
            .recv()
            .map_err(|_| anyhow!("wprsc-decode worker exited before replying"))
            .location(loc!())?
    }

    pub(crate) fn record_surface_destroyed(
        &self,
        client_id: ClientId,
        surface_id: WlSurfaceId,
    ) -> Result<()> {
        if !self.is_wire_recording_active() {
            return Ok(());
        }
        self.cmd_tx
            .as_ref()
            .context(loc!(), "decode worker command channel closed")?
            .send(DecodeCommand::RecordSurfaceDestroyed {
                client_id,
                surface_id,
            })
            .map_err(|_| anyhow!("wprsc-decode worker thread exited unexpectedly"))
            .location(loc!())
    }

    pub(crate) fn record_client_surfaces_destroyed(
        &self,
        client_id: ClientId,
        surface_ids: Vec<WlSurfaceId>,
    ) -> Result<()> {
        if surface_ids.is_empty() || !self.is_wire_recording_active() {
            return Ok(());
        }
        self.cmd_tx
            .as_ref()
            .context(loc!(), "decode worker command channel closed")?
            .send(DecodeCommand::RecordClientSurfacesDestroyed {
                client_id,
                surface_ids,
            })
            .map_err(|_| anyhow!("wprsc-decode worker thread exited unexpectedly"))
            .location(loc!())
    }

    pub(crate) fn take_result_channel(&mut self) -> Option<Channel<DecodeResult>> {
        self.result_rx.take()
    }

    pub(crate) fn is_in_flight(&self) -> bool {
        self.in_flight
    }

    /// Queues `request` behind an in-flight decode, or returns `Some(request)`
    /// when the pipeline is idle so the caller can dispatch it immediately.
    pub(crate) fn enqueue_if_in_flight(
        &mut self,
        request: RecvType<Request>,
    ) -> Option<RecvType<Request>> {
        if self.in_flight {
            self.pending_ordered_requests.push_back(request);
            return None;
        }
        assert!(
            self.pending_ordered_requests.is_empty(),
            "Ordered requests must not remain queued while decode pipeline is idle.",
        );
        Some(request)
    }

    /// Pops the next queued ordered request when no decode is in flight.
    pub(crate) fn next_ready_ordered_request(&mut self) -> Option<RecvType<Request>> {
        (!self.in_flight)
            .then(|| self.pending_ordered_requests.pop_front())
            .flatten()
    }

    /// Advances the session generation on transport disconnect so any stale
    /// in-flight `DecodeResult` from the dropped session is discarded cleanly
    /// while queuing either a video-decoder-only clear (preserving the warm
    /// RAM tile cache for `#96` reconnect resume) or a full tile-cache +
    /// video-decoder clear strictly ahead of any future session's decodes.
    pub(crate) fn reset_session(&mut self, preserve_tile_cache: bool) -> Result<()> {
        self.pending_ordered_requests.clear();
        self.session_gen = self
            .session_gen
            .checked_add(1)
            .expect("DecodePipeline session generation overflowed u64");
        self.in_flight = false;
        if preserve_tile_cache {
            self.clear_video_decoders()
        } else {
            self.clear_tile_cache()
        }
    }

    /// Marks the current session's in-flight decode completed, returning
    /// `false` if `session_gen` belongs to an earlier disconnected session.
    pub(crate) fn finish_in_flight(&mut self, session_gen: u64) -> bool {
        if session_gen != self.session_gen {
            return false;
        }
        assert!(
            self.in_flight,
            "Received DecodeResult while no decode was in flight.",
        );
        self.in_flight = false;
        true
    }

    pub(crate) fn decode_frame(
        &mut self,
        client_id: ClientId,
        surface_id: WlSurfaceId,
        frame_seq: u64,
        buffer_stream: CompressedTileStream,
        prev_buffer: Option<RemoteBuffer>,
        overlay_eligible: bool,
    ) -> Result<()> {
        assert!(
            !self.in_flight,
            "Cannot dispatch a second DecodeFrame while one is already in flight.",
        );
        self.cmd_tx
            .as_ref()
            .context(loc!(), "decode worker command channel closed")?
            .send(DecodeCommand::DecodeFrame {
                session_gen: self.session_gen,
                client_id,
                surface_id,
                frame_seq,
                buffer_stream,
                prev_buffer,
                overlay_eligible,
            })
            .map_err(|_| anyhow!("wprsc-decode worker thread exited unexpectedly"))
            .location(loc!())?;
        self.in_flight = true;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn decode_video_frame(
        &mut self,
        client_id: ClientId,
        surface_id: WlSurfaceId,
        frame_seq: u64,
        video_frame: VideoFrame,
        prev_buffer: Option<RemoteBuffer>,
        overlay_eligible: bool,
        hw_decode_eligible: bool,
    ) -> Result<()> {
        assert!(
            !self.in_flight,
            "Cannot dispatch a second decode while one is already in flight.",
        );
        self.cmd_tx
            .as_ref()
            .context(loc!(), "decode worker command channel closed")?
            .send(DecodeCommand::DecodeVideoFrame {
                session_gen: self.session_gen,
                client_id,
                surface_id,
                frame_seq,
                video_frame,
                prev_buffer,
                overlay_eligible,
                hw_decode_eligible,
            })
            .map_err(|_| anyhow!("wprsc-decode worker thread exited unexpectedly"))
            .location(loc!())?;
        self.in_flight = true;
        Ok(())
    }

    pub(crate) fn set_debug_overlay(&self, enabled: bool) -> Result<()> {
        self.cmd_tx
            .as_ref()
            .context(loc!(), "decode worker command channel closed")?
            .send(DecodeCommand::SetDebugOverlay(enabled))
            .map_err(|_| anyhow!("wprsc-decode worker thread exited unexpectedly"))
            .location(loc!())
    }

    pub(crate) fn refresh_debug_overlay_buffers(
        &self,
        buffers: Vec<(ClientSurface, RemoteBuffer, bool)>,
    ) -> Result<Vec<(ClientSurface, RemoteBuffer, Result<bool>)>> {
        assert!(
            !self.in_flight,
            "Cannot refresh debug overlay buffers while a decode is in flight.",
        );
        let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
        self.cmd_tx
            .as_ref()
            .context(loc!(), "decode worker command channel closed")?
            .send(DecodeCommand::RefreshDebugOverlay { buffers, reply_tx })
            .map_err(|_| anyhow!("wprsc-decode worker thread exited unexpectedly"))
            .location(loc!())?;
        reply_rx
            .recv()
            .map_err(|_| anyhow!("wprsc-decode worker exited before replying"))
            .location(loc!())
    }

    pub(crate) fn create_single_pixel_shm_buffer(
        &self,
        client_id: ClientId,
        surface_id: WlSurfaceId,
        bgra: [u8; 4],
        format: BufferFormat,
        prev_buffer: Option<(BufferFormat, [u8; 4], ShmBuffer)>,
    ) -> Result<ShmBuffer> {
        assert!(
            !self.in_flight,
            "Cannot allocate single-pixel shm buffer while a decode is in flight.",
        );
        let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
        self.cmd_tx
            .as_ref()
            .context(loc!(), "decode worker command channel closed")?
            .send(DecodeCommand::FillSinglePixel {
                client_id,
                surface_id,
                bgra,
                format,
                prev_buffer,
                reply_tx,
            })
            .map_err(|_| anyhow!("wprsc-decode worker thread exited unexpectedly"))
            .location(loc!())?;
        reply_rx
            .recv()
            .map_err(|_| anyhow!("wprsc-decode worker exited before replying"))
            .location(loc!())?
    }

    pub(crate) fn drop_video_decoder(
        &self,
        client_id: ClientId,
        surface_id: WlSurfaceId,
    ) -> Result<()> {
        self.cmd_tx
            .as_ref()
            .context(loc!(), "decode worker command channel closed")?
            .send(DecodeCommand::DropVideoDecoder {
                client_id,
                surface_id,
            })
            .map_err(|_| anyhow!("wprsc-decode worker thread exited unexpectedly"))
            .location(loc!())
    }

    pub(crate) fn drop_client_video_decoders(&self, client_id: ClientId) -> Result<()> {
        self.cmd_tx
            .as_ref()
            .context(loc!(), "decode worker command channel closed")?
            .send(DecodeCommand::DropClientVideoDecoders { client_id })
            .map_err(|_| anyhow!("wprsc-decode worker thread exited unexpectedly"))
            .location(loc!())
    }

    pub(crate) fn clear_tile_cache(&self) -> Result<()> {
        assert!(
            !self.in_flight,
            "Cannot clear tile cache while a decode is in flight.",
        );
        self.cmd_tx
            .as_ref()
            .context(loc!(), "decode worker command channel closed")?
            .send(DecodeCommand::ClearTileCache)
            .map_err(|_| anyhow!("wprsc-decode worker thread exited unexpectedly"))
            .location(loc!())
    }

    pub(crate) fn clear_video_decoders(&self) -> Result<()> {
        assert!(
            !self.in_flight,
            "Cannot clear video decoders while a decode is in flight.",
        );
        self.cmd_tx
            .as_ref()
            .context(loc!(), "decode worker command channel closed")?
            .send(DecodeCommand::ClearVideoDecoders)
            .map_err(|_| anyhow!("wprsc-decode worker thread exited unexpectedly"))
            .location(loc!())
    }

    #[cfg(test)]
    pub(crate) fn pending_ordered_len(&self) -> usize {
        self.pending_ordered_requests.len()
    }

    #[cfg(test)]
    pub(crate) fn recv_result_for_test(&self) -> Result<DecodeResult> {
        self.result_rx
            .as_ref()
            .context(loc!(), "decode result channel was already taken")?
            .recv()
            .map_err(|err| anyhow!("decode result channel closed: {err}"))
            .location(loc!())
    }

    #[cfg(test)]
    pub(crate) fn with_pool_for_test<R: Send + 'static>(
        &self,
        f: impl FnOnce(&mut ShmSlotPool) -> R + Send + 'static,
    ) -> R {
        let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
        self.cmd_tx
            .as_ref()
            .expect("decode worker command channel closed")
            .send(DecodeCommand::Inspect(Box::new(move |pool, _| {
                let _ = reply_tx.send(f(pool));
            })))
            .expect("wprsc-decode worker thread exited unexpectedly");
        reply_rx
            .recv()
            .expect("wprsc-decode inspect reply channel closed")
    }

    #[cfg(test)]
    pub(crate) fn with_tile_cache_for_test<R: Send + 'static>(
        &self,
        f: impl FnOnce(&mut filtering::ClientTileCache) -> R + Send + 'static,
    ) -> R {
        let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
        self.cmd_tx
            .as_ref()
            .expect("decode worker command channel closed")
            .send(DecodeCommand::Inspect(Box::new(move |_, tile_cache| {
                let _ = reply_tx.send(f(tile_cache));
            })))
            .expect("wprsc-decode worker thread exited unexpectedly");
        reply_rx
            .recv()
            .expect("wprsc-decode inspect reply channel closed")
    }
}

impl Drop for DecodePipeline {
    fn drop(&mut self) {
        // Drop queued `RawBuffer` tile receivers before closing the command
        // channel and joining `"wprsc-decode"`.
        self.pending_ordered_requests.clear();
        drop(self.cmd_tx.take());
        drop(self.result_rx.take());
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

#[cfg(test)]
#[path = "decode_worker_tests.rs"]
mod tests;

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

#[cfg(any(feature = "av1", all(target_os = "linux", feature = "vulkan"), test))]
use std::collections::HashMap;
use std::collections::HashSet;
use std::collections::VecDeque;
use std::mem;
use std::path::Path;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicU64;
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
use wprs_protocol::control_server::ClientTileCacheSummary;
use wprs_protocol::control_server::WireRecordStatus;
use wprs_protocol::prelude::*;
use wprs_protocol::serialization::ClientId;
use wprs_protocol::serialization::RecvType;
use wprs_protocol::serialization::Request;
use wprs_protocol::serialization::VideoCodec;
use wprs_protocol::serialization::VideoFrame;
use wprs_protocol::serialization::framing::CompressedTileStream;
use wprs_protocol::serialization::framing::RawBufferHeader;
use wprs_protocol::serialization::framing::TileRect;
use wprs_protocol::serialization::load_recv_timestamp_us;
use wprs_protocol::serialization::monotonic_clock_us;
use wprs_protocol::serialization::wayland::BufferFormat;
use wprs_protocol::serialization::wayland::BufferMetadata;
use wprs_protocol::serialization::wayland::ClientSurface;
use wprs_protocol::serialization::wayland::DataRequest;
use wprs_protocol::serialization::wayland::Role as WireRole;
use wprs_protocol::serialization::wayland::SelectionMessage;
use wprs_protocol::serialization::wayland::SurfaceRequestPayload;
use wprs_protocol::serialization::wayland::ToplevelIconUpdate;
use wprs_protocol::serialization::wayland::WlSurfaceId;
use wprs_protocol::wire_trace;
use wprs_protocol::wire_trace::WireRecordStatusHandle;
use wprs_protocol::wire_trace::WireTraceHeader;
use wprs_protocol::wire_trace::WireTraceRecord;
use wprs_protocol::wire_trace::WireTraceRecorder;

use crate::client::RemoteBuffer;
use crate::client::RemoteBufferState;
use crate::client::debug_overlay;
use crate::client::playout_pacer::VideoFrameTiming;
use crate::client::shm_pool::ShmBuffer;
use crate::client::shm_pool::ShmSlotPool;
use crate::client_utils::DecodedDamage;
use crate::proto_conv::IntoSctk;
#[cfg(all(target_os = "linux", feature = "vulkan"))]
use crate::video::bitstream::peek_bitstream_coded_extent;
#[cfg(feature = "av1")]
use crate::video::rav1d_dec::Av1Decoder;
#[cfg(feature = "av1")]
use crate::video::rav1d_dec::choose_rav1d_threads;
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
    pub(crate) video_timing: Option<VideoFrameTiming>,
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

#[inline]
fn modular_diff_us(later: u32, earlier: u32) -> u32 {
    let diff = later.wrapping_sub(earlier);
    if diff >= 0x8000_0000 { 0 } else { diff }
}

/// Failure category returned by `"wprsc-decode"`.
#[derive(Debug)]
pub(crate) enum DecodeError {
    /// Fatal frame validation, missing base buffer, pool, or `speshka` decode
    /// error requiring a full `BufferResyncRequested` and tile-cache reset.
    Resync(anyhow::Error),
    /// Video codec decode failure: the per-surface decoder has already been
    /// dropped, the untouched previous `RemoteBuffer` (if any) is returned, and
    /// `wprsc` emits `VideoKeyframeRequested` (PLI) without resetting
    /// `ClientTileCache`.
    #[cfg(any(feature = "av1", all(target_os = "linux", feature = "vulkan")))]
    VideoKeyframe {
        err: anyhow::Error,
        restored_buffer: Option<Box<RemoteBuffer>>,
    },
}

/// How a decoded frame affected `wprsc`'s connection-wide L2 tile cache state.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) enum TileCacheDecodeOutcome {
    /// Frame did not interact with the L2 tile cache (e.g. cache disabled or
    /// AV1 video frame).
    Unchanged,
    /// Frame cleanly applied to the L2 tile cache at `seq`. `reset_applied` is
    /// `true` when the header carried an in-band `reset_tile_cache`, and
    /// `state_digest` is the post-commit XOR digest of `ClientTileCache`.
    Applied {
        seq: u64,
        reset_applied: bool,
        state_digest: u64,
    },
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
    pub(crate) decode_us: u32,
    pub(crate) client_recv_us: u32,
    pub(crate) outcome: std::result::Result<DecodedFrame, DecodeError>,
    pub(crate) cache_outcome: TileCacheDecodeOutcome,
    /// True when a `speshka` frame was non-disjoint with (or superseded) any
    /// active video decoder on this surface so the main thread should tear down
    /// any live hardware video subsurface atomically on commit.
    pub(crate) evicted_video: bool,
    /// True when the Vulkan Video hardware decode context was poisoned or
    /// exceeded its consecutive runtime failure cap and disabled (`SM2`),
    /// signaling the main thread to send `Event::UpdateVideoDecodeCodecs`.
    pub(crate) hw_decode_disabled: bool,
}

enum DecodeCommand {
    DecodeFrame {
        session_gen: u64,
        client_id: ClientId,
        surface_id: WlSurfaceId,
        frame_seq: u64,
        buffer_stream: CompressedTileStream,
        prev_buffer: Option<RemoteBuffer>,
        recv_done_us: Option<Arc<AtomicU64>>,
        overlay_eligible: bool,
    },
    FillSinglePixel {
        bgra: [u8; 4],
        format: BufferFormat,
        prev_buffer: Option<(BufferFormat, [u8; 4], ShmBuffer)>,
        reply_tx: Sender<Result<ShmBuffer>>,
    },
    DecodeVideoFrame {
        session_gen: u64,
        client_id: ClientId,
        surface_id: WlSurfaceId,
        frame_seq: u64,
        video_frame: VideoFrame,
        prev_buffer: Option<RemoteBuffer>,
        recv_done_us: Option<Arc<AtomicU64>>,
        overlay_eligible: bool,
        hw_decode_eligible: bool,
    },
    SetDebugOverlay(bool),
    RefreshDebugOverlay {
        buffers: Vec<(ClientSurface, RemoteBuffer, bool)>,
        reply_tx: Sender<Vec<(ClientSurface, RemoteBuffer, Result<bool>)>>,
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
            client: ClientId(header.client),
            surface: WlSurfaceId(header.surface),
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
         header_opt: Option<wprs_protocol::serialization::framing::RawBufferHeader>,
         seed_opt: Option<(BufferMetadata, Vec<u8>)>,
         tiles: Vec<wprs_protocol::serialization::framing::CompressedTile>| {
            if let (Some(rec), Some(header)) = (rec_opt, header_opt) {
                let key = ClientSurface {
                    client: ClientId(header.client),
                    surface: WlSurfaceId(header.surface),
                };
                let ts = rec.recorder.elapsed_ns();
                let seed_ok = match seed_opt {
                    Some((seed_meta, packed_bgra)) => rec.recorder.try_record_uncompressed_seed(
                        ts,
                        key.client,
                        key.surface,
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
            video_timing: None,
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
            video_timing: None,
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
        video_timing: None,
    })
}

/// Maximum number of resident per-surface CPU AV1 decoders retained in
/// `wprsc` before LRU-evicting the oldest idle decoder.
#[cfg(any(feature = "av1", test))]
const MAX_RESIDENT_VIDEO_DECODERS: usize = 8;

#[cfg(all(feature = "av1", target_os = "linux", target_env = "gnu", not(miri)))]
fn release_freed_heap_to_os() {
    // SAFETY: `malloc_trim(0)` is thread-safe in glibc and returns unused
    // non-mmap heap pages to the OS after dropping `rav1d` decoder allocations.
    unsafe {
        nix::libc::malloc_trim(0);
    }
}

#[cfg(all(
    feature = "av1",
    not(all(target_os = "linux", target_env = "gnu", not(miri)))
))]
fn release_freed_heap_to_os() {}

/// Bounded per-surface LRU table with monotonic timestamp eviction and
/// deterministic `(last_used, client, surface)` tie-breaking.
#[cfg(any(feature = "av1", test))]
struct VideoDecoderLru<V> {
    entries: HashMap<ClientSurface, (u64, V)>,
    clock: u64,
    cap: usize,
}

#[cfg(any(feature = "av1", test))]
impl<V> VideoDecoderLru<V> {
    fn new(cap: usize) -> Self {
        assert!(cap > 0, "VideoDecoderLru capacity must be non-zero.");
        Self {
            entries: HashMap::new(),
            clock: 0,
            cap,
        }
    }

    fn next_stamp(&mut self) -> u64 {
        self.clock = self.clock.wrapping_add(1);
        self.clock
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.entries.len()
    }

    #[cfg(test)]
    fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn get(&self, key: &ClientSurface) -> Option<&V> {
        self.entries.get(key).map(|(_, v)| v)
    }

    fn get_mut_touch(&mut self, key: &ClientSurface) -> Option<&mut V> {
        let stamp = self.next_stamp();
        let (last_used, value) = self.entries.get_mut(key)?;
        *last_used = stamp;
        Some(value)
    }

    /// Inserts `value` at `key`, evicting the least-recently-used entry when
    /// inserting a new key at capacity. Returns the number of dropped values.
    fn insert(&mut self, key: ClientSurface, value: V) -> usize {
        let stamp = self.next_stamp();
        let mut dropped = 0usize;
        if !self.entries.contains_key(&key)
            && self.entries.len() >= self.cap
            && let Some(victim) = self
                .entries
                .iter()
                .min_by_key(|(cs, (used, _))| (*used, cs.client.0, cs.surface.0))
                .map(|(&cs, _)| cs)
        {
            self.entries.remove(&victim);
            dropped += 1;
        }
        if self.entries.insert(key, (stamp, value)).is_some() {
            dropped += 1;
        }
        dropped
    }

    fn remove(&mut self, key: &ClientSurface) -> bool {
        self.entries.remove(key).is_some()
    }

    fn retain_client_not(&mut self, client: ClientId) -> usize {
        let before = self.entries.len();
        self.entries.retain(|cs, _| cs.client != client);
        before - self.entries.len()
    }

    fn clear(&mut self) -> usize {
        let before = self.entries.len();
        self.entries.clear();
        before
    }
}

#[cfg(feature = "av1")]
struct VideoDecoderEntry {
    encoded_width: u32,
    encoded_height: u32,
    last_dst_rect: TileRect,
    decoder: Av1Decoder,
}

/// Consecutive hardware video decode failures before permanently disabling
/// Vulkan Video hardware decode for this client session (`SM2`) and notifying
/// `wprsd` via `Event::UpdateVideoDecodeCodecs`.
#[cfg(any(all(target_os = "linux", feature = "vulkan"), test))]
const MAX_CONSECUTIVE_HW_DECODE_FAILURES: u32 = 4;

/// Pure decision helper (`SM2`, `F2`): given a hardware video decode failure,
/// updates `consecutive_failures` and decides whether to disable the hardware
/// decode context permanently and whether a CPU `rav1d` fallback is legal
/// (strictly only for AV1 keyframes — never feed a P-frame to a brand-new
/// software `rav1d` decoder).
#[cfg(any(all(target_os = "linux", feature = "vulkan"), test))]
pub(crate) fn handle_hw_decode_failure_policy(
    poisoned: bool,
    consecutive_failures: &mut u32,
    codec: VideoCodec,
    is_keyframe: bool,
) -> (bool, bool) {
    *consecutive_failures = consecutive_failures.saturating_add(1);
    let disable_hw_ctx = poisoned || *consecutive_failures >= MAX_CONSECUTIVE_HW_DECODE_FAILURES;
    let can_fallback_cpu_av1 = codec == VideoCodec::Av1 && cfg!(feature = "av1") && is_keyframe;
    (disable_hw_ctx, can_fallback_cpu_av1)
}

#[cfg(any(feature = "av1", all(target_os = "linux", feature = "vulkan")))]
struct VideoDecoderMap {
    #[cfg(feature = "av1")]
    decoders: VideoDecoderLru<VideoDecoderEntry>,
    #[cfg(all(target_os = "linux", feature = "vulkan"))]
    hw_ctx: Option<VulkanVideoDecodeContext>,
    #[cfg(all(target_os = "linux", feature = "vulkan"))]
    hw_sessions: HashMap<ClientSurface, VulkanVideoDecoderSession>,
    #[cfg(all(target_os = "linux", feature = "vulkan"))]
    hw_codecs_snapshot: Arc<Mutex<Vec<String>>>,
    #[cfg(all(target_os = "linux", feature = "vulkan"))]
    consecutive_hw_failures: u32,
    #[cfg(all(target_os = "linux", feature = "vulkan"))]
    hw_disabled_pending_notify: bool,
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
            decoders: VideoDecoderLru::new(MAX_RESIDENT_VIDEO_DECODERS),
            #[cfg(all(target_os = "linux", feature = "vulkan"))]
            hw_ctx,
            #[cfg(all(target_os = "linux", feature = "vulkan"))]
            hw_sessions: HashMap::new(),
            #[cfg(all(target_os = "linux", feature = "vulkan"))]
            hw_codecs_snapshot,
            #[cfg(all(target_os = "linux", feature = "vulkan"))]
            consecutive_hw_failures: 0,
            #[cfg(all(target_os = "linux", feature = "vulkan"))]
            hw_disabled_pending_notify: false,
        }
    }

    #[cfg(feature = "av1")]
    fn insert(&mut self, key: ClientSurface, entry: VideoDecoderEntry) {
        if self.decoders.insert(key, entry) > 0 {
            release_freed_heap_to_os();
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
        if self.hw_ctx.take().is_some() {
            self.hw_codecs_snapshot.lock().unwrap().clear();
            self.hw_disabled_pending_notify = true;
        }
    }

    fn take_hw_disabled_notify(&mut self) -> bool {
        #[cfg(all(target_os = "linux", feature = "vulkan"))]
        {
            std::mem::take(&mut self.hw_disabled_pending_notify)
        }
        #[cfg(not(all(target_os = "linux", feature = "vulkan")))]
        {
            false
        }
    }

    fn remove(&mut self, client: ClientId, surface: WlSurfaceId) {
        let key = ClientSurface { client, surface };
        #[cfg(feature = "av1")]
        if self.decoders.remove(&key) {
            release_freed_heap_to_os();
        }
        #[cfg(all(target_os = "linux", feature = "vulkan"))]
        self.destroy_hw_session(&key);
    }

    /// Evicts the cached video decoder only when `header` overwrites the whole
    /// surface or overlaps `last_dst_rect`, preserving sub-rect decoder state
    /// across simultaneous disjoint outside `speshka` tile updates.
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
            && let Some(entry) = self.decoders.get(&key)
        {
            active_rect = Some(entry.last_dst_rect);
        }
        let Some(dst) = active_rect else {
            return false;
        };
        let overlaps = !header.incremental
            || header.tile_rects.iter().any(|&t| t.overlaps(dst))
            || header.copy_rects.iter().any(|c| {
                TileRect::overlaps(
                    TileRect {
                        x: c.dst_x,
                        y: c.dst_y,
                        w: c.w,
                        h: c.h,
                    },
                    dst,
                )
            });
        if overlaps {
            let mut evicted = false;
            #[cfg(feature = "av1")]
            if self.decoders.remove(&key) {
                release_freed_heap_to_os();
                evicted = true;
            }
            #[cfg(all(target_os = "linux", feature = "vulkan"))]
            if self.hw_sessions.contains_key(&key) {
                self.destroy_hw_session(&key);
                evicted = true;
            }
            return evicted;
        }
        false
    }

    fn drop_client(&mut self, client: ClientId) {
        #[cfg(feature = "av1")]
        if self.decoders.retain_client_not(client) > 0 {
            release_freed_heap_to_os();
        }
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
        if self.decoders.clear() > 0 {
            release_freed_heap_to_os();
        }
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

    fn take_hw_disabled_notify(&mut self) -> bool {
        false
    }

    fn remove(&mut self, _client: ClientId, _surface: WlSurfaceId) {}

    fn evict_for_speshka_header(
        &mut self,
        _client: ClientId,
        _surface: WlSurfaceId,
        _header: &RawBufferHeader,
    ) -> bool {
        false
    }

    fn drop_client(&mut self, _client: ClientId) {}

    fn clear(&mut self) {}
}

#[cfg(all(target_os = "linux", feature = "vulkan"))]
fn try_decode_video_frame_hw(
    video_frame: &VideoFrame,
    key: ClientSurface,
    video_decoders: &mut VideoDecoderMap,
) -> std::result::Result<HwDecodedVideoFrame, (anyhow::Error, bool)> {
    // Peek coded dimensions from sequence headers (`SM1`) so DPB/exported NV12
    // slots cover server encoder padding; preserve an existing session's header
    // coded extent across inter-frames that omit sequence headers.
    let existing_header_coded = video_decoders
        .hw_sessions
        .get(&key)
        .filter(|s| {
            !s.poisoned
                && s.key.codec == video_frame.codec
                && s.key.encoded_width == video_frame.encoded_width
                && s.key.encoded_height == video_frame.encoded_height
        })
        .map(|s| (s.key.header_coded_width, s.key.header_coded_height));
    let (header_coded_width, header_coded_height) =
        peek_bitstream_coded_extent(video_frame.codec, &video_frame.payload)
            .or(existing_header_coded)
            .unwrap_or((video_frame.encoded_width, video_frame.encoded_height));
    let session_key = VideoDecoderSessionKey {
        codec: video_frame.codec,
        encoded_width: video_frame.encoded_width,
        encoded_height: video_frame.encoded_height,
        header_coded_width,
        header_coded_height,
    };
    let needs_new = video_decoders
        .hw_sessions
        .get(&key)
        .is_none_or(|s| s.key != session_key || s.poisoned);
    if needs_new {
        video_decoders.destroy_hw_session(&key);
        let ctx = match video_decoders
            .hw_ctx
            .as_ref()
            .context(loc!(), "Vulkan Video decode context unavailable.")
        {
            Ok(ctx) => ctx,
            Err(err) => return Err((err, false)),
        };
        let session = match VulkanVideoDecoderSession::new(ctx, session_key, video_frame.dst_rect())
            .location(loc!())
        {
            Ok(session) => session,
            Err(err) => return Err((err, false)),
        };
        video_decoders.hw_sessions.insert(key, session);
    }
    #[cfg(feature = "av1")]
    if video_decoders.decoders.remove(&key) {
        release_freed_heap_to_os();
    }

    let decode_res = {
        let ctx = video_decoders
            .hw_ctx
            .as_ref()
            .expect("Vulkan Video decode context checked above");
        let session = video_decoders
            .hw_sessions
            .get_mut(&key)
            .expect("hardware video session inserted above");
        let res = session.decode_frame(ctx, video_frame);
        let poisoned = session.poisoned;
        (res, poisoned)
    };
    match decode_res {
        (Ok(hw_frame), _) => {
            video_decoders.consecutive_hw_failures = 0;
            Ok(hw_frame)
        },
        (Err(err), poisoned) => {
            video_decoders.destroy_hw_session(&key);
            let (disable_hw, can_fallback_cpu_av1) = handle_hw_decode_failure_policy(
                poisoned,
                &mut video_decoders.consecutive_hw_failures,
                video_frame.codec,
                video_frame.is_keyframe,
            );
            if disable_hw {
                error!(
                    ?err,
                    poisoned,
                    consecutive_failures = video_decoders.consecutive_hw_failures,
                    "Vulkan Video hardware decode disabled; notifying server to switch codecs."
                );
                video_decoders.disable_hw_context();
            }
            Err((err, can_fallback_cpu_av1))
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
#[allow(unused_variables, unused_mut)]
fn decode_video_frame(
    video_frame: &mut VideoFrame,
    clone_payload: bool,
    mut prev_buffer: Option<RemoteBuffer>,
    pool: &mut ShmSlotPool,
    decompressor: &mut ShardingDecompressor,
    video_decoders: &mut VideoDecoderMap,
    overlay_enabled: bool,
    hw_decode_eligible: bool,
) -> std::result::Result<DecodedFrame, DecodeError> {
    video_frame
        .validate()
        .location(loc!())
        .map_err(DecodeError::Resync)?;
    let key = ClientSurface {
        client: video_frame.client,
        surface: video_frame.surface,
    };
    let metadata = video_frame.metadata;
    let dst_rect = video_frame.dst_rect();
    let is_full = video_frame.is_full_surface();
    let timing = VideoFrameTiming {
        capture_ts_us: video_frame.capture_ts_us,
        is_keyframe: video_frame.is_keyframe,
        is_full_surface: is_full,
    };

    let has_matching_prev = prev_buffer
        .as_ref()
        .is_some_and(|buffer| buffer.metadata == metadata);
    if !is_full && !has_matching_prev {
        let prev_meta = prev_buffer.as_ref().map(|b| b.metadata);
        return Err(DecodeError::Resync(anyhow!(
            "Received sub-rect video update without a matching buffer ({prev_meta:?} -> {metadata:?}).",
        )));
    }

    #[cfg(all(target_os = "linux", feature = "vulkan"))]
    {
        let prefer_cpu_for_overlay =
            overlay_enabled && cfg!(feature = "av1") && video_frame.codec == VideoCodec::Av1;
        if hw_decode_eligible
            && !prefer_cpu_for_overlay
            && video_decoders.supports_hw_codec(video_frame.codec)
        {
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
                        video_timing: Some(timing),
                    });
                },
                Err((err, can_fallback_cpu_av1)) => {
                    if can_fallback_cpu_av1 {
                        warn!(
                            ?err,
                            "Vulkan Video AV1 hardware decode failed on keyframe; falling back to CPU rav1d."
                        );
                    } else {
                        // Never feed a non-keyframe P-frame to a brand-new CPU
                        // rav1d decoder (`F2`); request a clean keyframe (PLI)
                        // without wiping `ClientTileCache`.
                        return Err(DecodeError::VideoKeyframe {
                            err,
                            restored_buffer: has_matching_prev
                                .then(|| prev_buffer.take().map(Box::new))
                                .flatten(),
                        });
                    }
                },
            }
        }
    }

    #[cfg(feature = "av1")]
    {
        let display_w = metadata.width as u32;
        let display_h = metadata.height as u32;

        // Decode and validate the AV1 picture before mutating `prev_buffer` or
        // acquiring a swapchain slot so codec errors preserve the prior surface
        // pixels cleanly for PLI recovery.
        let decoded_pic = match video_frame.codec {
            VideoCodec::Av1 => {
                let needs_new = video_decoders.decoders.get(&key).is_none_or(|entry| {
                    entry.encoded_width != video_frame.encoded_width
                        || entry.encoded_height != video_frame.encoded_height
                });
                if needs_new {
                    let n_threads = choose_rav1d_threads(
                        video_frame.encoded_width,
                        video_frame.encoded_height,
                        default_worker_count().get(),
                    );
                    let decoder = match Av1Decoder::new(n_threads).location(loc!()) {
                        Ok(decoder) => decoder,
                        Err(err) => {
                            return Err(DecodeError::VideoKeyframe {
                                err,
                                restored_buffer: has_matching_prev
                                    .then(|| prev_buffer.take().map(Box::new))
                                    .flatten(),
                            });
                        },
                    };
                    video_decoders.insert(
                        key,
                        VideoDecoderEntry {
                            encoded_width: video_frame.encoded_width,
                            encoded_height: video_frame.encoded_height,
                            last_dst_rect: dst_rect,
                            decoder,
                        },
                    );
                }
                let entry = video_decoders
                    .decoders
                    .get_mut_touch(&key)
                    .expect("video decoder inserted above");
                entry.last_dst_rect = dst_rect;
                let payload = if clone_payload {
                    video_frame.payload.clone()
                } else {
                    mem::take(&mut video_frame.payload)
                };
                match entry.decoder.decode_picture_checked(
                    payload,
                    video_frame.encoded_width,
                    video_frame.encoded_height,
                    video_frame.color_space,
                ) {
                    Ok(pic) => pic,
                    Err(err) => {
                        video_decoders.remove(key.client, key.surface);
                        return Err(DecodeError::VideoKeyframe {
                            err,
                            restored_buffer: has_matching_prev
                                .then(|| prev_buffer.take().map(Box::new))
                                .flatten(),
                        });
                    },
                }
            },
            VideoCodec::H264 | VideoCodec::H265 => {
                return Err(DecodeError::Resync(anyhow!(
                    "Received unnegotiated {:?} VideoFrame; hardware video decoding is unavailable.",
                    video_frame.codec
                )));
            },
        };

        let mut buffer = if has_matching_prev {
            let mut buffer = prev_buffer.take().expect("checked matching prev_buffer");
            buffer.state = RemoteBufferState::Prepared;
            buffer
        } else {
            drop(prev_buffer);
            RemoteBuffer::new(metadata, pool)
                .location(loc!())
                .map_err(DecodeError::Resync)?
        };

        let decoder = &mut video_decoders
            .decoders
            .get_mut_touch(&key)
            .expect("video decoder present after decode_picture_checked")
            .decoder;

        if overlay_enabled {
            let stride = buffer.active_buffer.stride() as usize;
            let stride_px = stride / 4;
            let pixel_count = (display_h as usize) * stride_px;
            if buffer.clean_pixels.is_none() {
                let clean = if is_full {
                    vec![Vec4u8(0, 0, 0, 0); pixel_count]
                } else {
                    snapshot_active_buffer_clean_pixels(&buffer, pool)
                        .location(loc!())
                        .map_err(DecodeError::Resync)?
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
            let clean_bytes: &mut [u8] = bytemuck::cast_slice_mut(clean);
            let offset = (dst_rect.y as usize) * stride + (dst_rect.x as usize) * 4;
            if let Err(err) = decoder.write_bgra(
                decoded_pic,
                &mut clean_bytes[offset..],
                stride,
                dst_rect.w,
                dst_rect.h,
            ) {
                video_decoders.remove(key.client, key.surface);
                return Err(DecodeError::VideoKeyframe {
                    err,
                    restored_buffer: None,
                });
            }

            let (canvas, canvas_stride) = buffer
                .canvas(None, &[], pool, decompressor)
                .location(loc!())
                .map_err(DecodeError::Resync)?;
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
                video_timing: Some(timing),
            });
        }

        if let Some(clean) = buffer.clean_pixels.take() {
            let (canvas, canvas_stride) = buffer
                .canvas(None, &[], pool, decompressor)
                .location(loc!())
                .map_err(DecodeError::Resync)?;
            if !is_full {
                let clean_bytes: &[u8] = bytemuck::cast_slice(&clean);
                let byte_len = (display_h as usize) * canvas_stride;
                assert_eq!(clean_bytes.len(), byte_len);
                canvas[..byte_len].copy_from_slice(clean_bytes);
            }
            let offset = (dst_rect.y as usize) * canvas_stride + (dst_rect.x as usize) * 4;
            if let Err(err) = decoder.write_bgra(
                decoded_pic,
                &mut canvas[offset..],
                canvas_stride,
                dst_rect.w,
                dst_rect.h,
            ) {
                video_decoders.remove(key.client, key.surface);
                return Err(DecodeError::VideoKeyframe {
                    err,
                    restored_buffer: None,
                });
            }
            buffer.clear_back_buffer();
            return Ok(DecodedFrame {
                payload: DecodedFramePayload::Shm(buffer),
                damage: DecodedDamage::full(),
                video_timing: Some(timing),
            });
        }
        if is_full {
            let (canvas, canvas_stride) = buffer
                .canvas(None, &[], pool, decompressor)
                .location(loc!())
                .map_err(DecodeError::Resync)?;
            if let Err(err) =
                decoder.write_bgra(decoded_pic, canvas, canvas_stride, dst_rect.w, dst_rect.h)
            {
                video_decoders.remove(key.client, key.surface);
                return Err(DecodeError::VideoKeyframe {
                    err,
                    restored_buffer: None,
                });
            }
            Ok(DecodedFrame {
                payload: DecodedFramePayload::Shm(buffer),
                damage: DecodedDamage::full(),
                video_timing: Some(timing),
            })
        } else {
            let rects = [dst_rect];
            let (canvas, canvas_stride) = buffer
                .canvas(Some(&rects), &[], pool, decompressor)
                .location(loc!())
                .map_err(DecodeError::Resync)?;
            let offset = (dst_rect.y as usize) * canvas_stride + (dst_rect.x as usize) * 4;
            if let Err(err) = decoder.write_bgra(
                decoded_pic,
                &mut canvas[offset..],
                canvas_stride,
                dst_rect.w,
                dst_rect.h,
            ) {
                video_decoders.remove(key.client, key.surface);
                return Err(DecodeError::VideoKeyframe {
                    err,
                    restored_buffer: None,
                });
            }
            Ok(DecodedFrame {
                payload: DecodedFramePayload::Shm(buffer),
                damage: DecodedDamage::from_incremental(&[], &rects),
                video_timing: Some(timing),
            })
        }
    }

    #[cfg(not(feature = "av1"))]
    {
        match video_frame.codec {
            VideoCodec::Av1 => Err(DecodeError::Resync(anyhow!(
                "Received unexpected AV1 VideoFrame, but this wprsc build does not include the `av1` feature (and hardware AV1 decode is unavailable)."
            ))),
            VideoCodec::H264 | VideoCodec::H265 => Err(DecodeError::Resync(anyhow!(
                "Received unnegotiated {:?} VideoFrame; hardware video decoding is unavailable.",
                video_frame.codec
            ))),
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
                recv_done_us,
                overlay_eligible,
            } => {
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
                let decode_start_us = monotonic_clock_us();
                let outcome = decode_frame(
                    buffer_stream,
                    prev_buffer,
                    &mut pool,
                    &mut decompressor,
                    &mut tile_cache,
                    debug_overlay && overlay_eligible,
                    active_recorder.as_mut(),
                )
                .map_err(DecodeError::Resync);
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
                let decode_done_us = monotonic_clock_us();
                let client_recv_us = recv_done_us
                    .as_deref()
                    .and_then(load_recv_timestamp_us)
                    .unwrap_or(decode_start_us);
                let decode_us = modular_diff_us(decode_done_us, client_recv_us);
                let cache_outcome = match &outcome {
                    Ok(_) => {
                        if cache_seq != 0 || had_reset {
                            TileCacheDecodeOutcome::Applied {
                                seq: cache_seq,
                                reset_applied: had_reset,
                                state_digest: tile_cache.state_digest(),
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
                        decode_us,
                        client_recv_us,
                        outcome,
                        cache_outcome,
                        evicted_video,
                        hw_decode_disabled: false,
                    })
                    .is_err()
                {
                    break;
                }
            },
            DecodeCommand::FillSinglePixel {
                bgra,
                format,
                prev_buffer,
                reply_tx,
            } => {
                let outcome = fill_single_pixel_shm_buffer(bgra, format, prev_buffer, &mut pool);
                let _ = reply_tx.send(outcome);
            },
            DecodeCommand::DecodeVideoFrame {
                session_gen,
                client_id,
                surface_id,
                frame_seq,
                video_frame,
                prev_buffer,
                recv_done_us,
                overlay_eligible,
                hw_decode_eligible,
            } => {
                let mut video_frame = video_frame;
                let will_record_video = active_recorder.as_ref().is_some_and(|rec| {
                    !rec.recorder.has_failed()
                        && !rec.recorder.awaiting_sync()
                        && (video_frame.is_keyframe
                            || rec.video_synced_surfaces.contains(&ClientSurface {
                                client: client_id,
                                surface: surface_id,
                            }))
                });
                let pending_seed = if will_record_video
                    && !video_frame.is_full_surface()
                    && let Some(rec) = active_recorder.as_ref()
                    && !rec.seeded_surfaces.contains(&ClientSurface {
                        client: client_id,
                        surface: surface_id,
                    })
                    && let Some(prev) = prev_buffer.as_ref()
                    && prev.metadata == video_frame.metadata
                {
                    snapshot_packed_clean_bgra(prev, &mut pool).ok()
                } else {
                    None
                };
                let decode_start_us = monotonic_clock_us();
                let outcome = decode_video_frame(
                    &mut video_frame,
                    will_record_video,
                    prev_buffer,
                    &mut pool,
                    &mut decompressor,
                    &mut video_decoders,
                    debug_overlay && overlay_eligible,
                    hw_decode_eligible,
                );
                let hw_decode_disabled = video_decoders.take_hw_disabled_notify();
                let decode_done_us = monotonic_clock_us();
                let client_recv_us = recv_done_us
                    .as_deref()
                    .and_then(load_recv_timestamp_us)
                    .unwrap_or(decode_start_us);
                let decode_us = modular_diff_us(decode_done_us, client_recv_us);
                if outcome.is_ok()
                    && will_record_video
                    && let Some(rec) = active_recorder.as_mut()
                    && !rec.recorder.has_failed()
                    && !rec.recorder.awaiting_sync()
                {
                    let key = ClientSurface {
                        client: client_id,
                        surface: surface_id,
                    };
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
                        decode_us,
                        client_recv_us,
                        outcome,
                        cache_outcome: TileCacheDecodeOutcome::Unchanged,
                        evicted_video: false,
                        hw_decode_disabled,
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

/// Maximum number of ordered server requests buffered behind an in-flight
/// decode before disconnecting the peer.
pub(crate) const MAX_PENDING_ORDERED_REQUESTS: usize = 1024;

/// Maximum number of `RawBuffer` / `VideoFrame` payloads buffered behind an
/// in-flight decode before disconnecting the peer.
pub(crate) const MAX_PENDING_ORDERED_FRAMES: usize = 32;

/// Maximum estimated heap bytes buffered in `pending_ordered_requests` behind
/// an in-flight decode (`64 MiB`).
pub(crate) const MAX_PENDING_ORDERED_BYTES: usize = 64 * 1024 * 1024;

/// Outcome of [`DecodePipeline::enqueue_if_in_flight`].
pub(crate) enum EnqueueOutcome {
    DispatchNow(RecvType<Request>),
    Queued,
    Overflow(String),
}

fn estimated_request_bytes(req: &RecvType<Request>) -> usize {
    let base = mem::size_of::<RecvType<Request>>();
    let extra = match req {
        RecvType::VideoFrame(frame) => frame.payload.len(),
        RecvType::RawBuffer(stream) => stream
            .header
            .tile_rects
            .len()
            .saturating_mul(mem::size_of::<TileRect>()),
        RecvType::Object(obj) => match obj {
            Request::Data(DataRequest::TransferData(_, chunk))
            | Request::Selection(SelectionMessage::Data { chunk, .. }) => chunk.data.len(),
            Request::ActiveAppSessionKeys(keys) | Request::RemoveAppSessionKeys(keys) => {
                keys.iter().map(String::len).sum()
            },
            Request::Surface(surf) => match &surf.payload {
                SurfaceRequestPayload::Commit(state) => match &state.role {
                    Some(WireRole::XdgToplevel(tl)) => match &tl.icon {
                        ToplevelIconUpdate::Set(icon) => {
                            icon.buffers.iter().map(|b| b.data.len()).sum()
                        },
                        ToplevelIconUpdate::Unchanged | ToplevelIconUpdate::Clear => 0,
                    },
                    _ => 0,
                },
                SurfaceRequestPayload::Destroyed => 0,
            },
            _ => 0,
        },
        RecvType::Connected(_) | RecvType::Disconnected => 0,
    };
    base.saturating_add(extra)
}

pub(crate) struct DecodePipeline {
    session_gen: u64,
    in_flight: bool,
    // Declared before `cmd_tx`/`result_rx`/`worker` and cleared first in
    // `Drop` so queued `RawBuffer` tile receivers drop before closing the
    // command channel and joining `"wprsc-decode"`.
    pending_ordered_requests: VecDeque<(RecvType<Request>, usize)>,
    pending_ordered_bytes: usize,
    pending_ordered_frames: usize,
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
            pending_ordered_bytes: 0,
            pending_ordered_frames: 0,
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

    pub(crate) fn has_hw_video_decode(&self) -> bool {
        #[cfg(all(target_os = "linux", feature = "vulkan"))]
        {
            !self.hw_codecs_snapshot.lock().unwrap().is_empty()
        }
        #[cfg(not(all(target_os = "linux", feature = "vulkan")))]
        {
            false
        }
    }

    #[cfg(all(
        test,
        any(feature = "av1", all(target_os = "linux", feature = "vulkan"))
    ))]
    pub(crate) fn session_gen(&self) -> u64 {
        self.session_gen
    }

    #[cfg(all(
        test,
        any(feature = "av1", all(target_os = "linux", feature = "vulkan"))
    ))]
    pub(crate) fn mark_in_flight_for_test(&mut self) {
        self.in_flight = true;
    }

    pub(crate) fn clear_hw_video_decode_codecs(&self) {
        #[cfg(all(target_os = "linux", feature = "vulkan"))]
        {
            self.hw_codecs_snapshot.lock().unwrap().clear();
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

    pub(crate) fn pending_frame_count(&self) -> u16 {
        u16::try_from(self.pending_ordered_frames).unwrap_or(u16::MAX)
    }

    pub(crate) fn has_pending_ordered_matching(
        &self,
        predicate: impl Fn(&RecvType<Request>) -> bool,
    ) -> bool {
        self.pending_ordered_requests
            .iter()
            .any(|(req, _)| predicate(req))
    }

    /// Queues `request` behind an in-flight decode, returns
    /// [`EnqueueOutcome::DispatchNow`] when the pipeline is idle, or returns
    /// [`EnqueueOutcome::Overflow`] when the peer exceeds bounded queue limits.
    pub(crate) fn enqueue_if_in_flight(&mut self, request: RecvType<Request>) -> EnqueueOutcome {
        if self.in_flight {
            let is_frame = matches!(request, RecvType::RawBuffer(_) | RecvType::VideoFrame(_));
            let est_bytes = estimated_request_bytes(&request);
            if self.pending_ordered_requests.len() >= MAX_PENDING_ORDERED_REQUESTS {
                return EnqueueOutcome::Overflow(format!(
                    "Pending ordered request queue exceeded limit ({MAX_PENDING_ORDERED_REQUESTS} messages)."
                ));
            }
            if is_frame && self.pending_ordered_frames >= MAX_PENDING_ORDERED_FRAMES {
                return EnqueueOutcome::Overflow(format!(
                    "Pending ordered frame queue exceeded limit ({MAX_PENDING_ORDERED_FRAMES} frames)."
                ));
            }
            let new_bytes = self.pending_ordered_bytes.saturating_add(est_bytes);
            if new_bytes > MAX_PENDING_ORDERED_BYTES {
                return EnqueueOutcome::Overflow(format!(
                    "Pending ordered request queue exceeded byte limit ({new_bytes} > {MAX_PENDING_ORDERED_BYTES})."
                ));
            }
            self.pending_ordered_bytes = new_bytes;
            if is_frame {
                self.pending_ordered_frames += 1;
            }
            self.pending_ordered_requests
                .push_back((request, est_bytes));
            return EnqueueOutcome::Queued;
        }
        assert!(
            self.pending_ordered_requests.is_empty(),
            "Ordered requests must not remain queued while decode pipeline is idle.",
        );
        EnqueueOutcome::DispatchNow(request)
    }

    /// Pops the next queued ordered request when no decode is in flight.
    pub(crate) fn next_ready_ordered_request(&mut self) -> Option<RecvType<Request>> {
        if self.in_flight {
            return None;
        }
        let (request, est_bytes) = self.pending_ordered_requests.pop_front()?;
        self.pending_ordered_bytes = self.pending_ordered_bytes.saturating_sub(est_bytes);
        if matches!(request, RecvType::RawBuffer(_) | RecvType::VideoFrame(_)) {
            self.pending_ordered_frames = self.pending_ordered_frames.saturating_sub(1);
        }
        Some(request)
    }

    /// Advances the session generation on transport disconnect so any stale
    /// in-flight `DecodeResult` from the dropped session is discarded cleanly
    /// while queuing either a video-decoder-only clear (preserving the warm
    /// RAM tile cache for `#96` reconnect resume) or a full tile-cache +
    /// video-decoder clear strictly ahead of any future session's decodes.
    pub(crate) fn reset_session(&mut self, preserve_tile_cache: bool) -> Result<()> {
        self.pending_ordered_requests.clear();
        self.pending_ordered_bytes = 0;
        self.pending_ordered_frames = 0;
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
        recv_done_us: Option<Arc<AtomicU64>>,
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
                recv_done_us,
                overlay_eligible,
            })
            .map_err(|_| anyhow!("wprsc-decode worker thread exited unexpectedly"))
            .location(loc!())?;
        self.in_flight = true;
        Ok(())
    }

    pub(crate) fn create_single_pixel_shm_buffer(
        &self,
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

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn decode_video_frame(
        &mut self,
        client_id: ClientId,
        surface_id: WlSurfaceId,
        frame_seq: u64,
        video_frame: VideoFrame,
        prev_buffer: Option<RemoteBuffer>,
        recv_done_us: Option<Arc<AtomicU64>>,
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
                recv_done_us,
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
        self.pending_ordered_bytes = 0;
        self.pending_ordered_frames = 0;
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

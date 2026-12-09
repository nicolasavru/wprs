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

//! High-level stateful browser `wprsc-web` client coordinating handshake,
//! `speshka` tile decoding + S3-FIFO `ClientTileCache`, WebCodecs `VideoFrame`
//! dispatch, surface/toplevel/cursor state, clipboard sync, and input events.

use std::collections::BTreeMap;
use std::collections::VecDeque;
use std::num::NonZeroU32;
use std::num::NonZeroUsize;

use anyhow::Context;
use anyhow::Result;
use anyhow::bail;
use serde_derive::Deserialize;
use serde_derive::Serialize;
use speshka::filtering::ClientTileCache;
use speshka::filtering::apply_copy_rects_in_place;
use speshka::filtering::decompress_and_unfilter_tiles_with_stride;
use speshka::filtering::decompress_cache_puts_only_tiles;
use speshka::filtering::resolve_cache_hits_and_commit_with_stride;
use speshka::format::BufferFormat;
use speshka::format::BufferMetadata;
use speshka::format::CompressedTile;
use speshka::format::CopyRect;
use speshka::format::RawBufferHeader;
use speshka::format::TileCacheConfig;
use speshka::format::TileRect;
use speshka::sharding_compression::ShardingDecompressor;
use wprs_proto::serialization::ClientHandshake;
use wprs_proto::serialization::Event;
use wprs_proto::serialization::HandshakeStatus;
use wprs_proto::serialization::OpenUrlResult;
use wprs_proto::serialization::Request;
use wprs_proto::serialization::ServerHandshake;
use wprs_proto::serialization::TileCacheResumeToken;
use wprs_proto::serialization::VideoCodec;
use wprs_proto::serialization::VideoColorSpace;
use wprs_proto::serialization::VideoFrame;
use wprs_proto::serialization::geometry::Point;
use wprs_proto::serialization::geometry::Size;
use wprs_proto::serialization::serialization_version;
use wprs_proto::serialization::wayland::AxisRelativeDirection;
use wprs_proto::serialization::wayland::AxisScroll;
use wprs_proto::serialization::wayland::AxisSource;
use wprs_proto::serialization::wayland::CursorImageStatus;
use wprs_proto::serialization::wayland::CursorShape;
use wprs_proto::serialization::wayland::DATA_TRANSFER_CHUNK_BYTES;
use wprs_proto::serialization::wayland::DataToTransfer;
use wprs_proto::serialization::wayland::FRACTIONAL_SCALE_DENOMINATOR;
use wprs_proto::serialization::wayland::KeyInner;
use wprs_proto::serialization::wayland::KeyState;
use wprs_proto::serialization::wayland::KeyboardEvent;
use wprs_proto::serialization::wayland::Mode;
use wprs_proto::serialization::wayland::Output;
use wprs_proto::serialization::wayland::OutputEvent;
use wprs_proto::serialization::wayland::OutputInfo;
use wprs_proto::serialization::wayland::PointerEvent;
use wprs_proto::serialization::wayland::PointerEventKind;
use wprs_proto::serialization::wayland::PointerRelativeMotionEvent;
use wprs_proto::serialization::wayland::RawModifiers;
use wprs_proto::serialization::wayland::SelectionId;
use wprs_proto::serialization::wayland::SelectionKind;
use wprs_proto::serialization::wayland::SelectionMessage;
use wprs_proto::serialization::wayland::Subpixel;
use wprs_proto::serialization::wayland::SurfaceEvent;
use wprs_proto::serialization::wayland::SurfaceEventPayload;
use wprs_proto::serialization::wayland::SurfaceRequestPayload;
use wprs_proto::serialization::wayland::TransferId;
use wprs_proto::serialization::wayland::Transform;
use wprs_proto::serialization::wayland::WlSurfaceId;
use wprs_proto::serialization::xdg_shell::DecorationMode;
use wprs_proto::serialization::xdg_shell::PopupEvent;
use wprs_proto::serialization::xdg_shell::PopupRequestPayload;
use wprs_proto::serialization::xdg_shell::ToplevelClose;
use wprs_proto::serialization::xdg_shell::ToplevelConfigure;
use wprs_proto::serialization::xdg_shell::ToplevelEvent;
use wprs_proto::serialization::xdg_shell::ToplevelRequestPayload;
use wprs_proto::serialization::xdg_shell::WindowState;

use crate::protocol::WireItem;
use crate::protocol::WireReader;
use crate::protocol::WireWriter;
use crate::surface::CompositeLayer;
use crate::surface::SurfaceKey;
use crate::surface::SurfaceStore;
use crate::surface::ToplevelSummary;
use crate::surface::WebRole;
use crate::worker::blit_decoded_tile_batch;
use crate::worker::is_worker_offload_candidate;
use crate::worker::pack_worker_tile_batch;

/// Virtual Wayland output ID advertised to `wprsd` by the browser client.
const VIRTUAL_OUTPUT_ID: u32 = 1;

/// Maximum clipboard payload size accepted from remote applications (16 MiB).
const MAX_CLIPBOARD_BYTES: usize = 16 * 1024 * 1024;

/// Maximum pending video payloads retained awaiting JS extraction before oldest
/// entries are evicted.
const MAX_RETAINED_VIDEO_PAYLOADS: usize = 16;

/// Startup configuration passed from the browser UI into [`WebClient::new`].
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct WebClientConfig {
    #[serde(default = "default_true")]
    pub force: bool,
    #[serde(default)]
    pub av1_supported: bool,
    #[serde(default)]
    pub video_only: bool,
    #[serde(default = "default_tile_cache_l2_mib")]
    pub tile_cache_l2_mib: u32,
    #[serde(default = "default_tile_cache_l1_mib")]
    pub tile_cache_l1_mib: u32,
    #[serde(default)]
    pub parallel_workers: bool,
    #[serde(default = "default_viewport_w")]
    pub viewport_width: u32,
    #[serde(default = "default_viewport_h")]
    pub viewport_height: u32,
    #[serde(default = "default_scale_factor")]
    pub scale_factor: f64,
}

fn default_true() -> bool {
    true
}

fn default_tile_cache_l2_mib() -> u32 {
    64
}

fn default_tile_cache_l1_mib() -> u32 {
    32
}

fn default_viewport_w() -> u32 {
    1280
}

fn default_viewport_h() -> u32 {
    720
}

fn default_scale_factor() -> f64 {
    1.0
}

impl Default for WebClientConfig {
    fn default() -> Self {
        Self {
            force: true,
            av1_supported: false,
            video_only: false,
            tile_cache_l2_mib: default_tile_cache_l2_mib(),
            tile_cache_l1_mib: default_tile_cache_l1_mib(),
            parallel_workers: false,
            viewport_width: default_viewport_w(),
            viewport_height: default_viewport_h(),
            scale_factor: default_scale_factor(),
        }
    }
}

/// Serializable copy-rect payload emitted to the browser renderer.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct ActionCopyRect {
    pub src_x: u32,
    pub src_y: u32,
    pub dst_x: u32,
    pub dst_y: u32,
    pub w: u32,
    pub h: u32,
}

impl From<CopyRect> for ActionCopyRect {
    fn from(cr: CopyRect) -> Self {
        Self {
            src_x: cr.src_x,
            src_y: cr.src_y,
            dst_x: cr.dst_x,
            dst_y: cr.dst_y,
            w: cr.w,
            h: cr.h,
        }
    }
}

/// Serializable dirty rectangle emitted to the browser renderer.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct ActionTileRect {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
}

impl From<TileRect> for ActionTileRect {
    fn from(r: TileRect) -> Self {
        Self {
            x: r.x,
            y: r.y,
            w: r.w,
            h: r.h,
        }
    }
}

/// Serializable cursor update emitted to the browser UI.
#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum CursorAction {
    Hidden,
    Named {
        shape: String,
    },
    Surface {
        width: u32,
        height: u32,
        hotspot_x: i32,
        hotspot_y: i32,
    },
}

/// Action emitted by [`WebClient`] for the browser UI / GPU renderer to act on.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ClientAction {
    HandshakeAccepted {
        server_version: String,
    },
    HandshakeRejected {
        status: String,
        server_version: String,
        client_version: String,
    },
    Capabilities {
        xwayland: bool,
        tile_cache_resumed: bool,
        supported_video_codecs: Vec<String>,
    },
    InitialSyncComplete {
        toplevel_count: usize,
    },
    Displaced,
    HeartbeatAck {
        seq: String,
    },
    SceneChanged {
        toplevels: Vec<ToplevelSummary>,
        layers: Vec<CompositeLayer>,
    },
    SurfaceFrameReady {
        client_id: String,
        surface_id: String,
        frame_seq: String,
        width: u32,
        height: u32,
        stride: u32,
        opaque: bool,
        incremental: bool,
        copy_rects: Vec<ActionCopyRect>,
        dirty_rects: Vec<ActionTileRect>,
    },
    SurfaceRemoved {
        client_id: String,
        surface_id: String,
    },
    DecodeTilesParallel {
        job_id: String,
        tile_count: usize,
        batch_len: usize,
    },
    VideoFrameReady {
        payload_id: String,
        frame_seq: String,
        client_id: String,
        surface_id: String,
        width: u32,
        height: u32,
        dst_x: u32,
        dst_y: u32,
        dst_width: u32,
        dst_height: u32,
        encoded_width: u32,
        encoded_height: u32,
        is_keyframe: bool,
        codec: String,
        color_space: String,
        payload_len: usize,
    },
    CursorChanged {
        cursor: CursorAction,
    },
    ClipboardReceived {
        mime_type: String,
        byte_len: usize,
    },
    SystemBell,
}

/// Input/control command pushed from the browser UI into [`WebClient::push_input`].
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ClientInput {
    ViewportResize {
        width: u32,
        height: u32,
        scale_factor: f64,
    },
    ActivateToplevel {
        client_id: String,
        surface_id: String,
    },
    CloseToplevel {
        client_id: String,
        surface_id: String,
    },
    SetFullscreen {
        fullscreen: bool,
    },
    PointerMotion {
        x: f64,
        y: f64,
    },
    PointerLeave,
    PointerButton {
        x: f64,
        y: f64,
        button: u32,
        pressed: bool,
    },
    PointerAxis {
        x: f64,
        y: f64,
        dx: f64,
        dy: f64,
        v120_x: i32,
        v120_y: i32,
        discrete: bool,
    },
    PointerRelativeMotion {
        utime_us: String,
        dx: f64,
        dy: f64,
        dx_unaccel: f64,
        dy_unaccel: f64,
    },
    KeyboardKey {
        evdev_code: u32,
        state: String,
    },
    KeyboardModifiers {
        depressed: u32,
        latched: u32,
        locked: u32,
        layout_index: u32,
    },
    KeyboardFocus {
        focused: bool,
    },
    Heartbeat {
        seq: String,
    },
    FrameAck {
        seq: String,
    },
    RequestResync {
        client_id: String,
        surface_id: String,
    },
}

struct PendingParallelFrame {
    job_id: u64,
    header: RawBufferHeader,
    tiles: Vec<CompressedTile>,
    packed_jobs: Vec<u8>,
}

struct PendingRemoteClipboardRead {
    mime_type: String,
    data: Vec<u8>,
}

struct LocalClipboardOffer {
    selection_id: SelectionId,
    mime_types: Vec<String>,
    data: Vec<u8>,
}

/// Maps `CursorShape` to its canonical `snake_case` identifier for the browser
/// CSS cursor table.
pub fn cursor_shape_name(shape: CursorShape) -> &'static str {
    match shape {
        CursorShape::Default => "default",
        CursorShape::ContextMenu => "context_menu",
        CursorShape::Help => "help",
        CursorShape::Pointer => "pointer",
        CursorShape::Progress => "progress",
        CursorShape::Wait => "wait",
        CursorShape::Cell => "cell",
        CursorShape::Crosshair => "crosshair",
        CursorShape::Text => "text",
        CursorShape::VerticalText => "vertical_text",
        CursorShape::Alias => "alias",
        CursorShape::Copy => "copy",
        CursorShape::Move => "move",
        CursorShape::NoDrop => "no_drop",
        CursorShape::NotAllowed => "not_allowed",
        CursorShape::Grab => "grab",
        CursorShape::Grabbing => "grabbing",
        CursorShape::EResize => "e_resize",
        CursorShape::NResize => "n_resize",
        CursorShape::NeResize => "ne_resize",
        CursorShape::NwResize => "nw_resize",
        CursorShape::SResize => "s_resize",
        CursorShape::SeResize => "se_resize",
        CursorShape::SwResize => "sw_resize",
        CursorShape::WResize => "w_resize",
        CursorShape::EwResize => "ew_resize",
        CursorShape::NsResize => "ns_resize",
        CursorShape::NeswResize => "nesw_resize",
        CursorShape::NwseResize => "nwse_resize",
        CursorShape::ColResize => "col_resize",
        CursorShape::RowResize => "row_resize",
        CursorShape::AllScroll => "all_scroll",
        CursorShape::ZoomIn => "zoom_in",
        CursorShape::ZoomOut => "zoom_out",
        CursorShape::DndAsk => "dnd_ask",
        CursorShape::AllResize => "all_resize",
    }
}

fn parse_u64_id(raw: &str, label: &str) -> Result<u64> {
    raw.parse::<u64>()
        .with_context(|| format!("Invalid {label} u64 value {raw:?}."))
}

fn pick_preferred_clipboard_mime(mime_types: &[String]) -> Option<String> {
    const PREFERRED: &[&str] = &[
        "text/plain;charset=utf-8",
        "text/plain",
        "UTF8_STRING",
        "image/png",
    ];
    for &wanted in PREFERRED {
        if let Some(found) = mime_types.iter().find(|m| m.eq_ignore_ascii_case(wanted)) {
            return Some(found.clone());
        }
    }
    None
}

fn virtual_output_info(width: u32, height: u32, scale_factor: f64) -> OutputInfo {
    let clamped_scale = if scale_factor.is_finite() && scale_factor >= 1.0 {
        scale_factor.round().clamp(1.0, 4.0) as i32
    } else {
        1
    };
    let logical_w = (width.max(1) as i32).max(1);
    let logical_h = (height.max(1) as i32).max(1);
    let phys_w = logical_w.saturating_mul(clamped_scale);
    let phys_h = logical_h.saturating_mul(clamped_scale);
    OutputInfo {
        id: VIRTUAL_OUTPUT_ID,
        model: "Browser".to_string(),
        make: "wprs-web".to_string(),
        location: Point { x: 0, y: 0 },
        physical_size: Size {
            w: (logical_w * 254 / 960).max(1),
            h: (logical_h * 254 / 960).max(1),
        },
        subpixel: Subpixel::HorizontalRgb,
        transform: Transform::Normal,
        scale_factor: clamped_scale,
        mode: Mode {
            dimensions: Size {
                w: phys_w,
                h: phys_h,
            },
            refresh_rate: 60_000,
            current: true,
            preferred: true,
        },
        logical_position: Some(Point { x: 0, y: 0 }),
        logical_size: Some(Size {
            w: logical_w,
            h: logical_h,
        }),
        name: Some("WEB-1".to_string()),
        description: Some("wprs Browser Display".to_string()),
    }
}

fn fractional_scale_120(scale_factor: f64) -> u32 {
    if !scale_factor.is_finite() || scale_factor <= 0.0 {
        return FRACTIONAL_SCALE_DENOMINATOR;
    }
    (scale_factor * f64::from(FRACTIONAL_SCALE_DENOMINATOR))
        .round()
        .clamp(60.0, 960.0) as u32
}

/// Core stateful browser client handling protocol I/O, tile decoding, cache
/// lockstep, surface compositing state, input routing, and clipboard sync.
pub struct WebClient {
    config: WebClientConfig,
    reader: WireReader,
    writer: WireWriter,
    decompressor: ShardingDecompressor,
    tile_cache: ClientTileCache,
    tile_cache_config: TileCacheConfig,
    surfaces: SurfaceStore,
    actions: VecDeque<ClientAction>,
    handshake_accepted: bool,
    output_advertised: bool,
    next_serial: u32,
    next_job_id: u64,
    next_video_payload_id: u64,
    next_selection_id: u64,
    next_transfer_id: u64,
    hovered_surface: Option<WlSurfaceId>,
    keyboard_focused_surface: Option<WlSurfaceId>,
    fullscreen_active: bool,
    local_clipboard: Option<LocalClipboardOffer>,
    pending_remote_reads: BTreeMap<TransferId, PendingRemoteClipboardRead>,
    last_remote_clipboard: Option<(String, Vec<u8>)>,
    latest_clipboard_bytes: Vec<u8>,
    video_payloads: BTreeMap<u64, Vec<u8>>,
    pending_parallel: Option<PendingParallelFrame>,
    tile_cache_session_id: [u8; 16],
    last_cache_seq: u64,
}

impl WebClient {
    /// Creates a new [`WebClient`] configured by `config`.
    pub fn new(config: WebClientConfig) -> Result<Self> {
        if config.video_only && !config.av1_supported {
            bail!("Invalid WebClientConfig: video_only requires av1_supported to be true.");
        }
        let l2_bytes = (config.tile_cache_l2_mib as usize).saturating_mul(1024 * 1024);
        let l1_bytes = (config.tile_cache_l1_mib as usize).saturating_mul(1024 * 1024);
        let tile_cache_config = TileCacheConfig::from_l2_bytes(l2_bytes);
        let tile_cache = ClientTileCache::with_budgets(l1_bytes, tile_cache_config);
        let decompressor = ShardingDecompressor::new_pure_rust(NonZeroUsize::MIN)
            .context("Failed to initialize pure-Rust ShardingDecompressor.")?;

        Ok(Self {
            config,
            reader: WireReader::new(),
            writer: WireWriter::new(),
            decompressor,
            tile_cache,
            tile_cache_config,
            surfaces: SurfaceStore::new(),
            actions: VecDeque::new(),
            handshake_accepted: false,
            output_advertised: false,
            next_serial: 1,
            next_job_id: 1,
            next_video_payload_id: 1,
            next_selection_id: 1,
            next_transfer_id: 1,
            hovered_surface: None,
            keyboard_focused_surface: None,
            fullscreen_active: false,
            local_clipboard: None,
            pending_remote_reads: BTreeMap::new(),
            last_remote_clipboard: None,
            latest_clipboard_bytes: Vec::new(),
            video_payloads: BTreeMap::new(),
            pending_parallel: None,
            tile_cache_session_id: [0u8; 16],
            last_cache_seq: 0,
        })
    }

    fn alloc_serial(&mut self) -> u32 {
        let s = self.next_serial;
        self.next_serial = self.next_serial.wrapping_add(1).max(1);
        s
    }

    /// Queues the initial `wprs-proto` [`ClientHandshake`].
    pub fn start_handshake(&mut self) -> Result<()> {
        let supported_video_codecs = if self.config.av1_supported {
            vec![VideoCodec::Av1]
        } else {
            Vec::new()
        };
        let handshake = ClientHandshake::new(
            self.config.force,
            false,
            serialization_version(),
            TileCacheResumeToken::NONE,
            self.tile_cache_config,
            supported_video_codecs,
        )
        .with_video_only(self.config.video_only);
        self.writer.write_client_handshake(&handshake)
    }

    /// Feeds raw binary WebSocket bytes into the incremental wire parser and
    /// processes all complete messages.
    pub fn feed_bytes(&mut self, bytes: &[u8]) -> Result<()> {
        self.reader.push_bytes(bytes)?;
        while self.pending_parallel.is_none() {
            let Some(item) = self.reader.next_item()? else {
                break;
            };
            self.handle_wire_item(item)?;
        }
        Ok(())
    }

    /// Drains all queued outbound wire bytes ready to send on `/ws`.
    pub fn take_outbound(&mut self) -> Vec<u8> {
        self.writer.take_outbound()
    }

    /// Pops the next queued [`ClientAction`] for the browser UI / renderer.
    pub fn poll_action(&mut self) -> Option<ClientAction> {
        self.actions.pop_front()
    }

    /// Returns a zero-copy slice of a surface's tightly packed BGRA8 pixels.
    pub fn surface_pixels(&self, client_id: u64, surface_id: u64) -> Option<&[u8]> {
        let key = SurfaceKey {
            client_id,
            surface_id,
        };
        let surf = self.surfaces.get(key)?;
        (!surf.pixels.is_empty()).then_some(surf.pixels.as_slice())
    }

    /// Returns a zero-copy slice of the current custom cursor surface pixels.
    pub fn cursor_pixels(&self) -> Option<&[u8]> {
        self.surfaces
            .active_cursor_surface_pixels()
            .map(|(_, _, _, px)| px)
    }

    /// Returns a zero-copy slice of a retained `VideoFrame` AV1 OBU payload.
    pub fn video_payload(&self, payload_id: u64) -> Option<&[u8]> {
        self.video_payloads.get(&payload_id).map(Vec::as_slice)
    }

    /// Releases a retained `VideoFrame` payload once JS has constructed its
    /// `EncodedVideoChunk`.
    pub fn release_video_payload(&mut self, payload_id: u64) {
        self.video_payloads.remove(&payload_id);
    }

    /// Returns the most recently received remote clipboard payload bytes.
    pub fn latest_clipboard_bytes(&self) -> &[u8] {
        &self.latest_clipboard_bytes
    }

    /// Returns the packed binary tile-job buffer for the currently pending
    /// parallel Web Worker decode frame, if any.
    pub fn pending_parallel_jobs(&self) -> Option<&[u8]> {
        self.pending_parallel
            .as_ref()
            .map(|p| p.packed_jobs.as_slice())
    }

    /// Completes a pending parallel Web Worker decode frame by blitting the
    /// worker-decoded BGRA tiles into the surface buffer, resolving any
    /// `CacheHit` + `CachePut` lockstep S3-FIFO state on the main thread,
    /// queueing `Event::FrameAck`, and emitting `SurfaceFrameReady`.
    pub fn finish_parallel_frame(&mut self, job_id: u64, decoded_batch: &[u8]) -> Result<()> {
        let Some(pending) = self.pending_parallel.take() else {
            bail!("No parallel tile decode frame is pending.");
        };
        if pending.job_id != job_id {
            self.pending_parallel = Some(pending);
            bail!("Parallel frame job_id mismatch.");
        }

        let header = pending.header;
        let tiles = pending.tiles;
        let key = SurfaceKey {
            client_id: header.client,
            surface_id: header.surface,
        };
        let width = header.metadata.width as u32;
        let height = header.metadata.height as u32;
        let stride = (width as usize) * 4;

        let decode_res = (|| -> Result<()> {
            let surf = self.surfaces.ensure_surface(key);
            let actual_stride = surf.ensure_pixel_buffer(header.metadata)?;
            assert_eq!(actual_stride, stride);
            if !header.copy_rects.is_empty() {
                apply_copy_rects_in_place(&mut surf.pixels, stride, &header.copy_rects);
            }
            blit_decoded_tile_batch(
                decoded_batch,
                &header.tile_rects,
                &mut surf.pixels,
                width,
                height,
                stride,
            )?;
            resolve_cache_hits_and_commit_with_stride(
                &header,
                &tiles,
                &mut self.decompressor,
                &mut surf.pixels,
                stride,
                &mut self.tile_cache,
            )
            .context("Failed to resolve CacheHit/CachePut lockstep after worker decode.")?;
            Ok(())
        })();

        if let Err(err) = decode_res {
            self.writer.write_event(&Event::Surface(SurfaceEvent {
                surface_id: key.surface(),
                payload: SurfaceEventPayload::BufferResyncRequested,
            }))?;
            self.writer.write_event(&Event::FrameAck {
                seq: header.frame_seq,
            })?;
            return Err(err);
        }

        self.finalize_decoded_raw_buffer(&header)?;

        // Resume draining any additional wire frames that arrived while the
        // parallel worker batch was running.
        while self.pending_parallel.is_none() {
            let Some(item) = self.reader.next_item()? else {
                break;
            };
            self.handle_wire_item(item)?;
        }
        Ok(())
    }

    /// Publishes browser clipboard bytes (`text/plain;charset=utf-8` or
    /// `image/png`) to `wprsd`, suppressing echo loops if identical to the last
    /// clipboard payload received from `wprsd`.
    pub fn publish_clipboard(&mut self, mime_type: &str, data: Vec<u8>) -> Result<bool> {
        if !self.handshake_accepted || data.is_empty() || data.len() > MAX_CLIPBOARD_BYTES {
            return Ok(false);
        }
        if let Some((last_mime, last_data)) = &self.last_remote_clipboard
            && last_mime.eq_ignore_ascii_case(mime_type)
            && *last_data == data
        {
            return Ok(false);
        }
        if let Some(existing) = &self.local_clipboard
            && existing
                .mime_types
                .iter()
                .any(|m| m.eq_ignore_ascii_case(mime_type))
            && existing.data == data
        {
            return Ok(false);
        }

        let mime_types = if mime_type.starts_with("text/plain") {
            vec![
                "text/plain;charset=utf-8".to_string(),
                "text/plain".to_string(),
                "UTF8_STRING".to_string(),
            ]
        } else {
            vec![mime_type.to_string()]
        };

        let selection_id = SelectionId(self.next_selection_id);
        self.next_selection_id += 1;
        self.local_clipboard = Some(LocalClipboardOffer {
            selection_id,
            mime_types: mime_types.clone(),
            data,
        });
        self.writer
            .write_event(&Event::Selection(SelectionMessage::Offer {
                kind: SelectionKind::Clipboard,
                selection_id,
                serial: None,
                mime_types,
            }))?;
        Ok(true)
    }

    /// Processes a UI/input event from the browser and queues corresponding
    /// `wprs-proto` [`Event`]s.
    pub fn push_input(&mut self, input: ClientInput) -> Result<()> {
        match input {
            ClientInput::ViewportResize {
                width,
                height,
                scale_factor,
            } => {
                self.config.viewport_width = width.max(1);
                self.config.viewport_height = height.max(1);
                self.config.scale_factor = scale_factor;
                if !self.handshake_accepted {
                    return Ok(());
                }
                let info = virtual_output_info(
                    self.config.viewport_width,
                    self.config.viewport_height,
                    self.config.scale_factor,
                );
                if self.output_advertised {
                    self.writer
                        .write_event(&Event::Output(OutputEvent::Update(info)))?;
                } else {
                    self.output_advertised = true;
                    self.writer
                        .write_event(&Event::Output(OutputEvent::New(info)))?;
                }
                let scale120 = fractional_scale_120(self.config.scale_factor);
                if let Some(active) = self.surfaces.active_toplevel() {
                    self.writer.write_event(&Event::Surface(SurfaceEvent {
                        surface_id: active.surface(),
                        payload: SurfaceEventPayload::PreferredFractionalScale(scale120),
                    }))?;
                    self.send_toplevel_configure(active, true)?;
                }
            },
            ClientInput::ActivateToplevel {
                client_id,
                surface_id,
            } => {
                let key = SurfaceKey {
                    client_id: parse_u64_id(&client_id, "client_id")?,
                    surface_id: parse_u64_id(&surface_id, "surface_id")?,
                };
                let prev = self.surfaces.active_toplevel();
                if self.surfaces.set_active_toplevel(key) {
                    if self.handshake_accepted {
                        if let Some(old_key) = prev
                            && old_key != key
                        {
                            self.send_toplevel_configure(old_key, false)?;
                        }
                        self.send_toplevel_configure(key, true)?;
                        self.ensure_keyboard_focus(Some(key.surface()))?;
                    }
                    self.emit_scene_changed();
                }
            },
            ClientInput::CloseToplevel {
                client_id: _,
                surface_id,
            } => {
                if !self.handshake_accepted {
                    return Ok(());
                }
                let sid = WlSurfaceId(parse_u64_id(&surface_id, "surface_id")?);
                self.writer
                    .write_event(&Event::Toplevel(ToplevelEvent::Close(ToplevelClose {
                        surface_id: sid,
                    })))?;
            },
            ClientInput::SetFullscreen { fullscreen } => {
                self.fullscreen_active = fullscreen;
                if self.handshake_accepted
                    && let Some(active) = self.surfaces.active_toplevel()
                {
                    self.send_toplevel_configure(active, true)?;
                }
            },
            ClientInput::PointerMotion { x, y } => {
                if !self.handshake_accepted || !x.is_finite() || !y.is_finite() {
                    return Ok(());
                }
                let Some((target, lx, ly, _)) = self.surfaces.hit_test(x, y) else {
                    return Ok(());
                };
                let mut frame = Vec::new();
                self.append_pointer_enter_leave(&mut frame, Some(target), Point { x: lx, y: ly });
                frame.push(PointerEvent {
                    surface_id: target,
                    position: Point { x: lx, y: ly },
                    kind: PointerEventKind::Motion,
                });
                self.writer.write_event(&Event::PointerFrame(frame))?;
            },
            ClientInput::PointerLeave => {
                if !self.handshake_accepted {
                    return Ok(());
                }
                let mut frame = Vec::new();
                self.append_pointer_enter_leave(&mut frame, None, Point { x: 0.0, y: 0.0 });
                if !frame.is_empty() {
                    self.writer.write_event(&Event::PointerFrame(frame))?;
                }
            },
            ClientInput::PointerButton {
                x,
                y,
                button,
                pressed,
            } => {
                if !self.handshake_accepted || !x.is_finite() || !y.is_finite() {
                    return Ok(());
                }
                let Some((target, lx, ly, is_popup)) = self.surfaces.hit_test(x, y) else {
                    return Ok(());
                };
                if pressed && !is_popup {
                    for popup_id in self.surfaces.active_popup_ids() {
                        self.writer
                            .write_event(&Event::Popup(PopupEvent::Done(popup_id)))?;
                    }
                    if let Some(active) = self.surfaces.active_toplevel() {
                        self.ensure_keyboard_focus(Some(active.surface()))?;
                    }
                }
                let mut frame = Vec::new();
                self.append_pointer_enter_leave(&mut frame, Some(target), Point { x: lx, y: ly });
                let serial = self.alloc_serial();
                let kind = if pressed {
                    PointerEventKind::Press { button, serial }
                } else {
                    PointerEventKind::Release { button, serial }
                };
                frame.push(PointerEvent {
                    surface_id: target,
                    position: Point { x: lx, y: ly },
                    kind,
                });
                self.writer.write_event(&Event::PointerFrame(frame))?;
            },
            ClientInput::PointerAxis {
                x,
                y,
                dx,
                dy,
                v120_x,
                v120_y,
                discrete,
            } => {
                if !self.handshake_accepted
                    || !x.is_finite()
                    || !y.is_finite()
                    || !dx.is_finite()
                    || !dy.is_finite()
                {
                    return Ok(());
                }
                let Some((target, lx, ly, _)) = self.surfaces.hit_test(x, y) else {
                    return Ok(());
                };
                let mut frame = Vec::new();
                self.append_pointer_enter_leave(&mut frame, Some(target), Point { x: lx, y: ly });
                frame.push(PointerEvent {
                    surface_id: target,
                    position: Point { x: lx, y: ly },
                    kind: PointerEventKind::Axis {
                        horizontal: AxisScroll {
                            absolute: dx,
                            v120: if discrete { v120_x } else { 0 },
                            relative_direction: AxisRelativeDirection::Identical,
                            stop: false,
                        },
                        vertical: AxisScroll {
                            absolute: dy,
                            v120: if discrete { v120_y } else { 0 },
                            relative_direction: AxisRelativeDirection::Identical,
                            stop: false,
                        },
                        source: Some(if discrete {
                            AxisSource::Wheel
                        } else {
                            AxisSource::Continuous
                        }),
                    },
                });
                self.writer.write_event(&Event::PointerFrame(frame))?;
            },
            ClientInput::PointerRelativeMotion {
                utime_us,
                dx,
                dy,
                dx_unaccel,
                dy_unaccel,
            } => {
                if !self.handshake_accepted {
                    return Ok(());
                }
                let utime = parse_u64_id(&utime_us, "utime_us")?;
                let ev = PointerRelativeMotionEvent {
                    utime,
                    dx,
                    dy,
                    dx_unaccel,
                    dy_unaccel,
                };
                if ev.has_finite_floats() {
                    if self.hovered_surface.is_none()
                        && let Some(active) = self.surfaces.active_toplevel()
                    {
                        let mut frame = Vec::new();
                        self.append_pointer_enter_leave(
                            &mut frame,
                            Some(active.surface()),
                            Point { x: 0.0, y: 0.0 },
                        );
                        self.writer.write_event(&Event::PointerFrame(frame))?;
                    }
                    self.writer.write_event(&Event::PointerRelativeMotion(ev))?;
                }
            },
            ClientInput::KeyboardKey { evdev_code, state } => {
                if !self.handshake_accepted {
                    return Ok(());
                }
                let key_state = match state.as_str() {
                    "pressed" => KeyState::Pressed,
                    "released" => KeyState::Released,
                    "repeated" => KeyState::Repeated,
                    other => bail!("Unknown keyboard key state {other:?}."),
                };
                if let Some(active) = self.surfaces.active_toplevel() {
                    self.ensure_keyboard_focus(Some(active.surface()))?;
                }
                let serial = self.alloc_serial();
                self.writer
                    .write_event(&Event::KeyboardEvent(KeyboardEvent::Key(KeyInner {
                        serial,
                        raw_code: evdev_code,
                        state: key_state,
                    })))?;
            },
            ClientInput::KeyboardModifiers {
                depressed,
                latched,
                locked,
                layout_index,
            } => {
                if !self.handshake_accepted {
                    return Ok(());
                }
                let serial = self.alloc_serial();
                self.writer
                    .write_event(&Event::KeyboardEvent(KeyboardEvent::Modifiers {
                        serial,
                        raw_modifiers: RawModifiers {
                            depressed,
                            latched,
                            locked,
                        },
                        layout_index,
                    }))?;
            },
            ClientInput::KeyboardFocus { focused } => {
                if !self.handshake_accepted {
                    return Ok(());
                }
                let target = if focused {
                    self.surfaces.active_toplevel().map(SurfaceKey::surface)
                } else {
                    None
                };
                self.ensure_keyboard_focus(target)?;
            },
            ClientInput::Heartbeat { seq } => {
                if !self.handshake_accepted {
                    return Ok(());
                }
                let seq = parse_u64_id(&seq, "heartbeat seq")?;
                self.writer.write_event(&Event::Heartbeat { seq })?;
            },
            ClientInput::FrameAck { seq } => {
                if !self.handshake_accepted {
                    return Ok(());
                }
                let seq = parse_u64_id(&seq, "frame_ack seq")?;
                self.writer.write_event(&Event::FrameAck { seq })?;
            },
            ClientInput::RequestResync {
                client_id: _,
                surface_id,
            } => {
                if !self.handshake_accepted {
                    return Ok(());
                }
                let sid = WlSurfaceId(parse_u64_id(&surface_id, "surface_id")?);
                self.writer.write_event(&Event::Surface(SurfaceEvent {
                    surface_id: sid,
                    payload: SurfaceEventPayload::BufferResyncRequested,
                }))?;
            },
        }
        Ok(())
    }

    fn append_pointer_enter_leave(
        &mut self,
        frame: &mut Vec<PointerEvent>,
        target: Option<WlSurfaceId>,
        position: Point<f64>,
    ) {
        if self.hovered_surface == target {
            return;
        }
        if let Some(prev) = self.hovered_surface {
            let serial = self.alloc_serial();
            frame.push(PointerEvent {
                surface_id: prev,
                position: Point { x: 0.0, y: 0.0 },
                kind: PointerEventKind::Leave { serial },
            });
        }
        if let Some(next) = target {
            let serial = self.alloc_serial();
            frame.push(PointerEvent {
                surface_id: next,
                position,
                kind: PointerEventKind::Enter { serial },
            });
        }
        self.hovered_surface = target;
    }

    fn ensure_keyboard_focus(&mut self, target: Option<WlSurfaceId>) -> Result<()> {
        if self.keyboard_focused_surface == target {
            return Ok(());
        }
        if self.keyboard_focused_surface.is_some() {
            let serial = self.alloc_serial();
            self.writer
                .write_event(&Event::KeyboardEvent(KeyboardEvent::Leave { serial }))?;
        }
        if let Some(surface_id) = target {
            let serial = self.alloc_serial();
            self.writer
                .write_event(&Event::KeyboardEvent(KeyboardEvent::Enter {
                    serial,
                    surface_id,
                    keycodes: Vec::new(),
                    keysyms: Vec::new(),
                }))?;
        }
        self.keyboard_focused_surface = target;
        Ok(())
    }

    fn send_toplevel_configure(&mut self, key: SurfaceKey, activated: bool) -> Result<()> {
        let w = NonZeroU32::new(self.config.viewport_width.max(1));
        let h = NonZeroU32::new(self.config.viewport_height.max(1));
        let mut state = WindowState::EMPTY;
        if activated {
            state = state | WindowState::ACTIVATED;
        }
        if self.fullscreen_active {
            state = state | WindowState::FULLSCREEN;
        } else if let Some(WebRole::Toplevel(tl)) =
            self.surfaces.get(key).and_then(|s| s.role.as_ref())
        {
            if tl.fullscreen {
                state = state | WindowState::FULLSCREEN;
            }
            if tl.maximized {
                state = state | WindowState::MAXIMIZED;
            }
        }
        self.writer
            .write_event(&Event::Toplevel(ToplevelEvent::Configure(
                ToplevelConfigure {
                    surface_id: key.surface(),
                    new_size: Size { w, h },
                    suggested_bounds: Some(Size {
                        w: self.config.viewport_width.max(1),
                        h: self.config.viewport_height.max(1),
                    }),
                    decoration_mode: DecorationMode::Server,
                    state,
                    session_restored: false,
                },
            )))
    }

    fn emit_scene_changed(&mut self) {
        self.actions.push_back(ClientAction::SceneChanged {
            toplevels: self.surfaces.toplevel_summaries(),
            layers: self.surfaces.composite_layers(),
        });
    }

    fn emit_cursor_action(&mut self) {
        let Some(cursor) = self.surfaces.current_cursor() else {
            return;
        };
        let action = match cursor.status {
            CursorImageStatus::Hidden => CursorAction::Hidden,
            CursorImageStatus::Named(shape) => CursorAction::Named {
                shape: cursor_shape_name(shape).to_string(),
            },
            CursorImageStatus::Surface { .. } => {
                let Some((width, height, hotspot, _)) =
                    self.surfaces.active_cursor_surface_pixels()
                else {
                    return;
                };
                CursorAction::Surface {
                    width,
                    height,
                    hotspot_x: hotspot.x,
                    hotspot_y: hotspot.y,
                }
            },
        };
        self.actions
            .push_back(ClientAction::CursorChanged { cursor: action });
    }

    fn handle_wire_item(&mut self, item: WireItem) -> Result<()> {
        match item {
            WireItem::Handshake(reply) => self.handle_handshake_reply(reply),
            WireItem::Displaced => {
                self.actions.push_back(ClientAction::Displaced);
                Ok(())
            },
            WireItem::Request(req) => self.handle_request(req),
            WireItem::RawBuffer { header, tiles } => self.handle_raw_buffer(header, tiles),
            WireItem::VideoFrame(frame) => self.handle_video_frame(frame),
        }
    }

    fn handle_handshake_reply(&mut self, reply: ServerHandshake) -> Result<()> {
        match reply.status {
            HandshakeStatus::Accepted => {
                self.handshake_accepted = true;
                self.output_advertised = true;
                let info = virtual_output_info(
                    self.config.viewport_width,
                    self.config.viewport_height,
                    self.config.scale_factor,
                );
                self.writer
                    .write_event(&Event::Output(OutputEvent::New(info)))?;
                self.writer
                    .write_event(&Event::Output(OutputEvent::SyncComplete))?;
                self.actions.push_back(ClientAction::HandshakeAccepted {
                    server_version: reply.server_version,
                });
            },
            HandshakeStatus::AlreadyConnected => {
                self.actions.push_back(ClientAction::HandshakeRejected {
                    status: "already_connected".to_string(),
                    server_version: reply.server_version,
                    client_version: serialization_version().to_string(),
                });
            },
            HandshakeStatus::VersionMismatch => {
                self.actions.push_back(ClientAction::HandshakeRejected {
                    status: "version_mismatch".to_string(),
                    server_version: reply.server_version,
                    client_version: serialization_version().to_string(),
                });
            },
        }
        Ok(())
    }

    fn handle_request(&mut self, req: Request) -> Result<()> {
        match req {
            Request::Capabilities(caps) => {
                self.tile_cache_session_id = caps.tile_cache_session_id;
                if !caps.tile_cache_resumed {
                    self.last_cache_seq = 0;
                    self.tile_cache = ClientTileCache::with_budgets(
                        (self.config.tile_cache_l1_mib as usize).saturating_mul(1024 * 1024),
                        self.tile_cache_config,
                    );
                }
                let codecs = caps
                    .supported_video_codecs
                    .iter()
                    .map(|c| match c {
                        VideoCodec::Av1 => "av1".to_string(),
                    })
                    .collect();
                self.actions.push_back(ClientAction::Capabilities {
                    xwayland: caps.xwayland,
                    tile_cache_resumed: caps.tile_cache_resumed,
                    supported_video_codecs: codecs,
                });
            },
            Request::Surface(sreq) => match sreq.payload {
                SurfaceRequestPayload::Commit(state) => {
                    let key = SurfaceKey::from_client_surface(sreq.surface);
                    let outcome = self.surfaces.apply_commit(
                        sreq.surface,
                        state,
                        self.config.viewport_width,
                        self.config.viewport_height,
                    );
                    if outcome.needs_initial_toplevel_configure {
                        self.writer.write_event(&Event::Surface(SurfaceEvent {
                            surface_id: key.surface(),
                            payload: SurfaceEventPayload::OutputsChanged(vec![Output {
                                id: VIRTUAL_OUTPUT_ID,
                            }]),
                        }))?;
                        self.writer.write_event(&Event::Surface(SurfaceEvent {
                            surface_id: key.surface(),
                            payload: SurfaceEventPayload::PreferredFractionalScale(
                                fractional_scale_120(self.config.scale_factor),
                            ),
                        }))?;
                        let is_active = self.surfaces.active_toplevel() == Some(key);
                        self.send_toplevel_configure(key, is_active)?;
                        if is_active {
                            self.ensure_keyboard_focus(Some(key.surface()))?;
                        }
                    }
                    if let Some(popup_cfg) = outcome.popup_configure {
                        self.writer
                            .write_event(&Event::Popup(PopupEvent::Configure(popup_cfg)))?;
                    }
                    if outcome.single_pixel_updated
                        && let Some(surf) = self.surfaces.get(key)
                        && let Some(meta) = surf.buffer_metadata
                    {
                        self.actions.push_back(ClientAction::SurfaceFrameReady {
                            client_id: key.client_id.to_string(),
                            surface_id: key.surface_id.to_string(),
                            frame_seq: "0".to_string(),
                            width: meta.width as u32,
                            height: meta.height as u32,
                            stride: meta.stride as u32,
                            opaque: meta.format == BufferFormat::Xrgb8888,
                            incremental: false,
                            copy_rects: Vec::new(),
                            dirty_rects: vec![ActionTileRect {
                                x: 0,
                                y: 0,
                                w: meta.width as u32,
                                h: meta.height as u32,
                            }],
                        });
                        if self.is_active_cursor_surface(key) {
                            self.emit_cursor_action();
                        }
                    }
                    if outcome.unmapped {
                        self.actions.push_back(ClientAction::SurfaceRemoved {
                            client_id: key.client_id.to_string(),
                            surface_id: key.surface_id.to_string(),
                        });
                    }
                    if outcome.scene_changed {
                        self.emit_scene_changed();
                    }
                },
                SurfaceRequestPayload::Destroyed => {
                    let key = SurfaceKey::from_client_surface(sreq.surface);
                    if self.hovered_surface == Some(key.surface()) {
                        self.hovered_surface = None;
                    }
                    if self.keyboard_focused_surface == Some(key.surface()) {
                        self.keyboard_focused_surface = None;
                    }
                    if self.surfaces.destroy_surface(key) {
                        self.actions.push_back(ClientAction::SurfaceRemoved {
                            client_id: key.client_id.to_string(),
                            surface_id: key.surface_id.to_string(),
                        });
                        self.emit_scene_changed();
                    }
                },
            },
            Request::Toplevel(treq) => {
                let key = SurfaceKey::from_client_surface(treq.surface);
                let (scene_changed, needs_reconfigure) = self
                    .surfaces
                    .apply_toplevel_request(treq.surface, &treq.payload);
                if matches!(treq.payload, ToplevelRequestPayload::Destroyed) && scene_changed {
                    self.actions.push_back(ClientAction::SurfaceRemoved {
                        client_id: key.client_id.to_string(),
                        surface_id: key.surface_id.to_string(),
                    });
                }
                if needs_reconfigure {
                    let active = self.surfaces.active_toplevel() == Some(key);
                    self.send_toplevel_configure(key, active)?;
                }
                if scene_changed {
                    self.emit_scene_changed();
                }
            },
            Request::Popup(preq) => {
                if matches!(preq.payload, PopupRequestPayload::Destroyed) {
                    let key = SurfaceKey::from_client_surface(preq.surface);
                    if self.surfaces.destroy_surface(key) {
                        self.actions.push_back(ClientAction::SurfaceRemoved {
                            client_id: key.client_id.to_string(),
                            surface_id: key.surface_id.to_string(),
                        });
                        self.emit_scene_changed();
                    }
                }
            },
            Request::CursorImage(img) => {
                if self.surfaces.update_cursor(img) {
                    self.emit_cursor_action();
                }
            },
            Request::Selection(sel) => self.handle_selection_request(sel)?,
            Request::InitialSyncComplete => {
                self.actions.push_back(ClientAction::InitialSyncComplete {
                    toplevel_count: self.surfaces.mapped_toplevel_count(),
                });
                self.emit_scene_changed();
            },
            Request::ClientDisconnected(cid) => {
                let removed = self.surfaces.destroy_client(cid);
                for key in removed {
                    if self.hovered_surface == Some(key.surface()) {
                        self.hovered_surface = None;
                    }
                    if self.keyboard_focused_surface == Some(key.surface()) {
                        self.keyboard_focused_surface = None;
                    }
                    self.actions.push_back(ClientAction::SurfaceRemoved {
                        client_id: key.client_id.to_string(),
                        surface_id: key.surface_id.to_string(),
                    });
                }
                self.emit_scene_changed();
            },
            Request::HeartbeatAck { seq } => {
                self.actions.push_back(ClientAction::HeartbeatAck {
                    seq: seq.to_string(),
                });
            },
            Request::SystemBell(_) => {
                self.actions.push_back(ClientAction::SystemBell);
            },
            Request::OpenUrl(req) => {
                self.writer
                    .write_event(&Event::OpenUrlResult(OpenUrlResult {
                        request_id: req.request_id,
                        error: Some("URL forwarding is disabled in browser client.".to_string()),
                    }))?;
            },
            Request::Data(_)
            | Request::Activation(_)
            | Request::PointerConstraint(_)
            | Request::PointerWarp(_)
            | Request::TextInput(_)
            | Request::IdleInhibit(_)
            | Request::IdleNotify(_)
            | Request::KeyboardShortcutsInhibit(_)
            | Request::Tablet(_)
            | Request::RemoveAppSessionKeys(_)
            | Request::ActiveAppSessionKeys(_)
            | Request::LocalShmPoolResize { .. }
            | Request::LocalDmabufDestroyBuffer { .. }
            | Request::LocalDmabufDestroyTimeline { .. }
            | Request::LoopbackData { .. }
            | Request::LoopbackClose { .. }
            | Request::ServerInfo { .. }
            | Request::SetLogLevelResult { .. } => {},
        }
        Ok(())
    }

    fn handle_selection_request(&mut self, msg: SelectionMessage) -> Result<()> {
        match msg {
            SelectionMessage::Offer {
                kind,
                selection_id,
                serial: _,
                mime_types,
            } => {
                if kind != SelectionKind::Clipboard {
                    return Ok(());
                }
                let Some(mime_type) = pick_preferred_clipboard_mime(&mime_types) else {
                    return Ok(());
                };
                let transfer_id = TransferId(self.next_transfer_id);
                self.next_transfer_id += 1;
                self.pending_remote_reads.insert(
                    transfer_id,
                    PendingRemoteClipboardRead {
                        mime_type: mime_type.clone(),
                        data: Vec::new(),
                    },
                );
                self.writer
                    .write_event(&Event::Selection(SelectionMessage::Read {
                        kind,
                        selection_id,
                        transfer_id,
                        mime_type,
                    }))?;
            },
            SelectionMessage::Read {
                kind,
                selection_id,
                transfer_id,
                mime_type,
            } => {
                let matching_data = self
                    .local_clipboard
                    .as_ref()
                    .filter(|offer| {
                        kind == SelectionKind::Clipboard
                            && offer.selection_id == selection_id
                            && offer
                                .mime_types
                                .iter()
                                .any(|m| m.eq_ignore_ascii_case(&mime_type))
                    })
                    .map(|offer| offer.data.clone());

                let Some(data) = matching_data else {
                    self.writer
                        .write_event(&Event::Selection(SelectionMessage::Data {
                            transfer_id,
                            chunk: DataToTransfer::empty_eof(),
                        }))?;
                    return Ok(());
                };

                if data.is_empty() {
                    self.writer
                        .write_event(&Event::Selection(SelectionMessage::Data {
                            transfer_id,
                            chunk: DataToTransfer::empty_eof(),
                        }))?;
                    return Ok(());
                }

                let chunks: Vec<&[u8]> = data.chunks(DATA_TRANSFER_CHUNK_BYTES).collect();
                let last_idx = chunks.len() - 1;
                for (i, chunk) in chunks.into_iter().enumerate() {
                    self.writer
                        .write_event(&Event::Selection(SelectionMessage::Data {
                            transfer_id,
                            chunk: DataToTransfer::chunk(chunk.to_vec(), i == last_idx),
                        }))?;
                }
            },
            SelectionMessage::Data { transfer_id, chunk } => {
                let Some(pending) = self.pending_remote_reads.get_mut(&transfer_id) else {
                    return Ok(());
                };
                if pending.data.len().saturating_add(chunk.data.len()) > MAX_CLIPBOARD_BYTES {
                    self.pending_remote_reads.remove(&transfer_id);
                    return Ok(());
                }
                pending.data.extend_from_slice(&chunk.data);
                if chunk.eof {
                    let completed = self
                        .pending_remote_reads
                        .remove(&transfer_id)
                        .expect("transfer_id verified present");
                    if !completed.data.is_empty() {
                        let byte_len = completed.data.len();
                        let normalized_mime =
                            if completed.mime_type.eq_ignore_ascii_case("UTF8_STRING")
                                || completed.mime_type.eq_ignore_ascii_case("text/plain")
                            {
                                "text/plain;charset=utf-8".to_string()
                            } else {
                                completed.mime_type
                            };
                        self.last_remote_clipboard =
                            Some((normalized_mime.clone(), completed.data.clone()));
                        self.latest_clipboard_bytes = completed.data;
                        self.actions.push_back(ClientAction::ClipboardReceived {
                            mime_type: normalized_mime,
                            byte_len,
                        });
                    }
                }
            },
        }
        Ok(())
    }

    fn is_active_cursor_surface(&self, key: SurfaceKey) -> bool {
        matches!(
            self.surfaces.current_cursor().map(|c| c.status),
            Some(CursorImageStatus::Surface { client_surface, .. })
                if SurfaceKey::from_client_surface(client_surface) == key
        )
    }

    fn handle_raw_buffer(
        &mut self,
        header: RawBufferHeader,
        tiles: Vec<CompressedTile>,
    ) -> Result<()> {
        let key = SurfaceKey {
            client_id: header.client,
            surface_id: header.surface,
        };
        let is_incremental = header.incremental || !header.copy_rects.is_empty();
        let has_matching_prior = self
            .surfaces
            .get(key)
            .is_some_and(|s| s.matches_incremental(header.metadata));

        if is_incremental && !has_matching_prior {
            // Keep connection-wide S3-FIFO tile cache in exact lockstep even
            // when this surface needs a full keyframe resync.
            let _ = decompress_cache_puts_only_tiles(
                &header,
                &tiles,
                &mut self.decompressor,
                &mut self.tile_cache,
            );
            if header.cache_seq != 0 {
                self.last_cache_seq = header.cache_seq;
            }
            self.writer.write_event(&Event::Surface(SurfaceEvent {
                surface_id: key.surface(),
                payload: SurfaceEventPayload::BufferResyncRequested,
            }))?;
            self.writer.write_event(&Event::FrameAck {
                seq: header.frame_seq,
            })?;
            return Ok(());
        }

        let heavy_non_hit_tiles = tiles
            .iter()
            .filter(|t| is_worker_offload_candidate(t))
            .count();

        if self.config.parallel_workers && heavy_non_hit_tiles >= 2 {
            let (tile_count, packed_jobs) =
                pack_worker_tile_batch(&header.tile_rects, &tiles, header.metadata.format)?;
            let job_id = self.next_job_id;
            self.next_job_id += 1;
            let batch_len = packed_jobs.len();
            self.pending_parallel = Some(PendingParallelFrame {
                job_id,
                header,
                tiles,
                packed_jobs,
            });
            self.actions.push_back(ClientAction::DecodeTilesParallel {
                job_id: job_id.to_string(),
                tile_count,
                batch_len,
            });
            return Ok(());
        }

        let decode_res = (|| -> Result<()> {
            let surf = self.surfaces.ensure_surface(key);
            let stride = surf.ensure_pixel_buffer(header.metadata)?;
            if !header.copy_rects.is_empty() {
                apply_copy_rects_in_place(&mut surf.pixels, stride, &header.copy_rects);
            }
            decompress_and_unfilter_tiles_with_stride(
                &header,
                &tiles,
                &mut self.decompressor,
                &mut surf.pixels,
                stride,
                Some(&mut self.tile_cache),
            )
            .context("Failed to decode speshka tile frame.")
        })();

        if let Err(err) = decode_res {
            self.writer.write_event(&Event::Surface(SurfaceEvent {
                surface_id: key.surface(),
                payload: SurfaceEventPayload::BufferResyncRequested,
            }))?;
            self.writer.write_event(&Event::FrameAck {
                seq: header.frame_seq,
            })?;
            return Err(err);
        }

        self.finalize_decoded_raw_buffer(&header)
    }

    fn finalize_decoded_raw_buffer(&mut self, header: &RawBufferHeader) -> Result<()> {
        let key = SurfaceKey {
            client_id: header.client,
            surface_id: header.surface,
        };
        if header.cache_seq != 0 {
            self.last_cache_seq = header.cache_seq;
        }
        let width = header.metadata.width as u32;
        let height = header.metadata.height as u32;
        let stride = width * 4;
        let scene_changed = self.surfaces.note_surface_mapped(key);

        let dirty_rects: Vec<ActionTileRect> = if header.incremental {
            header
                .tile_rects
                .iter()
                .copied()
                .map(ActionTileRect::from)
                .collect()
        } else {
            vec![ActionTileRect {
                x: 0,
                y: 0,
                w: width,
                h: height,
            }]
        };
        let copy_rects: Vec<ActionCopyRect> = header
            .copy_rects
            .iter()
            .copied()
            .map(ActionCopyRect::from)
            .collect();

        self.actions.push_back(ClientAction::SurfaceFrameReady {
            client_id: key.client_id.to_string(),
            surface_id: key.surface_id.to_string(),
            frame_seq: header.frame_seq.to_string(),
            width,
            height,
            stride,
            opaque: header.metadata.format == BufferFormat::Xrgb8888,
            incremental: header.incremental,
            copy_rects,
            dirty_rects,
        });
        if scene_changed {
            self.emit_scene_changed();
        }
        if self.is_active_cursor_surface(key) {
            self.emit_cursor_action();
        }
        self.writer.write_event(&Event::FrameAck {
            seq: header.frame_seq,
        })?;
        Ok(())
    }

    fn handle_video_frame(&mut self, frame: VideoFrame) -> Result<()> {
        let key = SurfaceKey::new(frame.client, frame.surface);
        let surf = self.surfaces.ensure_surface(key);
        let width = frame.metadata.width as u32;
        let height = frame.metadata.height as u32;
        let prev_size_changed = surf
            .buffer_metadata
            .is_none_or(|m| m.width != frame.metadata.width || m.height != frame.metadata.height);
        if prev_size_changed || !surf.mapped {
            surf.buffer_metadata = Some(BufferMetadata {
                width: frame.metadata.width,
                height: frame.metadata.height,
                stride: (width * 4) as i32,
                format: frame.metadata.format,
            });
            surf.mapped = true;
        }
        let scene_changed = self.surfaces.note_surface_mapped(key) || prev_size_changed;

        let payload_id = self.next_video_payload_id;
        self.next_video_payload_id += 1;
        let payload_len = frame.payload.len();
        if self.video_payloads.len() >= MAX_RETAINED_VIDEO_PAYLOADS
            && let Some(&oldest) = self.video_payloads.keys().next()
        {
            self.video_payloads.remove(&oldest);
        }
        self.video_payloads.insert(payload_id, frame.payload);

        let codec = match frame.codec {
            VideoCodec::Av1 => "av1",
        };
        let color_space = match frame.color_space {
            VideoColorSpace::Bt709Limited => "bt709_limited",
            VideoColorSpace::Bt709Full => "bt709_full",
        };

        self.actions.push_back(ClientAction::VideoFrameReady {
            payload_id: payload_id.to_string(),
            frame_seq: frame.frame_seq.to_string(),
            client_id: key.client_id.to_string(),
            surface_id: key.surface_id.to_string(),
            width,
            height,
            dst_x: frame.dst_x,
            dst_y: frame.dst_y,
            dst_width: frame.dst_width,
            dst_height: frame.dst_height,
            encoded_width: frame.encoded_width,
            encoded_height: frame.encoded_height,
            is_keyframe: frame.is_keyframe,
            codec: codec.to_string(),
            color_space: color_space.to_string(),
            payload_len,
        });
        if scene_changed {
            self.emit_scene_changed();
        }
        Ok(())
    }

    /// Returns the active [`ClientTileCache`] (for diagnostics and tests).
    pub fn tile_cache(&self) -> &ClientTileCache {
        &self.tile_cache
    }

    /// Returns the active [`SurfaceStore`] (for diagnostics and tests).
    pub fn surfaces(&self) -> &SurfaceStore {
        &self.surfaces
    }
}

#[cfg(test)]
#[path = "client_tests.rs"]
mod tests;

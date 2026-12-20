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

//! Stateful browser `wprs-protocol` client core.
//!
//! Coordinates handshake negotiation, lockstep S3-FIFO `speshka` tile decoding
//! (single-threaded or parallel-worker split) with reconnect cache resumption,
//! zero-copy AV1 `VideoFrame` handoff, rootless toplevel/subsurface/popup
//! surface management, pointer/keyboard/IME/pointer-constraint input, cursor
//! rendering, and chunked multi-MIME clipboard synchronization.

use std::collections::BTreeMap;
use std::collections::BTreeSet;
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
use speshka::filtering::decompress_cache_puts_only_owned_tiles;
use speshka::filtering::resolve_cache_hit_region;
use speshka::filtering::resolve_cache_hits_and_commit_owned_with_stride;
use speshka::filtering::unfilter_single_tile_with_stride;
use speshka::format::BufferFormat;
use speshka::format::CacheHitRegion;
use speshka::format::CompressedTile;
use speshka::format::CopyRect;
use speshka::format::DEFAULT_TILE_CACHE_L1_MIB;
use speshka::format::DEFAULT_TILE_CACHE_L2_MIB;
use speshka::format::MAX_TILE_CACHE_L1_MIB;
use speshka::format::MAX_TILE_CACHE_L2_MIB;
use speshka::format::RawBufferHeader;
use speshka::format::TILE_H;
use speshka::format::TILE_W;
use speshka::format::TileCacheConfig;
use speshka::format::TilePayload;
use speshka::format::TileRect;
use speshka::format::validate_raw_buffer_header;
use speshka::sharding_compression::ShardingDecompressor;
use wprs_protocol::serialization::Capabilities;
use wprs_protocol::serialization::ClientHandshake;
use wprs_protocol::serialization::ClientId;
use wprs_protocol::serialization::Event;
use wprs_protocol::serialization::HandshakeStatus;
use wprs_protocol::serialization::HostProtocolCaps;
use wprs_protocol::serialization::Request;
use wprs_protocol::serialization::ServerHandshake;
use wprs_protocol::serialization::TileCacheResumeToken;
use wprs_protocol::serialization::VideoCodec;
use wprs_protocol::serialization::VideoColorSpace;
use wprs_protocol::serialization::VideoFrame;
use wprs_protocol::serialization::geometry::Point;
use wprs_protocol::serialization::geometry::Size;
use wprs_protocol::serialization::serialization_version;
use wprs_protocol::serialization::wayland::AxisRelativeDirection;
use wprs_protocol::serialization::wayland::AxisScroll;
use wprs_protocol::serialization::wayland::AxisSource;
use wprs_protocol::serialization::wayland::ClientSurface;
use wprs_protocol::serialization::wayland::ColorManagerHostCaps;
use wprs_protocol::serialization::wayland::CursorImage;
use wprs_protocol::serialization::wayland::CursorImageStatus;
use wprs_protocol::serialization::wayland::CursorShape;
use wprs_protocol::serialization::wayland::DataToTransfer;
use wprs_protocol::serialization::wayland::KeyInner;
use wprs_protocol::serialization::wayland::KeyState;
use wprs_protocol::serialization::wayland::KeyboardEvent;
use wprs_protocol::serialization::wayland::Mode;
use wprs_protocol::serialization::wayland::Output;
use wprs_protocol::serialization::wayland::OutputEvent;
use wprs_protocol::serialization::wayland::OutputInfo;
use wprs_protocol::serialization::wayland::PointerConstraintEvent;
use wprs_protocol::serialization::wayland::PointerConstraintId;
use wprs_protocol::serialization::wayland::PointerConstraintKind;
use wprs_protocol::serialization::wayland::PointerConstraintRequest;
use wprs_protocol::serialization::wayland::PointerEvent;
use wprs_protocol::serialization::wayland::PointerEventKind;
use wprs_protocol::serialization::wayland::PointerRelativeMotionEvent;
use wprs_protocol::serialization::wayland::RawModifiers;
use wprs_protocol::serialization::wayland::RepeatInfo;
use wprs_protocol::serialization::wayland::SelectionId;
use wprs_protocol::serialization::wayland::SelectionKind;
use wprs_protocol::serialization::wayland::SelectionMessage;
use wprs_protocol::serialization::wayland::Subpixel;
use wprs_protocol::serialization::wayland::SurfaceEvent;
use wprs_protocol::serialization::wayland::SurfaceEventPayload;
use wprs_protocol::serialization::wayland::SurfaceRequest;
use wprs_protocol::serialization::wayland::SurfaceRequestPayload;
use wprs_protocol::serialization::wayland::TextInputCommitAction;
use wprs_protocol::serialization::wayland::TextInputCommitString;
use wprs_protocol::serialization::wayland::TextInputContentPurpose;
use wprs_protocol::serialization::wayland::TextInputDone;
use wprs_protocol::serialization::wayland::TextInputEvent;
use wprs_protocol::serialization::wayland::TextInputId;
use wprs_protocol::serialization::wayland::TextInputPreedit;
use wprs_protocol::serialization::wayland::TextInputRequest;
use wprs_protocol::serialization::wayland::TransferId;
use wprs_protocol::serialization::wayland::WlSurfaceId;
use wprs_protocol::serialization::xdg_shell::DecorationMode;
use wprs_protocol::serialization::xdg_shell::PopupConfigureKind;
use wprs_protocol::serialization::xdg_shell::PopupEvent;
use wprs_protocol::serialization::xdg_shell::PopupRequest;
use wprs_protocol::serialization::xdg_shell::PopupRequestPayload;
use wprs_protocol::serialization::xdg_shell::ToplevelClose;
use wprs_protocol::serialization::xdg_shell::ToplevelConfigure;
use wprs_protocol::serialization::xdg_shell::ToplevelEvent;
use wprs_protocol::serialization::xdg_shell::ToplevelRequest;
use wprs_protocol::serialization::xdg_shell::ToplevelRequestPayload;
use wprs_protocol::serialization::xdg_shell::WindowState;
use wprs_protocol::serialization::xdg_shell::WmCapabilities;

use crate::protocol::WireItem;
use crate::protocol::WireReader;
use crate::protocol::WireWriter;
use crate::surface::CompositeLayer;
use crate::surface::DirtyRect;
use crate::surface::SurfaceKey;
use crate::surface::SurfaceStore;
use crate::surface::ToplevelSummary;
use crate::surface::TrackedRole;
use crate::surface::compute_popup_configure;
use crate::surface::content_type_str;
use crate::vram_l1::VramCmdEncoder;
use crate::vram_l1::VramL1Atlas;
use crate::vram_l1::try_encode_tile_wgsl;
use crate::worker::apply_worker_decoded_batch;
use crate::worker::decode_worker_batch_inline;
use crate::worker::decode_worker_batch_inline_each;
use crate::worker::encode_worker_dict_sync;
use crate::worker::for_each_worker_decoded_tile;
use crate::worker::is_worker_offload_candidate;
use crate::worker::pack_worker_tile_batch;
use crate::worker::pack_worker_tile_batch_filtered;

/// Default browser virtual `wl_output` ID.
const WEB_OUTPUT_ID: u32 = 1;

/// Default display refresh rate in millihertz (`60 Hz`) when browser
/// refresh-rate probing is unavailable.
pub const DEFAULT_REFRESH_RATE_MHZ: i32 = 60_000;

/// Maximum buffered clipboard payload accepted from either side (`16 MiB`).
const MAX_CLIPBOARD_BYTES: usize = 16 * 1024 * 1024;

/// Chunk size (`16 KiB`) for bulk clipboard replies pushed onto the paced bulk
/// outbound queue so interactive input is never head-of-line blocked.
pub const CLIPBOARD_CHUNK_BYTES: usize = 16 * 1024;

/// Maximum retained unconsumed `VideoFrame` payloads in linear memory.
const MAX_PENDING_VIDEO_PAYLOADS: usize = 32;

/// Maximum number of concurrent remote clipboard transfers tracked.
const MAX_PENDING_REMOTE_READS: usize = 16;

/// Configuration passed when creating or reconnecting a [`WebClient`].
#[derive(Debug, Clone, Deserialize)]
pub struct WebClientConfig {
    #[serde(default = "default_viewport_width")]
    pub viewport_width: i32,
    #[serde(default = "default_viewport_height")]
    pub viewport_height: i32,
    #[serde(default)]
    pub physical_width: i32,
    #[serde(default)]
    pub physical_height: i32,
    #[serde(default = "default_scale_factor")]
    pub scale_factor: f64,
    #[serde(default = "default_refresh_rate_mhz")]
    pub refresh_rate_mhz: i32,
    #[serde(default)]
    pub av1_supported: bool,
    #[serde(default)]
    pub h264_supported: bool,
    #[serde(default)]
    pub h265_supported: bool,
    #[serde(default)]
    pub video_only: bool,
    #[serde(default = "default_l2_mib")]
    pub tile_cache_l2_mib: u32,
    #[serde(default = "default_l1_mib")]
    pub tile_cache_l1_mib: u32,
    #[serde(default)]
    pub parallel_workers: bool,
    #[serde(default)]
    pub multi_lane: bool,
    #[serde(default)]
    pub vram_l1_enabled: bool,
    #[serde(default)]
    pub vram_wgsl_enabled: bool,
    #[serde(default)]
    pub display_p3_supported: bool,
}

fn default_viewport_width() -> i32 {
    1280
}

fn default_viewport_height() -> i32 {
    720
}

fn default_scale_factor() -> f64 {
    1.0
}

fn default_refresh_rate_mhz() -> i32 {
    DEFAULT_REFRESH_RATE_MHZ
}

fn default_l2_mib() -> u32 {
    DEFAULT_TILE_CACHE_L2_MIB
}

fn default_l1_mib() -> u32 {
    DEFAULT_TILE_CACHE_L1_MIB
}

impl Default for WebClientConfig {
    fn default() -> Self {
        Self {
            viewport_width: default_viewport_width(),
            viewport_height: default_viewport_height(),
            physical_width: 0,
            physical_height: 0,
            scale_factor: default_scale_factor(),
            refresh_rate_mhz: default_refresh_rate_mhz(),
            av1_supported: false,
            h264_supported: false,
            h265_supported: false,
            video_only: false,
            tile_cache_l2_mib: default_l2_mib(),
            tile_cache_l1_mib: default_l1_mib(),
            parallel_workers: false,
            multi_lane: false,
            vram_l1_enabled: false,
            vram_wgsl_enabled: false,
            display_p3_supported: false,
        }
    }
}

impl WebClientConfig {
    /// Returns supported video codecs in preference order (`AV1`, `H.265`, `H.264`)
    /// matching `wprsd`/`wprsc` (`Item 9c`).
    pub fn supported_video_codecs(&self) -> Vec<VideoCodec> {
        let mut codecs = Vec::with_capacity(3);
        if self.av1_supported {
            codecs.push(VideoCodec::Av1);
        }
        if self.h265_supported {
            codecs.push(VideoCodec::H265);
        }
        if self.h264_supported {
            codecs.push(VideoCodec::H264);
        }
        codecs
    }

    #[inline]
    pub fn supports_codec(&self, codec: VideoCodec) -> bool {
        match codec {
            VideoCodec::Av1 => self.av1_supported,
            VideoCodec::H264 => self.h264_supported,
            VideoCodec::H265 => self.h265_supported,
        }
    }

    #[inline]
    pub fn has_any_video_codec(&self) -> bool {
        self.av1_supported || self.h264_supported || self.h265_supported
    }
}

#[inline]
fn sanitize_scale_factor(scale: f64) -> f64 {
    if scale.is_finite() && scale > 0.0 {
        scale.clamp(0.25, 8.0)
    } else {
        1.0
    }
}

#[inline]
fn sanitize_refresh_rate_mhz(mhz: i32) -> i32 {
    if (10_000..=1_000_000).contains(&mhz) {
        mhz
    } else {
        DEFAULT_REFRESH_RATE_MHZ
    }
}

/// Cursor update emitted to the browser host.
#[derive(Debug, Clone, Eq, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum CursorAction {
    Hidden,
    Named {
        shape: String,
    },
    Surface {
        width: u32,
        height: u32,
        logical_width: i32,
        logical_height: i32,
        scale: i32,
        hotspot_x: i32,
        hotspot_y: i32,
    },
}

/// Actions polled by the browser TypeScript shell after feeding bytes or
/// completing parallel worker tile jobs.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ClientAction {
    HandshakeAccepted {
        server_version: String,
    },
    HandshakeRejected {
        status: String,
        server_version: String,
    },
    Displaced,
    CapabilitiesUpdated {
        xwayland: bool,
        av1_enabled: bool,
        tile_cache_resumed: bool,
    },
    InitialSyncComplete,
    ToplevelsChanged {
        toplevels: Vec<ToplevelSummary>,
    },
    CompositeChanged {
        layers: Vec<CompositeLayer>,
    },
    SurfaceFrameReady {
        client_id: String,
        surface_id: String,
        frame_seq: String,
        width: u32,
        height: u32,
        full_upload: bool,
        dirty_rects: Vec<DirtyRect>,
        layers: Vec<CompositeLayer>,
    },
    VramFrameReady {
        client_id: String,
        surface_id: String,
        frame_seq: String,
        width: u32,
        height: u32,
        cmd_len: usize,
        layers: Vec<CompositeLayer>,
    },
    SyncWorkerDicts {
        sync_id: String,
        batch_len: usize,
    },
    DecodeTileChunk {
        frame_id: String,
        chunk_id: u32,
        client_id: String,
        surface_id: String,
        frame_seq: String,
        tile_count: u32,
        batch_len: usize,
    },
    VideoFrameReady {
        payload_id: String,
        client_id: String,
        surface_id: String,
        frame_seq: String,
        codec: String,
        color_space: String,
        content_type: String,
        capture_ts_us: String,
        buf_width: u32,
        buf_height: u32,
        dst_x: u32,
        dst_y: u32,
        dst_width: u32,
        dst_height: u32,
        encoded_width: u32,
        encoded_height: u32,
        is_keyframe: bool,
        layers: Vec<CompositeLayer>,
    },
    CursorChanged {
        cursor: CursorAction,
    },
    ClipboardReceived {
        mime_type: String,
        byte_len: usize,
    },
    PointerConstraintChanged {
        locked: bool,
        surface_id: Option<String>,
    },
    TextInputChanged {
        active: bool,
        purpose: u32,
        hint: u32,
    },
    HeartbeatAck {
        seq: String,
        uplink_congested: bool,
    },
    ProtocolError {
        message: String,
    },
}

/// Low-frequency control events passed from TypeScript via JSON.
///
/// Externally tagged (no `#[serde(tag = "type")]` content buffering) so serde
/// codegen stays small on `wasm32`. High-frequency pointer/key/ack/heartbeat
/// inputs bypass JSON completely via direct numeric FFI methods.
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClientInput {
    ViewportResize {
        width: i32,
        height: i32,
        scale_factor: f64,
        #[serde(default)]
        physical_width: i32,
        #[serde(default)]
        physical_height: i32,
        #[serde(default)]
        refresh_rate_mhz: i32,
    },
    ActivateToplevel {
        client_id: String,
        surface_id: String,
    },
    CloseToplevel {
        client_id: String,
        surface_id: String,
    },
    PointerLockChanged {
        locked: bool,
    },
    VisibilityChanged {
        visible: bool,
    },
    RequestBufferResync {
        client_id: String,
        surface_id: String,
    },
    RequestVideoKeyframe {
        client_id: String,
        surface_id: String,
    },
    TextInputCommit {
        text: String,
    },
    TextInputPreedit {
        text: Option<String>,
        cursor_begin: i32,
        cursor_end: i32,
    },
    SetKeymap {
        keymap: String,
    },
    VramLost {
        #[serde(default)]
        vram_l1_enabled: bool,
        #[serde(default)]
        vram_wgsl_enabled: bool,
    },
}

struct ActiveStreamingFrame {
    frame_id: u64,
    key: SurfaceKey,
    header: RawBufferHeader,
    size_changed: bool,
    tight_stride: usize,
    puts_only: bool,
    reset_was_some: bool,
    vram_cmds: Option<VramCmdEncoder>,
    all_tiles: Vec<CompressedTile>,
    pending_chunks: BTreeMap<u32, Vec<u8>>,
    next_chunk_id: u32,
    wire_ended: bool,
}

struct RemoteClipboardRead {
    mime_type: String,
    buffer: Vec<u8>,
}

struct PendingVideoPayload {
    key: SurfaceKey,
    bytes: Vec<u8>,
}

struct ActivePointerConstraint {
    id: PointerConstraintId,
    surface: SurfaceKey,
    kind: PointerConstraintKind,
    active: bool,
}

struct ActiveTextInput {
    id: TextInputId,
    surface: SurfaceKey,
    commit_serial: u32,
    purpose: u32,
    hint: u32,
}

fn handshake_status_str(status: HandshakeStatus) -> &'static str {
    match status {
        HandshakeStatus::Accepted => "accepted",
        HandshakeStatus::AlreadyConnected => "already_connected",
        HandshakeStatus::VersionMismatch => "version_mismatch",
    }
}

fn video_color_space_str(cs: VideoColorSpace) -> &'static str {
    match cs {
        VideoColorSpace::Bt709Full => "bt709_full",
        VideoColorSpace::Bt709Limited => "bt709_limited",
    }
}

fn cursor_shape_css(shape: CursorShape) -> &'static str {
    match shape {
        CursorShape::Default => "default",
        CursorShape::ContextMenu => "context-menu",
        CursorShape::Help => "help",
        CursorShape::Pointer => "pointer",
        CursorShape::Progress => "progress",
        CursorShape::Wait => "wait",
        CursorShape::Cell => "cell",
        CursorShape::Crosshair => "crosshair",
        CursorShape::Text => "text",
        CursorShape::VerticalText => "vertical-text",
        CursorShape::Alias => "alias",
        CursorShape::Copy => "copy",
        CursorShape::Move => "move",
        CursorShape::NoDrop => "no-drop",
        CursorShape::NotAllowed => "not-allowed",
        CursorShape::Grab => "grab",
        CursorShape::Grabbing => "grabbing",
        CursorShape::EResize => "e-resize",
        CursorShape::NResize => "n-resize",
        CursorShape::NeResize => "ne-resize",
        CursorShape::NwResize => "nw-resize",
        CursorShape::SResize => "s-resize",
        CursorShape::SeResize => "se-resize",
        CursorShape::SwResize => "sw-resize",
        CursorShape::WResize => "w-resize",
        CursorShape::EwResize => "ew-resize",
        CursorShape::NsResize => "ns-resize",
        CursorShape::NeswResize => "nesw-resize",
        CursorShape::NwseResize => "nwse-resize",
        CursorShape::ColResize => "col-resize",
        CursorShape::RowResize => "row-resize",
        CursorShape::AllScroll => "all-scroll",
        CursorShape::ZoomIn => "zoom-in",
        CursorShape::ZoomOut => "zoom-out",
        CursorShape::DndAsk => "copy",
        CursorShape::AllResize => "move",
    }
}

fn text_input_purpose_u32(purpose: TextInputContentPurpose) -> u32 {
    match purpose {
        TextInputContentPurpose::Normal => 0,
        TextInputContentPurpose::Alpha => 1,
        TextInputContentPurpose::Digits => 2,
        TextInputContentPurpose::Number => 3,
        TextInputContentPurpose::Phone => 4,
        TextInputContentPurpose::Url => 5,
        TextInputContentPurpose::Email => 6,
        TextInputContentPurpose::Name => 7,
        TextInputContentPurpose::Password => 8,
        TextInputContentPurpose::Pin => 9,
        TextInputContentPurpose::Date => 10,
        TextInputContentPurpose::Time => 11,
        TextInputContentPurpose::Datetime => 12,
        TextInputContentPurpose::Terminal => 13,
    }
}

fn select_preferred_clipboard_mime(mimes: &[String]) -> Option<String> {
    const PREFERENCE: &[&str] = &[
        "text/plain;charset=utf-8",
        "UTF8_STRING",
        "text/plain",
        "image/png",
    ];
    for pref in PREFERENCE {
        if let Some(found) = mimes.iter().find(|m| m.eq_ignore_ascii_case(pref)) {
            return Some(found.clone());
        }
    }
    mimes
        .iter()
        .find(|m| m.starts_with("text/") || m.eq_ignore_ascii_case("image/png"))
        .cloned()
}

fn build_tile_cache_config(l2_mib: u32) -> TileCacheConfig {
    let clamped = l2_mib.min(MAX_TILE_CACHE_L2_MIB) as usize;
    if clamped == 0 {
        TileCacheConfig::DISABLED
    } else {
        TileCacheConfig::from_l2_bytes(clamped * 1024 * 1024)
    }
}

fn build_l1_bytes(l1_mib: u32) -> usize {
    (l1_mib.min(MAX_TILE_CACHE_L1_MIB) as usize) * 1024 * 1024
}

fn parse_surface_key(client_id: &str, surface_id: &str) -> Result<SurfaceKey> {
    let c = client_id
        .parse::<u64>()
        .with_context(|| format!("Invalid client_id '{client_id}'."))?;
    let s = surface_id
        .parse::<u64>()
        .with_context(|| format!("Invalid surface_id '{surface_id}'."))?;
    Ok(SurfaceKey::new(ClientId(c), WlSurfaceId(s)))
}

#[allow(clippy::too_many_arguments)]
fn decode_tile_to_vram_upload(
    src_rect: TileRect,
    dst_rect: TileRect,
    has_alpha: bool,
    payload: &TilePayload,
    band_dicts: Option<&speshka::filtering::ClientBandDictTable>,
    decompressor: &mut ShardingDecompressor,
    scratch: &mut Vec<u8>,
    cmds: &mut VramCmdEncoder,
) -> Result<()> {
    let n_px = src_rect.checked_pixels()?;
    let byte_len = n_px
        .checked_mul(4)
        .context("VRAM CPU tile upload byte length overflow.")?;
    let stride = (src_rect.w as usize)
        .checked_mul(4)
        .context("VRAM CPU tile upload stride overflow.")?;
    scratch.clear();
    scratch.resize(byte_len, 0);
    unfilter_single_tile_with_stride(
        src_rect,
        0,
        0,
        has_alpha,
        payload,
        band_dicts,
        decompressor,
        scratch,
        stride,
    )?;
    cmds.push_upload_cpu_tile(dst_rect, &scratch[..byte_len])
}

/// Core WASM browser `wprs` client.
pub struct WebClient {
    config: WebClientConfig,
    wire_reader: WireReader,
    interactive_reader: WireReader,
    bulk_reader: WireReader,
    wire_writer: WireWriter,
    decompressor: ShardingDecompressor,
    tile_cache: ClientTileCache,
    vram_l1: VramL1Atlas,
    last_vram_cmds: Vec<u8>,
    vram_tile_scratch: Vec<u8>,
    tile_cache_session_id: [u8; 16],
    last_cache_seq: u64,
    tile_cache_dirty: bool,
    resume_token_sent: bool,
    surfaces: SurfaceStore,
    actions: VecDeque<ClientAction>,
    handshake_accepted: bool,
    initial_sync_done: bool,
    capabilities: Option<Capabilities>,
    serial: u32,
    input_time_ms: u32,
    hovered_surface: Option<WlSurfaceId>,
    keyboard_focused_surface: Option<WlSurfaceId>,
    pointer_locked: bool,
    tab_visible: bool,
    paused_surfaces: BTreeSet<SurfaceKey>,
    active_pointer_constraint: Option<ActivePointerConstraint>,
    active_text_input: Option<ActiveTextInput>,
    active_cursor_surface: Option<(SurfaceKey, Point<i32>)>,
    last_cursor_pixels: Vec<u8>,
    video_payloads: BTreeMap<u64, PendingVideoPayload>,
    next_video_payload_id: u64,
    active_streaming: Option<ActiveStreamingFrame>,
    next_streaming_frame_id: u64,
    worker_dict_syncs: BTreeMap<u64, Vec<u8>>,
    next_worker_dict_sync_id: u64,
    next_selection_id: u64,
    next_transfer_id: u64,
    local_clipboard_selection_id: Option<SelectionId>,
    local_clipboard_entries: BTreeMap<String, Vec<u8>>,
    pending_remote_reads: BTreeMap<TransferId, RemoteClipboardRead>,
    last_received_clipboard: Option<(String, Vec<u8>)>,
}

impl WebClient {
    pub fn new(mut config: WebClientConfig) -> Result<Self> {
        if config.video_only && !config.has_any_video_codec() {
            bail!(
                "Invalid WebClientConfig: video_only requires at least one supported video codec."
            );
        }
        config.viewport_width = config.viewport_width.max(320);
        config.viewport_height = config.viewport_height.max(240);
        config.scale_factor = sanitize_scale_factor(config.scale_factor);
        config.refresh_rate_mhz = sanitize_refresh_rate_mhz(config.refresh_rate_mhz);

        let l2_cfg = build_tile_cache_config(config.tile_cache_l2_mib);
        let l1_bytes = if config.vram_l1_enabled {
            0
        } else {
            build_l1_bytes(config.tile_cache_l1_mib)
        };
        let tile_cache = ClientTileCache::with_budgets(l1_bytes, l2_cfg);
        let mut wire_writer = WireWriter::new()?;
        wire_writer.set_multi_lane(config.multi_lane);

        Ok(Self {
            config,
            wire_reader: WireReader::new()?,
            interactive_reader: WireReader::new_object_lane()?,
            bulk_reader: WireReader::new_object_lane()?,
            wire_writer,
            decompressor: ShardingDecompressor::new_pure_rust(NonZeroUsize::MIN)?,
            tile_cache,
            vram_l1: VramL1Atlas::new(),
            last_vram_cmds: Vec::new(),
            vram_tile_scratch: Vec::new(),
            tile_cache_session_id: [0u8; 16],
            last_cache_seq: 0,
            tile_cache_dirty: false,
            resume_token_sent: false,
            surfaces: SurfaceStore::new(),
            actions: VecDeque::new(),
            handshake_accepted: false,
            initial_sync_done: false,
            capabilities: None,
            serial: 1,
            input_time_ms: 1,
            hovered_surface: None,
            keyboard_focused_surface: None,
            pointer_locked: false,
            tab_visible: true,
            paused_surfaces: BTreeSet::new(),
            active_pointer_constraint: None,
            active_text_input: None,
            active_cursor_surface: None,
            last_cursor_pixels: Vec::new(),
            video_payloads: BTreeMap::new(),
            next_video_payload_id: 1,
            active_streaming: None,
            next_streaming_frame_id: 1,
            worker_dict_syncs: BTreeMap::new(),
            next_worker_dict_sync_id: 1,
            next_selection_id: 1,
            next_transfer_id: 1,
            local_clipboard_selection_id: None,
            local_clipboard_entries: BTreeMap::new(),
            pending_remote_reads: BTreeMap::new(),
            last_received_clipboard: None,
        })
    }

    /// Resets transient transport, surface, and input state for an in-tab
    /// reconnect while preserving the warm S3-FIFO [`ClientTileCache`],
    /// `tile_cache_session_id`, `last_cache_seq`, and `tile_cache_dirty` so
    /// [`Self::start_handshake`] can advertise a valid
    /// [`TileCacheResumeToken`] (`9d` / `R7`).
    pub fn reset_for_reconnect(&mut self, mut config: WebClientConfig) -> Result<()> {
        if config.video_only && !config.has_any_video_codec() {
            bail!(
                "Invalid WebClientConfig: video_only requires at least one supported video codec."
            );
        }
        config.viewport_width = config.viewport_width.max(320);
        config.viewport_height = config.viewport_height.max(240);
        config.scale_factor = sanitize_scale_factor(config.scale_factor);
        config.refresh_rate_mhz = sanitize_refresh_rate_mhz(config.refresh_rate_mhz);

        let prev_l2_cfg = build_tile_cache_config(self.config.tile_cache_l2_mib);
        let new_l2_cfg = build_tile_cache_config(config.tile_cache_l2_mib);
        let new_l1_bytes = if config.vram_l1_enabled {
            0
        } else {
            build_l1_bytes(config.tile_cache_l1_mib)
        };
        if prev_l2_cfg != new_l2_cfg {
            self.tile_cache = ClientTileCache::with_budgets(new_l1_bytes, new_l2_cfg);
            self.vram_l1.clear();
            self.tile_cache_session_id = [0u8; 16];
            self.last_cache_seq = 0;
            self.tile_cache_dirty = false;
        } else if self.config.vram_l1_enabled != config.vram_l1_enabled {
            self.vram_l1.clear();
        }
        self.last_vram_cmds.clear();
        self.wire_writer.set_multi_lane(config.multi_lane);
        self.config = config;

        self.wire_reader.reset();
        self.interactive_reader.reset();
        self.bulk_reader.reset();
        self.wire_writer.reset();
        self.surfaces.clear();
        self.actions.clear();
        self.handshake_accepted = false;
        self.initial_sync_done = false;
        self.capabilities = None;
        self.resume_token_sent = false;
        self.hovered_surface = None;
        self.keyboard_focused_surface = None;
        self.pointer_locked = false;
        self.tab_visible = true;
        self.paused_surfaces.clear();
        self.active_pointer_constraint = None;
        self.active_text_input = None;
        self.active_cursor_surface = None;
        self.last_cursor_pixels.clear();
        self.video_payloads.clear();
        self.active_streaming = None;
        self.worker_dict_syncs.clear();
        self.local_clipboard_selection_id = None;
        self.pending_remote_reads.clear();
        Ok(())
    }

    #[inline]
    fn next_serial(&mut self) -> u32 {
        let s = self.serial;
        self.serial = self.serial.wrapping_add(1).max(1);
        s
    }

    #[inline]
    fn next_time(&mut self) -> u32 {
        let t = self.input_time_ms;
        self.input_time_ms = self.input_time_ms.wrapping_add(1);
        t
    }

    /// Queues the initial binary `ClientHandshake` onto the outbound buffer,
    /// advertising a [`TileCacheResumeToken`] when the preserved S3-FIFO cache
    /// is clean and has a valid session ID and sequence number.
    pub fn start_handshake(&mut self) -> Result<()> {
        let l2_cfg = build_tile_cache_config(self.config.tile_cache_l2_mib);
        let video_codecs = self.config.supported_video_codecs();
        let resume_token = if !self.tile_cache_dirty
            && self.last_cache_seq > 0
            && self.tile_cache_session_id != [0u8; 16]
            && l2_cfg.is_enabled()
        {
            self.resume_token_sent = true;
            TileCacheResumeToken {
                session_id: self.tile_cache_session_id,
                last_applied_seq: self.last_cache_seq,
                state_digest: self.tile_cache.state_digest(),
            }
        } else {
            self.resume_token_sent = false;
            self.tile_cache.clear_and_trim();
            self.vram_l1.clear();
            self.tile_cache_session_id = [0u8; 16];
            self.last_cache_seq = 0;
            self.tile_cache_dirty = false;
            TileCacheResumeToken::NONE
        };
        let hs = ClientHandshake::new(
            true,
            false,
            serialization_version(),
            resume_token,
            l2_cfg,
            video_codecs,
        )
        .with_video_only(self.config.video_only);
        self.wire_writer.write_client_handshake(&hs)
    }

    /// Feeds raw incoming bytes from the primary (or WebSocket) transport and
    /// processes complete wire items incrementally (`27.1`).
    pub fn feed_bytes(&mut self, data: &[u8]) -> Result<()> {
        self.feed_lane_bytes(0, data)
    }

    /// Feeds raw incoming bytes for a WebTransport lane (`0 = Primary`,
    /// `1 = Interactive`, `2 = Bulk`, `20.8.A`). Interactive and Bulk object
    /// lanes drain immediately even while `Primary` is mid-`RawBuffer`, avoiding
    /// head-of-line blocking for cursor updates, heartbeats, and clipboard data.
    pub fn feed_lane_bytes(&mut self, lane: u8, data: &[u8]) -> Result<()> {
        match lane {
            0 => {
                self.wire_reader.push_bytes(data)?;
                self.drain_wire()
            },
            1 => {
                self.interactive_reader.push_bytes(data)?;
                self.drain_object_lane(true)
            },
            2 => {
                self.bulk_reader.push_bytes(data)?;
                self.drain_object_lane(false)
            },
            other => bail!("Invalid transport lane {other}: expected 0, 1, or 2."),
        }
    }

    fn drain_object_lane(&mut self, interactive: bool) -> Result<()> {
        loop {
            let reader = if interactive {
                &mut self.interactive_reader
            } else {
                &mut self.bulk_reader
            };
            let item = match reader.next_item() {
                Ok(Some(item)) => item,
                Ok(None) => break,
                Err(err) => {
                    self.actions.push_back(ClientAction::ProtocolError {
                        message: format!("{err:#}"),
                    });
                    return Err(err);
                },
            };
            self.handle_wire_item(item)?;
        }
        Ok(())
    }

    fn drain_wire(&mut self) -> Result<()> {
        while !self.active_streaming.as_ref().is_some_and(|s| s.wire_ended) {
            let item = match self.wire_reader.next_item() {
                Ok(Some(item)) => item,
                Ok(None) => break,
                Err(err) => {
                    self.actions.push_back(ClientAction::ProtocolError {
                        message: format!("{err:#}"),
                    });
                    return Err(err);
                },
            };
            self.handle_wire_item(item)?;
        }
        Ok(())
    }

    fn handle_wire_item(&mut self, item: WireItem) -> Result<()> {
        match item {
            WireItem::Handshake(hs) => self.handle_server_handshake(hs),
            WireItem::Request(req) => self.handle_request(req),
            WireItem::RawBufferStart(header) => self.handle_raw_buffer_start(header),
            WireItem::RawBufferTileChunk(tiles) => self.handle_raw_buffer_tile_chunk(tiles),
            WireItem::RawBufferEnd => self.handle_raw_buffer_end(),
            WireItem::VideoFrame(frame) => self.handle_video_frame(frame),
            WireItem::Displaced => {
                self.active_streaming = None;
                self.actions.push_back(ClientAction::Displaced);
                Ok(())
            },
        }
    }

    fn handle_server_handshake(&mut self, hs: ServerHandshake) -> Result<()> {
        if hs.status != HandshakeStatus::Accepted {
            self.actions.push_back(ClientAction::HandshakeRejected {
                status: handshake_status_str(hs.status).to_string(),
                server_version: hs.server_version,
            });
            return Ok(());
        }
        self.handshake_accepted = true;
        self.actions.push_back(ClientAction::HandshakeAccepted {
            server_version: hs.server_version,
        });

        let output_info = self.build_output_info();
        self.wire_writer
            .write_event(&Event::Output(Box::new(OutputEvent::New(output_info))))?;
        self.wire_writer
            .write_event(&Event::Output(Box::new(OutputEvent::SyncComplete)))?;
        // Advertise browser-supported Wayland protocol globals (cursor shape,
        // text-input-v3 IME bridge, full-range WebCodecs video color space,
        // and Display-P3 SDR color management when the display gamut is P3).
        let mut cap_bits = HostProtocolCaps::CURSOR_SHAPE.bits()
            | HostProtocolCaps::TEXT_INPUT_V3.bits()
            | HostProtocolCaps::VIDEO_FULL_RANGE.bits();
        if self.config.display_p3_supported {
            cap_bits |= HostProtocolCaps::COLOR_MANAGEMENT.bits();
        }
        let caps = HostProtocolCaps::from_bits_truncate(cap_bits);
        self.wire_writer
            .write_event(&Event::HostProtocolCaps(caps))?;
        if self.config.display_p3_supported {
            self.wire_writer
                .write_event(&Event::ColorManagerHostCaps(Box::new(
                    ColorManagerHostCaps::web_display_p3_sdr(),
                )))?;
        }
        // Browser DOM drives key repeat locally (`57.4.A` `P4`): tell remote
        // clients to disable server-side repeat timers so WAN jitter never
        // produces stuck or doubled repeated characters.
        self.wire_writer
            .write_event(&Event::KeyboardEvent(KeyboardEvent::RepeatInfo(
                RepeatInfo::Disable,
            )))?;
        Ok(())
    }

    fn build_output_info(&self) -> OutputInfo {
        let logical_w = self.config.viewport_width.max(320);
        let logical_h = self.config.viewport_height.max(240);
        let scale = sanitize_scale_factor(self.config.scale_factor);
        let int_scale = (scale.ceil() as i32).clamp(1, 4);
        let phys_w = if self.config.physical_width > 0 {
            self.config.physical_width
        } else {
            (f64::from(logical_w) * scale).round().max(1.0) as i32
        };
        let phys_h = if self.config.physical_height > 0 {
            self.config.physical_height
        } else {
            (f64::from(logical_h) * scale).round().max(1.0) as i32
        };
        OutputInfo {
            id: WEB_OUTPUT_ID,
            model: "Browser".to_string(),
            make: "wprs-web".to_string(),
            location: Point { x: 0, y: 0 },
            physical_size: Size {
                w: (logical_w * 26) / 100,
                h: (logical_h * 26) / 100,
            },
            subpixel: Subpixel::None,
            transform: wprs_protocol::serialization::wayland::Transform::Normal,
            scale_factor: int_scale,
            mode: Mode {
                dimensions: Size {
                    w: phys_w,
                    h: phys_h,
                },
                refresh_rate: sanitize_refresh_rate_mhz(self.config.refresh_rate_mhz),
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

    fn fractional_scale_120(&self) -> u32 {
        (sanitize_scale_factor(self.config.scale_factor) * 120.0)
            .round()
            .clamp(30.0, 960.0) as u32
    }

    fn send_surface_output_and_scale(&mut self, surface_id: WlSurfaceId) -> Result<()> {
        let scale120 = self.fractional_scale_120();
        let int_scale = (sanitize_scale_factor(self.config.scale_factor).ceil() as i32).clamp(1, 4);
        self.wire_writer.write_event(&Event::Surface(SurfaceEvent {
            surface_id,
            payload: SurfaceEventPayload::OutputsChanged(vec![Output { id: WEB_OUTPUT_ID }]),
        }))?;
        self.wire_writer.write_event(&Event::Surface(SurfaceEvent {
            surface_id,
            payload: SurfaceEventPayload::PreferredBufferScale(int_scale),
        }))?;
        self.wire_writer.write_event(&Event::Surface(SurfaceEvent {
            surface_id,
            payload: SurfaceEventPayload::PreferredFractionalScale(scale120),
        }))
    }

    fn send_toplevel_configure(
        &mut self,
        surface_id: WlSurfaceId,
        width: i32,
        height: i32,
        activated: bool,
    ) -> Result<()> {
        let mut state = WindowState::MAXIMIZED;
        if activated {
            state = state | WindowState::ACTIVATED;
        }
        let serial = self.next_serial();
        let w = NonZeroU32::new(width.max(320) as u32);
        let h = NonZeroU32::new(height.max(240) as u32);
        self.wire_writer
            .write_event(&Event::Toplevel(ToplevelEvent::Configure(
                ToplevelConfigure {
                    surface_id,
                    serial,
                    new_size: Size { w, h },
                    suggested_bounds: Some(Size {
                        w: self.config.viewport_width.max(320) as u32,
                        h: self.config.viewport_height.max(240) as u32,
                    }),
                    decoration_mode: DecorationMode::Server,
                    state,
                    capabilities: WmCapabilities::ALL,
                    session_restored: false,
                },
            )))
    }

    fn set_surface_paused(&mut self, key: SurfaceKey, paused: bool) -> Result<()> {
        let already_paused = self.paused_surfaces.contains(&key);
        if already_paused == paused {
            return Ok(());
        }
        if paused {
            self.paused_surfaces.insert(key);
        } else {
            self.paused_surfaces.remove(&key);
        }
        self.wire_writer.write_event(&Event::Surface(SurfaceEvent {
            surface_id: key.surface,
            payload: SurfaceEventPayload::Paused(paused),
        }))
    }

    fn sync_toplevel_pause_states(&mut self) -> Result<()> {
        let active = self.surfaces.active_toplevel();
        let toplevels = self.surfaces.toplevel_keys();
        for key in toplevels {
            let should_pause = !self.tab_visible || Some(key) != active;
            self.set_surface_paused(key, should_pause)?;
        }
        Ok(())
    }

    fn focus_toplevel_keyboard(&mut self, surface_id: WlSurfaceId) -> Result<()> {
        if self.keyboard_focused_surface == Some(surface_id) {
            return Ok(());
        }
        if self.keyboard_focused_surface.is_some() {
            let serial = self.next_serial();
            self.wire_writer
                .write_event(&Event::KeyboardEvent(KeyboardEvent::Leave { serial }))?;
        }
        let serial = self.next_serial();
        self.wire_writer
            .write_event(&Event::KeyboardEvent(KeyboardEvent::Enter {
                serial,
                surface_id,
                keycodes: Vec::new(),
                keysyms: Vec::new(),
            }))?;
        self.keyboard_focused_surface = Some(surface_id);
        Ok(())
    }

    /// Shared surface-removal cleanup called from all 4 destroy paths
    /// (`Surface::Destroyed`, `Toplevel::Destroyed`, `Popup::Destroyed`, and
    /// `ClientDisconnected`) so focus, hover, cursor, constraints, IME, and
    /// fallback toplevel activation stay consistent (`56.5.A` `R11`).
    fn on_surface_removed(&mut self, key: SurfaceKey) -> Result<()> {
        let was_toplevel = self
            .surfaces
            .get(key)
            .is_some_and(|s| matches!(s.role, Some(crate::surface::TrackedRole::Toplevel { .. })));
        let active_changed = self.surfaces.remove_surface(key);
        self.paused_surfaces.remove(&key);

        if self.hovered_surface == Some(key.surface) {
            self.hovered_surface = None;
        }
        if self.keyboard_focused_surface == Some(key.surface) {
            self.keyboard_focused_surface = None;
        }
        if self
            .active_cursor_surface
            .is_some_and(|(cur_key, _)| cur_key == key)
        {
            self.active_cursor_surface = None;
            self.last_cursor_pixels.clear();
        }
        if self
            .active_pointer_constraint
            .as_ref()
            .is_some_and(|c| c.surface == key)
        {
            self.active_pointer_constraint = None;
            self.actions
                .push_back(ClientAction::PointerConstraintChanged {
                    locked: false,
                    surface_id: None,
                });
        }
        if self
            .active_text_input
            .as_ref()
            .is_some_and(|t| t.surface == key)
        {
            self.active_text_input = None;
            self.actions.push_back(ClientAction::TextInputChanged {
                active: false,
                purpose: 0,
                hint: 0,
            });
        }
        self.video_payloads.retain(|_, payload| payload.key != key);

        if active_changed && let Some(next_active) = self.surfaces.active_toplevel() {
            let cfg_size = SurfaceStore::initial_configure_size(
                self.config.viewport_width,
                self.config.viewport_height,
            );
            self.send_surface_output_and_scale(next_active.surface)?;
            self.send_toplevel_configure(next_active.surface, cfg_size.w, cfg_size.h, true)?;
            self.focus_toplevel_keyboard(next_active.surface)?;
            self.sync_toplevel_pause_states()?;
        }

        if was_toplevel || active_changed {
            self.actions.push_back(ClientAction::ToplevelsChanged {
                toplevels: self.surfaces.toplevel_summaries(),
            });
        }
        self.actions.push_back(ClientAction::CompositeChanged {
            layers: self.surfaces.composite_layers(),
        });
        Ok(())
    }

    fn handle_request(&mut self, req: Request) -> Result<()> {
        match req {
            Request::Capabilities(caps) => {
                if caps.tile_cache_resumed {
                    if !self.resume_token_sent || self.tile_cache_dirty {
                        self.tile_cache.clear_and_trim();
                        self.vram_l1.clear();
                        self.last_cache_seq = 0;
                        self.tile_cache_dirty = false;
                        self.actions.push_back(ClientAction::ProtocolError {
                            message: "Server reported tile_cache_resumed without a clean client resume token.".to_string(),
                        });
                    }
                } else {
                    self.tile_cache.clear_and_trim();
                    self.vram_l1.clear();
                    self.last_cache_seq = 0;
                    self.tile_cache_dirty = false;
                }
                self.tile_cache_session_id = caps.tile_cache_session_id;
                let av1_enabled = caps.supported_video_codecs.contains(&VideoCodec::Av1);
                let xwayland = caps.xwayland;
                let resumed = caps.tile_cache_resumed;
                self.capabilities = Some(caps);
                self.actions.push_back(ClientAction::CapabilitiesUpdated {
                    xwayland,
                    av1_enabled,
                    tile_cache_resumed: resumed,
                });
                Ok(())
            },
            Request::InitialSyncComplete => {
                self.initial_sync_done = true;
                self.sync_toplevel_pause_states()?;
                self.actions.push_back(ClientAction::InitialSyncComplete);
                self.actions.push_back(ClientAction::ToplevelsChanged {
                    toplevels: self.surfaces.toplevel_summaries(),
                });
                self.actions.push_back(ClientAction::CompositeChanged {
                    layers: self.surfaces.composite_layers(),
                });
                Ok(())
            },
            Request::HeartbeatAck {
                seq,
                uplink_congested,
            } => {
                self.actions.push_back(ClientAction::HeartbeatAck {
                    seq: seq.to_string(),
                    uplink_congested,
                });
                Ok(())
            },
            Request::Surface(SurfaceRequest { surface, payload }) => {
                self.handle_surface_request(surface, payload)
            },
            Request::Toplevel(ToplevelRequest { surface, payload }) => {
                self.handle_toplevel_request(surface, payload)
            },
            Request::Popup(PopupRequest { surface, payload }) => {
                self.handle_popup_request(surface, payload)
            },
            Request::CursorImage(cursor) => self.handle_cursor_image(cursor),
            Request::Selection(sel) => self.handle_selection_message(sel),
            Request::PointerConstraint(req) => self.handle_pointer_constraint_request(req),
            Request::TextInput(req) => self.handle_text_input_request(req),
            Request::ClientDisconnected(cid) => {
                let keys: Vec<SurfaceKey> = self
                    .surfaces
                    .all_keys()
                    .into_iter()
                    .filter(|k| k.client == cid)
                    .collect();
                for key in keys {
                    self.on_surface_removed(key)?;
                }
                Ok(())
            },
            Request::Data(_)
            | Request::Activation(_)
            | Request::PointerWarp(_)
            | Request::IdleInhibit(_)
            | Request::IdleNotify(_)
            | Request::KeyboardShortcutsInhibit(_)
            | Request::SystemBell(_)
            | Request::Tablet(_)
            | Request::RemoveAppSessionKeys(_)
            | Request::ActiveAppSessionKeys(_)
            | Request::LocalShmPoolResize { .. }
            | Request::LocalDmabufDestroyBuffer { .. }
            | Request::LocalDmabufDestroyTimeline { .. }
            | Request::OpenUrl(_)
            | Request::LoopbackData { .. }
            | Request::LoopbackClose { .. }
            | Request::ServerInfo { .. }
            | Request::SetLogLevelResult { .. } => Ok(()),
        }
    }

    fn handle_surface_request(
        &mut self,
        surface: ClientSurface,
        payload: SurfaceRequestPayload,
    ) -> Result<()> {
        let key = SurfaceKey::from_client_surface(surface);
        match payload {
            SurfaceRequestPayload::Commit(state) => {
                let is_new_surface = self.surfaces.get(key).is_none();
                let prev_active = self.surfaces.active_toplevel();
                let outcome = self.surfaces.apply_commit(
                    surface,
                    *state,
                    self.config.viewport_width,
                    self.config.viewport_height,
                    self.initial_sync_done,
                )?;
                if is_new_surface || outcome.needs_initial_toplevel_configure {
                    self.send_surface_output_and_scale(surface.surface)?;
                }
                if outcome.needs_initial_toplevel_configure {
                    let cfg_size = SurfaceStore::initial_configure_size(
                        self.config.viewport_width,
                        self.config.viewport_height,
                    );
                    let is_active = self.surfaces.active_toplevel() == Some(key);
                    self.send_toplevel_configure(
                        surface.surface,
                        cfg_size.w,
                        cfg_size.h,
                        is_active,
                    )?;
                    if is_active {
                        self.focus_toplevel_keyboard(surface.surface)?;
                    }
                    self.sync_toplevel_pause_states()?;
                } else if let Some(new_active) = outcome.auto_activated_toplevel
                    && prev_active != Some(new_active)
                {
                    if let Some(old) = prev_active {
                        let cfg_size = SurfaceStore::initial_configure_size(
                            self.config.viewport_width,
                            self.config.viewport_height,
                        );
                        self.send_toplevel_configure(old.surface, cfg_size.w, cfg_size.h, false)?;
                    }
                    self.focus_toplevel_keyboard(new_active.surface)?;
                    self.sync_toplevel_pause_states()?;
                }
                if let Some(mut cfg) = outcome.popup_configure {
                    cfg.serial = self.next_serial();
                    self.wire_writer
                        .write_event(&Event::Popup(PopupEvent::Configure(cfg)))?;
                }
                if outcome.single_pixel_updated {
                    self.actions.push_back(ClientAction::SurfaceFrameReady {
                        client_id: surface.client.0.to_string(),
                        surface_id: surface.surface.0.to_string(),
                        frame_seq: "0".to_string(),
                        width: 1,
                        height: 1,
                        full_upload: true,
                        dirty_rects: vec![DirtyRect {
                            x: 0,
                            y: 0,
                            w: 1,
                            h: 1,
                        }],
                        layers: self.surfaces.composite_layers(),
                    });
                } else if outcome.buffer_detached {
                    self.actions.push_back(ClientAction::CompositeChanged {
                        layers: self.surfaces.composite_layers(),
                    });
                }
                if outcome.toplevels_changed {
                    self.actions.push_back(ClientAction::ToplevelsChanged {
                        toplevels: self.surfaces.toplevel_summaries(),
                    });
                    self.actions.push_back(ClientAction::CompositeChanged {
                        layers: self.surfaces.composite_layers(),
                    });
                }
                Ok(())
            },
            SurfaceRequestPayload::Destroyed => self.on_surface_removed(key),
        }
    }

    fn handle_toplevel_request(
        &mut self,
        surface: ClientSurface,
        payload: ToplevelRequestPayload,
    ) -> Result<()> {
        let key = SurfaceKey::from_client_surface(surface);
        match payload {
            ToplevelRequestPayload::Destroyed => self.on_surface_removed(key),
            ToplevelRequestPayload::SetMaximized => {
                self.surfaces.set_toplevel_state(key, true, false);
                self.send_toplevel_configure(
                    surface.surface,
                    self.config.viewport_width,
                    self.config.viewport_height,
                    self.surfaces.active_toplevel() == Some(key),
                )?;
                self.actions.push_back(ClientAction::ToplevelsChanged {
                    toplevels: self.surfaces.toplevel_summaries(),
                });
                Ok(())
            },
            ToplevelRequestPayload::UnsetMaximized => {
                self.surfaces.set_toplevel_state(key, false, false);
                self.send_toplevel_configure(
                    surface.surface,
                    self.config.viewport_width,
                    self.config.viewport_height,
                    self.surfaces.active_toplevel() == Some(key),
                )?;
                self.actions.push_back(ClientAction::ToplevelsChanged {
                    toplevels: self.surfaces.toplevel_summaries(),
                });
                Ok(())
            },
            ToplevelRequestPayload::SetFullscreen(_) => {
                self.surfaces.set_toplevel_state(key, true, true);
                self.send_toplevel_configure(
                    surface.surface,
                    self.config.viewport_width,
                    self.config.viewport_height,
                    self.surfaces.active_toplevel() == Some(key),
                )?;
                self.actions.push_back(ClientAction::ToplevelsChanged {
                    toplevels: self.surfaces.toplevel_summaries(),
                });
                Ok(())
            },
            ToplevelRequestPayload::UnsetFullscreen => {
                self.surfaces.set_toplevel_state(key, true, false);
                self.send_toplevel_configure(
                    surface.surface,
                    self.config.viewport_width,
                    self.config.viewport_height,
                    self.surfaces.active_toplevel() == Some(key),
                )?;
                self.actions.push_back(ClientAction::ToplevelsChanged {
                    toplevels: self.surfaces.toplevel_summaries(),
                });
                Ok(())
            },
            _ => Ok(()),
        }
    }

    fn handle_popup_request(
        &mut self,
        surface: ClientSurface,
        payload: PopupRequestPayload,
    ) -> Result<()> {
        let key = SurfaceKey::from_client_surface(surface);
        match payload {
            PopupRequestPayload::Destroyed => self.on_surface_removed(key),
            PopupRequestPayload::Reposition { positioner, token } => {
                let serial = self.next_serial();
                let cfg = compute_popup_configure(
                    surface.surface,
                    serial,
                    &positioner,
                    self.config.viewport_width,
                    self.config.viewport_height,
                    PopupConfigureKind::Reposition { token },
                );
                self.surfaces.set_popup_geometry(key, cfg);
                self.wire_writer
                    .write_event(&Event::Popup(PopupEvent::Configure(cfg)))?;
                self.actions.push_back(ClientAction::CompositeChanged {
                    layers: self.surfaces.composite_layers(),
                });
                Ok(())
            },
            PopupRequestPayload::Grab { .. } => Ok(()),
        }
    }

    fn handle_pointer_constraint_request(&mut self, req: PointerConstraintRequest) -> Result<()> {
        match req {
            PointerConstraintRequest::Create {
                id, surface, kind, ..
            } => {
                let key = SurfaceKey::from_client_surface(surface);
                let locked = kind == PointerConstraintKind::Locked;
                self.active_pointer_constraint = Some(ActivePointerConstraint {
                    id,
                    surface: key,
                    kind,
                    active: false,
                });
                if locked {
                    self.actions
                        .push_back(ClientAction::PointerConstraintChanged {
                            locked: true,
                            surface_id: Some(surface.surface.0.to_string()),
                        });
                }
                Ok(())
            },
            PointerConstraintRequest::Destroy { id } => {
                if self
                    .active_pointer_constraint
                    .as_ref()
                    .is_some_and(|c| c.id == id)
                {
                    let was_locked = self
                        .active_pointer_constraint
                        .as_ref()
                        .is_some_and(|c| c.kind == PointerConstraintKind::Locked);
                    self.active_pointer_constraint = None;
                    if was_locked {
                        self.actions
                            .push_back(ClientAction::PointerConstraintChanged {
                                locked: false,
                                surface_id: None,
                            });
                    }
                }
                Ok(())
            },
            PointerConstraintRequest::SetRegion { .. }
            | PointerConstraintRequest::SetCursorPositionHint { .. } => Ok(()),
        }
    }

    fn handle_text_input_request(&mut self, req: TextInputRequest) -> Result<()> {
        match req {
            TextInputRequest::Commit {
                id,
                surface,
                commit_serial,
                action,
            } => {
                let key = SurfaceKey::from_client_surface(surface);
                match action {
                    TextInputCommitAction::Enable(update) => {
                        let ct = update.content_type.unwrap_or_default().sanitized();
                        let purpose = text_input_purpose_u32(ct.purpose);
                        let prev_surface = self.active_text_input.as_ref().map(|t| t.surface);
                        if prev_surface != Some(key) {
                            if let Some(prev) = prev_surface {
                                self.wire_writer.write_event(&Event::TextInput(
                                    TextInputEvent::Leave {
                                        surface: prev.to_client_surface(),
                                    },
                                ))?;
                            }
                            self.wire_writer.write_event(&Event::TextInput(
                                TextInputEvent::Enter { surface },
                            ))?;
                        }
                        self.active_text_input = Some(ActiveTextInput {
                            id,
                            surface: key,
                            commit_serial,
                            purpose,
                            hint: ct.hint,
                        });
                        self.actions.push_back(ClientAction::TextInputChanged {
                            active: true,
                            purpose,
                            hint: ct.hint,
                        });
                    },
                    TextInputCommitAction::Update(update) => {
                        if let Some(ti) = self.active_text_input.as_mut()
                            && ti.id == id
                        {
                            ti.commit_serial = commit_serial;
                            if let Some(ct) = update.content_type {
                                let ct = ct.sanitized();
                                ti.purpose = text_input_purpose_u32(ct.purpose);
                                ti.hint = ct.hint;
                                self.actions.push_back(ClientAction::TextInputChanged {
                                    active: true,
                                    purpose: ti.purpose,
                                    hint: ti.hint,
                                });
                            }
                        }
                    },
                    TextInputCommitAction::Disable => {
                        if let Some(ti) = self.active_text_input.take() {
                            if ti.id == id {
                                self.wire_writer.write_event(&Event::TextInput(
                                    TextInputEvent::Leave {
                                        surface: ti.surface.to_client_surface(),
                                    },
                                ))?;
                                self.actions.push_back(ClientAction::TextInputChanged {
                                    active: false,
                                    purpose: 0,
                                    hint: 0,
                                });
                            } else {
                                self.active_text_input = Some(ti);
                            }
                        }
                    },
                }
                Ok(())
            },
            TextInputRequest::Deactivate { id } => {
                if self
                    .active_text_input
                    .as_ref()
                    .is_some_and(|ti| ti.id == id)
                {
                    let ti = self.active_text_input.take().unwrap();
                    self.wire_writer
                        .write_event(&Event::TextInput(TextInputEvent::Leave {
                            surface: ti.surface.to_client_surface(),
                        }))?;
                    self.actions.push_back(ClientAction::TextInputChanged {
                        active: false,
                        purpose: 0,
                        hint: 0,
                    });
                }
                Ok(())
            },
        }
    }

    fn handle_cursor_image(&mut self, cursor: CursorImage) -> Result<()> {
        match cursor.status {
            CursorImageStatus::Hidden => {
                self.active_cursor_surface = None;
                self.last_cursor_pixels.clear();
                self.actions.push_back(ClientAction::CursorChanged {
                    cursor: CursorAction::Hidden,
                });
            },
            CursorImageStatus::Named(shape) => {
                self.active_cursor_surface = None;
                self.last_cursor_pixels.clear();
                self.actions.push_back(ClientAction::CursorChanged {
                    cursor: CursorAction::Named {
                        shape: cursor_shape_css(shape).to_string(),
                    },
                });
            },
            CursorImageStatus::Surface {
                client_surface,
                hotspot,
            } => {
                let key = SurfaceKey::from_client_surface(client_surface);
                self.active_cursor_surface = Some((key, hotspot));
                if let Some(surf) = self.surfaces.get_mut(key)
                    && surf.vram_resident
                    && surf.pixels.is_empty()
                {
                    surf.vram_resident = false;
                    self.wire_writer.write_event(&Event::Surface(SurfaceEvent {
                        surface_id: key.surface,
                        payload: SurfaceEventPayload::BufferResyncRequested,
                    }))?;
                } else {
                    self.emit_cursor_surface_if_ready(key, hotspot);
                }
            },
        }
        Ok(())
    }

    fn emit_cursor_surface_if_ready(&mut self, key: SurfaceKey, hotspot: Point<i32>) {
        if let Some((w, h, logical_w, logical_h, scale, pixels)) =
            self.surfaces.cursor_surface_pixels(key)
        {
            self.last_cursor_pixels.clear();
            self.last_cursor_pixels.extend_from_slice(pixels);
            self.actions.push_back(ClientAction::CursorChanged {
                cursor: CursorAction::Surface {
                    width: w,
                    height: h,
                    logical_width: logical_w,
                    logical_height: logical_h,
                    scale,
                    hotspot_x: hotspot.x,
                    hotspot_y: hotspot.y,
                },
            });
        }
    }

    fn handle_selection_message(&mut self, msg: SelectionMessage) -> Result<()> {
        match msg {
            SelectionMessage::Offer {
                kind,
                selection_id,
                mime_types,
                ..
            } => {
                if kind != SelectionKind::Clipboard {
                    return Ok(());
                }
                // Clear stale in-flight remote reads on a new Offer (`B8`).
                self.pending_remote_reads.clear();
                if let Some(mime) = select_preferred_clipboard_mime(&mime_types) {
                    if self.pending_remote_reads.len() >= MAX_PENDING_REMOTE_READS {
                        self.pending_remote_reads.clear();
                    }
                    let tid = TransferId(self.next_transfer_id);
                    self.next_transfer_id += 1;
                    self.pending_remote_reads.insert(
                        tid,
                        RemoteClipboardRead {
                            mime_type: mime.clone(),
                            buffer: Vec::new(),
                        },
                    );
                    self.wire_writer
                        .write_event(&Event::Selection(SelectionMessage::Read {
                            kind,
                            selection_id,
                            transfer_id: tid,
                            mime_type: mime,
                        }))?;
                }
                Ok(())
            },
            SelectionMessage::Read {
                kind,
                selection_id,
                transfer_id,
                mime_type,
            } => {
                if kind != SelectionKind::Clipboard {
                    return Ok(());
                }
                let payload = if self.local_clipboard_selection_id == Some(selection_id) {
                    self.lookup_local_clipboard(&mime_type)
                } else {
                    None
                };
                if let Some(bytes) = payload {
                    if bytes.is_empty() {
                        self.wire_writer.write_bulk_event(&Event::Selection(
                            SelectionMessage::Data {
                                transfer_id,
                                chunk: DataToTransfer::empty_eof(),
                            },
                        ))?;
                    } else {
                        let chunks: Vec<&[u8]> = bytes.chunks(CLIPBOARD_CHUNK_BYTES).collect();
                        let last_idx = chunks.len() - 1;
                        for (idx, chunk) in chunks.into_iter().enumerate() {
                            self.wire_writer.write_bulk_event(&Event::Selection(
                                SelectionMessage::Data {
                                    transfer_id,
                                    chunk: DataToTransfer::chunk(chunk.to_vec(), idx == last_idx),
                                },
                            ))?;
                        }
                    }
                } else {
                    self.wire_writer
                        .write_event(&Event::Selection(SelectionMessage::Data {
                            transfer_id,
                            chunk: DataToTransfer::empty_eof(),
                        }))?;
                }
                Ok(())
            },
            SelectionMessage::Data { transfer_id, chunk } => {
                let mut completed: Option<RemoteClipboardRead> = None;
                let mut overflowed = false;
                if let Some(read) = self.pending_remote_reads.get_mut(&transfer_id) {
                    if read.buffer.len().saturating_add(chunk.data.len()) <= MAX_CLIPBOARD_BYTES {
                        read.buffer.extend_from_slice(&chunk.data);
                    } else {
                        overflowed = true;
                    }
                }
                if overflowed {
                    self.pending_remote_reads.remove(&transfer_id);
                    return Ok(());
                }
                if chunk.eof {
                    completed = self.pending_remote_reads.remove(&transfer_id);
                }
                if let Some(done) = completed {
                    let byte_len = done.buffer.len();
                    let mime_type = done.mime_type.clone();
                    self.last_received_clipboard = Some((done.mime_type, done.buffer));
                    self.actions.push_back(ClientAction::ClipboardReceived {
                        mime_type,
                        byte_len,
                    });
                }
                Ok(())
            },
        }
    }

    fn lookup_local_clipboard(&self, requested_mime: &str) -> Option<Vec<u8>> {
        if let Some(exact) = self.local_clipboard_entries.get(requested_mime) {
            return Some(exact.clone());
        }
        if requested_mime.starts_with("text/") || requested_mime.eq_ignore_ascii_case("UTF8_STRING")
        {
            for (mime, bytes) in &self.local_clipboard_entries {
                if mime.starts_with("text/") || mime.eq_ignore_ascii_case("UTF8_STRING") {
                    return Some(bytes.clone());
                }
            }
        }
        None
    }

    /// Publishes a single-MIME local browser clipboard update (echo-suppressed).
    pub fn publish_clipboard(&mut self, mime_type: &str, bytes: Vec<u8>) -> Result<bool> {
        self.publish_clipboard_entries(vec![(mime_type.to_string(), bytes)])
    }

    /// Publishes one or more simultaneous MIME representations (for example,
    /// both `image/png` and `text/plain;charset=utf-8` from a single browser
    /// copy) without one clobbering the other (`B8`), echo-suppressed when
    /// identical to the last remote clipboard update.
    pub fn publish_clipboard_entries(&mut self, entries: Vec<(String, Vec<u8>)>) -> Result<bool> {
        if entries.is_empty() {
            return Ok(false);
        }
        let mut normalized = BTreeMap::new();
        for (mime, bytes) in entries {
            if bytes.len() > MAX_CLIPBOARD_BYTES {
                bail!(
                    "Clipboard payload size {} exceeds limit {MAX_CLIPBOARD_BYTES}.",
                    bytes.len()
                );
            }
            normalized.insert(mime, bytes);
        }
        if normalized.len() == 1
            && let Some((last_mime, last_bytes)) = &self.last_received_clipboard
            && let Some((mime, bytes)) = normalized.iter().next()
            && *bytes == *last_bytes
            && (last_mime == mime || (last_mime.starts_with("text/") && mime.starts_with("text/")))
        {
            return Ok(false);
        }
        if self.local_clipboard_entries == normalized {
            return Ok(false);
        }

        let mut mime_types = Vec::new();
        let mut has_text = false;
        for mime in normalized.keys() {
            mime_types.push(mime.clone());
            if mime.starts_with("text/") {
                has_text = true;
            }
        }
        if has_text {
            for alias in ["text/plain;charset=utf-8", "UTF8_STRING", "text/plain"] {
                if !mime_types.iter().any(|m| m == alias) {
                    mime_types.push(alias.to_string());
                }
            }
        }

        let sel_id = SelectionId(self.next_selection_id);
        self.next_selection_id += 1;
        let serial = self.next_serial();
        self.local_clipboard_selection_id = Some(sel_id);
        self.local_clipboard_entries = normalized;
        self.wire_writer
            .write_event(&Event::Selection(SelectionMessage::Offer {
                kind: SelectionKind::Clipboard,
                selection_id: sel_id,
                serial: Some(serial),
                mime_types,
            }))?;
        Ok(true)
    }

    #[inline]
    fn is_cursor_surface(&self, key: SurfaceKey) -> bool {
        self.active_cursor_surface
            .is_some_and(|(cur_key, _)| cur_key == key)
            || matches!(
                self.surfaces.get(key).and_then(|s| s.role.as_ref()),
                Some(TrackedRole::Cursor { .. })
            )
    }

    fn handle_raw_buffer_start(&mut self, mut header: RawBufferHeader) -> Result<()> {
        if self.active_streaming.is_some() {
            bail!("Received RawBufferStart while another streaming frame is active.");
        }
        let key = SurfaceKey::new(ClientId(header.client), WlSurfaceId(header.surface));
        let meta = header.metadata;
        let _validated = validate_raw_buffer_header(&header)?;

        // Apply tile-cache reset and `20.2.B` band-dictionary ops immediately
        // on frame start so both 1T inline streaming decode and parallel Web
        // Workers have live dictionaries before any tile chunk arrives (`27.1`).
        let reset_was_some = header.reset_tile_cache.is_some();
        if reset_was_some || !header.dict_ops.is_empty() {
            if let Err(err) = self
                .tile_cache
                .apply_header_ops(header.reset_tile_cache, &header.dict_ops)
            {
                self.tile_cache_dirty = true;
                self.vram_l1.clear();
                return Err(err);
            }
            if reset_was_some {
                self.vram_l1.clear();
            }
            if self.config.parallel_workers {
                let encoded = encode_worker_dict_sync(reset_was_some, &header.dict_ops)?;
                let sync_id = self.next_worker_dict_sync_id;
                self.next_worker_dict_sync_id += 1;
                let batch_len = encoded.len();
                self.worker_dict_syncs.insert(sync_id, encoded);
                self.actions.push_back(ClientAction::SyncWorkerDicts {
                    sync_id: sync_id.to_string(),
                    batch_len,
                });
            }
            // Clear applied ops so completion-time `resolve_cache_hits_*` does
            // not re-apply them a second time.
            header.reset_tile_cache = None;
            header.dict_ops.clear();
        }

        let use_vram = self.config.vram_l1_enabled && !self.is_cursor_surface(key);

        // If an incremental frame arrives for a surface that has no matching
        // prior backing (VRAM texture or CPU buffer), keep connection-wide
        // S3-FIFO state in lockstep via `puts_only` streaming and request a
        // full keyframe on completion.
        let puts_only = header.incremental
            && self.surfaces.get(key).is_none_or(|s| {
                let missing_backing = if use_vram {
                    !s.vram_resident
                } else {
                    s.pixels.is_empty()
                };
                missing_backing
                    || s.metadata
                        .is_none_or(|prev| prev.width != meta.width || prev.height != meta.height)
            });

        let (size_changed, tight_stride, vram_cmds) = if puts_only {
            (false, meta.stride as usize, None)
        } else if use_vram {
            let changed = self.surfaces.ensure_vram_surface(key, meta)?;
            let mut cmds = VramCmdEncoder::new();
            if header.incremental {
                for &copy in &header.copy_rects {
                    cmds.push_copy_rect(copy)?;
                }
            }
            (changed, (meta.width as usize) * 4, Some(cmds))
        } else {
            let (changed, stride) = self.surfaces.ensure_pixel_buffer(key, meta)?;
            if header.incremental && !header.copy_rects.is_empty() {
                let surf = self.surfaces.get_mut(key).expect("surface ensured above");
                apply_copy_rects_in_place(&mut surf.pixels, stride, &header.copy_rects);
            }
            (changed, stride, None)
        };

        let frame_id = self.next_streaming_frame_id;
        self.next_streaming_frame_id += 1;
        let expected_tiles = header.tile_rects.len();
        self.active_streaming = Some(ActiveStreamingFrame {
            frame_id,
            key,
            header,
            size_changed,
            tight_stride,
            puts_only,
            reset_was_some,
            vram_cmds,
            all_tiles: Vec::with_capacity(expected_tiles),
            pending_chunks: BTreeMap::new(),
            next_chunk_id: 1,
            wire_ended: false,
        });
        Ok(())
    }

    fn handle_raw_buffer_tile_chunk(&mut self, chunk_tiles: Vec<CompressedTile>) -> Result<()> {
        let Some(active) = self.active_streaming.as_mut() else {
            bail!("Received RawBufferTileChunk without active streaming frame.");
        };
        if active.puts_only {
            active.all_tiles.extend(chunk_tiles);
            return Ok(());
        }

        let key = active.key;
        let has_alpha = active.header.metadata.format == BufferFormat::Argb8888;
        let tight_stride = active.tight_stride;

        if let Some(cmds) = active.vram_cmds.as_mut() {
            let wgsl_enabled = self.config.vram_wgsl_enabled;
            if self.config.parallel_workers {
                let mut handled = vec![false; chunk_tiles.len()];
                for (idx, tile) in chunk_tiles.iter().enumerate() {
                    if matches!(tile.payload, TilePayload::CacheHit(_)) {
                        handled[idx] = true;
                        continue;
                    }
                    let rect = *active
                        .header
                        .tile_rects
                        .get(tile.tile_idx as usize)
                        .context("Streaming tile index out of bounds.")?;
                    if wgsl_enabled {
                        match try_encode_tile_wgsl(
                            rect,
                            rect.x,
                            rect.y,
                            has_alpha,
                            &tile.payload,
                            Some(self.tile_cache.band_dicts()),
                            &mut self.decompressor,
                            cmds,
                        ) {
                            Ok(true) => {
                                handled[idx] = true;
                                continue;
                            },
                            Ok(false) => {},
                            Err(err) => {
                                self.tile_cache_dirty = true;
                                self.vram_l1.clear();
                                self.active_streaming = None;
                                return Err(err);
                            },
                        }
                    }
                    if !is_worker_offload_candidate(&tile.payload, true) {
                        if let Err(err) = decode_tile_to_vram_upload(
                            rect,
                            rect,
                            has_alpha,
                            &tile.payload,
                            Some(self.tile_cache.band_dicts()),
                            &mut self.decompressor,
                            &mut self.vram_tile_scratch,
                            cmds,
                        ) {
                            self.tile_cache_dirty = true;
                            self.vram_l1.clear();
                            self.active_streaming = None;
                            return Err(err);
                        }
                        handled[idx] = true;
                    }
                }
                let (tile_count, packed_jobs) = pack_worker_tile_batch_filtered(
                    &active.header.tile_rects,
                    &chunk_tiles,
                    has_alpha,
                    true,
                    |idx, _| !handled[idx],
                )?;
                if tile_count > 0 {
                    let chunk_id = active.next_chunk_id;
                    active.next_chunk_id = active.next_chunk_id.wrapping_add(1).max(1);
                    let batch_len = packed_jobs.len();
                    let frame_id = active.frame_id;
                    let frame_seq = active.header.frame_seq;
                    active.pending_chunks.insert(chunk_id, packed_jobs);
                    self.actions.push_back(ClientAction::DecodeTileChunk {
                        frame_id: frame_id.to_string(),
                        chunk_id,
                        client_id: key.client.0.to_string(),
                        surface_id: key.surface.0.to_string(),
                        frame_seq: frame_seq.to_string(),
                        tile_count,
                        batch_len,
                    });
                }
            } else {
                for tile in &chunk_tiles {
                    if matches!(tile.payload, TilePayload::CacheHit(_)) {
                        continue;
                    }
                    let rect = *active
                        .header
                        .tile_rects
                        .get(tile.tile_idx as usize)
                        .context("Streaming tile index out of bounds.")?;
                    if wgsl_enabled {
                        match try_encode_tile_wgsl(
                            rect,
                            rect.x,
                            rect.y,
                            has_alpha,
                            &tile.payload,
                            Some(self.tile_cache.band_dicts()),
                            &mut self.decompressor,
                            cmds,
                        ) {
                            Ok(true) => continue,
                            Ok(false) => {},
                            Err(err) => {
                                self.tile_cache_dirty = true;
                                self.vram_l1.clear();
                                self.active_streaming = None;
                                return Err(err);
                            },
                        }
                    }
                    if let Err(err) = decode_tile_to_vram_upload(
                        rect,
                        rect,
                        has_alpha,
                        &tile.payload,
                        Some(self.tile_cache.band_dicts()),
                        &mut self.decompressor,
                        &mut self.vram_tile_scratch,
                        cmds,
                    ) {
                        self.tile_cache_dirty = true;
                        self.vram_l1.clear();
                        self.active_streaming = None;
                        return Err(err);
                    }
                }
            }
            active.all_tiles.extend(chunk_tiles);
            return Ok(());
        }

        if self.config.parallel_workers {
            // Fill non-offloadable non-hit tiles (`Solid`, `W2`) directly on the
            // main thread immediately as the chunk arrives.
            {
                let surf = self
                    .surfaces
                    .get_mut(key)
                    .context("Streaming surface disappeared mid-frame.")?;
                for tile in &chunk_tiles {
                    if matches!(tile.payload, TilePayload::CacheHit(_))
                        || is_worker_offload_candidate(&tile.payload, true)
                    {
                        continue;
                    }
                    let rect = *active
                        .header
                        .tile_rects
                        .get(tile.tile_idx as usize)
                        .context("Streaming tile index out of bounds.")?;
                    if let Err(err) = unfilter_single_tile_with_stride(
                        rect,
                        rect.x as usize,
                        rect.y as usize,
                        has_alpha,
                        &tile.payload,
                        Some(self.tile_cache.band_dicts()),
                        &mut self.decompressor,
                        &mut surf.pixels,
                        tight_stride,
                    ) {
                        self.tile_cache_dirty = true;
                        self.active_streaming = None;
                        return Err(err);
                    }
                }
            }

            let (tile_count, packed_jobs) =
                pack_worker_tile_batch(&active.header.tile_rects, &chunk_tiles, has_alpha, true)?;
            if tile_count > 0 {
                let chunk_id = active.next_chunk_id;
                active.next_chunk_id = active.next_chunk_id.wrapping_add(1).max(1);
                let batch_len = packed_jobs.len();
                let frame_id = active.frame_id;
                let frame_seq = active.header.frame_seq;
                active.pending_chunks.insert(chunk_id, packed_jobs);
                self.actions.push_back(ClientAction::DecodeTileChunk {
                    frame_id: frame_id.to_string(),
                    chunk_id,
                    client_id: key.client.0.to_string(),
                    surface_id: key.surface.0.to_string(),
                    frame_seq: frame_seq.to_string(),
                    tile_count,
                    batch_len,
                });
            }
            active.all_tiles.extend(chunk_tiles);
            return Ok(());
        }

        // Single-threaded incremental streaming decode (`27.1`): decode each
        // non-hit tile immediately as its chunk arrives instead of waiting for
        // the end of the frame.
        {
            let surf = self
                .surfaces
                .get_mut(key)
                .context("Streaming surface disappeared mid-frame.")?;
            for tile in &chunk_tiles {
                if matches!(tile.payload, TilePayload::CacheHit(_)) {
                    continue;
                }
                let rect = *active
                    .header
                    .tile_rects
                    .get(tile.tile_idx as usize)
                    .context("Streaming tile index out of bounds.")?;
                if let Err(err) = unfilter_single_tile_with_stride(
                    rect,
                    rect.x as usize,
                    rect.y as usize,
                    has_alpha,
                    &tile.payload,
                    Some(self.tile_cache.band_dicts()),
                    &mut self.decompressor,
                    &mut surf.pixels,
                    tight_stride,
                ) {
                    self.tile_cache_dirty = true;
                    self.active_streaming = None;
                    return Err(err);
                }
            }
        }
        active.all_tiles.extend(chunk_tiles);
        Ok(())
    }

    fn handle_raw_buffer_end(&mut self) -> Result<()> {
        let ready = {
            let Some(active) = self.active_streaming.as_mut() else {
                bail!("Received RawBufferEnd without active streaming frame.");
            };
            active.wire_ended = true;
            active.pending_chunks.is_empty()
        };
        if ready {
            self.complete_streaming_frame()?;
        }
        Ok(())
    }

    /// Completes a previously emitted [`ClientAction::DecodeTileChunk`] by
    /// blitting worker-decoded BGRA pixels into the active surface. When the
    /// final chunk of a completed stream finishes, commits S3-FIFO state in
    /// lockstep, emits `SurfaceFrameReady` atomically, and resumes wire
    /// draining (`27.1`).
    pub fn finish_tile_chunk(
        &mut self,
        frame_id: u64,
        chunk_id: u32,
        decoded_batch: &[u8],
    ) -> Result<()> {
        let ready = {
            let Some(active) = self.active_streaming.as_mut() else {
                bail!("No active streaming frame for frame_id {frame_id}.");
            };
            if active.frame_id != frame_id {
                bail!(
                    "Streaming frame_id mismatch: got {frame_id}, expected {}.",
                    active.frame_id
                );
            }
            if active.pending_chunks.remove(&chunk_id).is_none() {
                bail!("Unknown or already-completed chunk_id {chunk_id} for frame {frame_id}.");
            }
            let key = active.key;
            let meta = active.header.metadata;
            let tight_stride = active.tight_stride;
            if let Some(cmds) = active.vram_cmds.as_mut() {
                if let Err(err) = for_each_worker_decoded_tile(
                    decoded_batch,
                    &active.header.tile_rects,
                    meta.width as u32,
                    meta.height as u32,
                    |rect, bgra| cmds.push_upload_cpu_tile(rect, bgra),
                ) {
                    self.tile_cache_dirty = true;
                    self.vram_l1.clear();
                    self.active_streaming = None;
                    return Err(err);
                }
            } else {
                let surf = self
                    .surfaces
                    .get_mut(key)
                    .context("Streaming surface disappeared before chunk completion.")?;
                if let Err(err) = apply_worker_decoded_batch(
                    decoded_batch,
                    &active.header.tile_rects,
                    &mut surf.pixels,
                    tight_stride,
                    meta.width as u32,
                    meta.height as u32,
                ) {
                    self.tile_cache_dirty = true;
                    self.active_streaming = None;
                    return Err(err);
                }
            }
            active.wire_ended && active.pending_chunks.is_empty()
        };
        if ready {
            self.complete_streaming_frame()?;
            self.drain_wire()?;
        }
        Ok(())
    }

    /// Inline 1T fallback for a chunk whose Web Worker failed or timed out,
    /// preserving deterministic S3-FIFO lockstep without tearing down the
    /// display connection.
    pub fn fallback_tile_chunk(&mut self, frame_id: u64, chunk_id: u32) -> Result<()> {
        let ready = {
            let Some(active) = self.active_streaming.as_mut() else {
                bail!("No active streaming frame for fallback frame_id {frame_id}.");
            };
            if active.frame_id != frame_id {
                bail!(
                    "Streaming fallback frame_id mismatch: got {frame_id}, expected {}.",
                    active.frame_id
                );
            }
            let Some(packed) = active.pending_chunks.remove(&chunk_id) else {
                bail!("Unknown chunk_id {chunk_id} for inline fallback on frame {frame_id}.");
            };
            let key = active.key;
            let tight_stride = active.tight_stride;
            if let Some(cmds) = active.vram_cmds.as_mut() {
                if let Err(err) = decode_worker_batch_inline_each(
                    &packed,
                    Some(self.tile_cache.band_dicts()),
                    &mut self.decompressor,
                    &mut self.vram_tile_scratch,
                    |rect, bgra| cmds.push_upload_cpu_tile(rect, bgra),
                ) {
                    self.tile_cache_dirty = true;
                    self.vram_l1.clear();
                    self.active_streaming = None;
                    return Err(err);
                }
            } else {
                let surf = self
                    .surfaces
                    .get_mut(key)
                    .context("Streaming surface disappeared before inline fallback.")?;
                if let Err(err) = decode_worker_batch_inline(
                    &packed,
                    Some(self.tile_cache.band_dicts()),
                    &mut self.decompressor,
                    &mut surf.pixels,
                    tight_stride,
                ) {
                    self.tile_cache_dirty = true;
                    self.active_streaming = None;
                    return Err(err);
                }
            }
            active.wire_ended && active.pending_chunks.is_empty()
        };
        if ready {
            self.complete_streaming_frame()?;
            self.drain_wire()?;
        }
        Ok(())
    }

    fn encode_vram_frame_completion(
        &mut self,
        active: &ActiveStreamingFrame,
        cmds: &mut VramCmdEncoder,
    ) -> Result<()> {
        let mut same_frame_puts: BTreeMap<u32, TileRect> = BTreeMap::new();
        for tile in &active.all_tiles {
            if let Some(put) = tile.cache_put {
                let rect = *active
                    .header
                    .tile_rects
                    .get(tile.tile_idx as usize)
                    .context("VRAM CachePut tile_idx out of bounds.")?;
                if same_frame_puts.insert(put.slot_id, rect).is_some() {
                    bail!("Duplicate CachePut slot_id {} in frame.", put.slot_id);
                }
            }
        }

        let wgsl_enabled = self.config.vram_wgsl_enabled;
        let mut pending_l1_promotes: Vec<(u32, TileRect)> = Vec::new();

        // Pass 1: Resolve all CacheHits before issuing any L1 promotions so a
        // same-frame promotion can never evict an L1 entry needed by another
        // CacheHit in this frame.
        for tile in &active.all_tiles {
            let TilePayload::CacheHit(hit) = tile.payload else {
                continue;
            };
            let hit_rect = *active
                .header
                .tile_rects
                .get(tile.tile_idx as usize)
                .context("VRAM CacheHit tile_idx out of bounds.")?;

            if let Some(&put_rect) = same_frame_puts.get(&hit.slot_id) {
                let (src_x, src_y, rw, rh) =
                    resolve_cache_hit_region(put_rect.w, put_rect.h, hit.region)?;
                if rw != hit_rect.w || rh != hit_rect.h {
                    bail!(
                        "Same-frame CacheHit region {rw}x{rh} != dst {}x{}.",
                        hit_rect.w,
                        hit_rect.h
                    );
                }
                cmds.push_copy_rect(CopyRect {
                    src_x: put_rect.x + src_x as u32,
                    src_y: put_rect.y + src_y as u32,
                    dst_x: hit_rect.x,
                    dst_y: hit_rect.y,
                    w: hit_rect.w,
                    h: hit_rect.h,
                })?;
                continue;
            }

            let Some((slot_w, slot_h, slot_has_alpha, l2_payload)) =
                self.tile_cache.l2_slot_payload(hit.slot_id)
            else {
                bail!("VRAM CacheHit references empty L2 slot {}.", hit.slot_id);
            };
            let (src_x, src_y, rw, rh) =
                resolve_cache_hit_region(u32::from(slot_w), u32::from(slot_h), hit.region)?;
            if rw != hit_rect.w || rh != hit_rect.h {
                bail!(
                    "VRAM CacheHit region {rw}x{rh} != dst {}x{}.",
                    hit_rect.w,
                    hit_rect.h
                );
            }

            if let Some(atlas_slot) = self.vram_l1.get(hit.slot_id, slot_w, slot_h) {
                cmds.push_copy_from_l1(
                    atlas_slot,
                    src_x as u16,
                    src_y as u16,
                    hit_rect.x as u16,
                    hit_rect.y as u16,
                    hit_rect.w as u16,
                    hit_rect.h as u16,
                );
                continue;
            }

            // L2-only hit (evicted from 1,024-slot VRAM L1 or post-device-lost):
            // decode via WGSL or CPU tile scratch and promote full tiles to VRAM L1.
            let l2_src_rect = TileRect {
                x: 0,
                y: 0,
                w: u32::from(slot_w),
                h: u32::from(slot_h),
            };
            if hit.region == CacheHitRegion::Full {
                let encoded_wgsl = if wgsl_enabled {
                    try_encode_tile_wgsl(
                        l2_src_rect,
                        hit_rect.x,
                        hit_rect.y,
                        slot_has_alpha,
                        l2_payload,
                        Some(self.tile_cache.band_dicts()),
                        &mut self.decompressor,
                        cmds,
                    )?
                } else {
                    false
                };
                if !encoded_wgsl {
                    decode_tile_to_vram_upload(
                        l2_src_rect,
                        hit_rect,
                        slot_has_alpha,
                        l2_payload,
                        Some(self.tile_cache.band_dicts()),
                        &mut self.decompressor,
                        &mut self.vram_tile_scratch,
                        cmds,
                    )?;
                }
                pending_l1_promotes.push((hit.slot_id, hit_rect));
            } else {
                let parent_px = l2_src_rect.checked_pixels()?;
                let parent_bytes = parent_px
                    .checked_mul(4)
                    .context("L2 quadrant parent byte len overflow.")?;
                let parent_stride = (slot_w as usize) * 4;
                self.vram_tile_scratch.clear();
                self.vram_tile_scratch.resize(parent_bytes, 0);
                unfilter_single_tile_with_stride(
                    l2_src_rect,
                    0,
                    0,
                    slot_has_alpha,
                    l2_payload,
                    Some(self.tile_cache.band_dicts()),
                    &mut self.decompressor,
                    &mut self.vram_tile_scratch,
                    parent_stride,
                )?;
                let row_bytes = (rw as usize) * 4;
                let mut sub_bgra = vec![0u8; row_bytes * (rh as usize)];
                for row in 0..(rh as usize) {
                    let s = (src_y + row) * parent_stride + src_x * 4;
                    sub_bgra[row * row_bytes..(row + 1) * row_bytes]
                        .copy_from_slice(&self.vram_tile_scratch[s..s + row_bytes]);
                }
                cmds.push_upload_cpu_tile(hit_rect, &sub_bgra)?;
            }
        }

        // Pass 2: Promote full L2-only hits and new CachePut tiles into the
        // VRAM L1 texture-array atlas via GPU-local copies.
        for (slot_id, rect) in pending_l1_promotes.into_iter().chain(same_frame_puts) {
            if (rect.w as usize) <= TILE_W && (rect.h as usize) <= TILE_H {
                let atlas_slot = self.vram_l1.put(slot_id, rect.w as u16, rect.h as u16);
                cmds.push_promote_to_l1(atlas_slot, rect)?;
            }
        }
        Ok(())
    }

    fn complete_streaming_frame(&mut self) -> Result<()> {
        let Some(mut active) = self.active_streaming.take() else {
            return Ok(());
        };
        let key = active.key;
        let validated = validate_raw_buffer_header(&active.header)?;

        if active.puts_only {
            let puts_res = decompress_cache_puts_only_owned_tiles(
                validated,
                active.all_tiles,
                &mut self.decompressor,
                &mut self.tile_cache,
            );
            match puts_res {
                Ok(()) => {
                    if active.reset_was_some {
                        self.tile_cache_dirty = false;
                    }
                    if active.header.cache_seq > 0 {
                        self.last_cache_seq = active.header.cache_seq;
                    }
                },
                Err(err) => {
                    self.tile_cache_dirty = true;
                    return Err(err);
                },
            }
            self.wire_writer.write_event(&Event::Surface(SurfaceEvent {
                surface_id: key.surface,
                payload: SurfaceEventPayload::BufferResyncRequested,
            }))?;
            return self.send_frame_ack(active.header.frame_seq, 0);
        }

        if let Some(mut cmds) = active.vram_cmds.take() {
            if let Err(err) = self.encode_vram_frame_completion(&active, &mut cmds) {
                self.vram_l1.clear();
                self.tile_cache_dirty = true;
                return Err(err);
            }

            // Pass 3: Commit S3-FIFO L2 state in lockstep with `wprsd`.
            if let Err(err) = decompress_cache_puts_only_owned_tiles(
                validated,
                active.all_tiles,
                &mut self.decompressor,
                &mut self.tile_cache,
            ) {
                self.vram_l1.clear();
                self.tile_cache_dirty = true;
                return Err(err);
            }

            if active.reset_was_some {
                self.tile_cache_dirty = false;
            }
            if active.header.cache_seq > 0 {
                self.last_cache_seq = active.header.cache_seq;
            }
            if let Some(surf) = self.surfaces.get_mut(key) {
                surf.video_active = false;
                surf.last_frame_seq = active.header.frame_seq;
            }
            self.last_vram_cmds = cmds.finish();
            let cmd_len = self.last_vram_cmds.len();
            self.actions.push_back(ClientAction::VramFrameReady {
                client_id: key.client.0.to_string(),
                surface_id: key.surface.0.to_string(),
                frame_seq: active.header.frame_seq.to_string(),
                width: active.header.metadata.width as u32,
                height: active.header.metadata.height as u32,
                cmd_len,
                layers: self.surfaces.composite_layers(),
            });
            return self.send_frame_ack(active.header.frame_seq, 0);
        }

        let resolve_res = {
            let surf = self
                .surfaces
                .get_mut(key)
                .context("Streaming surface disappeared at frame completion.")?;
            resolve_cache_hits_and_commit_owned_with_stride(
                validated,
                active.all_tiles,
                &mut self.decompressor,
                &mut surf.pixels,
                active.tight_stride,
                &mut self.tile_cache,
            )
        };
        if let Err(err) = resolve_res {
            self.tile_cache_dirty = true;
            return Err(err);
        }

        self.finalize_decoded_raw_buffer(
            key,
            &active.header,
            active.size_changed,
            active.reset_was_some,
        )
    }

    fn finalize_decoded_raw_buffer(
        &mut self,
        key: SurfaceKey,
        header: &RawBufferHeader,
        size_changed: bool,
        reset_was_some: bool,
    ) -> Result<()> {
        if reset_was_some {
            self.tile_cache_dirty = false;
        }
        if header.cache_seq > 0 {
            self.last_cache_seq = header.cache_seq;
        }
        if let Some(surf) = self.surfaces.get_mut(key) {
            surf.video_active = false;
            surf.last_frame_seq = header.frame_seq;
        }

        if let Some((cur_key, hotspot)) = self.active_cursor_surface
            && cur_key == key
        {
            self.emit_cursor_surface_if_ready(key, hotspot);
        }

        let full_upload = !header.incremental || size_changed || !header.copy_rects.is_empty();
        let dirty_rects = if full_upload {
            Vec::new()
        } else {
            let mut rects = Vec::with_capacity(header.tile_rects.len() + header.copy_rects.len());
            for c in &header.copy_rects {
                rects.push(DirtyRect::from_copy_dst(*c));
            }
            for r in &header.tile_rects {
                rects.push(DirtyRect::from_tile(*r));
            }
            rects
        };

        self.actions.push_back(ClientAction::SurfaceFrameReady {
            client_id: key.client.0.to_string(),
            surface_id: key.surface.0.to_string(),
            frame_seq: header.frame_seq.to_string(),
            width: header.metadata.width as u32,
            height: header.metadata.height as u32,
            full_upload,
            dirty_rects,
            layers: self.surfaces.composite_layers(),
        });

        self.send_frame_ack(header.frame_seq, 0)
    }

    fn handle_video_frame(&mut self, frame: VideoFrame) -> Result<()> {
        if !self.config.supports_codec(frame.codec) {
            bail!(
                "Received unnegotiated {:?} VideoFrame; browser did not advertise {:?}.",
                frame.codec,
                frame.codec
            );
        }
        let key = SurfaceKey::new(frame.client, frame.surface);
        let prev_size_changed = self.surfaces.get(key).is_some_and(|s| {
            s.metadata.is_some_and(|prev| {
                prev.width != frame.metadata.width || prev.height != frame.metadata.height
            })
        });
        if prev_size_changed {
            // Reclaim stale CPU pixel buffer on video surface resize (`W4`).
            self.surfaces.clear_surface_pixels(key);
        }
        let content_type = {
            let surf = self.surfaces.ensure_surface(key)?;
            surf.metadata = Some(frame.metadata);
            surf.has_buffer = true;
            surf.video_active = true;
            surf.last_frame_seq = frame.frame_seq;
            surf.content_type
        };

        // Cap retained unconsumed video payloads so a stalled decoder cannot
        // exhaust WASM memory.
        while self.video_payloads.len() >= MAX_PENDING_VIDEO_PAYLOADS {
            if let Some(oldest) = self.video_payloads.keys().next().copied() {
                self.video_payloads.remove(&oldest);
            }
        }
        let payload_id = self.next_video_payload_id;
        self.next_video_payload_id += 1;
        self.video_payloads.insert(
            payload_id,
            PendingVideoPayload {
                key,
                bytes: frame.payload,
            },
        );

        self.actions.push_back(ClientAction::VideoFrameReady {
            payload_id: payload_id.to_string(),
            client_id: frame.client.0.to_string(),
            surface_id: frame.surface.0.to_string(),
            frame_seq: frame.frame_seq.to_string(),
            codec: frame.codec.as_str().to_string(),
            color_space: video_color_space_str(frame.color_space).to_string(),
            content_type: content_type_str(content_type).to_string(),
            capture_ts_us: frame.capture_ts_us.to_string(),
            buf_width: frame.metadata.width as u32,
            buf_height: frame.metadata.height as u32,
            dst_x: frame.dst_x,
            dst_y: frame.dst_y,
            dst_width: frame.dst_width,
            dst_height: frame.dst_height,
            encoded_width: frame.encoded_width,
            encoded_height: frame.encoded_height,
            is_keyframe: frame.is_keyframe,
            layers: self.surfaces.composite_layers(),
        });
        Ok(())
    }

    fn send_frame_ack(&mut self, seq: u64, decode_us: u32) -> Result<()> {
        self.wire_writer.write_interactive_event(&Event::FrameAck {
            seq,
            queue_depth: 0,
            decode_us,
            client_recv_us: 0,
            cache_state_digest: self.tile_cache.state_digest(),
        })
    }

    /// Direct numeric high-frequency input methods (`G6`, bypassing JSON).
    pub fn pointer_motion(&mut self, x: f64, y: f64) -> Result<()> {
        if !self.handshake_accepted || !x.is_finite() || !y.is_finite() {
            return Ok(());
        }
        let Some((sid, lx, ly, _)) = self.surfaces.hit_test(x, y) else {
            return Ok(());
        };
        let mut frame = Vec::with_capacity(3);
        self.append_hover_transition(sid, lx, ly, &mut frame);
        let time = self.next_time();
        frame.push(PointerEvent {
            surface_id: sid,
            position: Point { x: lx, y: ly },
            kind: PointerEventKind::Motion { time },
        });
        self.wire_writer
            .write_interactive_event(&Event::PointerFrame(frame))
    }

    pub fn pointer_button(&mut self, x: f64, y: f64, button: u32, pressed: bool) -> Result<()> {
        if !self.handshake_accepted || !x.is_finite() || !y.is_finite() {
            return Ok(());
        }
        let Some((sid, lx, ly, is_popup)) = self.surfaces.hit_test(x, y) else {
            return Ok(());
        };
        if pressed && !is_popup {
            let popups = self.surfaces.active_popups();
            for pkey in popups {
                self.wire_writer
                    .write_event(&Event::Popup(PopupEvent::Done(pkey.surface)))?;
            }
        }
        let mut frame = Vec::with_capacity(3);
        self.append_hover_transition(sid, lx, ly, &mut frame);
        let time = self.next_time();
        let serial = self.next_serial();
        frame.push(PointerEvent {
            surface_id: sid,
            position: Point { x: lx, y: ly },
            kind: if pressed {
                PointerEventKind::Press {
                    time,
                    button,
                    serial,
                }
            } else {
                PointerEventKind::Release {
                    time,
                    button,
                    serial,
                }
            },
        });
        self.wire_writer
            .write_interactive_event(&Event::PointerFrame(frame))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pointer_axis(
        &mut self,
        x: f64,
        y: f64,
        dx: f64,
        dy: f64,
        v120_x: i32,
        v120_y: i32,
        discrete: bool,
        stop_x: bool,
        stop_y: bool,
    ) -> Result<()> {
        if !self.handshake_accepted
            || !x.is_finite()
            || !y.is_finite()
            || !dx.is_finite()
            || !dy.is_finite()
        {
            return Ok(());
        }
        let Some((sid, lx, ly, _)) = self.surfaces.hit_test(x, y) else {
            return Ok(());
        };
        let mut frame = Vec::with_capacity(3);
        self.append_hover_transition(sid, lx, ly, &mut frame);
        let time = self.next_time();
        frame.push(PointerEvent {
            surface_id: sid,
            position: Point { x: lx, y: ly },
            kind: PointerEventKind::Axis {
                time,
                horizontal: AxisScroll {
                    absolute: dx,
                    v120: v120_x,
                    stop: stop_x,
                    relative_direction: AxisRelativeDirection::Identical,
                },
                vertical: AxisScroll {
                    absolute: dy,
                    v120: v120_y,
                    stop: stop_y,
                    relative_direction: AxisRelativeDirection::Identical,
                },
                source: Some(if discrete {
                    AxisSource::Wheel
                } else {
                    AxisSource::Continuous
                }),
            },
        });
        self.wire_writer
            .write_interactive_event(&Event::PointerFrame(frame))
    }

    pub fn pointer_relative_motion(
        &mut self,
        utime_us: u64,
        dx: f64,
        dy: f64,
        dx_unaccel: f64,
        dy_unaccel: f64,
    ) -> Result<()> {
        if !self.handshake_accepted
            || !dx.is_finite()
            || !dy.is_finite()
            || !dx_unaccel.is_finite()
            || !dy_unaccel.is_finite()
        {
            return Ok(());
        }
        self.wire_writer
            .write_interactive_event(&Event::PointerRelativeMotion(PointerRelativeMotionEvent {
                utime: utime_us,
                dx,
                dy,
                dx_unaccel,
                dy_unaccel,
            }))
    }

    pub fn pointer_leave(&mut self) -> Result<()> {
        if !self.handshake_accepted {
            return Ok(());
        }
        if let Some(prev) = self.hovered_surface.take() {
            let serial = self.next_serial();
            self.wire_writer
                .write_interactive_event(&Event::PointerFrame(vec![PointerEvent {
                    surface_id: prev,
                    position: Point { x: 0.0, y: 0.0 },
                    kind: PointerEventKind::Leave { serial },
                }]))?;
        }
        Ok(())
    }

    pub fn keyboard_key(&mut self, evdev_code: u32, pressed: bool) -> Result<()> {
        if !self.handshake_accepted {
            return Ok(());
        }
        if let Some(active) = self.surfaces.active_toplevel() {
            self.focus_toplevel_keyboard(active.surface)?;
        }
        let serial = self.next_serial();
        let time = self.next_time();
        self.wire_writer
            .write_interactive_event(&Event::KeyboardEvent(KeyboardEvent::Key(KeyInner {
                serial,
                time,
                raw_code: evdev_code,
                state: if pressed {
                    KeyState::Pressed
                } else {
                    KeyState::Released
                },
            })))
    }

    pub fn keyboard_modifiers(
        &mut self,
        depressed: u32,
        latched: u32,
        locked: u32,
        group: u32,
    ) -> Result<()> {
        if !self.handshake_accepted {
            return Ok(());
        }
        let serial = self.next_serial();
        self.wire_writer
            .write_interactive_event(&Event::KeyboardEvent(KeyboardEvent::Modifiers {
                serial,
                raw_modifiers: RawModifiers {
                    depressed,
                    latched,
                    locked,
                },
                layout_index: group,
            }))
    }

    pub fn frame_ack(&mut self, seq: u64) -> Result<()> {
        if !self.handshake_accepted {
            return Ok(());
        }
        self.send_frame_ack(seq, 0)
    }

    pub fn heartbeat(&mut self, seq: u64) -> Result<()> {
        if !self.handshake_accepted {
            return Ok(());
        }
        self.wire_writer.write_interactive_event(&Event::Heartbeat {
            seq,
            last_rtt_us: None,
        })
    }

    /// Processes a low-frequency control [`ClientInput`] from TypeScript.
    pub fn push_input(&mut self, input: ClientInput) -> Result<()> {
        if !self.handshake_accepted {
            return Ok(());
        }
        match input {
            ClientInput::ViewportResize {
                width,
                height,
                scale_factor,
                physical_width,
                physical_height,
                refresh_rate_mhz,
            } => {
                self.config.viewport_width = width.max(320);
                self.config.viewport_height = height.max(240);
                self.config.physical_width = physical_width.max(0);
                self.config.physical_height = physical_height.max(0);
                self.config.scale_factor = sanitize_scale_factor(scale_factor);
                if refresh_rate_mhz > 0 {
                    self.config.refresh_rate_mhz = sanitize_refresh_rate_mhz(refresh_rate_mhz);
                }
                let output_info = self.build_output_info();
                self.wire_writer
                    .write_event(&Event::Output(Box::new(OutputEvent::Update(output_info))))?;
                // Broadcast updated scale and output membership to ALL mapped
                // surfaces (toplevels, subsurfaces, popups, cursors — `B10`).
                for key in self.surfaces.all_keys() {
                    self.send_surface_output_and_scale(key.surface)?;
                }
                if let Some(active) = self.surfaces.active_toplevel() {
                    self.send_toplevel_configure(
                        active.surface,
                        self.config.viewport_width,
                        self.config.viewport_height,
                        true,
                    )?;
                }
                Ok(())
            },
            ClientInput::ActivateToplevel {
                client_id,
                surface_id,
            } => {
                let key = parse_surface_key(&client_id, &surface_id)?;
                let prev = self.surfaces.active_toplevel();
                if self.surfaces.set_active_toplevel(key) {
                    if let Some(old) = prev {
                        self.send_toplevel_configure(
                            old.surface,
                            self.config.viewport_width,
                            self.config.viewport_height,
                            false,
                        )?;
                    }
                    self.send_surface_output_and_scale(key.surface)?;
                    self.send_toplevel_configure(
                        key.surface,
                        self.config.viewport_width,
                        self.config.viewport_height,
                        true,
                    )?;
                    self.focus_toplevel_keyboard(key.surface)?;
                    self.sync_toplevel_pause_states()?;
                    self.actions.push_back(ClientAction::ToplevelsChanged {
                        toplevels: self.surfaces.toplevel_summaries(),
                    });
                    self.actions.push_back(ClientAction::CompositeChanged {
                        layers: self.surfaces.composite_layers(),
                    });
                }
                Ok(())
            },
            ClientInput::CloseToplevel {
                client_id,
                surface_id,
            } => {
                let key = parse_surface_key(&client_id, &surface_id)?;
                self.wire_writer
                    .write_event(&Event::Toplevel(ToplevelEvent::Close(ToplevelClose {
                        surface_id: key.surface,
                    })))
            },
            ClientInput::PointerLockChanged { locked } => {
                self.pointer_locked = locked;
                if let Some(constraint) = self.active_pointer_constraint.as_mut()
                    && constraint.active != locked
                {
                    constraint.active = locked;
                    let ev = if locked {
                        PointerConstraintEvent::Active { id: constraint.id }
                    } else {
                        PointerConstraintEvent::Inactive { id: constraint.id }
                    };
                    self.wire_writer
                        .write_event(&Event::PointerConstraint(ev))?;
                }
                Ok(())
            },
            ClientInput::VisibilityChanged { visible } => {
                self.tab_visible = visible;
                self.sync_toplevel_pause_states()
            },
            ClientInput::RequestBufferResync {
                client_id,
                surface_id,
            } => {
                let key = parse_surface_key(&client_id, &surface_id)?;
                self.wire_writer.write_event(&Event::Surface(SurfaceEvent {
                    surface_id: key.surface,
                    payload: SurfaceEventPayload::BufferResyncRequested,
                }))
            },
            ClientInput::RequestVideoKeyframe {
                client_id,
                surface_id,
            } => {
                let key = parse_surface_key(&client_id, &surface_id)?;
                self.wire_writer.write_event(&Event::Surface(SurfaceEvent {
                    surface_id: key.surface,
                    payload: SurfaceEventPayload::VideoKeyframeRequested,
                }))
            },
            ClientInput::TextInputCommit { text } => {
                let Some(ti) = self.active_text_input.as_ref() else {
                    return Ok(());
                };
                let Some(commit_string) = TextInputCommitString::sanitize(Some(text)) else {
                    return Ok(());
                };
                self.wire_writer
                    .write_event(&Event::TextInput(TextInputEvent::Done(TextInputDone {
                        target_id: ti.id,
                        serial: ti.commit_serial,
                        preedit: Some(TextInputPreedit {
                            text: None,
                            cursor_begin: -1,
                            cursor_end: -1,
                        }),
                        commit_string: Some(commit_string),
                        delete_surrounding: None,
                    })))
            },
            ClientInput::TextInputPreedit {
                text,
                cursor_begin,
                cursor_end,
            } => {
                let Some(ti) = self.active_text_input.as_ref() else {
                    return Ok(());
                };
                let preedit = TextInputPreedit::sanitize(text, cursor_begin, cursor_end);
                self.wire_writer
                    .write_event(&Event::TextInput(TextInputEvent::Done(TextInputDone {
                        target_id: ti.id,
                        serial: ti.commit_serial,
                        preedit,
                        commit_string: None,
                        delete_surrounding: None,
                    })))
            },
            ClientInput::SetKeymap { keymap } => self
                .wire_writer
                .write_event(&Event::KeyboardEvent(KeyboardEvent::Keymap(keymap))),
            ClientInput::VramLost {
                vram_l1_enabled,
                vram_wgsl_enabled,
            } => {
                self.vram_l1.clear();
                self.last_vram_cmds.clear();
                self.config.vram_l1_enabled = vram_l1_enabled;
                self.config.vram_wgsl_enabled = vram_l1_enabled && vram_wgsl_enabled;
                let lost_keys = self.surfaces.mark_all_vram_lost();
                for key in lost_keys {
                    self.wire_writer.write_event(&Event::Surface(SurfaceEvent {
                        surface_id: key.surface,
                        payload: SurfaceEventPayload::BufferResyncRequested,
                    }))?;
                }
                Ok(())
            },
        }
    }

    fn append_hover_transition(
        &mut self,
        sid: WlSurfaceId,
        lx: f64,
        ly: f64,
        frame: &mut Vec<PointerEvent>,
    ) {
        if self.hovered_surface == Some(sid) {
            return;
        }
        if let Some(prev) = self.hovered_surface {
            let serial = self.next_serial();
            frame.push(PointerEvent {
                surface_id: prev,
                position: Point { x: 0.0, y: 0.0 },
                kind: PointerEventKind::Leave { serial },
            });
        }
        let serial = self.next_serial();
        frame.push(PointerEvent {
            surface_id: sid,
            position: Point { x: lx, y: ly },
            kind: PointerEventKind::Enter { serial },
        });
        self.hovered_surface = Some(sid);
    }

    #[inline]
    pub fn poll_action(&mut self) -> Option<ClientAction> {
        self.actions.pop_front()
    }

    #[inline]
    pub fn has_outbound(&self) -> bool {
        self.wire_writer.has_outbound()
    }

    #[inline]
    pub fn has_interactive_outbound(&self) -> bool {
        self.wire_writer.has_interactive_outbound()
    }

    #[inline]
    pub fn has_bulk_outbound(&self) -> bool {
        self.wire_writer.has_bulk_outbound()
    }

    #[inline]
    pub fn take_outbound(&mut self) -> Vec<u8> {
        self.wire_writer.take_outbound()
    }

    #[inline]
    pub fn take_interactive_outbound(&mut self) -> Vec<u8> {
        self.wire_writer.take_interactive_outbound()
    }

    #[inline]
    pub fn take_bulk_chunk(&mut self) -> Vec<u8> {
        self.wire_writer.take_bulk_chunk()
    }

    pub fn surface_pixels(&self, client_id: u64, surface_id: u64) -> Option<&[u8]> {
        let key = SurfaceKey::new(ClientId(client_id), WlSurfaceId(surface_id));
        let surf = self.surfaces.get(key)?;
        (!surf.pixels.is_empty()).then_some(&surf.pixels)
    }

    /// Returns the binary VRAM command stream encoded for the latest
    /// [`ClientAction::VramFrameReady`].
    #[inline]
    pub fn last_vram_cmds(&self) -> &[u8] {
        &self.last_vram_cmds
    }

    /// Returns the number of currently occupied VRAM L1 atlas slots.
    #[inline]
    pub fn vram_l1_occupied(&self) -> usize {
        self.vram_l1.occupied_count()
    }

    pub fn video_payload(&self, payload_id: u64) -> Option<&[u8]> {
        self.video_payloads
            .get(&payload_id)
            .map(|p| p.bytes.as_slice())
    }

    pub fn release_video_payload(&mut self, payload_id: u64) {
        self.video_payloads.remove(&payload_id);
    }

    pub fn worker_dict_sync(&self, sync_id: u64) -> Option<&[u8]> {
        self.worker_dict_syncs.get(&sync_id).map(Vec::as_slice)
    }

    pub fn release_worker_dict_sync(&mut self, sync_id: u64) {
        self.worker_dict_syncs.remove(&sync_id);
    }

    pub fn pending_chunk_jobs(&self, chunk_id: u32) -> Option<&[u8]> {
        self.active_streaming
            .as_ref()
            .and_then(|s| s.pending_chunks.get(&chunk_id))
            .map(Vec::as_slice)
    }

    pub fn latest_clipboard_bytes(&self) -> &[u8] {
        self.last_received_clipboard
            .as_ref()
            .map_or(&[], |(_, b)| b.as_slice())
    }

    pub fn cursor_pixels(&self) -> Option<&[u8]> {
        (!self.last_cursor_pixels.is_empty()).then_some(&self.last_cursor_pixels)
    }

    pub fn tile_cache(&self) -> &ClientTileCache {
        &self.tile_cache
    }

    #[inline]
    pub fn last_cache_seq(&self) -> u64 {
        self.last_cache_seq
    }

    #[inline]
    pub fn tile_cache_dirty(&self) -> bool {
        self.tile_cache_dirty
    }

    #[inline]
    pub fn is_pointer_locked(&self) -> bool {
        self.pointer_locked
    }

    #[inline]
    pub fn surface_store(&self) -> &SurfaceStore {
        &self.surfaces
    }
}

#[cfg(test)]
#[path = "client_tests.rs"]
mod tests;

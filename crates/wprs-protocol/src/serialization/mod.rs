// Copyright 2024 Google LLC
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

#[cfg(not(target_arch = "wasm32"))]
use std::collections::VecDeque;
use std::fmt;
use std::fmt::Debug;
#[cfg(not(target_arch = "wasm32"))]
use std::io;
#[cfg(not(target_arch = "wasm32"))]
use std::io::BufReader;
#[cfg(not(target_arch = "wasm32"))]
use std::io::BufWriter;
use std::io::Read;
use std::io::Write;
#[cfg(not(target_arch = "wasm32"))]
use std::mem;
#[cfg(not(target_arch = "wasm32"))]
use std::net::Shutdown;
use std::ops::BitOr;
use std::ops::BitOrAssign;
#[cfg(not(target_arch = "wasm32"))]
use std::os::fd::OwnedFd;
#[cfg(not(target_arch = "wasm32"))]
use std::os::unix::net::UnixListener;
#[cfg(all(not(target_arch = "wasm32"), any(test, feature = "test-support")))]
use std::os::unix::net::UnixStream;
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::Arc;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::Mutex;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::OnceLock;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicU64;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
#[cfg(not(target_arch = "wasm32"))]
use std::thread;
#[cfg(not(target_arch = "wasm32"))]
use std::time::Duration;
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;

#[cfg(not(target_arch = "wasm32"))]
use calloop::EventLoop;
#[cfg(not(target_arch = "wasm32"))]
use calloop::Interest;
#[cfg(not(target_arch = "wasm32"))]
use calloop::LoopSignal;
#[cfg(not(target_arch = "wasm32"))]
use calloop::Mode;
#[cfg(not(target_arch = "wasm32"))]
use calloop::PostAction;
#[cfg(not(target_arch = "wasm32"))]
use calloop::channel;
#[cfg(not(target_arch = "wasm32"))]
use calloop::channel::Channel;
#[cfg(not(target_arch = "wasm32"))]
use calloop::generic::Generic;
#[cfg(not(target_arch = "wasm32"))]
use crossbeam_channel::Receiver;
#[cfg(not(target_arch = "wasm32"))]
use crossbeam_channel::RecvTimeoutError;
#[cfg(not(target_arch = "wasm32"))]
use crossbeam_channel::Sender;
#[cfg(all(not(target_arch = "wasm32"), any(test, feature = "test-support")))]
use crossbeam_channel::TryRecvError;
use num_enum::IntoPrimitive;
use num_enum::TryFromPrimitive;
use rkyv::Archive;
use rkyv::Deserialize;
use rkyv::Serialize;
use rkyv::api::high::HighDeserializer;
use rkyv::api::high::HighSerializer;
use rkyv::api::high::HighValidator;
use rkyv::bytecheck;
use rkyv::option::ArchivedOption;
use rkyv::rancor::Error as RancorError;
use rkyv::ser::allocator::ArenaHandle;
use rkyv::string::ArchivedString;
pub use rkyv::util::AlignedVec;
#[cfg(not(target_arch = "wasm32"))]
use rkyv::util::clear_arena;
use rkyv::vec::ArchivedVec;
#[cfg(not(target_arch = "wasm32"))]
use static_assertions::const_assert;

#[cfg(not(target_arch = "wasm32"))]
use crate::local_fd;
use crate::prelude::*;
use crate::selection::MAX_MIME_TYPE_LEN;
use crate::selection::MAX_MIME_TYPES;
#[cfg(not(target_arch = "wasm32"))]
use crate::transport;
#[cfg(not(target_arch = "wasm32"))]
use crate::transport::MULTI_STREAM_CLOSE_DISPLACED;
#[cfg(not(target_arch = "wasm32"))]
use crate::transport::MULTI_STREAM_CLOSE_NORMAL;
#[cfg(not(target_arch = "wasm32"))]
use crate::transport::MultiStreamClose;
#[cfg(not(target_arch = "wasm32"))]
use crate::transport::MultiStreamConnection;
#[cfg(not(target_arch = "wasm32"))]
use crate::transport::MultiStreamDialer;
#[cfg(not(target_arch = "wasm32"))]
use crate::transport::MultiStreamListener;
#[cfg(not(target_arch = "wasm32"))]
use crate::transport::MultiStreamListenerClose;
#[cfg(not(target_arch = "wasm32"))]
use crate::transport::ServerTransportListener;
#[cfg(not(target_arch = "wasm32"))]
use crate::transport::TransportBindOptions;
#[cfg(not(target_arch = "wasm32"))]
use crate::transport::TransportConnectOptions;
#[cfg(not(target_arch = "wasm32"))]
use crate::transport::TransportConnection;
#[cfg(not(target_arch = "wasm32"))]
use crate::transport::TransportEndpoint;
use crate::transport::TransportLane;
#[cfg(not(target_arch = "wasm32"))]
use crate::transport::TransportLinkStats;
#[cfg(not(target_arch = "wasm32"))]
use crate::transport::TransportListener;
#[cfg(not(target_arch = "wasm32"))]
use crate::transport::TransportStream;
#[cfg(not(target_arch = "wasm32"))]
use crate::utils;
#[cfg(not(target_arch = "wasm32"))]
use crate::utils::OwnedSocketPath;

#[cfg(all(not(target_arch = "wasm32"), not(loom)))]
mod sync {
    pub(super) use std::sync::Arc;
    pub(super) use std::sync::Condvar;
    pub(super) use std::sync::Mutex;
    pub(super) use std::sync::atomic::AtomicBool;
    pub(super) use std::sync::atomic::AtomicUsize;
}

#[cfg(all(not(target_arch = "wasm32"), loom))]
mod sync {
    pub(super) use loom::sync::Arc;
    pub(super) use loom::sync::Condvar;
    pub(super) use loom::sync::Mutex;
    pub(super) use loom::sync::atomic::AtomicBool;
    pub(super) use loom::sync::atomic::AtomicUsize;
}

pub mod framing;
pub mod geometry;
mod handshake;
#[cfg(test)]
#[cfg(all(not(target_arch = "wasm32"), loom))]
#[path = "mod_loom.rs"]
mod loom_tests;
pub mod tablet;
#[cfg(test)]
#[cfg(all(not(target_arch = "wasm32"), not(loom)))]
mod tests;
pub mod wayland;
pub mod xdg_shell;

use framing::CompressedTileStream;
pub use framing::CompressionMode;
use framing::Framed;
pub use framing::JpegSubsamp;
#[cfg(not(target_arch = "wasm32"))]
use framing::MAX_INTERLEAVED_OBJECTS_PER_RAW_BUFFER;
#[cfg(not(target_arch = "wasm32"))]
use framing::MAX_RETAINED_OBJECT_BUF_BYTES;
#[cfg(not(target_arch = "wasm32"))]
use framing::ObjectCompressor;
use framing::ObjectDecompressor;
pub use framing::PendingVideoFrame;
use framing::StreamingCompressedTiles;
#[cfg(not(target_arch = "wasm32"))]
use framing::TILE_STREAM_CHANNEL_CAPACITY;
pub use framing::TileCacheConfig;
#[cfg(not(target_arch = "wasm32"))]
use framing::TileInterleaveAction;
#[cfg(not(target_arch = "wasm32"))]
use framing::TileStreamMarker;
#[cfg(not(target_arch = "wasm32"))]
use framing::TileStreamReadOutcome;
#[cfg(not(target_arch = "wasm32"))]
use framing::TileStreamWriteOutcome;
pub use framing::VideoCodec;
pub use framing::VideoColorSpace;
pub use framing::VideoFrame;
#[cfg(not(target_arch = "wasm32"))]
use handshake::CLIENT_HANDSHAKE_TIMEOUT;
pub use handshake::ClientAttachInfo;
pub use handshake::ClientConnectOptions;
pub use handshake::ClientHandshake;
#[cfg(not(target_arch = "wasm32"))]
use handshake::DeadlineReader;
pub use handshake::DisconnectReason;
#[cfg(not(target_arch = "wasm32"))]
use handshake::HandshakeDecision;
pub use handshake::HandshakeStatus;
#[cfg(not(target_arch = "wasm32"))]
use handshake::MAX_CONCURRENT_HANDSHAKES;
use handshake::MAX_HANDSHAKE_VIDEO_CODECS;
#[cfg(not(target_arch = "wasm32"))]
use handshake::SERVER_CONTROL_WRITE_TIMEOUT;
#[cfg(not(target_arch = "wasm32"))]
use handshake::SERVER_HANDSHAKE_READ_TIMEOUT;
pub use handshake::ServerHandshake;
pub use handshake::ServerOptions;
pub use handshake::TILE_CACHE_RESUME_TOKEN_LEN;
pub use handshake::TileCacheResumeToken;
#[cfg(not(target_arch = "wasm32"))]
use handshake::decide_handshake;
pub use handshake::decide_tile_cache_resume;

#[derive(Archive, Deserialize, Serialize, Debug, Copy, Clone, Hash, Eq, PartialEq)]
pub struct ClientId(pub u64);

impl ClientId {
    /// Allocates the next collision-free monotonic [`ClientId`].
    pub fn next() -> Self {
        static NEXT_CLIENT_ID: AtomicU64 = AtomicU64::new(1);
        let id = NEXT_CLIENT_ID.fetch_add(1, Ordering::Relaxed);
        assert!(id != 0, "ClientId counter overflowed u64");
        Self(id)
    }
}

impl From<ClientId> for u64 {
    #[inline]
    fn from(id: ClientId) -> Self {
        id.0
    }
}

impl From<u64> for ClientId {
    #[inline]
    fn from(id: u64) -> Self {
        Self(id)
    }
}

#[derive(
    Debug,
    Default,
    Clone,
    Eq,
    PartialEq,
    Archive,
    Deserialize,
    Serialize,
    serde_derive::Deserialize,
    serde_derive::Serialize,
)]
pub struct Capabilities {
    pub xwayland: bool,
    /// Configured X11 display number (e.g. `100` for `:100`) when XWayland is
    /// enabled on `wprsd`, or `None` when XWayland is disabled.
    pub xwayland_display: Option<u32>,
    /// Path to the `0600` `MIT-MAGIC-COOKIE-1` `.Xauthority` file enforced on
    /// `wprsd`'s XWayland display when applicable, or `None` when XWayland is
    /// disabled or does not use a `wprsd`-managed `.Xauthority` file.
    #[serde(default)]
    pub xwayland_xauthority: Option<String>,
    /// Process-lifetime 128-bit identity minted once by `wprsd` on startup and
    /// never rotated across reconnects or tile-cache resets.
    pub server_instance_id: [u8; 16],
    /// Persistent 128-bit identity for the remote `wprsd` host/state directory,
    /// preserved across `wprsd` restarts and remote reboots.
    pub remote_host_id: [u8; 16],
    pub tile_cache_session_id: [u8; 16],
    pub tile_cache_resumed: bool,
    /// Video codecs negotiated between `wprsc` and `wprsd`.
    pub supported_video_codecs: Vec<VideoCodec>,
    /// Whether same-kernel `SCM_RIGHTS` `wl_shm` passthrough is active for this
    /// session.
    pub local_shm: bool,
}

/// Compact bitmask of optional Wayland protocol capabilities reported by
/// `wprsc` for its active host compositor so `wprsd` can gate fallback-sensitive
/// globals and decoration replies accurately.
#[derive(Debug, Copy, Clone, Default, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct HostProtocolCaps(u32);

impl HostProtocolCaps {
    pub const EMPTY: Self = Self(0);
    pub const POINTER_WARP: Self = Self(1 << 0);
    pub const BACKGROUND_EFFECT_BLUR: Self = Self(1 << 1);
    pub const SYSTEM_BELL: Self = Self(1 << 2);
    pub const CURSOR_SHAPE: Self = Self(1 << 3);
    pub const XDG_TOPLEVEL_DRAG: Self = Self(1 << 4);
    pub const TEXT_INPUT_V3: Self = Self(1 << 5);
    pub const XDG_DECORATION: Self = Self(1 << 6);
    pub const VIDEO_FULL_RANGE: Self = Self(1 << 7);
    pub const COLOR_MANAGEMENT: Self = Self(1 << 8);

    pub const ALL: Self = Self(
        Self::POINTER_WARP.0
            | Self::BACKGROUND_EFFECT_BLUR.0
            | Self::SYSTEM_BELL.0
            | Self::CURSOR_SHAPE.0
            | Self::XDG_TOPLEVEL_DRAG.0
            | Self::TEXT_INPUT_V3.0
            | Self::XDG_DECORATION.0
            | Self::VIDEO_FULL_RANGE.0
            | Self::COLOR_MANAGEMENT.0,
    );

    #[inline]
    pub const fn from_bits(bits: u32) -> Option<Self> {
        if (bits & !Self::ALL.0) == 0 {
            Some(Self(bits))
        } else {
            None
        }
    }

    #[inline]
    pub const fn from_bits_truncate(bits: u32) -> Self {
        Self(bits & Self::ALL.0)
    }

    #[inline]
    pub const fn bits(self) -> u32 {
        self.0
    }

    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

impl BitOr for HostProtocolCaps {
    type Output = Self;

    #[inline]
    fn bitor(self, rhs: Self) -> Self::Output {
        self.union(rhs)
    }
}

impl BitOrAssign for HostProtocolCaps {
    #[inline]
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

/// Selects which logging output sink(s) a runtime log-filter reload applies to.
#[derive(
    Debug,
    Copy,
    Clone,
    Default,
    Eq,
    PartialEq,
    Archive,
    Deserialize,
    Serialize,
    serde_derive::Deserialize,
    serde_derive::Serialize,
)]
#[serde(rename_all = "snake_case")]
pub enum LogTarget {
    #[default]
    All,
    Stderr,
    File,
}

/// Request from `wprsd` asking `wprsc` to open a validated `http://` or
/// `https://` URL in the local browser.
#[derive(Debug, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct OpenUrlRequest {
    pub request_id: u64,
    pub url: String,
}

/// Reply from `wprsc` reporting whether [`OpenUrlRequest`] succeeded (`None`)
/// or was rejected/failed with a bounded error reason (`Some`).
#[derive(Debug, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct OpenUrlResult {
    pub request_id: u64,
    pub error: Option<String>,
}

/// Maximum payload bytes carried by a single [`Request::LoopbackData`] or
/// [`Event::LoopbackData`] message on the wire (enforced on both send and
/// receive).
pub const MAX_LOOPBACK_CHUNK_BYTES: usize = 32 * 1024;

// TODO: https://github.com/rust-lang/rfcs/pull/2593 - simplify all the enums.

#[derive(Debug, Clone, PartialEq, Archive, Deserialize, Serialize)]
pub enum Request {
    Surface(wayland::SurfaceRequest),
    CursorImage(wayland::CursorImage),
    Toplevel(xdg_shell::ToplevelRequest),
    Popup(xdg_shell::PopupRequest),
    Selection(wayland::SelectionMessage),
    Data(wayland::DataRequest),
    Activation(wayland::ActivationRequest),
    PointerConstraint(wayland::PointerConstraintRequest),
    PointerWarp(wayland::PointerWarpRequest),
    TextInput(wayland::TextInputRequest),
    IdleInhibit(wayland::IdleInhibitRequest),
    IdleNotify(wayland::IdleNotifyRequest),
    KeyboardShortcutsInhibit(wayland::KeyboardShortcutsInhibitRequest),
    SystemBell(wayland::SystemBellRequest),
    Tablet(tablet::TabletRequest),
    ClientDisconnected(ClientId),
    Capabilities(Capabilities),
    /// Immediate deletion of one or more `"app:<session_id>:<name>"` keys from
    /// `wprsc`'s host `xdg_session_v1` (explicit app removal, `xx` explicit
    /// toplevel destroy, or TTL/LRU eviction).
    RemoveAppSessionKeys(Vec<String>),
    /// Authoritative sorted snapshot of all persisted `"app:<session_id>:<name>"`
    /// keys currently retained by `wprsd`, emitted strictly prior to
    /// [`Request::InitialSyncComplete`] so `wprsc` reconciles stale `"app:..."`
    /// entries on reconnect.
    ActiveAppSessionKeys(Vec<String>),
    /// Non-coalescing FIFO boundary emitted by `wprsd` once every surface tree
    /// from the initial post-connect sync has committed on the wire.
    InitialSyncComplete,
    /// Notification that a same-kernel shared `memfd` pool grew via
    /// `ftruncate(2)` and `wprsc` must call `wl_shm_pool.resize(new_size)`
    /// before creating buffers referencing offsets in the grown region.
    LocalShmPoolResize {
        pool_id: u32,
        new_size: u32,
    },
    /// Releases and destroys a cached host `wl_buffer` previously imported
    /// over the local `SCM_RIGHTS` side-channel.
    LocalDmabufDestroyBuffer {
        local_buf_id: u64,
    },
    /// Destroys a cached host `wp_linux_drm_syncobj_timeline_v1` previously
    /// imported over the local `SCM_RIGHTS` side-channel.
    LocalDmabufDestroyTimeline {
        timeline_id: u64,
    },
    HeartbeatAck {
        seq: u64,
        uplink_congested: bool,
    },
    /// Request to open an `http://` or `https://` URL in the local browser
    /// when opt-in URL forwarding is enabled on `wprsc`.
    OpenUrl(OpenUrlRequest),
    /// Loopback TCP stream payload chunk (`<= MAX_LOOPBACK_CHUNK_BYTES`) from
    /// remote loopback on `wprsd` to the forwarded local loopback client on
    /// `wprsc`.
    LoopbackData {
        conn_id: u64,
        data: Vec<u8>,
    },
    /// Closes a forwarded loopback TCP stream from `wprsd` to `wprsc`.
    /// When `write_eof` is `true`, `wprsc` performs a clean write half-close
    /// (`Shutdown::Write`) after draining queued bytes; when `false`, `wprsc`
    /// tears down the connection immediately.
    LoopbackClose {
        conn_id: u64,
        write_eof: bool,
    },
    /// Reply to a prior [`Event::QueryServerInfo`] carrying a JSON-encoded
    /// `WprsdInfo` snapshot from `wprsd`.
    ServerInfo {
        request_id: u64,
        payload_json: String,
    },
    /// Reply to a prior [`Event::SetLogLevel`] reporting the updated active log
    /// filters (`ok == true`) or an actionable rejection reason (`ok == false`).
    SetLogLevelResult {
        request_id: u64,
        ok: bool,
        stderr: String,
        file: Option<String>,
        error: String,
    },
}

#[derive(Debug, Clone, PartialEq, Archive, Deserialize, Serialize)]
pub enum Event {
    Output(Box<wayland::OutputEvent>),
    /// Host `wp_presentation_feedback.presented` scanout phase and VRR/refresh
    /// sample forwarded by `wprsc` so `wprsd` can phase-lock its virtual vblank
    /// grid (`±0.25 ms/frame` PLL slew) and propagate VRR (`refresh_ns == 0`).
    OutputPresentationFeedback(wayland::OutputPresentationFeedback),
    PointerFrame(Vec<wayland::PointerEvent>),
    PointerRelativeMotion(wayland::PointerRelativeMotionEvent),
    PointerGesture(wayland::PointerGestureEvent),
    PointerConstraint(wayland::PointerConstraintEvent),
    Touch(wayland::TouchEvent),
    Tablet(tablet::TabletEvent),
    TextInput(wayland::TextInputEvent),
    IdleNotify(wayland::IdleNotifyEvent),
    KeyboardShortcutsInhibit(wayland::KeyboardShortcutsInhibitEvent),
    KeyboardEvent(wayland::KeyboardEvent),
    Toplevel(xdg_shell::ToplevelEvent),
    Popup(xdg_shell::PopupEvent),
    Selection(wayland::SelectionMessage),
    Data(wayland::DataEvent),
    Surface(wayland::SurfaceEvent),
    /// Enables or disables opt-in cross-machine file drag-and-drop interception
    /// for this session (disabled by default on `wprsd`).
    SetFileDndEnabled(bool),
    ToplevelIconSizes(Vec<u32>),
    /// Optional host compositor protocol capabilities advertised by `wprsc`
    /// during initial session sync and whenever a gated global changes.
    HostProtocolCaps(HostProtocolCaps),
    /// Host compositor `wp_color_management_v1` parametric/Windows capabilities
    /// and preferred output image description (`CM4`).
    ColorManagerHostCaps(Box<wayland::ColorManagerHostCaps>),
    /// Runtime update of the client's supported video decode codecs (for
    /// example, revoking hardware-only codecs after a Vulkan Video decode
    /// context poison so `wprsd` falls back cleanly to software AV1 or
    /// `speshka` instead of streaming an unrecoverable codec).
    UpdateVideoDecodeCodecs(Vec<VideoCodec>),
    ActivationTokenDone {
        request_id: u64,
        token: Option<String>,
    },
    /// Notification that the host compositor released and `wprsc` destroyed
    /// the `wl_buffer` backing `(pool_id, slot_id)`, allowing `wprsd` to reuse
    /// or recycle the slot safely.
    LocalShmSlotReleased {
        pool_id: u32,
        slot_id: u32,
    },
    /// Host compositor `zwp_linux_dmabuf_v1` formats and explicit-sync support
    /// advertised by `wprsc` over a local same-kernel connection.
    LocalDmabufHostCaps(wayland::LocalDmabufHostCaps),
    /// Per-surface host `zwp_linux_dmabuf_feedback_v1` update forwarded by
    /// `wprsc` for a mapped toplevel.
    LocalDmabufSurfaceFeedback(wayland::LocalDmabufSurfaceFeedback),
    /// Notification that the host compositor fired `wl_buffer.release` for a
    /// cached local-passthrough `dmabuf` commit, or that `wprsc` dropped the
    /// commit before committing it to the host compositor.
    LocalDmabufBufferReleased {
        local_buf_id: u64,
        commit_seq: u64,
        /// `true` when `wprsc` discarded or dropped a commit that carried an
        /// explicit `release_sync` point without ever committing
        /// `wp_linux_drm_syncobj_surface_v1.set_release_point` +
        /// `wl_surface.commit()` on the host compositor.
        release_sync_abandoned: bool,
    },
    FrameAck {
        seq: u64,
        queue_depth: u16,
        decode_us: u32,
        client_recv_us: u32,
        cache_state_digest: u64,
    },
    Heartbeat {
        seq: u64,
        last_rtt_us: Option<u32>,
    },
    SessionLocked(bool),
    SetCompressionMode(#[rkyv(with = framing::CompressionModeRemote)] CompressionMode),
    /// Enables or disables adaptive hybrid quality step-down and idle lossless
    /// refresh on `wprsd`.
    SetAdaptiveHybrid(bool),
    SetTileCacheConfig(#[rkyv(with = framing::TileCacheConfigRemote)] TileCacheConfig),
    /// Reply for a prior [`Request::OpenUrl`] request.
    OpenUrlResult(OpenUrlResult),
    /// Opens a forwarded loopback TCP connection on `wprsd` for an authorized
    /// port (`>= 1024`). `prefer_ipv6` hints whether `[::1]` should be tried
    /// before `127.0.0.1`.
    LoopbackOpen {
        conn_id: u64,
        port: u16,
        prefer_ipv6: bool,
    },
    /// Loopback TCP stream payload chunk (`<= MAX_LOOPBACK_CHUNK_BYTES`) from
    /// a local loopback client on `wprsc` to the remote loopback server on
    /// `wprsd`.
    LoopbackData {
        conn_id: u64,
        data: Vec<u8>,
    },
    /// Closes a forwarded loopback TCP stream from `wprsc` to `wprsd`.
    /// When `write_eof` is `true`, `wprsd` performs a clean write half-close
    /// (`Shutdown::Write`) after draining queued bytes; when `false`, `wprsd`
    /// tears down the connection immediately.
    LoopbackClose {
        conn_id: u64,
        write_eof: bool,
    },
    /// Requests a read-only JSON telemetry snapshot ([`Request::ServerInfo`])
    /// from `wprsd`.
    QueryServerInfo {
        request_id: u64,
    },
    /// Requests a live `tracing` filter reload on `wprsd`, replied to with
    /// [`Request::SetLogLevelResult`].
    SetLogLevel {
        request_id: u64,
        target: LogTarget,
        filter: String,
    },
}

// Keep hot wire-message enums compact so channel ring slots and reader/writer
// stack frames stay small even as rare variants grow; box large rare payloads
// (`SurfaceState`, `OutputEvent`) instead of inflating every message.
static_assertions::const_assert!(std::mem::size_of::<Request>() <= 128);
static_assertions::const_assert!(std::mem::size_of::<Event>() <= 128);

#[cfg(not(target_arch = "wasm32"))]
const CHANNEL_SIZE: usize = 1024;

/// Token-bucket burst ceiling (`16 KiB`) for WAN-only slice pacing in
/// `write_loop` (`~12.8 ms` at `10 Mbps`, `~6.4 ms` at `20 Mbps`).
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
pub(crate) const WAN_PACER_BURST_BYTES: usize = 16 * 1024;

/// Maximum per-slice sleep emitted by [`TokenBucketPacer`] so a transient low
/// rate estimate never wedges `write_loop` across seconds.
#[cfg(not(target_arch = "wasm32"))]
const MAX_PACER_WAIT: Duration = Duration::from_secs(1);

/// Maximum number of recent in-flight frame timestamps / pacing delays cached
/// between `read_loop`/`write_loop` and the main event loop.
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
const MAX_RECENT_FRAME_META: usize = 64;

/// Flag bit stored in `AtomicU64` receive-completion timestamp slots once the
/// reader thread has stamped the low 32-bit wrapping microsecond counter.
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
const RECV_STAMP_VALID_BIT: u64 = 1u64 << 32;

/// Returns elapsed microseconds (`u64`) since the process-wide monotonic epoch.
#[cfg(not(target_arch = "wasm32"))]
#[inline]
pub(crate) fn monotonic_clock_us_u64() -> u64 {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    EPOCH.get_or_init(Instant::now).elapsed().as_micros() as u64
}

/// Returns wrapping elapsed microseconds since a process-wide monotonic epoch.
#[cfg(not(target_arch = "wasm32"))]
#[inline]
pub fn monotonic_clock_us() -> u32 {
    monotonic_clock_us_u64() as u32
}

/// Decodes a stamped wrapping microsecond timestamp from an `AtomicU64` slot,
/// returning `None` if the reader thread has not completed the frame yet.
#[cfg(not(target_arch = "wasm32"))]
#[inline]
pub fn load_recv_timestamp_us(slot: &AtomicU64) -> Option<u32> {
    let raw = slot.load(Ordering::Acquire);
    ((raw & RECV_STAMP_VALID_BIT) != 0).then_some(raw as u32)
}

#[cfg(not(target_arch = "wasm32"))]
#[inline]
fn encode_recv_timestamp_us(us: u32) -> u64 {
    u64::from(us) | RECV_STAMP_VALID_BIT
}

/// Bounded map of `frame_seq -> receive-completion timestamp slot` shared
/// between `read_loop` and `wprsc`'s decode pipeline.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Default)]
struct FrameRecvTimestamps {
    count: AtomicUsize,
    entries: Mutex<VecDeque<(u64, Arc<AtomicU64>)>>,
}

#[cfg(not(target_arch = "wasm32"))]
impl FrameRecvTimestamps {
    fn insert(&self, seq: u64, slot: Arc<AtomicU64>) {
        let mut entries = self.entries.lock().unwrap();
        if let Some((_, existing)) = entries.iter_mut().find(|(s, _)| *s == seq) {
            *existing = slot;
        } else {
            if entries.len() >= MAX_RECENT_FRAME_META {
                entries.pop_front();
            }
            entries.push_back((seq, slot));
        }
        self.count.store(entries.len(), Ordering::Release);
    }

    fn take(&self, seq: u64) -> Option<Arc<AtomicU64>> {
        if self.count.load(Ordering::Acquire) == 0 {
            return None;
        }
        let mut entries = self.entries.lock().unwrap();
        let pos = entries.iter().position(|(s, _)| *s == seq)?;
        let (_, slot) = entries.remove(pos).expect("pos is in bounds");
        self.count.store(entries.len(), Ordering::Release);
        Some(slot)
    }

    fn clear(&self) {
        if self.count.load(Ordering::Acquire) == 0 {
            return;
        }
        let mut entries = self.entries.lock().unwrap();
        entries.clear();
        self.count.store(0, Ordering::Release);
    }
}

/// Bounded map of `frame_seq -> intentional WAN pacer sleep duration` recorded
/// strictly when `pacing_bps > 0` so `LinkEstimator` excludes intentional
/// pacing delay from network RTT without touching a lock on LAN paths.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Default)]
struct FramePacingDelays {
    count: AtomicUsize,
    entries: Mutex<VecDeque<(u64, Duration, Instant)>>,
}

#[cfg(not(target_arch = "wasm32"))]
impl FramePacingDelays {
    fn record(&self, seq: u64, delay: Duration, completed_at: Option<Instant>) {
        let Some(completed_at) = completed_at.filter(|_| !delay.is_zero()) else {
            return;
        };
        let mut entries = self.entries.lock().unwrap();
        if entries.len() >= MAX_RECENT_FRAME_META {
            entries.pop_front();
        }
        entries.push_back((seq, delay, completed_at));
        self.count.store(entries.len(), Ordering::Release);
    }

    fn take(&self, seq: u64) -> Option<(Duration, Instant)> {
        if self.count.load(Ordering::Acquire) == 0 {
            return None;
        }
        let mut entries = self.entries.lock().unwrap();
        let pos = entries.iter().position(|(s, _, _)| *s == seq)?;
        let (_, delay, completed_at) = entries.remove(pos).expect("pos is in bounds");
        self.count.store(entries.len(), Ordering::Release);
        Some((delay, completed_at))
    }

    fn clear(&self) {
        if self.count.load(Ordering::Acquire) == 0 {
            return;
        }
        let mut entries = self.entries.lock().unwrap();
        entries.clear();
        self.count.store(0, Ordering::Release);
    }
}

/// Pure-Rust token-bucket slice pacer used by `write_loop` strictly when
/// `pacing_bps > 0` (`< 100 Mbps` WAN).
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Clone)]
pub(crate) struct TokenBucketPacer {
    tokens_bytes: f64,
    last_refill: Option<Instant>,
    burst_bytes: f64,
}

#[cfg(not(target_arch = "wasm32"))]
impl TokenBucketPacer {
    #[inline]
    pub(crate) fn new(burst_bytes: usize) -> Self {
        assert!(burst_bytes > 0, "TokenBucketPacer burst_bytes must be > 0.");
        Self {
            tokens_bytes: burst_bytes as f64,
            last_refill: None,
            burst_bytes: burst_bytes as f64,
        }
    }

    #[inline]
    pub(crate) fn reset(&mut self) {
        self.tokens_bytes = self.burst_bytes;
        self.last_refill = None;
    }

    fn refill(&mut self, pacing_bps: u64, now: Instant) -> f64 {
        let bytes_per_sec = (pacing_bps as f64) / 8.0;
        match self.last_refill {
            Some(last) => {
                let elapsed_s = now.saturating_duration_since(last).as_secs_f64();
                self.tokens_bytes =
                    (self.tokens_bytes + elapsed_s * bytes_per_sec).min(self.burst_bytes);
            },
            None => {
                self.tokens_bytes = self.burst_bytes;
            },
        }
        self.last_refill = Some(now);
        bytes_per_sec
    }

    /// Returns the remaining delay to clear any prior deficit before writing
    /// the next paced slice, or `Duration::ZERO` when unthrottled (`0` bps) or
    /// credits are available.
    #[inline]
    pub(crate) fn deficit_wait(&mut self, pacing_bps: u64, now: Instant) -> Duration {
        if pacing_bps == 0 {
            self.reset();
            return Duration::ZERO;
        }
        let bytes_per_sec = self.refill(pacing_bps, now);
        if self.tokens_bytes >= 0.0 || bytes_per_sec <= 0.0 {
            Duration::ZERO
        } else {
            Duration::from_secs_f64(((-self.tokens_bytes) / bytes_per_sec).min(1.0))
                .min(MAX_PACER_WAIT)
        }
    }

    /// Debits `bytes` flushed at `now` and returns how long to wait before the
    /// next paced slice when the bucket drops below zero (`Duration::ZERO` when
    /// `pacing_bps == 0` or `bytes == 0`).
    #[inline]
    pub(crate) fn charge(&mut self, bytes: usize, pacing_bps: u64, now: Instant) -> Duration {
        if pacing_bps == 0 {
            self.reset();
            return Duration::ZERO;
        }
        if bytes == 0 {
            return Duration::ZERO;
        }
        let bytes_per_sec = self.refill(pacing_bps, now);
        self.tokens_bytes = (self.tokens_bytes - bytes as f64).max(-bytes_per_sec);
        if self.tokens_bytes >= 0.0 || bytes_per_sec <= 0.0 {
            Duration::ZERO
        } else {
            Duration::from_secs_f64(((-self.tokens_bytes) / bytes_per_sec).min(1.0))
                .min(MAX_PACER_WAIT)
        }
    }
}

// Keeping the interleave cap strictly below `CHANNEL_SIZE` ensures `read_loop`
// can never block on `output_channel` while `wprsc`'s main thread is inside
// `handle_buffer` waiting for the remaining tiles of that frame.
#[cfg(not(target_arch = "wasm32"))]
const_assert!(MAX_INTERLEAVED_OBJECTS_PER_RAW_BUFFER <= CHANNEL_SIZE / 2);

const MAX_WIRE_APP_SESSION_KEYS: usize = 4096;
const MAX_WIRE_APP_SESSION_KEY_LEN: usize = 512;
const MAX_WIRE_APP_SESSION_KEYS_BYTES: usize = 1024 * 1024;
const MAX_WIRE_POINTER_FRAME_EVENTS: usize = 4096;
const MAX_WIRE_SURFACE_CHILDREN: usize = 4096;
const MAX_WIRE_DAMAGE_RECTS: usize = 4096;
const MAX_WIRE_SURFACE_OUTPUT_IDS: usize = 64;
const MAX_WIRE_OUTPUTS_CHANGED: usize = 64;
const MAX_WIRE_KEYCODES: usize = 4096;
const MAX_WIRE_KEYSYMS: usize = 4096;
const MAX_WIRE_KEYMAP_BYTES: usize = 1024 * 1024;
const MAX_WIRE_TOPLEVEL_TITLE_LEN: usize = 8192;
const MAX_WIRE_TOPLEVEL_APP_ID_LEN: usize = 1024;
const MAX_WIRE_TOPLEVEL_TAG_LEN: usize = 1024;
const MAX_WIRE_TOPLEVEL_DESCRIPTION_LEN: usize = 4096;
const MAX_WIRE_TOPLEVEL_ICON_NAME_LEN: usize = 512;
const MAX_WIRE_TOPLEVEL_ICON_BUFFER_BYTES: usize =
    (wayland::MAX_TOPLEVEL_ICON_DIM as usize) * (wayland::MAX_TOPLEVEL_ICON_DIM as usize) * 4;
const MAX_WIRE_TOPLEVEL_ICON_SIZES: usize = 64;
const MAX_WIRE_DMABUF_TOTAL_TRANCHE_FORMATS: usize = 16_384;
const MAX_WIRE_TABLET_NAME_LEN: usize = 512;
const MAX_WIRE_TABLET_PATH_LEN: usize = 512;
const MAX_WIRE_TABLET_CAPABILITIES: usize = 64;
const MAX_WIRE_TABLET_BUTTONS: usize = 256;
const MAX_WIRE_TABLET_FEEDBACK_DESC_LEN: usize = 4096;

fn validate_wire_str(field: &str, value: &str, max_len: usize) -> Result<()> {
    if value.len() > max_len {
        bail!(
            "Wire string {field} length {} exceeds limit {max_len}.",
            value.len()
        );
    }
    if value.contains('\0') {
        bail!("Wire string {field} contains an interior NUL byte.");
    }
    Ok(())
}

fn validate_opt_wire_str(
    field: &str,
    value: &ArchivedOption<ArchivedString>,
    max_len: usize,
) -> Result<()> {
    if let Some(s) = value.as_ref() {
        validate_wire_str(field, s.as_str(), max_len)?;
    }
    Ok(())
}

fn validate_finite_f64(field: &str, v: f64) -> Result<()> {
    if !v.is_finite() {
        bail!("Wire float {field} is non-finite ({v}).");
    }
    Ok(())
}

fn validate_finite_point(field: &str, p: &geometry::ArchivedPoint<f64>) -> Result<()> {
    validate_finite_f64(field, p.x.to_native())?;
    validate_finite_f64(field, p.y.to_native())
}

fn validate_archived_mime_list(field: &str, mimes: &ArchivedVec<ArchivedString>) -> Result<()> {
    if mimes.len() > MAX_MIME_TYPES {
        bail!(
            "Wire {field} count {} exceeds MAX_MIME_TYPES ({MAX_MIME_TYPES}).",
            mimes.len()
        );
    }
    for mime in mimes.iter() {
        validate_wire_str(field, mime.as_str(), MAX_MIME_TYPE_LEN)?;
    }
    Ok(())
}

fn validate_archived_data_transfer(data: &wayland::ArchivedDataToTransfer) -> Result<()> {
    if data.data.len() > wayland::DATA_TRANSFER_CHUNK_BYTES {
        bail!(
            "Wire DataToTransfer chunk length {} exceeds DATA_TRANSFER_CHUNK_BYTES ({}).",
            data.data.len(),
            wayland::DATA_TRANSFER_CHUNK_BYTES
        );
    }
    Ok(())
}

fn validate_archived_selection(msg: &wayland::ArchivedSelectionMessage) -> Result<()> {
    match msg {
        wayland::ArchivedSelectionMessage::Offer { mime_types, .. } => {
            validate_archived_mime_list("SelectionMessage::Offer.mime_types", mime_types)
        },
        wayland::ArchivedSelectionMessage::Read { mime_type, .. } => validate_wire_str(
            "SelectionMessage::Read.mime_type",
            mime_type.as_str(),
            MAX_MIME_TYPE_LEN,
        ),
        wayland::ArchivedSelectionMessage::Data { chunk, .. } => {
            validate_archived_data_transfer(chunk)
        },
    }
}

fn validate_archived_region(
    field: &str,
    region: &ArchivedOption<wayland::ArchivedRegion>,
) -> Result<()> {
    if let Some(r) = region.as_ref()
        && r.len() > wayland::MAX_REGION_RECTS
    {
        bail!(
            "Wire {field} rect count {} exceeds MAX_REGION_RECTS ({}).",
            r.len(),
            wayland::MAX_REGION_RECTS
        );
    }
    Ok(())
}

fn validate_archived_viewport(viewport: &wayland::ArchivedViewportState) -> Result<()> {
    if let Some(src) = viewport.src.as_ref() {
        let x = src.loc.x.to_native();
        let y = src.loc.y.to_native();
        let w = src.size.w.to_native();
        let h = src.size.h.to_native();
        if !x.is_finite() || !y.is_finite() || !w.is_finite() || !h.is_finite() {
            bail!("Wire ViewportState.src contains non-finite coordinate.");
        }
        if x < 0.0 || y < 0.0 || w <= 0.0 || h <= 0.0 {
            bail!("Wire ViewportState.src has invalid bounds ({x}, {y}, {w}, {h}).");
        }
    }
    if let Some(dst) = viewport.dst.as_ref() {
        let w = dst.w.to_native();
        let h = dst.h.to_native();
        if w <= 0 || h <= 0 {
            bail!("Wire ViewportState.dst has non-positive size ({w}x{h}).");
        }
    }
    Ok(())
}

fn validate_archived_toplevel_icon(icon: &wayland::ArchivedToplevelIconUpdate) -> Result<()> {
    if let wayland::ArchivedToplevelIconUpdate::Set(icon) = icon {
        validate_opt_wire_str(
            "ToplevelIcon.name",
            &icon.name,
            MAX_WIRE_TOPLEVEL_ICON_NAME_LEN,
        )?;
        if icon.buffers.len() > wayland::MAX_TOPLEVEL_ICON_BUFFERS {
            bail!(
                "Wire ToplevelIcon buffer count {} exceeds MAX_TOPLEVEL_ICON_BUFFERS ({}).",
                icon.buffers.len(),
                wayland::MAX_TOPLEVEL_ICON_BUFFERS
            );
        }
        for buf in icon.buffers.iter() {
            if buf.data.len() > MAX_WIRE_TOPLEVEL_ICON_BUFFER_BYTES {
                bail!(
                    "Wire ToplevelIconBuffer length {} exceeds {MAX_WIRE_TOPLEVEL_ICON_BUFFER_BYTES}.",
                    buf.data.len()
                );
            }
        }
    }
    Ok(())
}

fn validate_archived_parametric_image_description(
    desc: &wayland::ArchivedParametricImageDescription,
) -> Result<()> {
    match desc {
        wayland::ArchivedParametricImageDescription::WindowsScRgb
        | wayland::ArchivedParametricImageDescription::WindowsBt2100 => Ok(()),
        wayland::ArchivedParametricImageDescription::Parametric {
            primaries,
            transfer_function,
            luminances,
            mastering_primaries,
            mastering_luminance,
            ..
        } => {
            if let wayland::ArchivedColorPrimariesSpec::Custom(coords) = primaries {
                let arr = coords.map(rkyv::rend::i32_le::to_native);
                wayland::validate_color_primaries_coords(arr)?;
            }
            let is_pq = matches!(
                transfer_function,
                wayland::ArchivedColorTransferFunctionSpec::Named(
                    wayland::ArchivedColorTransferFunctionNamed::St2084Pq
                )
            );
            if let wayland::ArchivedColorTransferFunctionSpec::Power(eexp) = transfer_function {
                wayland::validate_tf_power(eexp.to_native())?;
            }
            if let Some(lum) = luminances.as_ref() {
                wayland::validate_color_luminances(
                    lum.min_lum.to_native(),
                    lum.max_lum.to_native(),
                    lum.reference_lum.to_native(),
                    is_pq,
                )?;
            }
            if let Some(mp) = mastering_primaries.as_ref() {
                let arr = mp.map(rkyv::rend::i32_le::to_native);
                wayland::validate_color_primaries_coords(arr)?;
            }
            if let Some(ml) = mastering_luminance.as_ref() {
                wayland::validate_mastering_luminance(
                    ml.min_lum.to_native(),
                    ml.max_lum.to_native(),
                )?;
            }
            Ok(())
        },
    }
}

fn validate_archived_surface_state(state: &wayland::ArchivedSurfaceState) -> Result<()> {
    validate_archived_region("SurfaceState.opaque_region", &state.opaque_region)?;
    validate_archived_region("SurfaceState.input_region", &state.input_region)?;
    validate_archived_region("SurfaceState.blur_region", &state.blur_region)?;
    if let Some(color_desc) = state.color_description.as_ref() {
        validate_archived_parametric_image_description(&color_desc.image_description)?;
    }
    if state.z_ordered_children.len() > MAX_WIRE_SURFACE_CHILDREN {
        bail!(
            "Wire SurfaceState.z_ordered_children length {} exceeds {MAX_WIRE_SURFACE_CHILDREN}.",
            state.z_ordered_children.len()
        );
    }
    if let Some(damage) = state.damage.as_ref()
        && damage.len() > MAX_WIRE_DAMAGE_RECTS
    {
        bail!(
            "Wire SurfaceState.damage length {} exceeds {MAX_WIRE_DAMAGE_RECTS}.",
            damage.len()
        );
    }
    if state.output_ids.len() > MAX_WIRE_SURFACE_OUTPUT_IDS {
        bail!(
            "Wire SurfaceState.output_ids length {} exceeds {MAX_WIRE_SURFACE_OUTPUT_IDS}.",
            state.output_ids.len()
        );
    }
    if let Some(vp) = state.viewport_state.as_ref() {
        validate_archived_viewport(vp)?;
    }
    if let Some(delay_ns) = state.commit_timing_delay_ns.as_ref()
        && delay_ns.to_native() > wayland::MAX_COMMIT_TIMING_DELAY_NS
    {
        bail!(
            "Wire SurfaceState.commit_timing_delay_ns {} exceeds MAX_COMMIT_TIMING_DELAY_NS ({}).",
            delay_ns.to_native(),
            wayland::MAX_COMMIT_TIMING_DELAY_NS
        );
    }
    if let Some(wayland::ArchivedRole::XdgToplevel(tl)) = state.role.as_ref() {
        validate_opt_wire_str(
            "XdgToplevelState.title",
            &tl.title,
            MAX_WIRE_TOPLEVEL_TITLE_LEN,
        )?;
        validate_opt_wire_str(
            "XdgToplevelState.app_id",
            &tl.app_id,
            MAX_WIRE_TOPLEVEL_APP_ID_LEN,
        )?;
        validate_opt_wire_str("XdgToplevelState.tag", &tl.tag, MAX_WIRE_TOPLEVEL_TAG_LEN)?;
        validate_opt_wire_str(
            "XdgToplevelState.description",
            &tl.description,
            MAX_WIRE_TOPLEVEL_DESCRIPTION_LEN,
        )?;
        validate_archived_toplevel_icon(&tl.icon)?;
        if let Some(binding) = tl.session_binding.as_ref() {
            validate_wire_str(
                "ToplevelSessionBinding.key",
                binding.key.as_str(),
                MAX_WIRE_APP_SESSION_KEY_LEN,
            )?;
        }
    }
    Ok(())
}

fn validate_archived_app_session_keys(
    field: &str,
    keys: &ArchivedVec<ArchivedString>,
) -> Result<()> {
    if keys.len() > MAX_WIRE_APP_SESSION_KEYS {
        bail!(
            "Wire {field} count {} exceeds {MAX_WIRE_APP_SESSION_KEYS}.",
            keys.len()
        );
    }
    let mut total_bytes = 0usize;
    for key in keys.iter() {
        let s = key.as_str();
        validate_wire_str(field, s, MAX_WIRE_APP_SESSION_KEY_LEN)?;
        total_bytes = total_bytes.saturating_add(s.len());
        if total_bytes > MAX_WIRE_APP_SESSION_KEYS_BYTES {
            bail!(
                "Wire {field} aggregate string bytes {total_bytes} exceed {MAX_WIRE_APP_SESSION_KEYS_BYTES}."
            );
        }
    }
    Ok(())
}

fn validate_archived_text_input_update(
    update: &wayland::ArchivedTextInputStateUpdate,
) -> Result<()> {
    if let Some(surr) = update.surrounding_text.as_ref() {
        validate_wire_str(
            "TextInputSurroundingText.text",
            surr.text.as_str(),
            wayland::MAX_TEXT_INPUT_STRING_LEN,
        )?;
    }
    Ok(())
}

fn validate_archived_dmabuf_tranches(
    field: &str,
    tranches: &ArchivedVec<wayland::ArchivedLocalDmabufTranche>,
) -> Result<()> {
    if tranches.len() > wayland::MAX_LOCAL_DMABUF_TRANCHES {
        bail!(
            "Wire {field} tranche count {} exceeds MAX_LOCAL_DMABUF_TRANCHES ({}).",
            tranches.len(),
            wayland::MAX_LOCAL_DMABUF_TRANCHES
        );
    }
    let mut total_formats = 0usize;
    for tranche in tranches.iter() {
        if tranche.formats.len() > wayland::MAX_LOCAL_DMABUF_FORMATS {
            bail!(
                "Wire {field} tranche format count {} exceeds MAX_LOCAL_DMABUF_FORMATS ({}).",
                tranche.formats.len(),
                wayland::MAX_LOCAL_DMABUF_FORMATS
            );
        }
        total_formats = total_formats.saturating_add(tranche.formats.len());
        if total_formats > MAX_WIRE_DMABUF_TOTAL_TRANCHE_FORMATS {
            bail!(
                "Wire {field} total tranche format count {total_formats} exceeds {MAX_WIRE_DMABUF_TOTAL_TRANCHE_FORMATS}."
            );
        }
    }
    Ok(())
}

fn validate_archived_output_info(info: &wayland::ArchivedOutputInfo) -> Result<()> {
    validate_wire_str(
        "OutputInfo.model",
        info.model.as_str(),
        wayland::MAX_OUTPUT_STRING_LEN,
    )?;
    validate_wire_str(
        "OutputInfo.make",
        info.make.as_str(),
        wayland::MAX_OUTPUT_STRING_LEN,
    )?;
    validate_opt_wire_str(
        "OutputInfo.name",
        &info.name,
        wayland::MAX_OUTPUT_STRING_LEN,
    )?;
    validate_opt_wire_str(
        "OutputInfo.description",
        &info.description,
        wayland::MAX_OUTPUT_STRING_LEN,
    )
}

fn validate_archived_tablet_event(ev: &tablet::ArchivedTabletEvent) -> Result<()> {
    match ev {
        tablet::ArchivedTabletEvent::TabletAdded { descriptor, .. } => {
            validate_opt_wire_str(
                "TabletDescriptor.name",
                &descriptor.name,
                MAX_WIRE_TABLET_NAME_LEN,
            )?;
            if descriptor.paths.len() > tablet::MAX_TABLET_DEVICE_PATHS {
                bail!(
                    "Wire TabletDescriptor.paths count {} exceeds MAX_TABLET_DEVICE_PATHS ({}).",
                    descriptor.paths.len(),
                    tablet::MAX_TABLET_DEVICE_PATHS
                );
            }
            for path in descriptor.paths.iter() {
                validate_wire_str(
                    "TabletDescriptor.paths",
                    path.as_str(),
                    MAX_WIRE_TABLET_PATH_LEN,
                )?;
            }
        },
        tablet::ArchivedTabletEvent::ToolAdded { descriptor, .. } => {
            if descriptor.capabilities.len() > MAX_WIRE_TABLET_CAPABILITIES {
                bail!(
                    "Wire TabletToolDescriptor.capabilities count {} exceeds {MAX_WIRE_TABLET_CAPABILITIES}.",
                    descriptor.capabilities.len()
                );
            }
        },
        tablet::ArchivedTabletEvent::PadAdded { descriptor, .. } => {
            if descriptor.paths.len() > tablet::MAX_TABLET_DEVICE_PATHS {
                bail!(
                    "Wire TabletPadDescriptor.paths count {} exceeds MAX_TABLET_DEVICE_PATHS ({}).",
                    descriptor.paths.len(),
                    tablet::MAX_TABLET_DEVICE_PATHS
                );
            }
            for path in descriptor.paths.iter() {
                validate_wire_str(
                    "TabletPadDescriptor.paths",
                    path.as_str(),
                    MAX_WIRE_TABLET_PATH_LEN,
                )?;
            }
            if descriptor.groups.len() > tablet::MAX_TABLET_PAD_GROUPS {
                bail!(
                    "Wire TabletPadDescriptor.groups count {} exceeds MAX_TABLET_PAD_GROUPS ({}).",
                    descriptor.groups.len(),
                    tablet::MAX_TABLET_PAD_GROUPS
                );
            }
            for group in descriptor.groups.iter() {
                if group.buttons.len() > MAX_WIRE_TABLET_BUTTONS {
                    bail!(
                        "Wire TabletPadGroupDescriptor.buttons count {} exceeds {MAX_WIRE_TABLET_BUTTONS}.",
                        group.buttons.len()
                    );
                }
            }
        },
        tablet::ArchivedTabletEvent::ToolMotion { position, .. } => {
            validate_finite_point("TabletEvent::ToolMotion.position", position)?;
        },
        tablet::ArchivedTabletEvent::ToolTilt { tilt_x, tilt_y, .. } => {
            validate_finite_f64("TabletEvent::ToolTilt.tilt_x", tilt_x.to_native())?;
            validate_finite_f64("TabletEvent::ToolTilt.tilt_y", tilt_y.to_native())?;
        },
        tablet::ArchivedTabletEvent::ToolRotation { degrees, .. }
        | tablet::ArchivedTabletEvent::ToolWheel { degrees, .. }
        | tablet::ArchivedTabletEvent::PadRingAngle { degrees, .. } => {
            validate_finite_f64("TabletEvent.degrees", degrees.to_native())?;
        },
        tablet::ArchivedTabletEvent::PadGroupButtons { buttons, .. } => {
            if buttons.len() > MAX_WIRE_TABLET_BUTTONS {
                bail!(
                    "Wire TabletEvent::PadGroupButtons count {} exceeds {MAX_WIRE_TABLET_BUTTONS}.",
                    buttons.len()
                );
            }
        },
        tablet::ArchivedTabletEvent::TabletRemoved(_)
        | tablet::ArchivedTabletEvent::ToolRemoved(_)
        | tablet::ArchivedTabletEvent::PadRemoved(_)
        | tablet::ArchivedTabletEvent::ToolProximityIn { .. }
        | tablet::ArchivedTabletEvent::ToolProximityOut { .. }
        | tablet::ArchivedTabletEvent::ToolDown { .. }
        | tablet::ArchivedTabletEvent::ToolUp { .. }
        | tablet::ArchivedTabletEvent::ToolPressure { .. }
        | tablet::ArchivedTabletEvent::ToolDistance { .. }
        | tablet::ArchivedTabletEvent::ToolSlider { .. }
        | tablet::ArchivedTabletEvent::ToolButton { .. }
        | tablet::ArchivedTabletEvent::ToolFrame { .. }
        | tablet::ArchivedTabletEvent::PadEnter { .. }
        | tablet::ArchivedTabletEvent::PadLeave { .. }
        | tablet::ArchivedTabletEvent::PadButton { .. }
        | tablet::ArchivedTabletEvent::PadGroupModeSwitch { .. }
        | tablet::ArchivedTabletEvent::PadRingSource { .. }
        | tablet::ArchivedTabletEvent::PadRingStop { .. }
        | tablet::ArchivedTabletEvent::PadRingFrame { .. }
        | tablet::ArchivedTabletEvent::PadStripSource { .. }
        | tablet::ArchivedTabletEvent::PadStripPosition { .. }
        | tablet::ArchivedTabletEvent::PadStripStop { .. }
        | tablet::ArchivedTabletEvent::PadStripFrame { .. }
        | tablet::ArchivedTabletEvent::PadDialDelta { .. }
        | tablet::ArchivedTabletEvent::PadDialFrame { .. } => {},
    }
    Ok(())
}

fn validate_archived_file_drop(msg: &wayland::ArchivedFileDropMessage) -> Result<()> {
    const MAX_WIRE_FILE_DROP_FILENAME_LEN: usize = 1024;
    match msg {
        wayland::ArchivedFileDropMessage::Begin {
            file_count,
            total_bytes,
            ..
        } => {
            let count = file_count.to_native() as usize;
            if count > crate::constants::MAX_FILE_DND_FILE_COUNT {
                bail!(
                    "Wire FileDropMessage::Begin file_count {count} exceeds MAX_FILE_DND_FILE_COUNT ({}).",
                    crate::constants::MAX_FILE_DND_FILE_COUNT
                );
            }
            let total = total_bytes.to_native();
            if total > crate::constants::MAX_FILE_DND_TOTAL_BYTES {
                bail!(
                    "Wire FileDropMessage::Begin total_bytes {total} exceeds MAX_FILE_DND_TOTAL_BYTES ({}).",
                    crate::constants::MAX_FILE_DND_TOTAL_BYTES
                );
            }
        },
        wayland::ArchivedFileDropMessage::FileStart { filename, size, .. } => {
            validate_wire_str(
                "FileDropMessage::FileStart.filename",
                filename.as_str(),
                MAX_WIRE_FILE_DROP_FILENAME_LEN,
            )?;
            let file_size = size.to_native();
            if file_size > crate::constants::MAX_FILE_DND_FILE_BYTES {
                bail!(
                    "Wire FileDropMessage::FileStart size {file_size} exceeds MAX_FILE_DND_FILE_BYTES ({}).",
                    crate::constants::MAX_FILE_DND_FILE_BYTES
                );
            }
        },
        wayland::ArchivedFileDropMessage::FileChunk { data, .. } => {
            if data.len() > crate::constants::FILE_DND_CHUNK_BYTES {
                bail!(
                    "Wire FileDropMessage::FileChunk len {} exceeds FILE_DND_CHUNK_BYTES ({}).",
                    data.len(),
                    crate::constants::FILE_DND_CHUNK_BYTES
                );
            }
        },
        wayland::ArchivedFileDropMessage::Complete { .. }
        | wayland::ArchivedFileDropMessage::Abort { .. } => {},
    }
    Ok(())
}

fn validate_archived_request(archived: &ArchivedRequest) -> Result<()> {
    match archived {
        ArchivedRequest::Surface(req) => {
            if let wayland::ArchivedSurfaceRequestPayload::Commit(state) = &req.payload {
                validate_archived_surface_state(state.as_ref())?;
            }
        },
        ArchivedRequest::Toplevel(req) => match &req.payload {
            xdg_shell::ArchivedToplevelRequestPayload::SetTag(tag) => {
                validate_opt_wire_str("ToplevelRequest::SetTag", tag, MAX_WIRE_TOPLEVEL_TAG_LEN)?;
            },
            xdg_shell::ArchivedToplevelRequestPayload::SetDescription(desc) => {
                validate_opt_wire_str(
                    "ToplevelRequest::SetDescription",
                    desc,
                    MAX_WIRE_TOPLEVEL_DESCRIPTION_LEN,
                )?;
            },
            xdg_shell::ArchivedToplevelRequestPayload::SetSessionBinding(binding) => {
                if let Some(binding) = binding.as_ref() {
                    validate_wire_str(
                        "ToplevelRequest::SetSessionBinding.key",
                        binding.key.as_str(),
                        MAX_WIRE_APP_SESSION_KEY_LEN,
                    )?;
                }
            },
            xdg_shell::ArchivedToplevelRequestPayload::Destroyed
            | xdg_shell::ArchivedToplevelRequestPayload::SetMaximized
            | xdg_shell::ArchivedToplevelRequestPayload::UnsetMaximized
            | xdg_shell::ArchivedToplevelRequestPayload::SetFullscreen(_)
            | xdg_shell::ArchivedToplevelRequestPayload::UnsetFullscreen
            | xdg_shell::ArchivedToplevelRequestPayload::SetMinimized
            | xdg_shell::ArchivedToplevelRequestPayload::Move(_)
            | xdg_shell::ArchivedToplevelRequestPayload::Resize(_)
            | xdg_shell::ArchivedToplevelRequestPayload::ShowWindowMenu { .. }
            | xdg_shell::ArchivedToplevelRequestPayload::SetDialogHint(_)
            | xdg_shell::ArchivedToplevelRequestPayload::SetParent(_)
            | xdg_shell::ArchivedToplevelRequestPayload::SetDecorationIntent(_) => {},
        },
        ArchivedRequest::Selection(sel) => validate_archived_selection(sel)?,
        ArchivedRequest::Data(data) => match data {
            wayland::ArchivedDataRequest::SourceRequest(
                wayland::ArchivedDataSourceRequest::StartDrag(drag),
            ) => {
                validate_archived_mime_list(
                    "StartDrag.source.mime_types",
                    &drag.source.mime_types,
                )?;
            },
            wayland::ArchivedDataRequest::DestinationRequest(
                wayland::ArchivedDataDestinationRequest::DnDAcceptMimeType { mime_type, .. },
            ) => {
                validate_opt_wire_str("DnDAcceptMimeType.mime_type", mime_type, MAX_MIME_TYPE_LEN)?;
            },
            wayland::ArchivedDataRequest::DestinationRequest(
                wayland::ArchivedDataDestinationRequest::DnDRequestDataTransfer {
                    mime_type, ..
                },
            ) => {
                validate_wire_str(
                    "DnDRequestDataTransfer.mime_type",
                    mime_type.as_str(),
                    MAX_MIME_TYPE_LEN,
                )?;
            },
            wayland::ArchivedDataRequest::TransferData(_, chunk) => {
                validate_archived_data_transfer(chunk)?;
            },
            wayland::ArchivedDataRequest::FileDrop(msg) => {
                validate_archived_file_drop(msg)?;
            },
            wayland::ArchivedDataRequest::SourceRequest(
                wayland::ArchivedDataSourceRequest::StartInternalDrag { .. }
                | wayland::ArchivedDataSourceRequest::CancelDrag(_)
                | wayland::ArchivedDataSourceRequest::ToplevelDragAttach { .. },
            )
            | wayland::ArchivedDataRequest::DestinationRequest(
                wayland::ArchivedDataDestinationRequest::DnDFinish { .. }
                | wayland::ArchivedDataDestinationRequest::DnDCancel { .. }
                | wayland::ArchivedDataDestinationRequest::DnDSetDestinationActions { .. },
            ) => {},
        },
        ArchivedRequest::Activation(act) => match act {
            wayland::ArchivedActivationRequest::CreateToken { app_id, .. } => {
                validate_opt_wire_str(
                    "ActivationRequest::CreateToken.app_id",
                    app_id,
                    wayland::MAX_ACTIVATION_APP_ID_LEN,
                )?;
            },
            wayland::ArchivedActivationRequest::Activate { token, .. } => {
                validate_wire_str(
                    "ActivationRequest::Activate.token",
                    token.as_str(),
                    wayland::MAX_ACTIVATION_TOKEN_LEN,
                )?;
            },
        },
        ArchivedRequest::PointerConstraint(req) => match req {
            wayland::ArchivedPointerConstraintRequest::Create { region, .. }
            | wayland::ArchivedPointerConstraintRequest::SetRegion { region, .. } => {
                validate_archived_region("PointerConstraintRequest.region", region)?;
            },
            wayland::ArchivedPointerConstraintRequest::SetCursorPositionHint { x, y, .. } => {
                validate_finite_f64("PointerConstraintRequest.x", x.to_native())?;
                validate_finite_f64("PointerConstraintRequest.y", y.to_native())?;
            },
            wayland::ArchivedPointerConstraintRequest::Destroy { .. } => {},
        },
        ArchivedRequest::PointerWarp(req) => {
            validate_finite_point("PointerWarpRequest.position", &req.position)?;
        },
        ArchivedRequest::TextInput(req) => {
            if let wayland::ArchivedTextInputRequest::Commit { action, .. } = req {
                match action {
                    wayland::ArchivedTextInputCommitAction::Enable(update)
                    | wayland::ArchivedTextInputCommitAction::Update(update) => {
                        validate_archived_text_input_update(update)?;
                    },
                    wayland::ArchivedTextInputCommitAction::Disable => {},
                }
            }
        },
        ArchivedRequest::Tablet(req) => {
            if let tablet::ArchivedTabletRequest::SetFeedback { description, .. } = req {
                validate_wire_str(
                    "TabletRequest::SetFeedback.description",
                    description.as_str(),
                    MAX_WIRE_TABLET_FEEDBACK_DESC_LEN,
                )?;
            }
        },
        ArchivedRequest::Capabilities(caps) => {
            if caps.supported_video_codecs.len() > MAX_HANDSHAKE_VIDEO_CODECS {
                bail!(
                    "Wire Capabilities.supported_video_codecs count {} exceeds MAX_HANDSHAKE_VIDEO_CODECS ({MAX_HANDSHAKE_VIDEO_CODECS}).",
                    caps.supported_video_codecs.len()
                );
            }
        },
        ArchivedRequest::RemoveAppSessionKeys(keys) => {
            validate_archived_app_session_keys("RemoveAppSessionKeys", keys)?;
        },
        ArchivedRequest::ActiveAppSessionKeys(keys) => {
            validate_archived_app_session_keys("ActiveAppSessionKeys", keys)?;
        },
        ArchivedRequest::OpenUrl(req) => {
            validate_wire_str(
                "OpenUrlRequest.url",
                req.url.as_str(),
                crate::constants::MAX_OPEN_URL_LEN,
            )?;
        },
        ArchivedRequest::LoopbackData { data, .. } => {
            if data.len() > MAX_LOOPBACK_CHUNK_BYTES {
                bail!(
                    "Wire Request::LoopbackData chunk length {} exceeds MAX_LOOPBACK_CHUNK_BYTES ({MAX_LOOPBACK_CHUNK_BYTES}).",
                    data.len()
                );
            }
        },
        ArchivedRequest::LoopbackClose { .. } => {},
        ArchivedRequest::ServerInfo { payload_json, .. } => {
            validate_wire_str(
                "Request::ServerInfo.payload_json",
                payload_json.as_str(),
                crate::constants::MAX_SERVER_INFO_JSON_BYTES,
            )?;
        },
        ArchivedRequest::SetLogLevelResult {
            stderr,
            file,
            error,
            ..
        } => {
            validate_wire_str(
                "Request::SetLogLevelResult.stderr",
                stderr.as_str(),
                crate::constants::MAX_LOG_FILTER_BYTES,
            )?;
            validate_opt_wire_str(
                "Request::SetLogLevelResult.file",
                file,
                crate::constants::MAX_LOG_FILTER_BYTES,
            )?;
            validate_wire_str(
                "Request::SetLogLevelResult.error",
                error.as_str(),
                crate::constants::MAX_LOG_FILTER_BYTES,
            )?;
        },
        ArchivedRequest::CursorImage(_)
        | ArchivedRequest::Popup(_)
        | ArchivedRequest::IdleInhibit(_)
        | ArchivedRequest::IdleNotify(_)
        | ArchivedRequest::KeyboardShortcutsInhibit(_)
        | ArchivedRequest::SystemBell(_)
        | ArchivedRequest::ClientDisconnected(_)
        | ArchivedRequest::InitialSyncComplete
        | ArchivedRequest::LocalShmPoolResize { .. }
        | ArchivedRequest::LocalDmabufDestroyBuffer { .. }
        | ArchivedRequest::LocalDmabufDestroyTimeline { .. }
        | ArchivedRequest::HeartbeatAck { .. } => {},
    }
    Ok(())
}

fn validate_archived_event(archived: &ArchivedEvent) -> Result<()> {
    match archived {
        ArchivedEvent::Output(ev) => match ev.as_ref() {
            wayland::ArchivedOutputEvent::New(info)
            | wayland::ArchivedOutputEvent::Update(info)
            | wayland::ArchivedOutputEvent::Destroy(info) => validate_archived_output_info(info)?,
            wayland::ArchivedOutputEvent::SyncComplete => {},
        },
        ArchivedEvent::OutputPresentationFeedback(fb) => {
            if fb.tv_nsec.to_native() > wayland::MAX_VALID_TV_NSEC {
                bail!(
                    "Wire OutputPresentationFeedback.tv_nsec {} exceeds MAX_VALID_TV_NSEC ({}).",
                    fb.tv_nsec.to_native(),
                    wayland::MAX_VALID_TV_NSEC
                );
            }
        },
        ArchivedEvent::PointerFrame(events) => {
            if events.len() > MAX_WIRE_POINTER_FRAME_EVENTS {
                bail!(
                    "Wire PointerFrame event count {} exceeds {MAX_WIRE_POINTER_FRAME_EVENTS}.",
                    events.len()
                );
            }
            for ev in events.iter() {
                validate_finite_point("PointerEvent.position", &ev.position)?;
                if let wayland::ArchivedPointerEventKind::Axis {
                    horizontal,
                    vertical,
                    ..
                } = &ev.kind
                {
                    validate_finite_f64(
                        "PointerEvent.horizontal.absolute",
                        horizontal.absolute.to_native(),
                    )?;
                    validate_finite_f64(
                        "PointerEvent.vertical.absolute",
                        vertical.absolute.to_native(),
                    )?;
                }
            }
        },
        ArchivedEvent::PointerRelativeMotion(ev) => {
            validate_finite_f64("PointerRelativeMotion.dx", ev.dx.to_native())?;
            validate_finite_f64("PointerRelativeMotion.dy", ev.dy.to_native())?;
            validate_finite_f64(
                "PointerRelativeMotion.dx_unaccel",
                ev.dx_unaccel.to_native(),
            )?;
            validate_finite_f64(
                "PointerRelativeMotion.dy_unaccel",
                ev.dy_unaccel.to_native(),
            )?;
        },
        ArchivedEvent::PointerGesture(ev) => match &ev.kind {
            wayland::ArchivedPointerGestureEventKind::SwipeUpdate { dx, dy } => {
                validate_finite_f64("PointerGesture.dx", dx.to_native())?;
                validate_finite_f64("PointerGesture.dy", dy.to_native())?;
            },
            wayland::ArchivedPointerGestureEventKind::PinchUpdate {
                dx,
                dy,
                scale,
                rotation,
            } => {
                validate_finite_f64("PointerGesture.dx", dx.to_native())?;
                validate_finite_f64("PointerGesture.dy", dy.to_native())?;
                validate_finite_f64("PointerGesture.scale", scale.to_native())?;
                validate_finite_f64("PointerGesture.rotation", rotation.to_native())?;
            },
            wayland::ArchivedPointerGestureEventKind::SwipeBegin { .. }
            | wayland::ArchivedPointerGestureEventKind::SwipeEnd { .. }
            | wayland::ArchivedPointerGestureEventKind::PinchBegin { .. }
            | wayland::ArchivedPointerGestureEventKind::PinchEnd { .. }
            | wayland::ArchivedPointerGestureEventKind::HoldBegin { .. }
            | wayland::ArchivedPointerGestureEventKind::HoldEnd { .. } => {},
        },
        ArchivedEvent::Touch(ev) => match ev {
            wayland::ArchivedTouchEvent::Down { position, .. }
            | wayland::ArchivedTouchEvent::Motion { position, .. } => {
                validate_finite_point("TouchEvent.position", position)?;
            },
            wayland::ArchivedTouchEvent::Shape { major, minor, .. } => {
                validate_finite_f64("TouchEvent::Shape.major", major.to_native())?;
                validate_finite_f64("TouchEvent::Shape.minor", minor.to_native())?;
            },
            wayland::ArchivedTouchEvent::Orientation { orientation, .. } => {
                validate_finite_f64(
                    "TouchEvent::Orientation.orientation",
                    orientation.to_native(),
                )?;
            },
            wayland::ArchivedTouchEvent::Capability(_)
            | wayland::ArchivedTouchEvent::Up { .. }
            | wayland::ArchivedTouchEvent::Frame
            | wayland::ArchivedTouchEvent::Cancel => {},
        },
        ArchivedEvent::Tablet(ev) => validate_archived_tablet_event(ev)?,
        ArchivedEvent::TextInput(ev) => {
            if let wayland::ArchivedTextInputEvent::Done(done) = ev {
                if let Some(preedit) = done.preedit.as_ref() {
                    validate_opt_wire_str(
                        "TextInputPreedit.text",
                        &preedit.text,
                        wayland::MAX_TEXT_INPUT_STRING_LEN,
                    )?;
                }
                if let Some(commit) = done.commit_string.as_ref() {
                    validate_opt_wire_str(
                        "TextInputCommitString.0",
                        &commit.0,
                        wayland::MAX_TEXT_INPUT_STRING_LEN,
                    )?;
                }
            }
        },
        ArchivedEvent::KeyboardEvent(ev) => match ev {
            wayland::ArchivedKeyboardEvent::Enter {
                keycodes, keysyms, ..
            } => {
                if keycodes.len() > MAX_WIRE_KEYCODES {
                    bail!(
                        "Wire KeyboardEvent::Enter keycodes count {} exceeds {MAX_WIRE_KEYCODES}.",
                        keycodes.len()
                    );
                }
                if keysyms.len() > MAX_WIRE_KEYSYMS {
                    bail!(
                        "Wire KeyboardEvent::Enter keysyms count {} exceeds {MAX_WIRE_KEYSYMS}.",
                        keysyms.len()
                    );
                }
            },
            wayland::ArchivedKeyboardEvent::Keymap(keymap) => {
                validate_wire_str(
                    "KeyboardEvent::Keymap",
                    keymap.as_str(),
                    MAX_WIRE_KEYMAP_BYTES,
                )?;
            },
            wayland::ArchivedKeyboardEvent::Leave { .. }
            | wayland::ArchivedKeyboardEvent::Key(_)
            | wayland::ArchivedKeyboardEvent::RepeatInfo(_)
            | wayland::ArchivedKeyboardEvent::Modifiers { .. } => {},
        },
        ArchivedEvent::Selection(sel) => validate_archived_selection(sel)?,
        ArchivedEvent::Data(data) => match data {
            wayland::ArchivedDataEvent::SourceEvent(src) => match src {
                wayland::ArchivedDataSourceEvent::DnDMimeTypeAcceptedByDestination {
                    mime_type,
                    ..
                } => {
                    validate_opt_wire_str(
                        "DnDMimeTypeAcceptedByDestination.mime_type",
                        mime_type,
                        MAX_MIME_TYPE_LEN,
                    )?;
                },
                wayland::ArchivedDataSourceEvent::DnDSendRequested { mime_type, .. } => {
                    validate_wire_str(
                        "DnDSendRequested.mime_type",
                        mime_type.as_str(),
                        MAX_MIME_TYPE_LEN,
                    )?;
                },
                wayland::ArchivedDataSourceEvent::DnDActionSelected { .. }
                | wayland::ArchivedDataSourceEvent::DnDDropPerformed { .. }
                | wayland::ArchivedDataSourceEvent::DnDCancelled { .. }
                | wayland::ArchivedDataSourceEvent::DnDFinished { .. } => {},
            },
            wayland::ArchivedDataEvent::DestinationEvent(dst) => match dst {
                wayland::ArchivedDataDestinationEvent::DnDEnter(drag) => {
                    validate_finite_point("DragEnter.loc", &drag.loc)?;
                    validate_archived_mime_list("DragEnter.mime_types", &drag.mime_types)?;
                },
                wayland::ArchivedDataDestinationEvent::DnDMotion { loc, .. }
                | wayland::ArchivedDataDestinationEvent::InternalDnDEnter { loc, .. }
                | wayland::ArchivedDataDestinationEvent::InternalDnDMotion { loc } => {
                    validate_finite_point("DataDestinationEvent.loc", loc)?;
                },
                wayland::ArchivedDataDestinationEvent::DnDSourceActions { .. }
                | wayland::ArchivedDataDestinationEvent::DnDActionSelected { .. }
                | wayland::ArchivedDataDestinationEvent::DnDLeave { .. }
                | wayland::ArchivedDataDestinationEvent::DnDDrop { .. }
                | wayland::ArchivedDataDestinationEvent::InternalDnDDrop
                | wayland::ArchivedDataDestinationEvent::InternalDnDLeave => {},
            },
            wayland::ArchivedDataEvent::TransferData(_, chunk) => {
                validate_archived_data_transfer(chunk)?;
            },
            wayland::ArchivedDataEvent::FileDrop(msg) => {
                validate_archived_file_drop(msg)?;
            },
        },
        ArchivedEvent::Surface(ev) => {
            if let wayland::ArchivedSurfaceEventPayload::OutputsChanged(outputs) = &ev.payload
                && outputs.len() > MAX_WIRE_OUTPUTS_CHANGED
            {
                bail!(
                    "Wire SurfaceEvent::OutputsChanged count {} exceeds {MAX_WIRE_OUTPUTS_CHANGED}.",
                    outputs.len()
                );
            }
        },
        ArchivedEvent::ToplevelIconSizes(sizes) => {
            if sizes.len() > MAX_WIRE_TOPLEVEL_ICON_SIZES {
                bail!(
                    "Wire ToplevelIconSizes count {} exceeds {MAX_WIRE_TOPLEVEL_ICON_SIZES}.",
                    sizes.len()
                );
            }
        },
        ArchivedEvent::ActivationTokenDone { token, .. } => {
            validate_opt_wire_str(
                "ActivationTokenDone.token",
                token,
                wayland::MAX_ACTIVATION_TOKEN_LEN,
            )?;
        },
        ArchivedEvent::LocalDmabufHostCaps(caps) => {
            if caps.formats.len() > wayland::MAX_LOCAL_DMABUF_FORMATS {
                bail!(
                    "Wire LocalDmabufHostCaps.formats count {} exceeds MAX_LOCAL_DMABUF_FORMATS ({}).",
                    caps.formats.len(),
                    wayland::MAX_LOCAL_DMABUF_FORMATS
                );
            }
            validate_archived_dmabuf_tranches("LocalDmabufHostCaps", &caps.tranches)?;
        },
        ArchivedEvent::LocalDmabufSurfaceFeedback(fb) => {
            validate_archived_dmabuf_tranches("LocalDmabufSurfaceFeedback", &fb.tranches)?;
        },
        ArchivedEvent::OpenUrlResult(res) => {
            validate_opt_wire_str(
                "OpenUrlResult.error",
                &res.error,
                crate::constants::MAX_OPEN_URL_ERROR_LEN,
            )?;
        },
        ArchivedEvent::LoopbackData { data, .. } => {
            if data.len() > MAX_LOOPBACK_CHUNK_BYTES {
                bail!(
                    "Wire Event::LoopbackData chunk length {} exceeds MAX_LOOPBACK_CHUNK_BYTES ({MAX_LOOPBACK_CHUNK_BYTES}).",
                    data.len()
                );
            }
        },
        ArchivedEvent::LoopbackOpen { .. } | ArchivedEvent::LoopbackClose { .. } => {},
        ArchivedEvent::SetLogLevel { filter, .. } => {
            validate_wire_str(
                "Event::SetLogLevel.filter",
                filter.as_str(),
                crate::constants::MAX_LOG_FILTER_BYTES,
            )?;
        },
        ArchivedEvent::ColorManagerHostCaps(caps) => {
            if let Some(pref) = caps.preferred_description.as_ref() {
                validate_archived_parametric_image_description(pref)?;
            }
        },
        ArchivedEvent::UpdateVideoDecodeCodecs(codecs) => {
            if codecs.len() > MAX_HANDSHAKE_VIDEO_CODECS {
                bail!(
                    "Wire Event::UpdateVideoDecodeCodecs length {} exceeds MAX_HANDSHAKE_VIDEO_CODECS ({MAX_HANDSHAKE_VIDEO_CODECS}).",
                    codecs.len()
                );
            }
            for (idx, a) in codecs.iter().enumerate() {
                for b in &codecs[idx + 1..] {
                    if std::mem::discriminant(a) == std::mem::discriminant(b) {
                        bail!("Wire Event::UpdateVideoDecodeCodecs contains duplicate codec.");
                    }
                }
            }
        },
        ArchivedEvent::PointerConstraint(_)
        | ArchivedEvent::IdleNotify(_)
        | ArchivedEvent::KeyboardShortcutsInhibit(_)
        | ArchivedEvent::Toplevel(_)
        | ArchivedEvent::Popup(_)
        | ArchivedEvent::LocalShmSlotReleased { .. }
        | ArchivedEvent::LocalDmabufBufferReleased { .. }
        | ArchivedEvent::FrameAck { .. }
        | ArchivedEvent::Heartbeat { .. }
        | ArchivedEvent::SessionLocked(_)
        | ArchivedEvent::SetFileDndEnabled(_)
        | ArchivedEvent::SetCompressionMode(_)
        | ArchivedEvent::SetAdaptiveHybrid(_)
        | ArchivedEvent::SetTileCacheConfig(_)
        | ArchivedEvent::HostProtocolCaps(_)
        | ArchivedEvent::QueryServerInfo { .. } => {},
    }
    Ok(())
}

/// Outbound scheduling priority lane for `write_loop`.
///
/// Messages dequeue strictly in `High > Normal > Bulk` order, preserving FIFO
/// ordering within each lane.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum OutboundPriority {
    /// Latency-critical messages with zero surface/cache ordering dependency
    /// on `Normal` traffic; eligible to interleave at tile boundaries inside
    /// `RawBuffer` streams.
    High,
    /// Ordered input, surface, cache, frame (`RawBuffer`), and control protocol
    /// stream. Preempts `Bulk` transfers at every `<= 64 KiB` chunk boundary.
    Normal,
    /// Large chunked clipboard/DnD transfers (`DataToTransfer`). Yields to
    /// both `High` and `Normal` traffic at every chunk boundary.
    Bulk,
}

pub trait Serializable:
    Sized
    + Debug
    + Send
    + Archive
    + for<'a> Serialize<HighSerializer<AlignedVec, ArenaHandle<'a>, RancorError>>
    + 'static
{
    fn priority(&self) -> OutboundPriority;

    /// Returns the multi-stream transport lane for this message (used on QUIC;
    /// single-stream transports continue to schedule strictly by [`Self::priority`]).
    fn transport_lane(&self) -> TransportLane {
        match self.priority() {
            OutboundPriority::High => TransportLane::Interactive,
            OutboundPriority::Normal => TransportLane::Primary,
            OutboundPriority::Bulk => TransportLane::Bulk,
        }
    }

    /// Validates an archived wire payload without heap allocation before
    /// `rkyv::deserialize` materializes any owned collections or strings.
    fn validate_archived(_archived: &Self::Archived) -> Result<()> {
        Ok(())
    }

    /// Attempts to coalesce `newer` into `self` in place when both sit
    /// back-to-back in the same outbound priority lane. Returns `Ok(())` if
    /// `newer` was absorbed or `Err(newer)` if `newer` must be queued
    /// separately.
    fn try_coalesce(&mut self, newer: Self) -> std::result::Result<(), Self> {
        Err(newer)
    }
}

/// Serializes a wire protocol object (`Request` or `Event`) into `buf` using `rkyv`.
pub fn serialize_object_into<T>(obj: &T, buf: AlignedVec) -> Result<AlignedVec>
where
    T: Serializable,
{
    rkyv::api::high::to_bytes_in::<_, RancorError>(obj, buf).location(loc!())
}

/// Zero-copy `rkyv::access` + pre-deserialization structural/float/string
/// validation followed by `rkyv::deserialize`.
pub fn deserialize_object<RT>(buf: &[u8]) -> Result<RT>
where
    RT: Serializable,
    RT::Archived: Deserialize<RT, HighDeserializer<RancorError>>
        + for<'a> bytecheck::CheckBytes<HighValidator<'a, RancorError>>,
{
    let archived = rkyv::access::<RT::Archived, RancorError>(buf).location(loc!())?;
    RT::validate_archived(archived).location(loc!())?;
    rkyv::deserialize::<RT, RancorError>(archived).location(loc!())
}

/// Classifies an archived `wprsd -> client` [`Request`] into its multi-stream
/// [`TransportLane`] without allocating or deserializing owned payloads.
///
/// Matches [`Request::priority`] and [`Request::transport_lane`] 1-to-1 so a
/// multi-stream proxy (such as WebTransport) routes framed `MessageType::Object`
/// payloads onto the exact same lane `wprsd` selects natively over QUIC.
pub fn archived_request_transport_lane(archived: &ArchivedRequest) -> TransportLane {
    match archived {
        ArchivedRequest::HeartbeatAck { .. }
        | ArchivedRequest::CursorImage(wayland::ArchivedCursorImage {
            status:
                wayland::ArchivedCursorImageStatus::Hidden
                | wayland::ArchivedCursorImageStatus::Named(_),
            ..
        })
        | ArchivedRequest::Toplevel(xdg_shell::ArchivedToplevelRequest {
            payload:
                xdg_shell::ArchivedToplevelRequestPayload::Move(_)
                | xdg_shell::ArchivedToplevelRequestPayload::Resize(_)
                | xdg_shell::ArchivedToplevelRequestPayload::ShowWindowMenu { .. },
            ..
        })
        | ArchivedRequest::TextInput(
            wayland::ArchivedTextInputRequest::Commit { .. }
            | wayland::ArchivedTextInputRequest::Deactivate { .. },
        ) => TransportLane::Interactive,
        ArchivedRequest::Selection(wayland::ArchivedSelectionMessage::Data { .. })
        | ArchivedRequest::Data(
            wayland::ArchivedDataRequest::TransferData(..)
            | wayland::ArchivedDataRequest::FileDrop(_),
        )
        | ArchivedRequest::LoopbackData { .. }
        | ArchivedRequest::LoopbackClose { .. } => TransportLane::Bulk,
        ArchivedRequest::Surface(_)
        | ArchivedRequest::CursorImage(wayland::ArchivedCursorImage {
            status: wayland::ArchivedCursorImageStatus::Surface { .. },
            ..
        })
        | ArchivedRequest::Toplevel(_)
        | ArchivedRequest::Popup(_)
        | ArchivedRequest::Selection(
            wayland::ArchivedSelectionMessage::Offer { .. }
            | wayland::ArchivedSelectionMessage::Read { .. },
        )
        | ArchivedRequest::Data(
            wayland::ArchivedDataRequest::SourceRequest(_)
            | wayland::ArchivedDataRequest::DestinationRequest(_),
        )
        | ArchivedRequest::Activation(_)
        | ArchivedRequest::PointerConstraint(_)
        | ArchivedRequest::PointerWarp(_)
        | ArchivedRequest::IdleInhibit(_)
        | ArchivedRequest::IdleNotify(_)
        | ArchivedRequest::KeyboardShortcutsInhibit(_)
        | ArchivedRequest::SystemBell(_)
        | ArchivedRequest::Tablet(_)
        | ArchivedRequest::ClientDisconnected(_)
        | ArchivedRequest::Capabilities(_)
        | ArchivedRequest::RemoveAppSessionKeys(_)
        | ArchivedRequest::ActiveAppSessionKeys(_)
        | ArchivedRequest::InitialSyncComplete
        | ArchivedRequest::LocalShmPoolResize { .. }
        | ArchivedRequest::LocalDmabufDestroyBuffer { .. }
        | ArchivedRequest::LocalDmabufDestroyTimeline { .. }
        | ArchivedRequest::OpenUrl(_)
        | ArchivedRequest::ServerInfo { .. }
        | ArchivedRequest::SetLogLevelResult { .. } => TransportLane::Primary,
    }
}

/// Peeks the [`TransportLane`] of a framed `MessageType::Object` [`Request`]
/// wire body (`wire_body` starts immediately after the `MessageType::Object`
/// tag byte) without deserializing owned collections.
pub fn peek_request_transport_lane(
    decompressor: &mut ObjectDecompressor,
    wire_body: &[u8],
) -> Result<TransportLane> {
    decompressor.read_framed_slice_with(wire_body, |bytes| {
        let archived = rkyv::access::<ArchivedRequest, RancorError>(bytes).location(loc!())?;
        Ok(archived_request_transport_lane(archived))
    })
}

impl Serializable for Request {
    fn validate_archived(archived: &Self::Archived) -> Result<()> {
        validate_archived_request(archived)
    }

    fn priority(&self) -> OutboundPriority {
        match self {
            Self::HeartbeatAck { .. }
            | Self::CursorImage(wayland::CursorImage {
                status: wayland::CursorImageStatus::Hidden | wayland::CursorImageStatus::Named(_),
                ..
            })
            | Self::Toplevel(xdg_shell::ToplevelRequest {
                payload:
                    xdg_shell::ToplevelRequestPayload::Move(_)
                    | xdg_shell::ToplevelRequestPayload::Resize(_)
                    | xdg_shell::ToplevelRequestPayload::ShowWindowMenu { .. },
                ..
            })
            | Self::TextInput(
                wayland::TextInputRequest::Commit { .. }
                | wayland::TextInputRequest::Deactivate { .. },
            ) => OutboundPriority::High,
            Self::Selection(wayland::SelectionMessage::Data { .. })
            | Self::Data(
                wayland::DataRequest::TransferData(..) | wayland::DataRequest::FileDrop(_),
            )
            | Self::LoopbackData { .. }
            | Self::LoopbackClose { .. } => OutboundPriority::Bulk,
            Self::Surface(_)
            | Self::CursorImage(wayland::CursorImage {
                status: wayland::CursorImageStatus::Surface { .. },
                ..
            })
            | Self::Toplevel(_)
            | Self::Popup(_)
            | Self::Selection(
                wayland::SelectionMessage::Offer { .. } | wayland::SelectionMessage::Read { .. },
            )
            | Self::Data(
                wayland::DataRequest::SourceRequest(_)
                | wayland::DataRequest::DestinationRequest(_),
            )
            | Self::Activation(_)
            | Self::PointerConstraint(_)
            | Self::PointerWarp(_)
            | Self::IdleInhibit(_)
            | Self::IdleNotify(_)
            | Self::KeyboardShortcutsInhibit(_)
            | Self::SystemBell(_)
            | Self::Tablet(_)
            | Self::ClientDisconnected(_)
            | Self::Capabilities(_)
            | Self::RemoveAppSessionKeys(_)
            | Self::ActiveAppSessionKeys(_)
            | Self::InitialSyncComplete
            | Self::LocalShmPoolResize { .. }
            | Self::LocalDmabufDestroyBuffer { .. }
            | Self::LocalDmabufDestroyTimeline { .. }
            | Self::OpenUrl(_)
            | Self::ServerInfo { .. }
            | Self::SetLogLevelResult { .. } => OutboundPriority::Normal,
        }
    }
}

fn single_surface_motion_only(events: &[wayland::PointerEvent]) -> Option<wayland::WlSurfaceId> {
    let first = events.first()?;
    if events.iter().all(|event| {
        matches!(event.kind, wayland::PointerEventKind::Motion { .. })
            && event.surface_id == first.surface_id
    }) {
        Some(first.surface_id)
    } else {
        None
    }
}

impl Serializable for Event {
    fn validate_archived(archived: &Self::Archived) -> Result<()> {
        validate_archived_event(archived)
    }

    fn priority(&self) -> OutboundPriority {
        match self {
            Self::Selection(wayland::SelectionMessage::Data { .. })
            | Self::Data(wayland::DataEvent::TransferData(..) | wayland::DataEvent::FileDrop(_))
            | Self::LoopbackOpen { .. }
            | Self::LoopbackData { .. }
            | Self::LoopbackClose { .. } => OutboundPriority::Bulk,
            // `wprsc` never sends `RawBuffer`s, so keeping all non-`Data` /
            // non-`TransferData` client->server events in `Normal` gives a
            // single strict-FIFO lane that preempts `Bulk` clipboard chunks
            // every `<= 64 KiB` without triggering `High`'s tile-interleave
            // atomic/notify path (`High` stays strictly reserved for messages
            // eligible to preempt mid-`RawBuffer` at tile boundaries).
            Self::Output(_)
            | Self::OutputPresentationFeedback(_)
            | Self::PointerFrame(_)
            | Self::PointerRelativeMotion(_)
            | Self::PointerGesture(_)
            | Self::PointerConstraint(_)
            | Self::Touch(_)
            | Self::Tablet(_)
            | Self::TextInput(_)
            | Self::IdleNotify(_)
            | Self::KeyboardShortcutsInhibit(_)
            | Self::KeyboardEvent(_)
            | Self::Toplevel(_)
            | Self::Popup(_)
            | Self::Selection(
                wayland::SelectionMessage::Offer { .. } | wayland::SelectionMessage::Read { .. },
            )
            | Self::Data(
                wayland::DataEvent::SourceEvent(_) | wayland::DataEvent::DestinationEvent(_),
            )
            | Self::Surface(_)
            | Self::SetFileDndEnabled(_)
            | Self::ToplevelIconSizes(_)
            | Self::HostProtocolCaps(_)
            | Self::ColorManagerHostCaps(_)
            | Self::UpdateVideoDecodeCodecs(_)
            | Self::ActivationTokenDone { .. }
            | Self::LocalShmSlotReleased { .. }
            | Self::LocalDmabufHostCaps(_)
            | Self::LocalDmabufSurfaceFeedback(_)
            | Self::LocalDmabufBufferReleased { .. }
            | Self::FrameAck { .. }
            | Self::Heartbeat { .. }
            | Self::SessionLocked(_)
            | Self::SetCompressionMode(_)
            | Self::SetAdaptiveHybrid(_)
            | Self::SetTileCacheConfig(_)
            | Self::OpenUrlResult(_)
            | Self::QueryServerInfo { .. }
            | Self::SetLogLevel { .. } => OutboundPriority::Normal,
        }
    }

    fn transport_lane(&self) -> TransportLane {
        match self {
            // Keep IME commits, screen-lock transitions, and DnD grab
            // lifecycle signals on the same FIFO stream as pointer/keyboard
            // input so cross-lane QUIC reordering cannot let input overtake
            // `SessionLocked(true)`, swallow post-drop clicks, or reorder
            // `commit_string` behind a following keystroke.
            Self::Heartbeat { .. }
            | Self::FrameAck { .. }
            | Self::OutputPresentationFeedback(_)
            | Self::PointerFrame(_)
            | Self::PointerRelativeMotion(_)
            | Self::PointerGesture(_)
            | Self::KeyboardEvent(_)
            | Self::TextInput(_)
            | Self::SessionLocked(_)
            | Self::Touch(_)
            | Self::Tablet(_)
            | Self::Data(
                wayland::DataEvent::DestinationEvent(
                    wayland::DataDestinationEvent::DnDEnter(_)
                    | wayland::DataDestinationEvent::DnDMotion { .. }
                    | wayland::DataDestinationEvent::DnDLeave { .. }
                    | wayland::DataDestinationEvent::DnDDrop { .. }
                    | wayland::DataDestinationEvent::InternalDnDEnter { .. }
                    | wayland::DataDestinationEvent::InternalDnDMotion { .. }
                    | wayland::DataDestinationEvent::InternalDnDDrop
                    | wayland::DataDestinationEvent::InternalDnDLeave,
                )
                | wayland::DataEvent::SourceEvent(
                    wayland::DataSourceEvent::DnDFinished { .. }
                    | wayland::DataSourceEvent::DnDCancelled { .. },
                ),
            ) => TransportLane::Interactive,
            Self::Selection(wayland::SelectionMessage::Data { .. })
            | Self::Data(wayland::DataEvent::TransferData(..) | wayland::DataEvent::FileDrop(_))
            | Self::LoopbackOpen { .. }
            | Self::LoopbackData { .. }
            | Self::LoopbackClose { .. } => TransportLane::Bulk,
            Self::Output(_)
            | Self::PointerConstraint(_)
            | Self::IdleNotify(_)
            | Self::KeyboardShortcutsInhibit(_)
            | Self::Toplevel(_)
            | Self::Popup(_)
            | Self::Selection(
                wayland::SelectionMessage::Offer { .. } | wayland::SelectionMessage::Read { .. },
            )
            | Self::Data(
                wayland::DataEvent::SourceEvent(
                    wayland::DataSourceEvent::DnDMimeTypeAcceptedByDestination { .. }
                    | wayland::DataSourceEvent::DnDSendRequested { .. }
                    | wayland::DataSourceEvent::DnDActionSelected { .. }
                    | wayland::DataSourceEvent::DnDDropPerformed { .. },
                )
                | wayland::DataEvent::DestinationEvent(
                    wayland::DataDestinationEvent::DnDSourceActions { .. }
                    | wayland::DataDestinationEvent::DnDActionSelected { .. },
                ),
            )
            | Self::Surface(_)
            | Self::SetCompressionMode(_)
            | Self::SetAdaptiveHybrid(_)
            | Self::SetTileCacheConfig(_)
            | Self::SetFileDndEnabled(_)
            | Self::ToplevelIconSizes(_)
            | Self::ActivationTokenDone { .. }
            | Self::HostProtocolCaps(_)
            | Self::ColorManagerHostCaps(_)
            | Self::UpdateVideoDecodeCodecs(_)
            | Self::LocalShmSlotReleased { .. }
            | Self::LocalDmabufHostCaps(_)
            | Self::LocalDmabufBufferReleased { .. }
            | Self::LocalDmabufSurfaceFeedback(_)
            | Self::OpenUrlResult(_)
            | Self::QueryServerInfo { .. }
            | Self::SetLogLevel { .. } => TransportLane::Primary,
        }
    }

    fn try_coalesce(&mut self, newer: Self) -> std::result::Result<(), Self> {
        match (self, newer) {
            (Self::OutputPresentationFeedback(older), Self::OutputPresentationFeedback(newer))
                if older.output_id == newer.output_id =>
            {
                *older = newer;
                Ok(())
            },
            (Self::PointerFrame(older_evs), Self::PointerFrame(newer_evs)) => {
                if let (Some(older_sid), Some(newer_sid)) = (
                    single_surface_motion_only(older_evs),
                    single_surface_motion_only(&newer_evs),
                ) && older_sid == newer_sid
                {
                    *older_evs = newer_evs;
                    return Ok(());
                }
                if let (
                    [
                        wayland::PointerEvent {
                            surface_id: o_sid,
                            position: o_pos,
                            kind:
                                wayland::PointerEventKind::Axis {
                                    time: o_time,
                                    horizontal: o_h,
                                    vertical: o_v,
                                    source: o_src,
                                },
                        },
                    ],
                    [
                        wayland::PointerEvent {
                            surface_id: n_sid,
                            position: n_pos,
                            kind:
                                wayland::PointerEventKind::Axis {
                                    time: n_time,
                                    horizontal: n_h,
                                    vertical: n_v,
                                    source: n_src,
                                },
                        },
                    ],
                ) = (older_evs.as_mut_slice(), newer_evs.as_slice())
                    && *o_sid == *n_sid
                    && *o_src == *n_src
                    && let (Some(h), Some(v)) = (o_h.try_merge(*n_h), o_v.try_merge(*n_v))
                {
                    *o_pos = *n_pos;
                    *o_time = *n_time;
                    *o_h = h;
                    *o_v = v;
                    return Ok(());
                }
                Err(Self::PointerFrame(newer_evs))
            },
            (Self::PointerRelativeMotion(older), Self::PointerRelativeMotion(newer)) => {
                if let Some(merged) = older.try_merge(newer) {
                    *older = merged;
                    Ok(())
                } else {
                    Err(Self::PointerRelativeMotion(newer))
                }
            },
            (Self::PointerGesture(older), Self::PointerGesture(newer)) => {
                if let Some(merged) = older.try_merge(newer) {
                    *older = merged;
                    Ok(())
                } else {
                    Err(Self::PointerGesture(newer))
                }
            },
            (_, newer) => Err(newer),
        }
    }
}

#[cfg(test)]
impl Serializable for u32 {
    fn priority(&self) -> OutboundPriority {
        OutboundPriority::Normal
    }
}

/// Returns the build-time schema hash covering all wire serialization types.
pub fn serialization_version() -> &'static str {
    env!("SERIALIZATION_TREE_HASH")
}

#[cfg(all(not(target_arch = "wasm32"), any(test, feature = "test-support")))]
pub fn test_client_handshake(stream: &mut UnixStream, force: bool) -> Result<()> {
    ClientHandshake::new(
        force,
        false,
        serialization_version(),
        TileCacheResumeToken::NONE,
        TileCacheConfig::DISABLED,
        Vec::new(),
    )
    .write_to(stream)
    .location(loc!())?;
    stream.flush().location(loc!())?;
    let reply = ServerHandshake::read_from(stream).location(loc!())?;
    if reply.status != HandshakeStatus::Accepted {
        bail!("Server rejected test client handshake: {:?}.", reply.status);
    }
    Ok(())
}

// TODO: figure out how to shorten the T::Archived bound. This may require
// https://github.com/rust-lang/rust/issues/52662.

pub enum SendType<ST>
where
    ST: Serializable,
    ST::Archived: Deserialize<ST, HighDeserializer<RancorError>>
        + for<'a> bytecheck::CheckBytes<HighValidator<'a, RancorError>>,
{
    Object(ST),
    RawBuffer(StreamingCompressedTiles),
    VideoFrame(PendingVideoFrame),
}

impl<ST> SendType<ST>
where
    ST: Serializable,
    ST::Archived: Deserialize<ST, HighDeserializer<RancorError>>
        + for<'a> bytecheck::CheckBytes<HighValidator<'a, RancorError>>,
{
    pub fn priority(&self) -> OutboundPriority {
        match self {
            Self::Object(obj) => obj.priority(),
            Self::RawBuffer(_) | Self::VideoFrame(_) => OutboundPriority::Normal,
        }
    }

    pub fn transport_lane(&self) -> TransportLane {
        match self {
            Self::Object(obj) => obj.transport_lane(),
            Self::RawBuffer(_) | Self::VideoFrame(_) => TransportLane::Primary,
        }
    }
}

impl<ST> fmt::Debug for SendType<ST>
where
    ST: Serializable,
    ST::Archived: Deserialize<ST, HighDeserializer<RancorError>>
        + for<'a> bytecheck::CheckBytes<HighValidator<'a, RancorError>>,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Object(obj) => write!(f, "Object({obj:?})"),
            Self::RawBuffer(tiles) => write!(
                f,
                "RawBuffer(seq={}, [{}])",
                tiles.header.frame_seq,
                tiles.uncompressed_size()
            ),
            Self::VideoFrame(pending) => {
                write!(f, "VideoFrame([{}])", pending.uncompressed_size)
            },
        }
    }
}

pub enum RecvType<RT>
where
    RT: Serializable,
    RT::Archived: Deserialize<RT, HighDeserializer<RancorError>>
        + for<'a> bytecheck::CheckBytes<HighValidator<'a, RancorError>>,
{
    Connected(ClientAttachInfo),
    Disconnected,
    Object(RT),
    RawBuffer(CompressedTileStream),
    VideoFrame(VideoFrame),
}

impl<RT> fmt::Debug for RecvType<RT>
where
    RT: Serializable,
    RT::Archived: Deserialize<RT, HighDeserializer<RancorError>>
        + for<'a> bytecheck::CheckBytes<HighValidator<'a, RancorError>>,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Connected(info) => write!(f, "Connected({info:?})"),
            Self::Disconnected => write!(f, "Disconnected"),
            Self::Object(obj) => write!(f, "Object({obj:?})"),
            Self::RawBuffer(tiles) => write!(
                f,
                "RawBuffer(seq={}, {:?}, {} tiles)",
                tiles.header.frame_seq,
                tiles.header.metadata,
                tiles.header.tile_rects.len()
            ),
            Self::VideoFrame(frame) => write!(f, "VideoFrame({frame:?})"),
        }
    }
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, IntoPrimitive, TryFromPrimitive)]
#[repr(u8)]
pub enum MessageType {
    Object = 0,
    RawBuffer = 1,
    VideoFrame = 2,
    Displaced = 3,
}

impl Framed for MessageType {
    fn framed_write<W: Write>(&self, stream: &mut W) -> Result<()> {
        u8::from(*self).framed_write(stream)
    }

    fn framed_read<R: Read>(stream: &mut R) -> Result<Self> {
        let tag = u8::framed_read(stream).location(loc!())?;
        Self::try_from(tag).with_context(loc!(), || format!("Invalid MessageType tag: {tag}."))
    }
}

#[cfg(not(target_arch = "wasm32"))]
trait Coalesce: Sized {
    fn try_coalesce(&mut self, newer: Self) -> std::result::Result<(), Self> {
        Err(newer)
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl<ST> Coalesce for SendType<ST>
where
    ST: Serializable,
    ST::Archived: Deserialize<ST, HighDeserializer<RancorError>>
        + for<'a> bytecheck::CheckBytes<HighValidator<'a, RancorError>>,
{
    fn try_coalesce(&mut self, newer: Self) -> std::result::Result<(), Self> {
        match (self, newer) {
            (Self::Object(older), Self::Object(newer_obj)) => {
                older.try_coalesce(newer_obj).map_err(Self::Object)
            },
            (_, newer) => Err(newer),
        }
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
impl Coalesce for &'static str {}

#[cfg(all(test, not(target_arch = "wasm32")))]
impl Coalesce for u32 {}

#[cfg(not(target_arch = "wasm32"))]
struct PriorityQueueState<T> {
    high: VecDeque<T>,
    normal: VecDeque<T>,
    bulk: VecDeque<T>,
    displaced: bool,
    reject_sends: bool,
    sender_closed: bool,
    receiver_closed: bool,
}

#[cfg(not(target_arch = "wasm32"))]
struct PriorityQueueInner<T> {
    state: sync::Mutex<PriorityQueueState<T>>,
    not_empty: sync::Condvar,
    /// Notified whenever a `Bulk` item is popped or the channel closes/displaces
    /// so background bulk producers can bound in-flight memory without stalling
    /// the main event loop.
    bulk_space: sync::Condvar,
    /// Set atomically when the peer is displaced so `write_loop` and
    /// `framed_write_with_interleave` abort immediately without draining
    /// queued frames.
    displaced: sync::AtomicBool,
    /// Exact count of queued `High` items, updated under `state` lock and
    /// checked lock-free in `try_recv_high()` at every tile boundary.
    high_len: sync::AtomicUsize,
    /// Exact count of queued items across all lanes, updated under `state` lock
    /// and checked lock-free in `try_recv_if()` before flushing an `Object`
    /// batch.
    queued_len: sync::AtomicUsize,
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Eq, PartialEq)]
enum PriorityRecv<T> {
    Item(T),
    Displaced,
    Closed,
}

#[cfg(not(target_arch = "wasm32"))]
fn peek_next_locked<T>(state: &PriorityQueueState<T>) -> Option<&T> {
    state
        .high
        .front()
        .or_else(|| state.normal.front())
        .or_else(|| state.bulk.front())
}

#[cfg(not(target_arch = "wasm32"))]
fn pop_next_locked<T>(
    state: &mut PriorityQueueState<T>,
    inner: &PriorityQueueInner<T>,
) -> Option<T> {
    let mut popped_bulk = false;
    let item = if let Some(item) = state.high.pop_front() {
        inner.high_len.store(state.high.len(), Ordering::SeqCst);
        item
    } else if let Some(item) = state.normal.pop_front() {
        item
    } else {
        popped_bulk = true;
        state.bulk.pop_front()?
    };
    inner.queued_len.store(
        state.high.len() + state.normal.len() + state.bulk.len(),
        Ordering::Release,
    );
    if popped_bulk {
        inner.bulk_space.notify_one();
    }
    Some(item)
}

#[cfg(not(target_arch = "wasm32"))]
struct PrioritySender<T> {
    inner: sync::Arc<PriorityQueueInner<T>>,
    high_notify_tx: Sender<()>,
}

#[cfg(not(target_arch = "wasm32"))]
impl<T> PrioritySender<T> {
    /// Marks this outbound channel as displaced, discarding any queued frames
    /// and waking `write_loop` immediately so it emits a `Displaced` control
    /// frame instead of draining stale payloads.
    fn mark_displaced(&self) {
        let dropped = {
            let mut state = self.inner.state.lock().unwrap();
            state.displaced = true;
            state.reject_sends = true;
            state.sender_closed = true;
            self.inner.displaced.store(true, Ordering::SeqCst);
            self.inner.high_len.store(0, Ordering::SeqCst);
            self.inner.queued_len.store(0, Ordering::Release);
            (
                mem::take(&mut state.high),
                mem::take(&mut state.normal),
                mem::take(&mut state.bulk),
            )
        };
        self.inner.not_empty.notify_all();
        self.inner.bulk_space.notify_all();
        // Best-effort wakeup for a writer blocked in `select!` inside
        // `RawBuffer` or `VideoFrame` streaming; a full bounded(1) channel
        // already has a wakeup queued.
        _ = self.high_notify_tx.try_send(());
        drop(dropped);
    }

    /// Discards queued items and rejects further sends without closing the
    /// channel, keeping `write_loop` parked so secondary multi-stream lanes do
    /// not drop their send streams and emit premature FINs before Stream 0
    /// finishes delivering `MessageType::Displaced`.
    fn discard_queued_and_reject_sends(&self) {
        let dropped = {
            let mut state = self.inner.state.lock().unwrap();
            state.reject_sends = true;
            self.inner.high_len.store(0, Ordering::SeqCst);
            self.inner.queued_len.store(0, Ordering::Release);
            (
                mem::take(&mut state.high),
                mem::take(&mut state.normal),
                mem::take(&mut state.bulk),
            )
        };
        self.inner.bulk_space.notify_all();
        drop(dropped);
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl<T: Coalesce> PrioritySender<T> {
    fn send(&self, priority: OutboundPriority, mut item: T) -> bool {
        let mut state = self.inner.state.lock().unwrap();
        if state.receiver_closed || state.sender_closed || state.displaced || state.reject_sends {
            return false;
        }
        let lane = match priority {
            OutboundPriority::High => &mut state.high,
            OutboundPriority::Normal => &mut state.normal,
            OutboundPriority::Bulk => &mut state.bulk,
        };
        if let Some(back) = lane.back_mut() {
            match back.try_coalesce(item) {
                Ok(()) => {
                    drop(state);
                    return true;
                },
                Err(returned) => item = returned,
            }
        }
        lane.push_back(item);
        let notify_high = priority == OutboundPriority::High;
        if notify_high {
            self.inner
                .high_len
                .store(state.high.len(), Ordering::SeqCst);
        }
        self.inner.queued_len.store(
            state.high.len() + state.normal.len() + state.bulk.len(),
            Ordering::Release,
        );
        drop(state);
        self.inner.not_empty.notify_one();
        if notify_high {
            _ = self.high_notify_tx.try_send(());
        }
        true
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl<T> Drop for PrioritySender<T> {
    fn drop(&mut self) {
        let mut state = self.inner.state.lock().unwrap();
        state.sender_closed = true;
        self.inner.not_empty.notify_all();
        self.inner.bulk_space.notify_all();
    }
}

#[cfg(not(target_arch = "wasm32"))]
trait CancelFlag {
    fn is_cancelled(&self) -> bool;
}

#[cfg(not(target_arch = "wasm32"))]
impl CancelFlag for AtomicBool {
    #[inline]
    fn is_cancelled(&self) -> bool {
        self.load(Ordering::Acquire)
    }
}

#[cfg(all(not(target_arch = "wasm32"), loom))]
impl CancelFlag for sync::AtomicBool {
    #[inline]
    fn is_cancelled(&self) -> bool {
        self.load(Ordering::Acquire)
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn send_bulk_paced_inner<T: Coalesce, C: CancelFlag>(
    inner: &PriorityQueueInner<T>,
    item: T,
    max_bulk_items: usize,
    cancel: &C,
) -> bool {
    assert!(max_bulk_items > 0, "max_bulk_items must be positive.");
    let mut state = inner.state.lock().unwrap();
    while state.bulk.len() >= max_bulk_items
        && !state.receiver_closed
        && !state.sender_closed
        && !state.displaced
        && !state.reject_sends
    {
        if cancel.is_cancelled() {
            return false;
        }
        let (guard, _) = inner
            .bulk_space
            .wait_timeout(state, Duration::from_millis(25))
            .unwrap();
        state = guard;
    }
    if state.receiver_closed
        || state.sender_closed
        || state.displaced
        || state.reject_sends
        || cancel.is_cancelled()
    {
        return false;
    }
    let item = if let Some(back) = state.bulk.back_mut() {
        match back.try_coalesce(item) {
            Ok(()) => return true,
            Err(uncoalesced) => uncoalesced,
        }
    } else {
        item
    };
    state.bulk.push_back(item);
    inner.queued_len.store(
        state.high.len() + state.normal.len() + state.bulk.len(),
        Ordering::Release,
    );
    drop(state);
    inner.not_empty.notify_one();
    true
}

#[cfg(not(target_arch = "wasm32"))]
pub struct PriorityReceiver<T> {
    inner: sync::Arc<PriorityQueueInner<T>>,
    high_notify_rx: Receiver<()>,
}

#[cfg(not(target_arch = "wasm32"))]
impl<T> PriorityReceiver<T> {
    fn is_displaced(&self) -> bool {
        self.inner.displaced.load(Ordering::Acquire)
    }

    fn recv(&self) -> PriorityRecv<T> {
        let mut state = self.inner.state.lock().unwrap();
        loop {
            if state.displaced {
                return PriorityRecv::Displaced;
            }
            if let Some(item) = pop_next_locked(&mut state, &self.inner) {
                return PriorityRecv::Item(item);
            }
            if state.sender_closed {
                return PriorityRecv::Closed;
            }
            state = self.inner.not_empty.wait(state).unwrap();
        }
    }

    fn try_recv_if<F>(&self, predicate: F) -> Option<T>
    where
        F: FnOnce(&T) -> bool,
    {
        if self.is_displaced() || self.inner.queued_len.load(Ordering::Acquire) == 0 {
            return None;
        }
        let mut state = self.inner.state.lock().unwrap();
        if state.displaced {
            return None;
        }
        let next = peek_next_locked(&state)?;
        if !predicate(next) {
            return None;
        }
        pop_next_locked(&mut state, &self.inner)
    }

    fn try_recv_high(&self) -> Option<T> {
        if self.is_displaced() || self.inner.high_len.load(Ordering::SeqCst) == 0 {
            return None;
        }
        let mut state = self.inner.state.lock().unwrap();
        if state.displaced {
            return None;
        }
        let item = state.high.pop_front()?;
        self.inner
            .high_len
            .store(state.high.len(), Ordering::SeqCst);
        self.inner.queued_len.store(
            state.high.len() + state.normal.len() + state.bulk.len(),
            Ordering::Release,
        );
        Some(item)
    }

    fn high_notify_rx(&self) -> &Receiver<()> {
        &self.high_notify_rx
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn empty() -> Self {
        priority_channel().1
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn try_iter(&self) -> impl Iterator<Item = T> + '_ {
        std::iter::from_fn(|| self.try_recv().ok())
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn try_recv(&self) -> std::result::Result<T, TryRecvError> {
        let mut state = self.inner.state.lock().unwrap();
        if let Some(item) = pop_next_locked(&mut state, &self.inner) {
            return Ok(item);
        }
        if state.sender_closed {
            Err(TryRecvError::Disconnected)
        } else {
            Err(TryRecvError::Empty)
        }
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn recv_timeout(&self, timeout: Duration) -> std::result::Result<T, RecvTimeoutError> {
        let deadline = Instant::now() + timeout;
        let mut state = self.inner.state.lock().unwrap();
        loop {
            if let Some(item) = pop_next_locked(&mut state, &self.inner) {
                return Ok(item);
            }
            if state.sender_closed {
                return Err(RecvTimeoutError::Disconnected);
            }
            let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                return Err(RecvTimeoutError::Timeout);
            };
            let (guard, wait_res) = self.inner.not_empty.wait_timeout(state, remaining).unwrap();
            state = guard;
            if wait_res.timed_out() {
                if let Some(item) = pop_next_locked(&mut state, &self.inner) {
                    return Ok(item);
                }
                if state.sender_closed {
                    return Err(RecvTimeoutError::Disconnected);
                }
                return Err(RecvTimeoutError::Timeout);
            }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl<T> Drop for PriorityReceiver<T> {
    fn drop(&mut self) {
        let mut state = self.inner.state.lock().unwrap();
        state.receiver_closed = true;
        self.inner.bulk_space.notify_all();
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn priority_channel<T>() -> (PrioritySender<T>, PriorityReceiver<T>) {
    let inner = sync::Arc::new(PriorityQueueInner {
        state: sync::Mutex::new(PriorityQueueState {
            high: VecDeque::new(),
            normal: VecDeque::new(),
            bulk: VecDeque::new(),
            displaced: false,
            reject_sends: false,
            sender_closed: false,
            receiver_closed: false,
        }),
        not_empty: sync::Condvar::new(),
        bulk_space: sync::Condvar::new(),
        displaced: sync::AtomicBool::new(false),
        high_len: sync::AtomicUsize::new(0),
        queued_len: sync::AtomicUsize::new(0),
    });
    let (high_notify_tx, high_notify_rx) = crossbeam_channel::bounded(1);
    (
        PrioritySender {
            inner: inner.clone(),
            high_notify_tx,
        },
        PriorityReceiver {
            inner,
            high_notify_rx,
        },
    )
}

#[cfg(not(target_arch = "wasm32"))]
enum ConnectionSender<T> {
    Single(PrioritySender<T>),
    Multi {
        primary: PrioritySender<T>,
        interactive: PrioritySender<T>,
        bulk: PrioritySender<T>,
    },
}

#[cfg(not(target_arch = "wasm32"))]
impl<T> ConnectionSender<T> {
    fn mark_displaced(&self) {
        match self {
            Self::Single(sender) => sender.mark_displaced(),
            Self::Multi {
                primary,
                interactive,
                bulk,
            } => {
                primary.mark_displaced();
                interactive.discard_queued_and_reject_sends();
                bulk.discard_queued_and_reject_sends();
            },
        }
    }

    fn bulk_queue_inner(&self) -> sync::Arc<PriorityQueueInner<T>> {
        match self {
            Self::Single(sender) => sender.inner.clone(),
            Self::Multi { bulk, .. } => bulk.inner.clone(),
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl<T: Coalesce> ConnectionSender<T> {
    fn send(&self, priority: OutboundPriority, lane: TransportLane, item: T) -> bool {
        match self {
            Self::Single(sender) => sender.send(priority, item),
            Self::Multi {
                primary,
                interactive,
                bulk,
            } => match lane {
                TransportLane::Primary => primary.send(OutboundPriority::Normal, item),
                TransportLane::Interactive => interactive.send(OutboundPriority::Normal, item),
                TransportLane::Bulk => bulk.send(OutboundPriority::Bulk, item),
            },
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
enum SessionCloseHandle {
    ByteStream(TransportStream),
    MultiStream(Arc<dyn MultiStreamClose>),
}

#[cfg(not(target_arch = "wasm32"))]
impl SessionCloseHandle {
    fn close_local(&self) {
        match self {
            Self::ByteStream(stream) => {
                // Ignore ENOTCONN when the peer already closed the socket.
                _ = stream.shutdown(Shutdown::Both);
            },
            Self::MultiStream(handle) => {
                handle.close(MULTI_STREAM_CLOSE_NORMAL, b"local close");
            },
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
enum ConnectionSession<T> {
    Disconnected,
    Pending {
        conn_id: u64,
        sender: ConnectionSender<T>,
        close_handle: Option<SessionCloseHandle>,
    },
    Active {
        conn_id: u64,
        sender: ConnectionSender<T>,
        close_handle: Option<SessionCloseHandle>,
    },
}

#[cfg(not(target_arch = "wasm32"))]
struct ConnectionState<T> {
    next_conn_id: u64,
    session: ConnectionSession<T>,
    disconnect_reason: Option<DisconnectReason>,
}

#[cfg(not(target_arch = "wasm32"))]
struct ConnectionSlot<T> {
    state: sync::Mutex<ConnectionState<T>>,
    pacing_bps: Arc<AtomicU64>,
    pacing_delays: Arc<FramePacingDelays>,
    recv_timestamps: Arc<FrameRecvTimestamps>,
}

#[cfg(not(target_arch = "wasm32"))]
impl<T> ConnectionSlot<T> {
    fn new_disconnected() -> sync::Arc<Self> {
        sync::Arc::new(Self {
            state: sync::Mutex::new(ConnectionState {
                next_conn_id: 0,
                session: ConnectionSession::Disconnected,
                disconnect_reason: None,
            }),
            pacing_bps: Arc::new(AtomicU64::new(0)),
            pacing_delays: Arc::new(FramePacingDelays::default()),
            recv_timestamps: Arc::new(FrameRecvTimestamps::default()),
        })
    }

    fn new_server() -> sync::Arc<Self> {
        Self::new_disconnected()
    }

    fn new_client(
        sender: ConnectionSender<T>,
        close_handle: Option<SessionCloseHandle>,
    ) -> sync::Arc<Self> {
        sync::Arc::new(Self {
            state: sync::Mutex::new(ConnectionState {
                next_conn_id: 1,
                session: ConnectionSession::Active {
                    conn_id: 1,
                    sender,
                    close_handle,
                },
                disconnect_reason: None,
            }),
            pacing_bps: Arc::new(AtomicU64::new(0)),
            pacing_delays: Arc::new(FramePacingDelays::default()),
            recv_timestamps: Arc::new(FrameRecvTimestamps::default()),
        })
    }

    fn begin_connection(
        &self,
        sender: ConnectionSender<T>,
        close_handle: Option<SessionCloseHandle>,
    ) -> u64 {
        self.pacing_bps.store(0, Ordering::Relaxed);
        self.pacing_delays.clear();
        self.recv_timestamps.clear();
        let (conn_id, _old_session) = {
            let mut guard = self.state.lock().unwrap();
            guard.next_conn_id += 1;
            let conn_id = guard.next_conn_id;
            let old = mem::replace(
                &mut guard.session,
                ConnectionSession::Pending {
                    conn_id,
                    sender,
                    close_handle,
                },
            );
            (conn_id, old)
        };
        conn_id
    }

    fn activate_connection(&self, conn_id: u64) -> bool {
        let mut guard = self.state.lock().unwrap();
        if !matches!(
            guard.session,
            ConnectionSession::Pending {
                conn_id: pending_id,
                ..
            } if pending_id == conn_id
        ) {
            return false;
        }
        let ConnectionSession::Pending {
            sender,
            close_handle,
            ..
        } = mem::replace(&mut guard.session, ConnectionSession::Disconnected)
        else {
            unreachable!();
        };
        guard.session = ConnectionSession::Active {
            conn_id,
            sender,
            close_handle,
        };
        true
    }

    fn is_connected(&self) -> bool {
        matches!(
            self.state.lock().unwrap().session,
            ConnectionSession::Active { .. }
        )
    }

    fn is_active_connection(&self, conn_id: u64) -> bool {
        matches!(
            &self.state.lock().unwrap().session,
            ConnectionSession::Active { conn_id: active_id, .. } if *active_id == conn_id
        )
    }

    fn poll_transport_link_stats(&self) -> Option<TransportLinkStats> {
        let guard = self.state.lock().unwrap();
        match &guard.session {
            ConnectionSession::Active {
                close_handle: Some(SessionCloseHandle::ByteStream(stream)),
                ..
            } => stream.poll_direct_link_stats(),
            ConnectionSession::Active {
                close_handle: Some(SessionCloseHandle::MultiStream(handle)),
                ..
            } => handle.poll_link_stats(),
            _ => None,
        }
    }

    fn active_conn_id(&self) -> Option<u64> {
        match &self.state.lock().unwrap().session {
            ConnectionSession::Active { conn_id, .. } => Some(*conn_id),
            ConnectionSession::Disconnected | ConnectionSession::Pending { .. } => None,
        }
    }

    fn end_connection(&self, conn_id: u64) {
        let _old_session = {
            let mut guard = self.state.lock().unwrap();
            let matches_id = match &guard.session {
                ConnectionSession::Disconnected => false,
                ConnectionSession::Pending { conn_id: id, .. }
                | ConnectionSession::Active { conn_id: id, .. } => *id == conn_id,
            };
            if matches_id {
                self.pacing_bps.store(0, Ordering::Relaxed);
                self.pacing_delays.clear();
                self.recv_timestamps.clear();
                Some(mem::replace(
                    &mut guard.session,
                    ConnectionSession::Disconnected,
                ))
            } else {
                None
            }
        };
    }

    /// Detaches `conn_id` from the slot, marks the primary lane displaced, and
    /// discards queued payloads on secondary lanes without closing them.
    ///
    /// Callers must retain the returned sender until Stream 0 displacement and
    /// connection-level close complete so secondary write threads do not drop
    /// their streams and emit premature FINs.
    #[must_use]
    fn displace_connection(&self, conn_id: u64) -> Option<ConnectionSender<T>> {
        let old_session = {
            let mut guard = self.state.lock().unwrap();
            let matches_id = match &guard.session {
                ConnectionSession::Disconnected => false,
                ConnectionSession::Pending { conn_id: id, .. }
                | ConnectionSession::Active { conn_id: id, .. } => *id == conn_id,
            };
            if matches_id {
                Some(mem::replace(
                    &mut guard.session,
                    ConnectionSession::Disconnected,
                ))
            } else {
                None
            }
        };
        if let Some(
            ConnectionSession::Pending { sender, .. } | ConnectionSession::Active { sender, .. },
        ) = old_session
        {
            sender.mark_displaced();
            Some(sender)
        } else {
            None
        }
    }

    fn disconnect_active_with_reason(&self, reason: DisconnectReason) -> bool {
        let old_session = {
            let mut guard = self.state.lock().unwrap();
            if !matches!(guard.session, ConnectionSession::Active { .. }) {
                return false;
            }
            guard.disconnect_reason.get_or_insert(reason);
            mem::replace(&mut guard.session, ConnectionSession::Disconnected)
        };
        if let ConnectionSession::Active {
            close_handle: Some(close_handle),
            ..
        } = old_session
        {
            close_handle.close_local();
        }
        true
    }

    fn disconnect_active(&self) -> bool {
        self.disconnect_active_with_reason(DisconnectReason::LocalClose)
    }

    fn set_disconnect_reason_if_unset(&self, reason: DisconnectReason) {
        let mut guard = self.state.lock().unwrap();
        guard.disconnect_reason.get_or_insert(reason);
    }

    fn disconnect_reason(&self) -> Option<DisconnectReason> {
        self.state.lock().unwrap().disconnect_reason.clone()
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub struct SerializerWriter<ST>(sync::Arc<ConnectionSlot<SendType<ST>>>)
where
    ST: Serializable,
    ST::Archived: Deserialize<ST, HighDeserializer<RancorError>>
        + for<'a> bytecheck::CheckBytes<HighValidator<'a, RancorError>>;

#[cfg(not(target_arch = "wasm32"))]
impl<ST> fmt::Debug for SerializerWriter<ST>
where
    ST: Serializable,
    ST::Archived: Deserialize<ST, HighDeserializer<RancorError>>
        + for<'a> bytecheck::CheckBytes<HighValidator<'a, RancorError>>,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SerializerWriter").finish_non_exhaustive()
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl<ST> SerializerWriter<ST>
where
    ST: Serializable,
    ST::Archived: Deserialize<ST, HighDeserializer<RancorError>>
        + for<'a> bytecheck::CheckBytes<HighValidator<'a, RancorError>>,
{
    pub fn send(&self, msg: SendType<ST>) -> bool {
        let guard = self.0.state.lock().unwrap();
        if let ConnectionSession::Active { sender, .. } = &guard.session {
            let priority = msg.priority();
            let lane = msg.transport_lane();
            return sender.send(priority, lane, msg);
        }
        false
    }

    pub fn active_conn_id(&self) -> Option<u64> {
        self.0.active_conn_id()
    }

    pub fn send_on_connection(&self, expected_conn_id: u64, msg: SendType<ST>) -> bool {
        let guard = self.0.state.lock().unwrap();
        if let ConnectionSession::Active {
            conn_id, sender, ..
        } = &guard.session
            && *conn_id == expected_conn_id
        {
            let priority = msg.priority();
            let lane = msg.transport_lane();
            return sender.send(priority, lane, msg);
        }
        false
    }

    fn send_on_connection_bulk_paced_with<C: CancelFlag>(
        &self,
        expected_conn_id: u64,
        msg: SendType<ST>,
        max_bulk_items: usize,
        cancel: &C,
    ) -> bool {
        assert_eq!(
            msg.priority(),
            OutboundPriority::Bulk,
            "send_on_connection_bulk_paced requires a Bulk-priority message."
        );
        let inner = {
            let guard = self.0.state.lock().unwrap();
            if let ConnectionSession::Active {
                conn_id, sender, ..
            } = &guard.session
                && *conn_id == expected_conn_id
            {
                sender.bulk_queue_inner()
            } else {
                return false;
            }
        };
        send_bulk_paced_inner(&inner, msg, max_bulk_items, cancel)
    }

    /// Sends a `Bulk`-priority message on `expected_conn_id`, pacing the
    /// calling background thread while `bulk.len() >= max_bulk_items` so large
    /// transfers do not buffer unboundedly in memory over slow links.
    ///
    /// Drops the connection-slot lock before waiting and wakes promptly on
    /// bulk drain, disconnect, displacement, or `cancel`.
    pub fn send_on_connection_bulk_paced(
        &self,
        expected_conn_id: u64,
        msg: SendType<ST>,
        max_bulk_items: usize,
        cancel: &AtomicBool,
    ) -> bool {
        self.send_on_connection_bulk_paced_with(expected_conn_id, msg, max_bulk_items, cancel)
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn new_test_writer() -> (Self, PriorityReceiver<SendType<ST>>) {
        let (tx, rx) = priority_channel();
        (
            Self(ConnectionSlot::new_client(
                ConnectionSender::Single(tx),
                None,
            )),
            rx,
        )
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl<ST> Clone for SerializerWriter<ST>
where
    ST: Serializable,
    ST::Archived: Deserialize<ST, HighDeserializer<RancorError>>
        + for<'a> bytecheck::CheckBytes<HighValidator<'a, RancorError>>,
{
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug)]
enum ReadLoopExit {
    /// Peer explicitly signaled that a newer client displaced this connection.
    Displaced,
    /// Server-side coordinator cancelled this reader during displacement or shutdown.
    Cancelled,
    /// Peer closed the socket cleanly at a frame boundary (EOF).
    PeerClosed,
    /// Underlying socket, framing, or deserialization error.
    Error(anyhow::Error),
}

#[cfg(not(target_arch = "wasm32"))]
fn is_cancelled(cancelled: Option<&AtomicBool>) -> bool {
    cancelled.is_some_and(|flag| flag.load(Ordering::Acquire))
}

#[cfg(not(target_arch = "wasm32"))]
fn read_and_forward_object<R, RT>(
    conn_id: u64,
    stream: &mut R,
    decompressor: &mut ObjectDecompressor,
    output_channel: &channel::SyncSender<(u64, RecvType<RT>)>,
    cancelled: Option<&AtomicBool>,
) -> Result<bool>
where
    R: Read,
    RT: Serializable,
    RT::Archived: Deserialize<RT, HighDeserializer<RancorError>>
        + for<'a> bytecheck::CheckBytes<HighValidator<'a, RancorError>>,
{
    decompressor
        .read_framed_with(stream, |buf| {
            if is_cancelled(cancelled) {
                return Ok(false);
            }
            let obj = RecvType::Object(
                debug_span!("deserialize")
                    .in_scope(|| deserialize_object::<RT>(buf))
                    .location(loc!())?,
            );
            debug!("read obj: {obj:?}");
            output_channel
                .send((conn_id, obj))
                // The error type is not Send + Sync, which anyhow requires.
                .map_err(|e| anyhow!("{e}"))
                .location(loc!())?;
            Ok(true)
        })
        .location(loc!())
}

#[cfg(not(target_arch = "wasm32"))]
fn read_loop<R, RT>(
    conn_id: u64,
    stream: R,
    output_channel: channel::SyncSender<(u64, RecvType<RT>)>,
    recv_timestamps: &FrameRecvTimestamps,
    cancelled: Option<&AtomicBool>,
) -> ReadLoopExit
where
    R: Read,
    RT: Serializable,
    RT::Archived: Deserialize<RT, HighDeserializer<RancorError>>
        + for<'a> bytecheck::CheckBytes<HighValidator<'a, RancorError>>,
{
    let mut stream = BufReader::with_capacity(256 * 1024, stream);
    let mut decompressor = match ObjectDecompressor::new().location(loc!()) {
        Ok(d) => d,
        Err(err) => return ReadLoopExit::Error(err),
    };

    loop {
        if is_cancelled(cancelled) {
            return ReadLoopExit::Cancelled;
        }
        let mut tag = [0u8; 1];
        match stream.read_exact(&mut tag) {
            Ok(()) => {},
            Err(err) => {
                if is_cancelled(cancelled) {
                    return ReadLoopExit::Cancelled;
                }
                if err.kind() == io::ErrorKind::UnexpectedEof {
                    return ReadLoopExit::PeerClosed;
                }
                return ReadLoopExit::Error(anyhow!(err).context(loc!()));
            },
        }
        let message_type = match MessageType::try_from(tag[0]).location(loc!()) {
            Ok(mt) => mt,
            Err(err) => return ReadLoopExit::Error(err),
        };
        debug!("read message_type: {:?}", message_type);

        // read_exact blocks waiting for data, so start the span afterward.
        let _span = debug_span!("serializer_read_loop").entered();

        match message_type {
            MessageType::Displaced => {
                return ReadLoopExit::Displaced;
            },
            MessageType::Object => {
                match read_and_forward_object(
                    conn_id,
                    &mut stream,
                    &mut decompressor,
                    &output_channel,
                    cancelled,
                )
                .location(loc!())
                {
                    Ok(true) => {},
                    Ok(false) => return ReadLoopExit::Cancelled,
                    Err(err) => {
                        return if is_cancelled(cancelled) {
                            ReadLoopExit::Cancelled
                        } else {
                            ReadLoopExit::Error(err)
                        };
                    },
                }
            },
            MessageType::RawBuffer => {
                let recv_done = Arc::new(AtomicU64::new(0));
                let recv_done_complete = Arc::clone(&recv_done);
                match CompressedTileStream::read_from_stream_with_interleave_and_complete(
                    &mut stream,
                    Some(TILE_STREAM_CHANNEL_CAPACITY),
                    |tile_stream| {
                        recv_timestamps.insert(tile_stream.header.frame_seq, recv_done);
                        let obj = RecvType::RawBuffer(tile_stream);
                        debug!("read obj: {obj:?}");
                        output_channel
                            .send((conn_id, obj))
                            // The error type is not Send + Sync, which anyhow requires.
                            .map_err(|e| anyhow!("{e}"))
                            .location(loc!())
                    },
                    |stream| {
                        read_and_forward_object(
                            conn_id,
                            stream,
                            &mut decompressor,
                            &output_channel,
                            cancelled,
                        )
                        .map(|_| ())
                    },
                    || {
                        recv_done_complete.store(
                            encode_recv_timestamp_us(monotonic_clock_us()),
                            Ordering::Release,
                        );
                    },
                )
                .location(loc!())
                {
                    Ok(TileStreamReadOutcome::Completed) => {},
                    Ok(TileStreamReadOutcome::Displaced) => return ReadLoopExit::Displaced,
                    Err(err) => {
                        return if is_cancelled(cancelled) {
                            ReadLoopExit::Cancelled
                        } else {
                            ReadLoopExit::Error(err)
                        };
                    },
                }
            },
            MessageType::VideoFrame => {
                let frame = match VideoFrame::framed_read(&mut stream).location(loc!()) {
                    Ok(f) => f,
                    Err(err) => {
                        return if is_cancelled(cancelled) {
                            ReadLoopExit::Cancelled
                        } else {
                            ReadLoopExit::Error(err)
                        };
                    },
                };
                if is_cancelled(cancelled) {
                    return ReadLoopExit::Cancelled;
                }
                recv_timestamps.insert(
                    frame.frame_seq,
                    Arc::new(AtomicU64::new(encode_recv_timestamp_us(
                        monotonic_clock_us(),
                    ))),
                );
                let obj = RecvType::VideoFrame(frame);
                debug!("read obj: {obj:?}");
                if let Err(err) = output_channel
                    .send((conn_id, obj))
                    .map_err(|e| anyhow!("{e}"))
                    .location(loc!())
                {
                    return ReadLoopExit::Error(err);
                }
            },
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn write_serialized_object<W, ST, T>(
    tag: T,
    obj: &ST,
    serialize_buf: &mut AlignedVec,
    compressor: &mut ObjectCompressor,
    stream: &mut W,
) -> Result<(usize, usize)>
where
    W: Write,
    ST: Serializable,
    T: Framed,
{
    serialize_buf.clear();
    let buf = debug_span!("serialize")
        .in_scope(|| rkyv::api::high::to_bytes_in::<_, RancorError>(obj, mem::take(serialize_buf)))
        .location(loc!())?;
    let uncompressed_size = buf.len();
    tag.framed_write(stream).location(loc!())?;
    let compressed_size = compressor.write_framed(&buf, stream).location(loc!())?;
    if buf.capacity() <= MAX_RETAINED_OBJECT_BUF_BYTES {
        *serialize_buf = buf;
    } else {
        // Release any oversized power-of-two `Block` retained by `rkyv`'s
        // thread-local `THREAD_ARENA` after serializing a large object.
        clear_arena();
    }
    Ok((uncompressed_size, compressed_size))
}

/// Maximum buffered wire bytes of already-queued same-lane `Object`s batched
/// into a single `BufWriter::flush()` call in `write_loop`.
#[cfg(not(target_arch = "wasm32"))]
const MAX_BATCHED_OBJECT_BYTES: usize = 64 * 1024;

/// Minimum framing header overhead per serialized `MessageType::Object`
/// (`1 B` `MessageType` + `4 B` uncompressed length + `1 B` compression tag).
#[cfg(not(target_arch = "wasm32"))]
const OBJECT_FRAME_OVERHEAD_BYTES: usize = 6;

#[cfg(not(target_arch = "wasm32"))]
enum VideoFrameWaitOutcome {
    Frame(Option<VideoFrame>),
    Displaced,
}

#[cfg(not(target_arch = "wasm32"))]
fn recv_video_frame_or_drain_high<W, ST>(
    frame_rx: &Receiver<Option<VideoFrame>>,
    stream: &mut W,
    input_channel: &PriorityReceiver<SendType<ST>>,
    serialize_buf: &mut AlignedVec,
    compressor: &mut ObjectCompressor,
) -> Result<VideoFrameWaitOutcome>
where
    W: Write,
    ST: Serializable,
    ST::Archived: Deserialize<ST, HighDeserializer<RancorError>>
        + for<'a> bytecheck::CheckBytes<HighValidator<'a, RancorError>>,
{
    let mut high_notify = Some(input_channel.high_notify_rx());
    let mut drain_high = |stream: &mut W| -> Result<TileInterleaveAction> {
        if input_channel.is_displaced() {
            return Ok(TileInterleaveAction::Displaced);
        }
        let mut wrote_any = false;
        while let Some(high_msg) = input_channel.try_recv_high() {
            match high_msg {
                SendType::Object(high_obj) => {
                    write_serialized_object(
                        MessageType::Object,
                        &high_obj,
                        serialize_buf,
                        compressor,
                        stream,
                    )
                    .location(loc!())?;
                    wrote_any = true;
                },
                SendType::RawBuffer(_) | SendType::VideoFrame(_) => {
                    unreachable!("frame streams are always enqueued at Normal priority");
                },
            }
        }
        if input_channel.is_displaced() {
            Ok(TileInterleaveAction::Displaced)
        } else if wrote_any {
            Ok(TileInterleaveAction::FlushedObjects)
        } else {
            Ok(TileInterleaveAction::None)
        }
    };
    loop {
        if input_channel.is_displaced() {
            return Ok(VideoFrameWaitOutcome::Displaced);
        }
        match frame_rx.try_recv() {
            Ok(frame) => return Ok(VideoFrameWaitOutcome::Frame(frame)),
            Err(crossbeam_channel::TryRecvError::Disconnected) => {
                return Ok(VideoFrameWaitOutcome::Frame(None));
            },
            Err(crossbeam_channel::TryRecvError::Empty) => {},
        }
        match drain_high(stream).location(loc!())? {
            TileInterleaveAction::None => {},
            TileInterleaveAction::FlushedObjects => stream.flush().location(loc!())?,
            TileInterleaveAction::Displaced => return Ok(VideoFrameWaitOutcome::Displaced),
        }
        let Some(notify_rx) = high_notify else {
            return Ok(VideoFrameWaitOutcome::Frame(frame_rx.recv().ok().flatten()));
        };
        match notify_rx.try_recv() {
            Ok(()) | Err(crossbeam_channel::TryRecvError::Empty) => {},
            Err(crossbeam_channel::TryRecvError::Disconnected) => {
                high_notify = None;
                continue;
            },
        }
        match drain_high(stream).location(loc!())? {
            TileInterleaveAction::None => {},
            TileInterleaveAction::FlushedObjects => stream.flush().location(loc!())?,
            TileInterleaveAction::Displaced => return Ok(VideoFrameWaitOutcome::Displaced),
        }
        crossbeam_channel::select! {
            recv(frame_rx) -> res => {
                return Ok(VideoFrameWaitOutcome::Frame(res.ok().flatten()));
            },
            recv(notify_rx) -> notify_res => {
                if notify_res.is_err() {
                    high_notify = None;
                }
                match drain_high(stream).location(loc!())? {
                    TileInterleaveAction::None => {},
                    TileInterleaveAction::FlushedObjects => stream.flush().location(loc!())?,
                    TileInterleaveAction::Displaced => return Ok(VideoFrameWaitOutcome::Displaced),
                }
            },
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
enum PaceWaitOutcome {
    Completed(Duration),
    Displaced,
}

#[cfg(not(target_arch = "wasm32"))]
fn pace_wait_with_high_drain<W, F>(
    wait: Duration,
    high_notify: &mut Option<&Receiver<()>>,
    stream: &mut W,
    drain_high: &mut F,
) -> Result<PaceWaitOutcome>
where
    W: Write,
    F: FnMut(&mut W) -> Result<TileInterleaveAction>,
{
    let start = Instant::now();
    let deadline = start + wait;
    loop {
        match drain_high(stream).location(loc!())? {
            TileInterleaveAction::None => {},
            TileInterleaveAction::FlushedObjects => stream.flush().location(loc!())?,
            TileInterleaveAction::Displaced => return Ok(PaceWaitOutcome::Displaced),
        }
        let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
            break;
        };
        if remaining.is_zero() {
            break;
        }
        let Some(notify_rx) = *high_notify else {
            thread::sleep(remaining);
            break;
        };
        match notify_rx.try_recv() {
            Ok(()) | Err(crossbeam_channel::TryRecvError::Empty) => {},
            Err(crossbeam_channel::TryRecvError::Disconnected) => {
                *high_notify = None;
                continue;
            },
        }
        match drain_high(stream).location(loc!())? {
            TileInterleaveAction::None => {},
            TileInterleaveAction::FlushedObjects => stream.flush().location(loc!())?,
            TileInterleaveAction::Displaced => return Ok(PaceWaitOutcome::Displaced),
        }
        let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
            break;
        };
        crossbeam_channel::select! {
            recv(notify_rx) -> notify_res => {
                if notify_res.is_err() {
                    *high_notify = None;
                }
            },
            default(remaining) => break,
        }
    }
    Ok(PaceWaitOutcome::Completed(start.elapsed()))
}

#[cfg(not(target_arch = "wasm32"))]
fn drain_high_objects<W, ST>(
    tag: MessageType,
    input_channel: &PriorityReceiver<SendType<ST>>,
    serialize_buf: &mut AlignedVec,
    compressor: &mut ObjectCompressor,
    stream: &mut W,
) -> Result<TileInterleaveAction>
where
    W: Write,
    ST: Serializable,
    ST::Archived: Deserialize<ST, HighDeserializer<RancorError>>
        + for<'a> bytecheck::CheckBytes<HighValidator<'a, RancorError>>,
{
    if input_channel.is_displaced() {
        return Ok(TileInterleaveAction::Displaced);
    }
    let mut wrote_any = false;
    while let Some(high_msg) = input_channel.try_recv_high() {
        match high_msg {
            SendType::Object(high_obj) => {
                write_serialized_object(tag, &high_obj, serialize_buf, compressor, stream)
                    .location(loc!())?;
                wrote_any = true;
            },
            SendType::RawBuffer(_) | SendType::VideoFrame(_) => {
                unreachable!("frame streams are always enqueued at Normal priority");
            },
        }
    }
    if input_channel.is_displaced() {
        Ok(TileInterleaveAction::Displaced)
    } else if wrote_any {
        Ok(TileInterleaveAction::FlushedObjects)
    } else {
        Ok(TileInterleaveAction::None)
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn write_loop<W, ST>(
    stream: W,
    input_channel: PriorityReceiver<SendType<ST>>,
    pacing_bps: &AtomicU64,
    pacing_delays: &FramePacingDelays,
) -> Result<()>
where
    W: Write,
    ST: Serializable,
    ST::Archived: Deserialize<ST, HighDeserializer<RancorError>>
        + for<'a> bytecheck::CheckBytes<HighValidator<'a, RancorError>>,
{
    write_loop_with_displaced_hook(stream, input_channel, pacing_bps, pacing_delays, |_| {})
}

#[cfg(not(target_arch = "wasm32"))]
fn write_loop_with_displaced_hook<W, ST, F>(
    stream: W,
    input_channel: PriorityReceiver<SendType<ST>>,
    pacing_bps: &AtomicU64,
    pacing_delays: &FramePacingDelays,
    on_displaced: F,
) -> Result<()>
where
    W: Write,
    F: FnOnce(&mut W),
    ST: Serializable,
    ST::Archived: Deserialize<ST, HighDeserializer<RancorError>>
        + for<'a> bytecheck::CheckBytes<HighValidator<'a, RancorError>>,
{
    let mut stream = BufWriter::with_capacity(transport::write_buffer_capacity(), stream);

    let mut object_compressor = ObjectCompressor::new(1).location(loc!())?;
    let mut serialize_buf = AlignedVec::new();
    let mut pacer = TokenBucketPacer::new(WAN_PACER_BURST_BYTES);

    loop {
        let obj = match input_channel.recv() {
            PriorityRecv::Item(obj) => obj,
            PriorityRecv::Displaced => {
                MessageType::Displaced
                    .framed_write(&mut stream)
                    .location(loc!())?;
                stream.flush().location(loc!())?;
                on_displaced(stream.get_mut());
                return Ok(());
            },
            PriorityRecv::Closed => return Ok(()),
        };
        debug!("sending obj: {:?}", obj);

        // recv blocks while waiting for data, so start the span afterward.
        let span = debug_span!(
            "serializer_write_loop",
            uncompressed_size = field::Empty,
            compressed_size = field::Empty,
            compression_ratio = field::Empty
        )
        .entered();
        let (uncompressed_size, compressed_size) = match obj {
            SendType::Object(obj) => {
                let batch_prio = obj.priority();
                let (mut uncompressed_size, mut compressed_size) = write_serialized_object(
                    MessageType::Object,
                    &obj,
                    &mut serialize_buf,
                    &mut object_compressor,
                    &mut stream,
                )
                .location(loc!())?;
                if batch_prio != OutboundPriority::Bulk {
                    let mut batch_wire_bytes = compressed_size + OBJECT_FRAME_OVERHEAD_BYTES;
                    while batch_wire_bytes < MAX_BATCHED_OBJECT_BYTES
                        && let Some(next_msg) = input_channel.try_recv_if(|msg| {
                            matches!(msg, SendType::Object(next) if next.priority() == batch_prio)
                        })
                    {
                        let SendType::Object(next_obj) = next_msg else {
                            unreachable!("try_recv_if matched SendType::Object");
                        };
                        debug!("sending obj: {:?}", next_obj);
                        let (next_uncomp, next_comp) = write_serialized_object(
                            MessageType::Object,
                            &next_obj,
                            &mut serialize_buf,
                            &mut object_compressor,
                            &mut stream,
                        )
                        .location(loc!())?;
                        uncompressed_size += next_uncomp;
                        compressed_size += next_comp;
                        batch_wire_bytes += next_comp + OBJECT_FRAME_OVERHEAD_BYTES;
                    }
                } else {
                    let rate = pacing_bps.load(Ordering::Relaxed);
                    if rate > 0 {
                        stream.flush().location(loc!())?;
                        let wire_bytes = compressed_size + OBJECT_FRAME_OVERHEAD_BYTES;
                        let wait = pacer.charge(wire_bytes, rate, Instant::now());
                        if !wait.is_zero() {
                            let mut notify = Some(input_channel.high_notify_rx());
                            let mut drain_high = |s: &mut BufWriter<W>| {
                                drain_high_objects(
                                    MessageType::Object,
                                    &input_channel,
                                    &mut serialize_buf,
                                    &mut object_compressor,
                                    s,
                                )
                            };
                            if matches!(
                                pace_wait_with_high_drain(
                                    wait,
                                    &mut notify,
                                    &mut stream,
                                    &mut drain_high,
                                )
                                .location(loc!())?,
                                PaceWaitOutcome::Displaced
                            ) {
                                MessageType::Displaced
                                    .framed_write(&mut stream)
                                    .location(loc!())?;
                                stream.flush().location(loc!())?;
                                on_displaced(stream.get_mut());
                                return Ok(());
                            }
                        }
                    } else {
                        pacer.reset();
                    }
                }
                (uncompressed_size, compressed_size)
            },
            SendType::RawBuffer(streaming_tiles) => {
                let uncompressed_size = streaming_tiles.uncompressed_size();
                let frame_seq = streaming_tiles.header.frame_seq;
                let initial_rate = pacing_bps.load(Ordering::Relaxed);
                let mut frame_pacing_delay = Duration::ZERO;
                let mut last_pace_end = None;
                if initial_rate > 0 {
                    let pre_wait = pacer.deficit_wait(initial_rate, Instant::now());
                    if !pre_wait.is_zero() {
                        let mut notify = Some(input_channel.high_notify_rx());
                        let mut drain_pre = |s: &mut BufWriter<W>| {
                            drain_high_objects(
                                MessageType::Object,
                                &input_channel,
                                &mut serialize_buf,
                                &mut object_compressor,
                                s,
                            )
                        };
                        match pace_wait_with_high_drain(
                            pre_wait,
                            &mut notify,
                            &mut stream,
                            &mut drain_pre,
                        )
                        .location(loc!())?
                        {
                            PaceWaitOutcome::Completed(waited) => {
                                frame_pacing_delay += waited;
                                last_pace_end = Some(Instant::now());
                            },
                            PaceWaitOutcome::Displaced => {
                                MessageType::Displaced
                                    .framed_write(&mut stream)
                                    .location(loc!())?;
                                stream.flush().location(loc!())?;
                                on_displaced(stream.get_mut());
                                return Ok(());
                            },
                        }
                    }
                } else {
                    pacer.reset();
                }
                MessageType::RawBuffer
                    .framed_write(&mut stream)
                    .location(loc!())?;
                let mut interleaved_count = 0usize;
                let drain_interleaved = |stream: &mut BufWriter<W>| {
                    if input_channel.is_displaced() {
                        return Ok(TileInterleaveAction::Displaced);
                    }
                    let mut wrote_any = false;
                    while interleaved_count < MAX_INTERLEAVED_OBJECTS_PER_RAW_BUFFER
                        && let Some(high_msg) = input_channel.try_recv_high()
                    {
                        match high_msg {
                            SendType::Object(high_obj) => {
                                write_serialized_object(
                                    TileStreamMarker::InterleavedObject,
                                    &high_obj,
                                    &mut serialize_buf,
                                    &mut object_compressor,
                                    stream,
                                )
                                .location(loc!())?;
                                interleaved_count += 1;
                                wrote_any = true;
                            },
                            SendType::RawBuffer(_) | SendType::VideoFrame(_) => {
                                unreachable!(
                                    "RawBuffer and VideoFrame are always enqueued at Normal priority"
                                );
                            },
                        }
                    }
                    if input_channel.is_displaced() {
                        Ok(TileInterleaveAction::Displaced)
                    } else if wrote_any {
                        Ok(TileInterleaveAction::FlushedObjects)
                    } else {
                        Ok(TileInterleaveAction::None)
                    }
                };
                let outcome = if initial_rate == 0 {
                    streaming_tiles
                        .framed_write_with_interleave(
                            &mut stream,
                            Some(input_channel.high_notify_rx()),
                            drain_interleaved,
                        )
                        .location(loc!())?
                } else {
                    let mut pace_notify = Some(input_channel.high_notify_rx());
                    streaming_tiles
                        .framed_write_with_interleave_and_pace(
                            &mut stream,
                            Some(input_channel.high_notify_rx()),
                            drain_interleaved,
                            WAN_PACER_BURST_BYTES,
                            |stream, flushed_bytes, has_more, drain_high| {
                                let rate = pacing_bps.load(Ordering::Relaxed);
                                let wait = pacer.charge(flushed_bytes, rate, Instant::now());
                                if has_more && !wait.is_zero() {
                                    match pace_wait_with_high_drain(
                                        wait,
                                        &mut pace_notify,
                                        stream,
                                        drain_high,
                                    )
                                    .location(loc!())?
                                    {
                                        PaceWaitOutcome::Completed(waited) => {
                                            frame_pacing_delay += waited;
                                            last_pace_end = Some(Instant::now());
                                        },
                                        PaceWaitOutcome::Displaced => {
                                            return Ok(framing::TilePaceOutcome::Displaced);
                                        },
                                    }
                                }
                                Ok(framing::TilePaceOutcome::Continue)
                            },
                        )
                        .location(loc!())?
                };
                match outcome {
                    TileStreamWriteOutcome::Completed(compressed_size) => {
                        pacing_delays.record(frame_seq, frame_pacing_delay, last_pace_end);
                        (uncompressed_size, compressed_size)
                    },
                    TileStreamWriteOutcome::Displaced => {
                        on_displaced(stream.get_mut());
                        return Ok(());
                    },
                }
            },
            SendType::VideoFrame(pending) => {
                let uncompressed_size = pending.uncompressed_size;
                let compressed_size = match recv_video_frame_or_drain_high(
                    &pending.frame,
                    &mut stream,
                    &input_channel,
                    &mut serialize_buf,
                    &mut object_compressor,
                )
                .location(loc!())?
                {
                    VideoFrameWaitOutcome::Frame(Some(frame)) => {
                        let wire_bytes = frame.wire_bytes() as usize;
                        let frame_seq = frame.frame_seq;
                        let initial_rate = pacing_bps.load(Ordering::Relaxed);
                        if initial_rate == 0 {
                            pacer.reset();
                            MessageType::VideoFrame
                                .framed_write(&mut stream)
                                .location(loc!())?;
                            frame.framed_write(&mut stream).location(loc!())?;
                        } else {
                            let mut frame_pacing_delay = Duration::ZERO;
                            let mut last_pace_end = None;
                            let pre_wait = pacer.deficit_wait(initial_rate, Instant::now());
                            if !pre_wait.is_zero() {
                                let mut notify = Some(input_channel.high_notify_rx());
                                let mut drain_pre = |s: &mut BufWriter<W>| {
                                    drain_high_objects(
                                        MessageType::Object,
                                        &input_channel,
                                        &mut serialize_buf,
                                        &mut object_compressor,
                                        s,
                                    )
                                };
                                match pace_wait_with_high_drain(
                                    pre_wait,
                                    &mut notify,
                                    &mut stream,
                                    &mut drain_pre,
                                )
                                .location(loc!())?
                                {
                                    PaceWaitOutcome::Completed(waited) => {
                                        frame_pacing_delay += waited;
                                        last_pace_end = Some(Instant::now());
                                    },
                                    PaceWaitOutcome::Displaced => {
                                        MessageType::Displaced
                                            .framed_write(&mut stream)
                                            .location(loc!())?;
                                        stream.flush().location(loc!())?;
                                        on_displaced(stream.get_mut());
                                        return Ok(());
                                    },
                                }
                            }
                            MessageType::VideoFrame
                                .framed_write(&mut stream)
                                .location(loc!())?;
                            frame.write_header(&mut stream).location(loc!())?;
                            let total_chunks = frame.payload.len().div_ceil(WAN_PACER_BURST_BYTES);
                            for (idx, chunk) in
                                frame.payload.chunks(WAN_PACER_BURST_BYTES).enumerate()
                            {
                                stream.write_all(chunk).location(loc!())?;
                                stream.flush().location(loc!())?;
                                let rate = pacing_bps.load(Ordering::Relaxed);
                                let wait = pacer.charge(chunk.len(), rate, Instant::now());
                                // `VideoFrame` wire framing has no interleaved
                                // object marker, so sleep strictly between
                                // `16 KiB` slices without emitting objects
                                // unless displacement wakes us early.
                                if idx + 1 < total_chunks
                                    && !wait.is_zero()
                                    && !input_channel.is_displaced()
                                {
                                    let sleep_start = Instant::now();
                                    let _ = input_channel.high_notify_rx().recv_timeout(wait);
                                    let sleep_end = Instant::now();
                                    frame_pacing_delay +=
                                        sleep_end.saturating_duration_since(sleep_start);
                                    last_pace_end = Some(sleep_end);
                                }
                            }
                            if input_channel.is_displaced() {
                                MessageType::Displaced
                                    .framed_write(&mut stream)
                                    .location(loc!())?;
                                stream.flush().location(loc!())?;
                                on_displaced(stream.get_mut());
                                return Ok(());
                            }
                            pacing_delays.record(frame_seq, frame_pacing_delay, last_pace_end);
                        }
                        wire_bytes
                    },
                    VideoFrameWaitOutcome::Frame(None) => 0,
                    VideoFrameWaitOutcome::Displaced => {
                        MessageType::Displaced
                            .framed_write(&mut stream)
                            .location(loc!())?;
                        stream.flush().location(loc!())?;
                        on_displaced(stream.get_mut());
                        return Ok(());
                    },
                };
                (uncompressed_size, compressed_size)
            },
        };
        stream.flush().location(loc!())?;

        // metrics
        {
            let compression_ratio = if compressed_size > 0 {
                uncompressed_size as f64 / compressed_size as f64
            } else {
                1.0
            };
            span.record("uncompressed_size", field::debug(uncompressed_size));
            span.record("compressed_size", compressed_size);
            span.record("compression_ratio", compression_ratio);

            #[cfg(feature = "tracy")]
            if let Some(tracy_client) = tracy_client::Client::running() {
                tracy_client.plot(
                    tracy_client::plot_name!("compressed_size"),
                    compressed_size as f64,
                );
                tracy_client.plot(
                    tracy_client::plot_name!("compression_ratio"),
                    compression_ratio,
                );
                if compression_ratio > 1.0 {
                    tracy_client.plot(
                        tracy_client::plot_name!("filtered_compression_ratio"),
                        compression_ratio,
                    );
                }
            }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
enum ServerControlMsg {
    IncomingClient {
        conn: TransportConnection,
        handshake: ClientHandshake,
    },
    PeerReadEnded {
        conn_id: u64,
    },
    Shutdown,
}

#[cfg(not(target_arch = "wasm32"))]
enum ActivePeerTransport {
    ByteStream {
        stream: TransportStream,
        read_thread: thread::JoinHandle<ReadLoopExit>,
        write_thread: thread::JoinHandle<Result<()>>,
        write_done_rx: Receiver<()>,
    },
    MultiStream {
        close_handle: Arc<dyn MultiStreamClose>,
        read_threads: [thread::JoinHandle<ReadLoopExit>; 3],
        write_threads: [thread::JoinHandle<Result<()>>; 3],
        primary_write_done_rx: Receiver<()>,
    },
}

#[cfg(not(target_arch = "wasm32"))]
struct ActivePeer {
    conn_id: u64,
    cancelled: Arc<AtomicBool>,
    transport: ActivePeerTransport,
}

#[cfg(not(target_arch = "wasm32"))]
struct PendingHandshakeGuard {
    counter: sync::Arc<sync::AtomicUsize>,
}

#[cfg(not(target_arch = "wasm32"))]
impl PendingHandshakeGuard {
    fn try_acquire_with_limit(
        counter: &sync::Arc<sync::AtomicUsize>,
        limit: usize,
    ) -> Option<Self> {
        let mut current = counter.load(Ordering::Acquire);
        loop {
            if current >= limit {
                return None;
            }
            match counter.compare_exchange_weak(
                current,
                current + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    return Some(Self {
                        counter: counter.clone(),
                    });
                },
                Err(observed) => current = observed,
            }
        }
    }

    fn try_acquire(counter: &sync::Arc<sync::AtomicUsize>) -> Option<Self> {
        Self::try_acquire_with_limit(counter, MAX_CONCURRENT_HANDSHAKES)
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for PendingHandshakeGuard {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::AcqRel);
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn drain_and_drop_stream(mut stream: TransportStream) {
    // Drain any unread bytes queued from the displaced peer before closing the
    // socket so Linux AF_UNIX delivers clean EOF instead of ECONNRESET after
    // our `MessageType::Displaced` control frame.
    if stream.set_nonblocking(true).is_ok() {
        let mut scratch = [0u8; 4096];
        for _ in 0..16 {
            match stream.read(&mut scratch) {
                Ok(0) | Err(_) => break,
                Ok(_) => {},
            }
        }
    }
    drop(stream);
}

#[cfg(not(target_arch = "wasm32"))]
fn reject_connection_with_handshake(
    conn: TransportConnection,
    reply: &ServerHandshake,
    close_reason: &[u8],
) {
    match conn {
        TransportConnection::ByteStream(mut stream) => {
            _ = stream.set_write_timeout(Some(SERVER_CONTROL_WRITE_TIMEOUT));
            _ = reply.write_to(&mut stream);
            _ = stream.flush();
            _ = stream.shutdown(Shutdown::Both);
            drain_and_drop_stream(stream);
        },
        TransportConnection::MultiStream(mut multi) => {
            _ = multi
                .primary
                .write
                .set_write_timeout(Some(SERVER_CONTROL_WRITE_TIMEOUT));
            _ = reply.write_to(&mut multi.primary.write);
            _ = multi.primary.write.flush();
            _ = multi.primary.write.finish_stream();
            multi
                .close_handle
                .close(MULTI_STREAM_CLOSE_NORMAL, close_reason);
        },
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[instrument(skip(stream, control_tx, shutdown, server_version), level = "debug")]
fn handle_incoming_handshake(
    mut stream: TransportStream,
    server_version: &str,
    control_tx: &Sender<ServerControlMsg>,
    shutdown: &AtomicBool,
) {
    if shutdown.load(Ordering::Acquire) {
        return;
    }
    if let Err(err) = stream
        .set_read_timeout(Some(SERVER_HANDSHAKE_READ_TIMEOUT))
        .and_then(|()| stream.set_write_timeout(Some(SERVER_CONTROL_WRITE_TIMEOUT)))
    {
        debug!("Failed to configure handshake timeouts on incoming socket: {err}");
        return;
    }
    let mut deadline_reader =
        DeadlineReader::new(&mut stream, Instant::now() + SERVER_HANDSHAKE_READ_TIMEOUT);
    let handshake = match ClientHandshake::read_from(&mut deadline_reader) {
        Ok(hs) => hs,
        Err(err) => {
            debug!("Rejecting incoming connection with invalid handshake: {err:#}");
            // Best-effort teardown of rejected probe socket.
            _ = stream.shutdown(Shutdown::Both);
            return;
        },
    };
    if handshake.version != server_version {
        warn!(
            client_version = %handshake.version,
            server_version = %server_version,
            "Rejecting incoming wprsc connection due to protocol version mismatch.",
        );
        reject_connection_with_handshake(
            TransportConnection::ByteStream(stream),
            &ServerHandshake::version_mismatch(server_version),
            b"version mismatch",
        );
        return;
    }
    if shutdown.load(Ordering::Acquire) {
        _ = stream.shutdown(Shutdown::Both);
        return;
    }
    // Ignore send error when the server coordinator is already shutting down.
    _ = control_tx.send(ServerControlMsg::IncomingClient {
        conn: TransportConnection::ByteStream(stream),
        handshake,
    });
}

#[cfg(not(target_arch = "wasm32"))]
#[instrument(skip(conn, control_tx, shutdown, server_version), level = "debug")]
fn handle_incoming_multi_handshake(
    mut conn: MultiStreamConnection,
    server_version: &str,
    control_tx: &Sender<ServerControlMsg>,
    shutdown: &AtomicBool,
) {
    if shutdown.load(Ordering::Acquire) {
        conn.close_handle
            .close(MULTI_STREAM_CLOSE_NORMAL, b"shutdown");
        return;
    }
    if let Err(err) = conn
        .primary
        .read
        .set_read_timeout(Some(SERVER_HANDSHAKE_READ_TIMEOUT))
        .and_then(|()| {
            conn.primary
                .write
                .set_write_timeout(Some(SERVER_CONTROL_WRITE_TIMEOUT))
        })
    {
        debug!("Failed to configure handshake timeouts on incoming multi-stream connection: {err}");
        conn.close_handle
            .close(MULTI_STREAM_CLOSE_NORMAL, b"timeout config error");
        return;
    }
    let mut deadline_reader = DeadlineReader::new(
        &mut conn.primary.read,
        Instant::now() + SERVER_HANDSHAKE_READ_TIMEOUT,
    );
    let handshake = match ClientHandshake::read_from(&mut deadline_reader) {
        Ok(hs) => hs,
        Err(err) => {
            debug!("Rejecting incoming multi-stream connection with invalid handshake: {err:#}");
            conn.close_handle
                .close(MULTI_STREAM_CLOSE_NORMAL, b"invalid handshake");
            return;
        },
    };
    if handshake.version != server_version {
        warn!(
            remote_client_schema = %handshake.version,
            local_server_schema = %server_version,
            "Rejecting incoming wprsc connection due to incompatible serialization schema hash; ensure both wprsc and wprsd are built from compatible wprs versions.",
        );
        reject_connection_with_handshake(
            TransportConnection::MultiStream(conn),
            &ServerHandshake::version_mismatch(server_version),
            b"version mismatch",
        );
        return;
    }
    if shutdown.load(Ordering::Acquire) {
        conn.close_handle
            .close(MULTI_STREAM_CLOSE_NORMAL, b"shutdown");
        return;
    }
    _ = control_tx.send(ServerControlMsg::IncomingClient {
        conn: TransportConnection::MultiStream(conn),
        handshake,
    });
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone)]
enum AcceptStopper {
    ByteStream(LoopSignal),
    MultiStream(Arc<dyn MultiStreamListenerClose>),
}

#[cfg(not(target_arch = "wasm32"))]
impl AcceptStopper {
    fn wake(&self) {
        match self {
            Self::ByteStream(signal) => signal.wakeup(),
            Self::MultiStream(close_handle) => close_handle.close(),
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn wake_all_server_accepts(shutdown: &AtomicBool, accept_stoppers: &[AcceptStopper]) {
    shutdown.store(true, Ordering::Release);
    for stopper in accept_stoppers {
        stopper.wake();
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn server_accept_loop(
    listener: TransportListener,
    control_tx: Sender<ServerControlMsg>,
    shutdown: Arc<AtomicBool>,
    pending_handshakes: sync::Arc<sync::AtomicUsize>,
    active_listeners: Arc<AtomicUsize>,
    server_version: Arc<str>,
    ready_tx: Sender<Result<LoopSignal>>,
) {
    let mut event_loop: EventLoop<()> = match EventLoop::try_new().location(loc!()) {
        Ok(el) => el,
        Err(err) => {
            _ = ready_tx.send(Err(err));
            return;
        },
    };
    let loop_signal = event_loop.get_signal();
    let cb_control_tx = control_tx.clone();
    let cb_shutdown = shutdown.clone();

    if let Err(err) = event_loop
        .handle()
        .insert_source(
            Generic::new(listener, Interest::READ, Mode::Level),
            move |_, listener, _| {
                loop {
                    if cb_shutdown.load(Ordering::Acquire) {
                        return Ok(PostAction::Remove);
                    }
                    match listener.accept() {
                        Ok(stream) => {
                            if cb_shutdown.load(Ordering::Acquire) {
                                _ = stream.shutdown(Shutdown::Both);
                                return Ok(PostAction::Remove);
                            }
                            if let Err(err) = stream.set_nonblocking(false) {
                                warn!("Failed to configure accepted client socket blocking: {err}");
                                _ = stream.shutdown(Shutdown::Both);
                                continue;
                            }
                            let Some(guard) =
                                PendingHandshakeGuard::try_acquire(&pending_handshakes)
                            else {
                                warn!(
                                    limit = MAX_CONCURRENT_HANDSHAKES,
                                    "Dropping incoming client connection: too many concurrent handshakes in progress.",
                                );
                                _ = stream.shutdown(Shutdown::Both);
                                continue;
                            };
                            let control_tx = cb_control_tx.clone();
                            let shutdown = cb_shutdown.clone();
                            let server_version = server_version.clone();
                            thread::spawn(move || {
                                let _guard = guard;
                                handle_incoming_handshake(
                                    stream,
                                    &server_version,
                                    &control_tx,
                                    &shutdown,
                                );
                            });
                        },
                        Err(err) if err.kind() == io::ErrorKind::WouldBlock => {
                            return Ok(PostAction::Continue);
                        },
                        Err(err) if err.kind() == io::ErrorKind::Interrupted => {
                            continue;
                        },
                        Err(err) if err.kind() == io::ErrorKind::PermissionDenied => {
                            debug!("Rejected unauthorized incoming client during accept: {err}");
                            continue;
                        },
                        Err(err)
                            if matches!(
                                err.kind(),
                                io::ErrorKind::ConnectionAborted | io::ErrorKind::ConnectionReset
                            ) =>
                        {
                            debug!("Incoming client closed before accept completed: {err}");
                            continue;
                        },
                        Err(err) => {
                            if !cb_shutdown.load(Ordering::Acquire) {
                                warn!("TransportListener accept failed: {err}; stopping accept loop.");
                            }
                            return Ok(PostAction::Remove);
                        },
                    }
                }
            },
        )
        .location(loc!())
    {
        _ = ready_tx.send(Err(err));
        return;
    }

    if ready_tx.send(Ok(loop_signal)).is_err() {
        return;
    }

    // Drive `dispatch()` against our monotonic `shutdown` flag (rather than
    // `EventLoop::run`, which clears calloop's internal stop flag on entry) so
    // an early wakeup can never be lost, and dropping `listener` closes only
    // this process's fd without `shutdown(SHUT_RDWR)` killing a systemd-owned
    // listening socket across restarts.
    while !shutdown.load(Ordering::Acquire) {
        if let Err(err) = event_loop.dispatch(None, &mut ()) {
            if !shutdown.load(Ordering::Acquire) {
                warn!("Server accept event loop dispatch failed: {err}");
            }
            break;
        }
    }
    if active_listeners.fetch_sub(1, Ordering::AcqRel) == 1 {
        _ = control_tx.send(ServerControlMsg::Shutdown);
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn server_accept_loop_multi(
    listener: Box<dyn MultiStreamListener>,
    control_tx: Sender<ServerControlMsg>,
    shutdown: Arc<AtomicBool>,
    pending_handshakes: sync::Arc<sync::AtomicUsize>,
    active_listeners: Arc<AtomicUsize>,
    server_version: Arc<str>,
) {
    while !shutdown.load(Ordering::Acquire) {
        match listener.accept() {
            Ok(conn) => {
                if shutdown.load(Ordering::Acquire) {
                    conn.close_handle
                        .close(MULTI_STREAM_CLOSE_NORMAL, b"shutdown");
                    break;
                }
                let Some(guard) = PendingHandshakeGuard::try_acquire(&pending_handshakes) else {
                    warn!(
                        limit = MAX_CONCURRENT_HANDSHAKES,
                        "Dropping incoming multi-stream connection: too many concurrent handshakes in progress.",
                    );
                    conn.close_handle.close(MULTI_STREAM_CLOSE_NORMAL, b"busy");
                    continue;
                };
                let control_tx = control_tx.clone();
                let shutdown = shutdown.clone();
                let server_version = server_version.clone();
                thread::spawn(move || {
                    let _guard = guard;
                    handle_incoming_multi_handshake(conn, &server_version, &control_tx, &shutdown);
                });
            },
            Err(err) => {
                if !shutdown.load(Ordering::Acquire) {
                    warn!("Multi-stream listener accept stopped: {err}");
                }
                break;
            },
        }
    }
    if active_listeners.fetch_sub(1, Ordering::AcqRel) == 1 {
        _ = control_tx.send(ServerControlMsg::Shutdown);
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[instrument(
    skip(active_peer, slot, read_channel_tx),
    fields(conn_id = active_peer.conn_id, displaced, notify_server),
    level = "debug"
)]
fn teardown_active_peer<ST, RT>(
    active_peer: ActivePeer,
    displaced: bool,
    notify_server: bool,
    slot: &ConnectionSlot<SendType<ST>>,
    read_channel_tx: &channel::SyncSender<(u64, RecvType<RT>)>,
) -> bool
where
    ST: Serializable,
    ST::Archived: Deserialize<ST, HighDeserializer<RancorError>>
        + for<'a> bytecheck::CheckBytes<HighValidator<'a, RancorError>>,
    RT: Serializable,
    RT::Archived: Deserialize<RT, HighDeserializer<RancorError>>
        + for<'a> bytecheck::CheckBytes<HighValidator<'a, RancorError>>,
{
    let ActivePeer {
        conn_id,
        cancelled,
        transport,
    } = active_peer;

    match transport {
        ActivePeerTransport::ByteStream {
            stream,
            read_thread,
            write_thread,
            write_done_rx,
        } => {
            if displaced {
                cancelled.store(true, Ordering::Release);
                // Bound any flush of `MessageType::Displaced` so a dead/wedged peer
                // never stalls the incoming client.
                _ = stream.set_write_timeout(Some(SERVER_CONTROL_WRITE_TIMEOUT));
                drop(slot.displace_connection(conn_id));
                if write_done_rx
                    .recv_timeout(SERVER_CONTROL_WRITE_TIMEOUT)
                    .is_err()
                {
                    debug!(
                        conn_id,
                        timeout = ?SERVER_CONTROL_WRITE_TIMEOUT,
                        "Displaced peer writer did not finish within timeout; force-closing socket.",
                    );
                }
            } else {
                if !notify_server {
                    cancelled.store(true, Ordering::Release);
                }
                slot.end_connection(conn_id);
            }

            // Shut down the socket before joining so a blocked `read()` or `write()`
            // wakes immediately. Ignore ENOTCONN when the peer already closed.
            _ = stream.shutdown(Shutdown::Both);

            let write_res = match write_thread.join() {
                Ok(res) => res,
                Err(payload) => std::panic::resume_unwind(payload),
            };
            debug!(conn_id, "write thread joined: {write_res:?}");

            let read_exit = match read_thread.join() {
                Ok(exit) => exit,
                Err(payload) => std::panic::resume_unwind(payload),
            };
            debug!(conn_id, "read thread joined: {read_exit:?}");

            if displaced {
                drain_and_drop_stream(stream);
            } else {
                drop(stream);
            }
        },
        ActivePeerTransport::MultiStream {
            close_handle,
            read_threads,
            write_threads,
            primary_write_done_rx,
        } => {
            if displaced {
                cancelled.store(true, Ordering::Release);
                let displaced_sender = slot.displace_connection(conn_id);
                if primary_write_done_rx
                    .recv_timeout(SERVER_CONTROL_WRITE_TIMEOUT)
                    .is_err()
                {
                    debug!(
                        conn_id,
                        timeout = ?SERVER_CONTROL_WRITE_TIMEOUT,
                        "Displaced multi-stream primary writer did not finish within timeout; force-closing connection.",
                    );
                }
                close_handle.close(MULTI_STREAM_CLOSE_DISPLACED, b"displaced");
                // Drop secondary-lane senders only after Stream 0 finished (or
                // timed out) and the connection-level `Displaced` close fired,
                // preventing premature FINs on Streams 1 and 2 before
                // `MessageType::Displaced` is delivered.
                drop(displaced_sender);
            } else {
                if !notify_server {
                    cancelled.store(true, Ordering::Release);
                }
                slot.end_connection(conn_id);
                close_handle.close(MULTI_STREAM_CLOSE_NORMAL, b"closed");
            }

            for write_thread in write_threads {
                let write_res = match write_thread.join() {
                    Ok(res) => res,
                    Err(payload) => std::panic::resume_unwind(payload),
                };
                debug!(conn_id, "multi-stream write thread joined: {write_res:?}");
            }
            for read_thread in read_threads {
                let read_exit = match read_thread.join() {
                    Ok(exit) => exit,
                    Err(payload) => std::panic::resume_unwind(payload),
                };
                debug!(conn_id, "multi-stream read thread joined: {read_exit:?}");
            }
        },
    }

    if notify_server {
        read_channel_tx
            .send((conn_id, RecvType::Disconnected))
            .is_ok()
    } else {
        true
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[instrument(skip_all, level = "debug")]
fn server_coordinator_loop<ST, RT>(
    control_rx: Receiver<ServerControlMsg>,
    peer_ended_tx: Sender<ServerControlMsg>,
    read_channel_tx: channel::SyncSender<(u64, RecvType<RT>)>,
    slot: sync::Arc<ConnectionSlot<SendType<ST>>>,
    options: ServerOptions,
    server_version: Arc<str>,
    shutdown: Arc<AtomicBool>,
    accept_stoppers: Vec<AcceptStopper>,
) where
    ST: Serializable,
    ST::Archived: Deserialize<ST, HighDeserializer<RancorError>>
        + for<'a> bytecheck::CheckBytes<HighValidator<'a, RancorError>>,
    RT: Serializable,
    RT::Archived: Deserialize<RT, HighDeserializer<RancorError>>
        + for<'a> bytecheck::CheckBytes<HighValidator<'a, RancorError>>,
{
    let mut active_peer: Option<ActivePeer> = None;

    while let Ok(msg) = control_rx.recv() {
        match msg {
            ServerControlMsg::Shutdown => {
                break;
            },
            ServerControlMsg::PeerReadEnded { conn_id } => {
                if active_peer
                    .as_ref()
                    .is_some_and(|peer| peer.conn_id == conn_id)
                {
                    let peer = active_peer.take().unwrap();
                    if !teardown_active_peer(peer, false, true, &slot, &read_channel_tx) {
                        wake_all_server_accepts(&shutdown, &accept_stoppers);
                        break;
                    }
                }
            },
            ServerControlMsg::IncomingClient { conn, handshake } => {
                if shutdown.load(Ordering::Acquire) {
                    conn.close_now(MULTI_STREAM_CLOSE_NORMAL, b"shutdown");
                    break;
                }
                let decision = decide_handshake(
                    &handshake.version,
                    &server_version,
                    handshake.force,
                    options.allow_force_disconnect,
                    active_peer.is_some(),
                );
                match decision {
                    HandshakeDecision::RejectVersionMismatch => {
                        warn!(
                            remote_client_schema = %handshake.version,
                            local_server_schema = %server_version,
                            "Rejecting incoming wprsc connection due to incompatible serialization schema hash; ensure both wprsc and wprsd are built from compatible wprs versions.",
                        );
                        reject_connection_with_handshake(
                            conn,
                            &ServerHandshake::version_mismatch(server_version.as_ref()),
                            b"version mismatch",
                        );
                    },
                    HandshakeDecision::RejectAlreadyConnected => {
                        info!(
                            client_force = handshake.force,
                            allow_force_disconnect = options.allow_force_disconnect,
                            "Rejecting incoming wprsc connection: another client is already connected.",
                        );
                        reject_connection_with_handshake(
                            conn,
                            &ServerHandshake::already_connected(server_version.as_ref()),
                            b"already connected",
                        );
                    },
                    HandshakeDecision::DisplaceAndAccept | HandshakeDecision::Accept => {
                        if let Some(old_peer) = active_peer.take() {
                            info!(
                                old_conn_id = old_peer.conn_id,
                                "Displacing existing wprsc client for incoming connection.",
                            );
                            if !teardown_active_peer(old_peer, true, true, &slot, &read_channel_tx)
                            {
                                conn.close_now(MULTI_STREAM_CLOSE_NORMAL, b"shutdown");
                                wake_all_server_accepts(&shutdown, &accept_stoppers);
                                break;
                            }
                        }

                        match conn {
                            TransportConnection::ByteStream(mut stream) => {
                                _ = stream.set_write_timeout(Some(SERVER_CONTROL_WRITE_TIMEOUT));
                                let prepared_probe = if options.allow_local_shm
                                    && handshake.local_shm
                                    && stream.supports_local_fd_passing()
                                {
                                    local_fd::prepare_server_local_shm_probe()
                                } else {
                                    None
                                };
                                if let Err(err) = ServerHandshake::accepted_with_local_shm_probe(
                                    server_version.as_ref(),
                                    prepared_probe.is_some(),
                                )
                                .write_to(&mut stream)
                                .and_then(|()| stream.flush().location(loc!()))
                                {
                                    warn!(
                                        "Failed to send handshake acceptance to incoming client: {err:#}"
                                    );
                                    _ = stream.shutdown(Shutdown::Both);
                                    continue;
                                }
                                let local_fd_channel = if let Some(probe) = prepared_probe {
                                    let unix_stream = stream.as_unix_mut().expect(
                                        "supports_local_fd_passing holds only for Unix streams",
                                    );
                                    match local_fd::run_server_local_shm_probe(
                                        unix_stream,
                                        probe,
                                        SERVER_HANDSHAKE_READ_TIMEOUT,
                                    ) {
                                        Ok(chan) => chan,
                                        Err(err) => {
                                            warn!(
                                                "Local SHM probe failed during client attach: {err:#}"
                                            );
                                            _ = stream.shutdown(Shutdown::Both);
                                            continue;
                                        },
                                    }
                                } else {
                                    None
                                };
                                if let Err(err) = stream
                                    .set_read_timeout(None)
                                    .and_then(|()| stream.set_write_timeout(None))
                                {
                                    warn!(
                                        "Failed to clear handshake timeouts on client socket: {err}"
                                    );
                                    _ = stream.shutdown(Shutdown::Both);
                                    continue;
                                }
                                let (slot_stream, read_stream, write_stream) = match (
                                    stream.try_clone(),
                                    stream.try_clone(),
                                    stream.try_clone(),
                                ) {
                                    (Ok(s), Ok(r), Ok(w)) => (s, r, w),
                                    (Err(err), _, _) | (_, Err(err), _) | (_, _, Err(err)) => {
                                        warn!("Failed to clone accepted client socket: {err}");
                                        _ = stream.shutdown(Shutdown::Both);
                                        continue;
                                    },
                                };
                                let (conn_tx, conn_rx) = priority_channel();
                                let conn_id = slot.begin_connection(
                                    ConnectionSender::Single(conn_tx),
                                    Some(SessionCloseHandle::ByteStream(slot_stream)),
                                );
                                let attach_info = ClientAttachInfo {
                                    cache_resume: handshake.cache_resume,
                                    tile_cache_l2: handshake.tile_cache_l2,
                                    supported_video_codecs: handshake.supported_video_codecs,
                                    local_fd_channel,
                                    is_vsock: stream.is_vsock(),
                                    video_only: handshake.video_only,
                                };
                                info!(conn_id, "wprs client connected");
                                if read_channel_tx
                                    .send((conn_id, RecvType::Connected(attach_info)))
                                    .is_err()
                                {
                                    slot.end_connection(conn_id);
                                    _ = stream.shutdown(Shutdown::Both);
                                    wake_all_server_accepts(&shutdown, &accept_stoppers);
                                    break;
                                }
                                let cancelled = Arc::new(AtomicBool::new(false));
                                let (write_done_tx, write_done_rx) = crossbeam_channel::bounded(1);
                                let read_tx = read_channel_tx.clone();
                                let ended_tx = peer_ended_tx.clone();
                                let read_cancelled = cancelled.clone();
                                let recv_timestamps = Arc::clone(&slot.recv_timestamps);
                                let read_thread = thread::spawn(move || {
                                    let exit = read_loop(
                                        conn_id,
                                        read_stream,
                                        read_tx,
                                        &recv_timestamps,
                                        Some(&read_cancelled),
                                    );
                                    _ = ended_tx.send(ServerControlMsg::PeerReadEnded { conn_id });
                                    exit
                                });
                                let pacing_bps = Arc::clone(&slot.pacing_bps);
                                let pacing_delays = Arc::clone(&slot.pacing_delays);
                                let write_thread = thread::spawn(move || {
                                    let res = write_loop(
                                        write_stream,
                                        conn_rx,
                                        &pacing_bps,
                                        &pacing_delays,
                                    );
                                    _ = write_done_tx.send(());
                                    res
                                });
                                active_peer = Some(ActivePeer {
                                    conn_id,
                                    cancelled,
                                    transport: ActivePeerTransport::ByteStream {
                                        stream,
                                        read_thread,
                                        write_thread,
                                        write_done_rx,
                                    },
                                });
                            },
                            TransportConnection::MultiStream(mut multi) => {
                                _ = multi
                                    .primary
                                    .write
                                    .set_write_timeout(Some(SERVER_CONTROL_WRITE_TIMEOUT));
                                if let Err(err) = ServerHandshake::accepted_with_local_shm_probe(
                                    server_version.as_ref(),
                                    false,
                                )
                                .write_to(&mut multi.primary.write)
                                .and_then(|()| multi.primary.write.flush().location(loc!()))
                                {
                                    warn!(
                                        "Failed to send handshake acceptance on multi-stream connection: {err:#}"
                                    );
                                    multi.close_handle.close(
                                        MULTI_STREAM_CLOSE_NORMAL,
                                        b"handshake write failed",
                                    );
                                    continue;
                                }
                                if let Err(err) = multi
                                    .primary
                                    .read
                                    .set_read_timeout(None)
                                    .and_then(|()| multi.primary.write.set_write_timeout(None))
                                {
                                    warn!(
                                        "Failed to clear handshake timeouts on multi-stream connection: {err}"
                                    );
                                    multi
                                        .close_handle
                                        .close(MULTI_STREAM_CLOSE_NORMAL, b"timeout reset failed");
                                    continue;
                                }

                                let (primary_tx, primary_rx) = priority_channel();
                                let (interactive_tx, interactive_rx) = priority_channel();
                                let (bulk_tx, bulk_rx) = priority_channel();
                                let close_handle = Arc::clone(&multi.close_handle);
                                let conn_id = slot.begin_connection(
                                    ConnectionSender::Multi {
                                        primary: primary_tx,
                                        interactive: interactive_tx,
                                        bulk: bulk_tx,
                                    },
                                    Some(SessionCloseHandle::MultiStream(Arc::clone(
                                        &close_handle,
                                    ))),
                                );
                                let attach_info = ClientAttachInfo {
                                    cache_resume: handshake.cache_resume,
                                    tile_cache_l2: handshake.tile_cache_l2,
                                    supported_video_codecs: handshake.supported_video_codecs,
                                    local_fd_channel: None,
                                    is_vsock: false,
                                    video_only: handshake.video_only,
                                };
                                info!(conn_id, "wprs client connected (multi-stream)");
                                if read_channel_tx
                                    .send((conn_id, RecvType::Connected(attach_info)))
                                    .is_err()
                                {
                                    slot.end_connection(conn_id);
                                    close_handle.close(MULTI_STREAM_CLOSE_NORMAL, b"shutdown");
                                    wake_all_server_accepts(&shutdown, &accept_stoppers);
                                    break;
                                }

                                let cancelled = Arc::new(AtomicBool::new(false));
                                let (primary_write_done_tx, primary_write_done_rx) =
                                    crossbeam_channel::bounded(1);

                                let spawn_reader =
                                    |read_half: Box<dyn transport::StreamReadHalf>| {
                                        let read_tx = read_channel_tx.clone();
                                        let ended_tx = peer_ended_tx.clone();
                                        let read_cancelled = cancelled.clone();
                                        let recv_timestamps = Arc::clone(&slot.recv_timestamps);
                                        thread::spawn(move || {
                                            let exit = read_loop(
                                                conn_id,
                                                read_half,
                                                read_tx,
                                                &recv_timestamps,
                                                Some(&read_cancelled),
                                            );
                                            _ = ended_tx
                                                .send(ServerControlMsg::PeerReadEnded { conn_id });
                                            exit
                                        })
                                    };

                                let read_threads = [
                                    spawn_reader(multi.primary.read),
                                    spawn_reader(multi.interactive.read),
                                    spawn_reader(multi.bulk.read),
                                ];

                                let primary_write = multi.primary.write;
                                let interactive_write = multi.interactive.write;
                                let bulk_write = multi.bulk.write;
                                let p_pacing_bps = Arc::clone(&slot.pacing_bps);
                                let p_pacing_delays = Arc::clone(&slot.pacing_delays);
                                let i_pacing_bps = Arc::clone(&slot.pacing_bps);
                                let i_pacing_delays = Arc::clone(&slot.pacing_delays);
                                let b_pacing_bps = Arc::clone(&slot.pacing_bps);
                                let b_pacing_delays = Arc::clone(&slot.pacing_delays);
                                let write_threads = [
                                    thread::spawn(move || {
                                        let res = write_loop_with_displaced_hook(
                                            primary_write,
                                            primary_rx,
                                            &p_pacing_bps,
                                            &p_pacing_delays,
                                            |w| {
                                                let _ = w.set_write_timeout(Some(
                                                    SERVER_CONTROL_WRITE_TIMEOUT,
                                                ));
                                                let _ = w.finish_stream();
                                            },
                                        );
                                        _ = primary_write_done_tx.send(());
                                        res
                                    }),
                                    thread::spawn(move || {
                                        write_loop(
                                            interactive_write,
                                            interactive_rx,
                                            &i_pacing_bps,
                                            &i_pacing_delays,
                                        )
                                    }),
                                    thread::spawn(move || {
                                        write_loop(
                                            bulk_write,
                                            bulk_rx,
                                            &b_pacing_bps,
                                            &b_pacing_delays,
                                        )
                                    }),
                                ];

                                active_peer = Some(ActivePeer {
                                    conn_id,
                                    cancelled,
                                    transport: ActivePeerTransport::MultiStream {
                                        close_handle,
                                        read_threads,
                                        write_threads,
                                        primary_write_done_rx,
                                    },
                                });
                            },
                        }
                    },
                }
            },
        }
    }

    if let Some(peer) = active_peer.take() {
        _ = teardown_active_peer(peer, false, false, &slot, &read_channel_tx);
    }
}

#[cfg(not(target_arch = "wasm32"))]
struct ServerShutdown {
    shutdown: Arc<AtomicBool>,
    accept_stoppers: Vec<AcceptStopper>,
    control_tx: Sender<ServerControlMsg>,
    accept_threads: Vec<thread::JoinHandle<()>>,
    coordinator_thread: Option<thread::JoinHandle<()>>,
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for ServerShutdown {
    fn drop(&mut self) {
        wake_all_server_accepts(&self.shutdown, &self.accept_stoppers);
        _ = self.control_tx.send(ServerControlMsg::Shutdown);
        for handle in self.accept_threads.drain(..) {
            _ = handle.join();
        }
        if let Some(handle) = self.coordinator_thread.take() {
            _ = handle.join();
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn client_loop<ST, RT>(
    stream: TransportStream,
    read_channel_tx: channel::SyncSender<(u64, RecvType<RT>)>,
    write_channel_rx: PriorityReceiver<SendType<ST>>,
    slot: sync::Arc<ConnectionSlot<SendType<ST>>>,
) where
    ST: Serializable,
    ST::Archived: Deserialize<ST, HighDeserializer<RancorError>>
        + for<'a> bytecheck::CheckBytes<HighValidator<'a, RancorError>>,
    RT: Serializable,
    RT::Archived: Deserialize<RT, HighDeserializer<RancorError>>
        + for<'a> bytecheck::CheckBytes<HighValidator<'a, RancorError>>,
{
    // Hold a clone of `read_channel_tx` until after `disconnect_reason` is
    // recorded on `slot` so the receiver never observes `ChannelEvent::Closed`
    // before `disconnect_reason()` is populated.
    let keepalive_tx = read_channel_tx.clone();
    thread::scope(|scope| {
        let (shutdown_stream, read_stream, write_stream) =
            match (stream.try_clone(), stream.try_clone(), stream.try_clone()) {
                (Ok(s), Ok(r), Ok(w)) => (s, r, w),
                (Err(err), _, _) | (_, Err(err), _) | (_, _, Err(err)) => {
                    slot.set_disconnect_reason_if_unset(DisconnectReason::TransportError(format!(
                        "Failed to clone client socket: {err}"
                    )));
                    slot.end_connection(1);
                    return;
                },
            };

        let recv_timestamps = &slot.recv_timestamps;
        let pacing_bps = &slot.pacing_bps;
        let pacing_delays = &slot.pacing_delays;
        let read_thread =
            scope.spawn(move || read_loop(1, read_stream, read_channel_tx, recv_timestamps, None));
        let write_thread = scope
            .spawn(move || write_loop(write_stream, write_channel_rx, pacing_bps, pacing_delays));

        let read_exit = utils::join_unwrap(read_thread);
        debug!("read thread joined: {read_exit:?}");
        let local_disconnect = !slot.is_connected();
        let reason = match read_exit {
            ReadLoopExit::Displaced => DisconnectReason::Displaced,
            ReadLoopExit::Cancelled => DisconnectReason::LocalClose,
            ReadLoopExit::PeerClosed => {
                if local_disconnect {
                    DisconnectReason::LocalClose
                } else {
                    DisconnectReason::PeerClosed
                }
            },
            ReadLoopExit::Error(err) => {
                if local_disconnect {
                    DisconnectReason::LocalClose
                } else {
                    DisconnectReason::TransportError(format!("{err:#}"))
                }
            },
        };
        slot.set_disconnect_reason_if_unset(reason);
        slot.end_connection(1);
        _ = shutdown_stream.shutdown(Shutdown::Both);
        let write_result = utils::join_unwrap(write_thread);
        debug!("write thread joined: {write_result:?}");
    });
    drop(keepalive_tx);
}

/// Bounded grace period `client_loop_multi` waits for Stream 0 (`Primary`)
/// after a secondary lane (`Interactive` or `Bulk`) ends, so an in-flight
/// `MessageType::Displaced` notice on Stream 0 is not aborted by an early
/// client-initiated connection close.
#[cfg(not(target_arch = "wasm32"))]
const MULTI_STREAM_PRIMARY_DRAIN_TIMEOUT: Duration = Duration::from_millis(500);

#[cfg(not(target_arch = "wasm32"))]
trait LaneDoneQueue {
    fn recv_lane(&self) -> Option<TransportLane>;
    fn recv_lane_timeout(
        &self,
        timeout: Duration,
    ) -> std::result::Result<TransportLane, RecvTimeoutError>;
}

#[cfg(not(target_arch = "wasm32"))]
impl LaneDoneQueue for Receiver<TransportLane> {
    fn recv_lane(&self) -> Option<TransportLane> {
        self.recv().ok()
    }

    fn recv_lane_timeout(
        &self,
        timeout: Duration,
    ) -> std::result::Result<TransportLane, RecvTimeoutError> {
        self.recv_timeout(timeout)
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn wait_for_multi_stream_read_exit_with<Q: LaneDoneQueue>(
    done_rx: &Q,
    peer_close_code: impl Fn() -> Option<u32>,
    primary_drain_timeout: Duration,
) {
    let Some(first_lane) = done_rx.recv_lane() else {
        return;
    };
    if first_lane == TransportLane::Primary
        || peer_close_code() == Some(MULTI_STREAM_CLOSE_DISPLACED)
    {
        return;
    }

    let deadline = Instant::now() + primary_drain_timeout;
    loop {
        if peer_close_code() == Some(MULTI_STREAM_CLOSE_DISPLACED) {
            return;
        }
        let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
            return;
        };
        match done_rx.recv_lane_timeout(remaining) {
            Ok(TransportLane::Primary)
            | Err(RecvTimeoutError::Timeout | RecvTimeoutError::Disconnected) => return,
            Ok(TransportLane::Interactive | TransportLane::Bulk) => {},
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn wait_for_multi_stream_read_exit(
    done_rx: &Receiver<TransportLane>,
    close_handle: &dyn MultiStreamClose,
    primary_drain_timeout: Duration,
) {
    wait_for_multi_stream_read_exit_with(
        done_rx,
        || close_handle.peer_close_code(),
        primary_drain_timeout,
    );
}

#[cfg(not(target_arch = "wasm32"))]
fn classify_multi_stream_disconnect(
    peer_displaced_before_close: bool,
    peer_close_code_after_join: Option<u32>,
    local_disconnect: bool,
    exits: &[ReadLoopExit],
) -> DisconnectReason {
    if peer_displaced_before_close
        || peer_close_code_after_join == Some(MULTI_STREAM_CLOSE_DISPLACED)
        || exits
            .iter()
            .any(|exit| matches!(exit, ReadLoopExit::Displaced))
    {
        DisconnectReason::Displaced
    } else if local_disconnect {
        DisconnectReason::LocalClose
    } else if let Some(ReadLoopExit::Error(err)) = exits
        .iter()
        .find(|exit| matches!(exit, ReadLoopExit::Error(_)))
    {
        DisconnectReason::TransportError(format!("{err:#}"))
    } else {
        DisconnectReason::PeerClosed
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn client_loop_multi<ST, RT>(
    conn: MultiStreamConnection,
    read_channel_tx: channel::SyncSender<(u64, RecvType<RT>)>,
    primary_rx: PriorityReceiver<SendType<ST>>,
    interactive_rx: PriorityReceiver<SendType<ST>>,
    bulk_rx: PriorityReceiver<SendType<ST>>,
    slot: sync::Arc<ConnectionSlot<SendType<ST>>>,
) where
    ST: Serializable,
    ST::Archived: Deserialize<ST, HighDeserializer<RancorError>>
        + for<'a> bytecheck::CheckBytes<HighValidator<'a, RancorError>>,
    RT: Serializable,
    RT::Archived: Deserialize<RT, HighDeserializer<RancorError>>
        + for<'a> bytecheck::CheckBytes<HighValidator<'a, RancorError>>,
{
    let keepalive_tx = read_channel_tx.clone();
    let close_handle = Arc::clone(&conn.close_handle);
    thread::scope(|scope| {
        let (done_tx, done_rx) = crossbeam_channel::bounded::<TransportLane>(3);

        let recv_timestamps = &slot.recv_timestamps;
        let pacing_bps = &slot.pacing_bps;
        let pacing_delays = &slot.pacing_delays;

        let p_read_tx = read_channel_tx.clone();
        let p_done = done_tx.clone();
        let p_read = conn.primary.read;
        let primary_read_thread = scope.spawn(move || {
            let exit = read_loop(1, p_read, p_read_tx, recv_timestamps, None);
            _ = p_done.send(TransportLane::Primary);
            exit
        });

        let i_read_tx = read_channel_tx.clone();
        let i_done = done_tx.clone();
        let i_read = conn.interactive.read;
        let interactive_read_thread = scope.spawn(move || {
            let exit = read_loop(1, i_read, i_read_tx, recv_timestamps, None);
            _ = i_done.send(TransportLane::Interactive);
            exit
        });

        let b_done = done_tx;
        let b_read = conn.bulk.read;
        let bulk_read_thread = scope.spawn(move || {
            let exit = read_loop(1, b_read, read_channel_tx, recv_timestamps, None);
            _ = b_done.send(TransportLane::Bulk);
            exit
        });

        let primary_write = conn.primary.write;
        let interactive_write = conn.interactive.write;
        let bulk_write = conn.bulk.write;
        let primary_write_thread =
            scope.spawn(move || write_loop(primary_write, primary_rx, pacing_bps, pacing_delays));
        let interactive_write_thread = scope.spawn(move || {
            write_loop(interactive_write, interactive_rx, pacing_bps, pacing_delays)
        });
        let bulk_write_thread =
            scope.spawn(move || write_loop(bulk_write, bulk_rx, pacing_bps, pacing_delays));

        wait_for_multi_stream_read_exit(
            &done_rx,
            close_handle.as_ref(),
            MULTI_STREAM_PRIMARY_DRAIN_TIMEOUT,
        );
        let local_disconnect = !slot.is_connected();
        let peer_displaced = close_handle.peer_close_code() == Some(MULTI_STREAM_CLOSE_DISPLACED);
        close_handle.close(MULTI_STREAM_CLOSE_NORMAL, b"closing");

        let exits = [
            utils::join_unwrap(primary_read_thread),
            utils::join_unwrap(interactive_read_thread),
            utils::join_unwrap(bulk_read_thread),
        ];
        debug!("multi-stream read threads joined: {exits:?}");

        let reason = classify_multi_stream_disconnect(
            peer_displaced,
            close_handle.peer_close_code(),
            local_disconnect,
            &exits,
        );

        slot.set_disconnect_reason_if_unset(reason);
        slot.end_connection(1);

        let _ = utils::join_unwrap(primary_write_thread);
        let _ = utils::join_unwrap(interactive_write_thread);
        let _ = utils::join_unwrap(bulk_write_thread);
    });
    drop(keepalive_tx);
}

#[cfg(not(target_arch = "wasm32"))]
pub struct Serializer<ST, RT>
where
    ST: Serializable,
    ST::Archived: Deserialize<ST, HighDeserializer<RancorError>>
        + for<'a> bytecheck::CheckBytes<HighValidator<'a, RancorError>>,
    RT: Serializable,
    RT::Archived: Deserialize<RT, HighDeserializer<RancorError>>
        + for<'a> bytecheck::CheckBytes<HighValidator<'a, RancorError>>,
{
    read_handle: Option<Channel<(u64, RecvType<RT>)>>,
    slot: sync::Arc<ConnectionSlot<SendType<ST>>>,
    server_shutdown: Option<ServerShutdown>,
    local_fd_channel: Option<OwnedFd>,
    local_endpoint: Option<TransportEndpoint>,
    transport_kind: Option<&'static str>,
    used_0rtt: bool,
}

#[cfg(not(target_arch = "wasm32"))]
impl<ST, RT> Drop for Serializer<ST, RT>
where
    ST: Serializable,
    ST::Archived: Deserialize<ST, HighDeserializer<RancorError>>
        + for<'a> bytecheck::CheckBytes<HighValidator<'a, RancorError>>,
    RT: Serializable,
    RT::Archived: Deserialize<RT, HighDeserializer<RancorError>>
        + for<'a> bytecheck::CheckBytes<HighValidator<'a, RancorError>>,
{
    fn drop(&mut self) {
        if self.server_shutdown.is_none() {
            // Wake any client transport threads on drop without clobbering an
            // already-recorded remote disconnect reason (such as `Displaced`).
            self.slot
                .disconnect_active_with_reason(DisconnectReason::LocalClose);
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl<ST, RT> Serializer<ST, RT>
where
    ST: Serializable,
    ST::Archived: Deserialize<ST, HighDeserializer<RancorError>>
        + for<'a> bytecheck::CheckBytes<HighValidator<'a, RancorError>>,
    RT: Serializable,
    RT::Archived: Deserialize<RT, HighDeserializer<RancorError>>
        + for<'a> bytecheck::CheckBytes<HighValidator<'a, RancorError>>,
{
    pub fn new_server<P: AsRef<Path>>(sock_path: P) -> Result<Self> {
        Self::new_server_with_options(sock_path, ServerOptions::default())
    }

    pub fn new_server_with_options<P: AsRef<Path>>(
        sock_path: P,
        options: ServerOptions,
    ) -> Result<Self> {
        let listener = utils::bind_user_socket(sock_path).location(loc!())?;
        Self::new_server_from_listener(listener, options)
    }

    /// Starts a server [`Serializer`] on a pre-bound [`UnixListener`] (such as
    /// a systemd socket-activated descriptor) without unlinking or rebinding
    /// the socket path on startup or shutdown.
    pub fn new_server_from_listener(
        listener: UnixListener,
        options: ServerOptions,
    ) -> Result<Self> {
        Self::new_server_from_transport_listener(
            TransportListener::from_unix_listener(listener),
            options,
        )
    }

    /// Binds a [`TransportListener`] for `endpoint` and starts a server
    /// [`Serializer`], returning an inode-safe [`OwnedSocketPath`] guard for
    /// Unix socket endpoints.
    pub fn new_server_at_endpoint(
        endpoint: &TransportEndpoint,
        bind_options: &TransportBindOptions,
        options: ServerOptions,
    ) -> Result<(Self, Option<OwnedSocketPath>)> {
        let (listener, guard) = TransportListener::bind(endpoint, bind_options).location(loc!())?;
        let serializer =
            Self::new_server_from_transport_listener(listener, options).location(loc!())?;
        Ok((serializer, guard))
    }

    /// Starts a server [`Serializer`] on a pre-bound [`TransportListener`].
    #[instrument(skip(listener), fields(allow_force_disconnect = options.allow_force_disconnect), level = "debug")]
    pub fn new_server_from_transport_listener(
        listener: TransportListener,
        options: ServerOptions,
    ) -> Result<Self> {
        Self::new_server_from_server_listeners(
            ServerTransportListener::ByteStream(listener),
            Vec::new(),
            options,
        )
    }

    /// Starts a server [`Serializer`] fed by `primary` and any `extra_listeners`
    /// (for example a Unix socket listener paired with a secondary QUIC
    /// listener sharing the same connection coordinator).
    #[instrument(skip(primary, extra_listeners), fields(allow_force_disconnect = options.allow_force_disconnect), level = "debug")]
    pub fn new_server_from_server_listeners(
        primary: ServerTransportListener,
        extra_listeners: Vec<ServerTransportListener>,
        options: ServerOptions,
    ) -> Result<Self> {
        let local_endpoint = primary.local_endpoint().ok();
        let transport_kind = local_endpoint.as_ref().map(TransportEndpoint::kind_name);

        let mut all_listeners = Vec::with_capacity(1 + extra_listeners.len());
        all_listeners.push(primary);
        all_listeners.extend(extra_listeners);

        let (reader_tx, reader_rx): (
            channel::SyncSender<(u64, RecvType<RT>)>,
            Channel<(u64, RecvType<RT>)>,
        ) = channel::sync_channel(CHANNEL_SIZE);
        let slot = ConnectionSlot::new_server();
        let (control_tx, control_rx) = crossbeam_channel::unbounded();
        let shutdown = Arc::new(AtomicBool::new(false));
        let pending_handshakes = sync::Arc::new(sync::AtomicUsize::new(0));
        let active_listeners = Arc::new(AtomicUsize::new(all_listeners.len()));
        let server_version: Arc<str> = Arc::from(serialization_version());

        let mut accept_stoppers = Vec::with_capacity(all_listeners.len());
        let mut accept_threads: Vec<thread::JoinHandle<()>> =
            Vec::with_capacity(all_listeners.len());

        for listener in all_listeners {
            match listener {
                ServerTransportListener::ByteStream(listener) => {
                    listener.configure_for_wprs();
                    if let Err(err) = listener.set_nonblocking(true).location(loc!()) {
                        wake_all_server_accepts(&shutdown, &accept_stoppers);
                        for handle in accept_threads {
                            _ = handle.join();
                        }
                        return Err(err);
                    }
                    let (ready_tx, ready_rx) = crossbeam_channel::bounded(1);
                    let accept_thread = {
                        let control_tx = control_tx.clone();
                        let shutdown = shutdown.clone();
                        let pending_handshakes = pending_handshakes.clone();
                        let active_listeners = active_listeners.clone();
                        let server_version = server_version.clone();
                        thread::spawn(move || {
                            server_accept_loop(
                                listener,
                                control_tx,
                                shutdown,
                                pending_handshakes,
                                active_listeners,
                                server_version,
                                ready_tx,
                            );
                        })
                    };
                    match ready_rx.recv() {
                        Ok(Ok(signal)) => {
                            accept_stoppers.push(AcceptStopper::ByteStream(signal));
                            accept_threads.push(accept_thread);
                        },
                        Ok(Err(err)) => {
                            wake_all_server_accepts(&shutdown, &accept_stoppers);
                            _ = accept_thread.join();
                            for handle in accept_threads {
                                _ = handle.join();
                            }
                            return Err(err);
                        },
                        Err(err) => {
                            wake_all_server_accepts(&shutdown, &accept_stoppers);
                            _ = accept_thread.join();
                            for handle in accept_threads {
                                _ = handle.join();
                            }
                            return Err(anyhow!(
                                "Server accept thread exited before initialization: {err}"
                            ))
                            .location(loc!());
                        },
                    }
                },
                ServerTransportListener::MultiStream(listener) => {
                    let close_handle = listener.close_handle();
                    let accept_thread = {
                        let control_tx = control_tx.clone();
                        let shutdown = shutdown.clone();
                        let pending_handshakes = pending_handshakes.clone();
                        let active_listeners = active_listeners.clone();
                        let server_version = server_version.clone();
                        thread::spawn(move || {
                            server_accept_loop_multi(
                                listener,
                                control_tx,
                                shutdown,
                                pending_handshakes,
                                active_listeners,
                                server_version,
                            );
                        })
                    };
                    accept_stoppers.push(AcceptStopper::MultiStream(close_handle));
                    accept_threads.push(accept_thread);
                },
            }
        }

        let coordinator_thread = {
            let slot = slot.clone();
            let peer_ended_tx = control_tx.clone();
            let shutdown = shutdown.clone();
            let coordinator_stoppers = accept_stoppers.clone();
            thread::spawn(move || {
                server_coordinator_loop(
                    control_rx,
                    peer_ended_tx,
                    reader_tx,
                    slot,
                    options,
                    server_version,
                    shutdown,
                    coordinator_stoppers,
                );
            })
        };

        Ok(Self {
            read_handle: Some(reader_rx),
            slot,
            server_shutdown: Some(ServerShutdown {
                shutdown,
                accept_stoppers,
                control_tx,
                accept_threads,
                coordinator_thread: Some(coordinator_thread),
            }),
            local_fd_channel: None,
            local_endpoint,
            transport_kind,
            used_0rtt: false,
        })
    }

    /// Creates a placeholder disconnected client `Serializer` whose writer
    /// drops outbound messages until replaced with a live connection.
    pub fn new_disconnected_client() -> Self {
        Self {
            read_handle: None,
            slot: ConnectionSlot::new_disconnected(),
            server_shutdown: None,
            local_fd_channel: None,
            local_endpoint: None,
            transport_kind: None,
            used_0rtt: false,
        }
    }

    pub fn new_client<P: AsRef<Path>>(sock_path: P) -> Result<Self> {
        Self::new_client_with_options(sock_path, ClientConnectOptions::default())
            .map_err(anyhow::Error::new)
    }

    pub fn new_client_with_options<P: AsRef<Path>>(
        sock_path: P,
        options: ClientConnectOptions,
    ) -> std::result::Result<Self, DisconnectReason> {
        let endpoint = TransportEndpoint::Unix(sock_path.as_ref().to_path_buf());
        Self::new_client_at_endpoint(&endpoint, TransportConnectOptions::default(), options)
    }

    /// Connects a client [`Serializer`] to `endpoint` (`unix://`, `tcp://`,
    /// `vsock://`, or `quic://`) and completes the `wprs` wire handshake.
    #[instrument(skip(endpoint), fields(force = options.force, allow_local_shm = options.allow_local_shm, allow_insecure_tcp = transport_options.allow_insecure_tcp), level = "debug")]
    pub fn new_client_at_endpoint(
        endpoint: &TransportEndpoint,
        transport_options: TransportConnectOptions,
        options: ClientConnectOptions,
    ) -> std::result::Result<Self, DisconnectReason> {
        Self::new_client_at_endpoint_with_dialer(endpoint, transport_options, None, options)
    }

    /// Connects a client [`Serializer`] to `endpoint`, reusing `quic_dialer`
    /// (for 0-RTT TLS session ticket resumption across reconnects) when
    /// `endpoint` uses `quic://`.
    #[instrument(skip(endpoint, quic_dialer), fields(force = options.force, allow_local_shm = options.allow_local_shm, allow_insecure_tcp = transport_options.allow_insecure_tcp), level = "debug")]
    pub fn new_client_at_endpoint_with_dialer(
        endpoint: &TransportEndpoint,
        transport_options: TransportConnectOptions,
        quic_dialer: Option<&Arc<dyn MultiStreamDialer>>,
        options: ClientConnectOptions,
    ) -> std::result::Result<Self, DisconnectReason> {
        let client_version = serialization_version();
        let request_local_shm = cfg!(target_os = "linux")
            && options.allow_local_shm
            && endpoint.supports_local_fd_passing();
        let handshake = ClientHandshake::new(
            options.force,
            request_local_shm,
            client_version,
            options.cache_resume,
            options.tile_cache_l2.clamped(),
            options.supported_video_codecs,
        )
        .with_video_only(options.video_only);
        let mut handshake_bytes = Vec::new();
        handshake.write_to(&mut handshake_bytes).map_err(|err| {
            DisconnectReason::TransportError(format!(
                "Failed to encode client handshake for wprsd: {err:#}"
            ))
        })?;

        let (conn, handshake_already_written) = transport::connect_client_transport(
            endpoint,
            transport_options,
            quic_dialer,
            &handshake_bytes,
            CLIENT_HANDSHAKE_TIMEOUT,
        )
        .map_err(|err| {
            DisconnectReason::TransportError(format!("Failed to connect to {endpoint}: {err:#}"))
        })?;
        let transport_kind = Some(endpoint.kind_name());
        let used_0rtt = conn.used_0rtt();

        match conn {
            TransportConnection::ByteStream(mut stream) => {
                stream
                    .set_read_timeout(Some(CLIENT_HANDSHAKE_TIMEOUT))
                    .and_then(|()| stream.set_write_timeout(Some(CLIENT_HANDSHAKE_TIMEOUT)))
                    .map_err(|err| {
                        DisconnectReason::TransportError(format!(
                            "Failed to configure client handshake timeout: {err}"
                        ))
                    })?;

                if !handshake_already_written {
                    stream
                        .write_all(&handshake_bytes)
                        .and_then(|()| stream.flush())
                        .map_err(|err| {
                            DisconnectReason::TransportError(format!(
                                "Failed to send client handshake to wprsd: {err:#}"
                            ))
                        })?;
                }

                let mut deadline_reader =
                    DeadlineReader::new(&mut stream, Instant::now() + CLIENT_HANDSHAKE_TIMEOUT);
                let reply = ServerHandshake::read_from(&mut deadline_reader).map_err(|err| {
                    DisconnectReason::TransportError(format!(
                        "Failed to read server handshake from wprsd: {err:#}"
                    ))
                })?;
                match reply.status {
                    HandshakeStatus::Accepted => {
                        if reply.server_version != client_version {
                            return Err(DisconnectReason::VersionMismatch {
                                client_version: client_version.to_string(),
                                server_version: reply.server_version,
                            });
                        }
                    },
                    HandshakeStatus::AlreadyConnected => {
                        return Err(DisconnectReason::AlreadyConnected);
                    },
                    HandshakeStatus::VersionMismatch => {
                        return Err(DisconnectReason::VersionMismatch {
                            client_version: client_version.to_string(),
                            server_version: reply.server_version,
                        });
                    },
                }

                let local_fd_channel = if reply.local_shm_probe {
                    if !request_local_shm {
                        return Err(DisconnectReason::TransportError(
                            "Server initiated local SHM probe without client request.".to_string(),
                        ));
                    }
                    let unix_stream = stream.as_unix_mut().ok_or_else(|| {
                        DisconnectReason::TransportError(
                            "Local SHM probe is only supported on Unix domain sockets.".to_string(),
                        )
                    })?;
                    local_fd::run_client_local_shm_probe(unix_stream).map_err(|err| {
                        DisconnectReason::TransportError(format!(
                            "Local SHM probe failed during client handshake: {err:#}"
                        ))
                    })?
                } else {
                    None
                };

                stream
                    .set_read_timeout(None)
                    .and_then(|()| stream.set_write_timeout(None))
                    .map_err(|err| {
                        DisconnectReason::TransportError(format!(
                            "Failed to clear client handshake timeout: {err}"
                        ))
                    })?;

                let (reader_tx, reader_rx): (
                    channel::SyncSender<(u64, RecvType<RT>)>,
                    Channel<(u64, RecvType<RT>)>,
                ) = channel::sync_channel(CHANNEL_SIZE);
                let (writer_tx, writer_rx) = priority_channel();
                let slot_stream = stream.try_clone().map_err(|err| {
                    DisconnectReason::TransportError(format!(
                        "Failed to clone client socket: {err}"
                    ))
                })?;
                let slot = ConnectionSlot::new_client(
                    ConnectionSender::Single(writer_tx),
                    Some(SessionCloseHandle::ByteStream(slot_stream)),
                );

                {
                    let slot = slot.clone();
                    thread::spawn(move || client_loop(stream, reader_tx, writer_rx, slot));
                }

                Ok(Self {
                    read_handle: Some(reader_rx),
                    slot,
                    server_shutdown: None,
                    local_fd_channel,
                    local_endpoint: None,
                    transport_kind,
                    used_0rtt: false,
                })
            },
            TransportConnection::MultiStream(mut multi) => {
                multi
                    .primary
                    .read
                    .set_read_timeout(Some(CLIENT_HANDSHAKE_TIMEOUT))
                    .and_then(|()| {
                        multi
                            .primary
                            .write
                            .set_write_timeout(Some(CLIENT_HANDSHAKE_TIMEOUT))
                    })
                    .map_err(|err| {
                        multi
                            .close_handle
                            .close(MULTI_STREAM_CLOSE_NORMAL, b"timeout config error");
                        DisconnectReason::TransportError(format!(
                            "Failed to configure multi-stream client handshake timeout: {err}"
                        ))
                    })?;

                if !handshake_already_written {
                    multi
                        .primary
                        .write
                        .write_all(&handshake_bytes)
                        .and_then(|()| multi.primary.write.flush())
                        .map_err(|err| {
                            multi
                                .close_handle
                                .close(MULTI_STREAM_CLOSE_NORMAL, b"handshake write error");
                            DisconnectReason::TransportError(format!(
                                "Failed to send client handshake to wprsd: {err:#}"
                            ))
                        })?;
                }

                let mut deadline_reader = DeadlineReader::new(
                    &mut multi.primary.read,
                    Instant::now() + CLIENT_HANDSHAKE_TIMEOUT,
                );
                let reply = ServerHandshake::read_from(&mut deadline_reader).map_err(|err| {
                    multi
                        .close_handle
                        .close(MULTI_STREAM_CLOSE_NORMAL, b"handshake read error");
                    DisconnectReason::TransportError(format!(
                        "Failed to read server handshake from wprsd: {err:#}"
                    ))
                })?;
                match reply.status {
                    HandshakeStatus::Accepted => {
                        if reply.server_version != client_version {
                            multi
                                .close_handle
                                .close(MULTI_STREAM_CLOSE_NORMAL, b"version mismatch");
                            return Err(DisconnectReason::VersionMismatch {
                                client_version: client_version.to_string(),
                                server_version: reply.server_version,
                            });
                        }
                    },
                    HandshakeStatus::AlreadyConnected => {
                        multi
                            .close_handle
                            .close(MULTI_STREAM_CLOSE_NORMAL, b"already connected");
                        return Err(DisconnectReason::AlreadyConnected);
                    },
                    HandshakeStatus::VersionMismatch => {
                        multi
                            .close_handle
                            .close(MULTI_STREAM_CLOSE_NORMAL, b"version mismatch");
                        return Err(DisconnectReason::VersionMismatch {
                            client_version: client_version.to_string(),
                            server_version: reply.server_version,
                        });
                    },
                }

                if reply.local_shm_probe {
                    multi
                        .close_handle
                        .close(MULTI_STREAM_CLOSE_NORMAL, b"invalid local_shm probe");
                    return Err(DisconnectReason::TransportError(
                        "Server initiated local SHM probe on a multi-stream transport.".to_string(),
                    ));
                }

                multi
                    .primary
                    .read
                    .set_read_timeout(None)
                    .and_then(|()| multi.primary.write.set_write_timeout(None))
                    .map_err(|err| {
                        multi
                            .close_handle
                            .close(MULTI_STREAM_CLOSE_NORMAL, b"timeout reset error");
                        DisconnectReason::TransportError(format!(
                            "Failed to clear client handshake timeout: {err}"
                        ))
                    })?;

                let (reader_tx, reader_rx): (
                    channel::SyncSender<(u64, RecvType<RT>)>,
                    Channel<(u64, RecvType<RT>)>,
                ) = channel::sync_channel(CHANNEL_SIZE);
                let (primary_tx, primary_rx) = priority_channel();
                let (interactive_tx, interactive_rx) = priority_channel();
                let (bulk_tx, bulk_rx) = priority_channel();
                let slot = ConnectionSlot::new_client(
                    ConnectionSender::Multi {
                        primary: primary_tx,
                        interactive: interactive_tx,
                        bulk: bulk_tx,
                    },
                    Some(SessionCloseHandle::MultiStream(Arc::clone(
                        &multi.close_handle,
                    ))),
                );

                {
                    let slot = slot.clone();
                    thread::spawn(move || {
                        client_loop_multi(
                            multi,
                            reader_tx,
                            primary_rx,
                            interactive_rx,
                            bulk_rx,
                            slot,
                        );
                    });
                }

                Ok(Self {
                    read_handle: Some(reader_rx),
                    slot,
                    server_shutdown: None,
                    local_fd_channel: None,
                    local_endpoint: None,
                    transport_kind,
                    used_0rtt,
                })
            },
        }
    }

    /// Returns the actual bound listening endpoint for a server [`Serializer`],
    /// if available.
    pub fn local_endpoint(&self) -> Option<&TransportEndpoint> {
        self.local_endpoint.as_ref()
    }

    /// Samples transport-layer link metrics from the active connection (such as
    /// Linux `TCP_INFO` on direct non-loopback TCP streams or QUIC `PathStats`
    /// on the selected path), or `None` when disconnected or unavailable.
    pub fn poll_transport_link_stats(&self) -> Option<TransportLinkStats> {
        self.slot.poll_transport_link_stats()
    }

    /// Returns the short transport kind label (for example `unix`, `tcp`,
    /// `vsock`, or `quic`) for this serializer, if connected or bound.
    #[inline]
    pub const fn transport_kind(&self) -> Option<&'static str> {
        self.transport_kind
    }

    /// Returns `true` if this client connection completed a 0-RTT handshake.
    #[inline]
    pub const fn used_0rtt(&self) -> bool {
        self.used_0rtt
    }

    /// Takes the dedicated non-blocking `SOCK_SEQPACKET` descriptor side-channel
    /// established by the same-kernel `SCM_RIGHTS` handshake probe, if any.
    pub fn take_local_fd_channel(&mut self) -> Option<OwnedFd> {
        self.local_fd_channel.take()
    }

    // TODO: https://github.com/rust-lang/rfcs/issues/1215 - Ideally this would
    // return an &mut, but we can't afford to tie up the entire serializer for,
    // well, ever. Change this to return an &mut once rust supports partial
    // borrowing of struct fields.
    pub fn reader(&mut self) -> Option<Channel<(u64, RecvType<RT>)>> {
        self.read_handle.take()
    }

    pub fn writer(&self) -> SerializerWriter<ST> {
        SerializerWriter(self.slot.clone())
    }

    /// Updates the WAN-only token-bucket slice pacing rate in bits/s (`0`
    /// bypasses pacing completely with zero extra delay or locks).
    #[inline]
    pub fn set_pacing_bps(&self, bps: u64) {
        self.slot.pacing_bps.store(bps, Ordering::Relaxed);
    }

    /// Takes any intentional WAN pacing delay and the end timestamp of the last
    /// pacing sleep recorded while sending `frame_seq` (`None` on unpaced
    /// LAN/localhost paths).
    #[inline]
    pub fn take_frame_pacing_delay(&self, frame_seq: u64) -> Option<(Duration, Instant)> {
        self.slot.pacing_delays.take(frame_seq)
    }

    /// Takes the receive-completion timestamp slot recorded by `read_loop` for
    /// `frame_seq`, if available.
    #[inline]
    pub fn take_frame_recv_timestamp(&self, frame_seq: u64) -> Option<Arc<AtomicU64>> {
        self.slot.recv_timestamps.take(frame_seq)
    }

    pub fn other_end_connected(&self) -> bool {
        self.slot.is_connected()
    }

    pub fn activate_connection(&mut self, conn_id: u64) -> bool {
        self.slot.activate_connection(conn_id)
    }

    pub fn is_active_connection(&self, conn_id: u64) -> bool {
        self.slot.is_active_connection(conn_id)
    }
    pub fn disconnect_active_connection(&self) -> bool {
        self.slot.disconnect_active()
    }

    pub fn disconnect_with_reason(&self, reason: DisconnectReason) -> bool {
        self.slot.disconnect_active_with_reason(reason)
    }

    pub fn disconnect_reason(&self) -> Option<DisconnectReason> {
        self.slot.disconnect_reason()
    }
}

/// Connects a `wprsc` [`Serializer`] to `endpoint`, falling back once to
/// `fallback_endpoint` when `endpoint` is QUIC and fails with a transport error
/// (for example when UDP is blocked by a firewall).
///
/// Handshake rejections (`AlreadyConnected`, `VersionMismatch`, `Displaced`)
/// are never masked by fallback. Returns the connected [`Serializer`] together
/// with the active [`TransportEndpoint`] that succeeded.
#[cfg(not(target_arch = "wasm32"))]
pub fn connect_client_with_fallback(
    endpoint: &TransportEndpoint,
    fallback_endpoint: Option<&TransportEndpoint>,
    transport_options: TransportConnectOptions,
    quic_dialer: Option<&Arc<dyn MultiStreamDialer>>,
    connect_options: ClientConnectOptions,
) -> std::result::Result<(Serializer<Event, Request>, TransportEndpoint), DisconnectReason> {
    match Serializer::new_client_at_endpoint_with_dialer(
        endpoint,
        transport_options,
        quic_dialer,
        connect_options.clone(),
    ) {
        Ok(serializer) => Ok((serializer, endpoint.clone())),
        Err(reason @ DisconnectReason::TransportError(_)) if endpoint.is_quic() => {
            let Some(fallback) = fallback_endpoint else {
                return Err(reason);
            };
            warn!(
                quic_endpoint = %endpoint,
                fallback_endpoint = %fallback,
                %reason,
                "Initial QUIC connection failed; falling back to secondary transport.",
            );
            let serializer =
                Serializer::new_client_at_endpoint(fallback, transport_options, connect_options)?;
            Ok((serializer, fallback.clone()))
        },
        Err(reason) => Err(reason),
    }
}

#[cfg(all(not(target_arch = "wasm32"), any(test, feature = "test-support")))]
impl<ST, RT> Serializer<ST, RT>
where
    ST: Serializable,
    ST::Archived: Deserialize<ST, HighDeserializer<RancorError>>
        + for<'a> bytecheck::CheckBytes<HighValidator<'a, RancorError>>,
    RT: Serializable,
    RT::Archived: Deserialize<RT, HighDeserializer<RancorError>>
        + for<'a> bytecheck::CheckBytes<HighValidator<'a, RancorError>>,
{
    pub fn new_test_server() -> Self {
        Self {
            read_handle: None,
            slot: ConnectionSlot::new_server(),
            server_shutdown: None,
            local_fd_channel: None,
            local_endpoint: None,
            transport_kind: None,
            used_0rtt: false,
        }
    }

    pub fn new_test_client() -> (Self, PriorityReceiver<SendType<ST>>) {
        let (tx, rx) = priority_channel();
        (
            Self {
                read_handle: None,
                slot: ConnectionSlot::new_client(ConnectionSender::Single(tx), None),
                server_shutdown: None,
                local_fd_channel: None,
                local_endpoint: None,
                transport_kind: None,
                used_0rtt: false,
            },
            rx,
        )
    }

    pub fn new_test_client_with_reader() -> (
        Self,
        PriorityReceiver<SendType<ST>>,
        channel::SyncSender<(u64, RecvType<RT>)>,
    ) {
        let (tx, rx) = priority_channel();
        let (read_tx, read_rx) = channel::sync_channel(CHANNEL_SIZE);
        (
            Self {
                read_handle: Some(read_rx),
                slot: ConnectionSlot::new_client(ConnectionSender::Single(tx), None),
                server_shutdown: None,
                local_endpoint: None,
                local_fd_channel: None,
                transport_kind: None,
                used_0rtt: false,
            },
            rx,
            read_tx,
        )
    }

    pub fn connect_test_client(&mut self) -> (u64, PriorityReceiver<SendType<ST>>) {
        let (tx, rx) = priority_channel();
        let conn_id = self
            .slot
            .begin_connection(ConnectionSender::Single(tx), None);
        (conn_id, rx)
    }

    pub fn disconnect_test_client(&mut self, conn_id: u64) {
        self.slot.end_connection(conn_id);
    }
}

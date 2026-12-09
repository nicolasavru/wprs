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
use std::mem;
#[cfg(not(target_arch = "wasm32"))]
use std::net::Shutdown;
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
use rkyv::rancor::Error as RancorError;
use rkyv::ser::allocator::ArenaHandle;
use rkyv::util::AlignedVec;

#[cfg(not(target_arch = "wasm32"))]
use crate::local_fd;
use crate::prelude::*;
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
use crate::transport::TransportConnection;
#[cfg(not(target_arch = "wasm32"))]
use crate::transport::TransportEndpoint;
use crate::transport::TransportLane;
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
#[cfg(not(loom))]
mod tests;
pub mod wayland;
pub mod xdg_shell;

use framing::CompressedTileStream;
pub use framing::CompressionMode;
use framing::Framed;
pub use framing::JpegQuality;
pub use framing::JpegSubsamp;
#[cfg(not(target_arch = "wasm32"))]
use framing::ObjectCompressor;
#[cfg(not(target_arch = "wasm32"))]
use framing::ObjectDecompressor;
pub use framing::PendingVideoFrame;
use framing::StreamingCompressedTiles;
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
pub use handshake::DisconnectReason;
#[cfg(not(target_arch = "wasm32"))]
use handshake::HandshakeDecision;
pub use handshake::HandshakeStatus;
#[cfg(not(target_arch = "wasm32"))]
use handshake::MAX_CONCURRENT_HANDSHAKES;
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
    /// Process-lifetime 128-bit identity minted once by `wprsd` on startup and
    /// never rotated across reconnects or tile-cache resets.
    pub server_instance_id: [u8; 16],
    /// Persistent 128-bit identity for the remote `wprsd` host/state directory,
    /// preserved across `wprsd` restarts and remote reboots.
    pub remote_host_id: [u8; 16],
    pub tile_cache_session_id: [u8; 16],
    pub tile_cache_resumed: bool,
    /// Whether same-kernel `SCM_RIGHTS` `wl_shm` passthrough is active for this
    /// session.
    pub local_shm: bool,
    /// Video codecs mutually supported by both `wprsd` and the connected
    /// `wprsc` for this session.
    pub supported_video_codecs: Vec<VideoCodec>,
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
    Output(wayland::OutputEvent),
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
    SetCompressionMode(#[rkyv(with = framing::CompressionModeRemote)] CompressionMode),
    /// Enables or disables adaptive hybrid quality step-down and idle lossless
    /// refresh on `wprsd`.
    SetAdaptiveHybrid(bool),
    SetTileCacheConfig(#[rkyv(with = framing::TileCacheConfigRemote)] TileCacheConfig),
    /// Enables or disables opt-in cross-machine file drag-and-drop interception
    /// for this session (disabled by default on `wprsd`).
    SetFileDndEnabled(bool),
    FrameAck {
        seq: u64,
    },
    Heartbeat {
        seq: u64,
    },
    SessionLocked(bool),
    ToplevelIconSizes(Vec<u32>),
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
    /// Notification that the host compositor fired `wl_buffer.release` for a
    /// cached local-passthrough `dmabuf` commit.
    LocalDmabufBufferReleased {
        local_buf_id: u64,
        commit_seq: u64,
    },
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

#[cfg(not(target_arch = "wasm32"))]
const CHANNEL_SIZE: usize = 1024;

/// Maximum number of `High`-priority objects interleaved inside a single
/// `RawBuffer` tile stream. Keeping this strictly below `CHANNEL_SIZE` ensures
/// `read_loop` can never block on `output_channel` while `wprsc`'s main thread
/// is inside `handle_buffer` waiting for the remaining tiles of that frame.
#[cfg(not(target_arch = "wasm32"))]
const MAX_INTERLEAVED_OBJECTS_PER_RAW_BUFFER: usize = CHANNEL_SIZE / 2;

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

/// Outcome of attempting to coalesce a newer queued item into an older
/// back-of-lane item in `PrioritySender`.
#[derive(Debug, Eq, PartialEq)]
pub enum CoalesceOutcome<T> {
    /// `newer` was folded into `self`; any displaced value is returned so the
    /// caller can drop it outside the queue mutex.
    Coalesced(Option<T>),
    /// `newer` could not be coalesced and must remain queued after `self`.
    KeepSeparate(T),
}

pub trait Serializable:
    Debug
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

    /// Attempts to fold `newer` into `self` when both sit back-to-back in the
    /// same outbound priority lane.
    fn try_coalesce(&mut self, newer: Self) -> CoalesceOutcome<Self>
    where
        Self: Sized,
    {
        CoalesceOutcome::KeepSeparate(newer)
    }
}

impl Serializable for Request {
    fn priority(&self) -> OutboundPriority {
        match self {
            Self::HeartbeatAck { .. }
            | Self::CursorImage(wayland::CursorImage {
                status: wayland::CursorImageStatus::Hidden | wayland::CursorImageStatus::Named(_),
                ..
            }) => OutboundPriority::High,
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
            | Self::TextInput(_)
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
        matches!(event.kind, wayland::PointerEventKind::Motion)
            && event.surface_id == first.surface_id
    }) {
        Some(first.surface_id)
    } else {
        None
    }
}

impl Serializable for Event {
    fn priority(&self) -> OutboundPriority {
        match self {
            Self::Selection(wayland::SelectionMessage::Data { .. })
            | Self::Data(wayland::DataEvent::TransferData(..) | wayland::DataEvent::FileDrop(_))
            | Self::LoopbackOpen { .. }
            | Self::LoopbackData { .. }
            | Self::LoopbackClose { .. } => OutboundPriority::Bulk,
            // `wprsc` never sends `RawBuffer`s, so keeping all non-`Data` /
            // non-`TransferData` client->server events in `Normal` gives a
            // single strict-FIFO lane that preempts `Bulk` selection chunks
            // every `<= 64 KiB` without triggering `High`'s tile-interleave
            // atomic/notify path (`High` stays strictly reserved for messages
            // eligible to preempt mid-`RawBuffer` at tile boundaries).
            Self::Output(_)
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
            | Self::SetCompressionMode(_)
            | Self::SetAdaptiveHybrid(_)
            | Self::SetTileCacheConfig(_)
            | Self::SetFileDndEnabled(_)
            | Self::FrameAck { .. }
            | Self::Heartbeat { .. }
            | Self::SessionLocked(_)
            | Self::ToplevelIconSizes(_)
            | Self::ActivationTokenDone { .. }
            | Self::LocalShmSlotReleased { .. }
            | Self::LocalDmabufHostCaps(_)
            | Self::LocalDmabufBufferReleased { .. }
            | Self::OpenUrlResult(_)
            | Self::QueryServerInfo { .. }
            | Self::SetLogLevel { .. } => OutboundPriority::Normal,
        }
    }

    fn transport_lane(&self) -> TransportLane {
        match self {
            Self::Heartbeat { .. }
            | Self::FrameAck { .. }
            | Self::PointerFrame(_)
            | Self::PointerRelativeMotion(_)
            | Self::PointerGesture(_)
            | Self::KeyboardEvent(_)
            | Self::Touch(_)
            | Self::Tablet(_) => TransportLane::Interactive,
            Self::Selection(wayland::SelectionMessage::Data { .. })
            | Self::Data(wayland::DataEvent::TransferData(..) | wayland::DataEvent::FileDrop(_))
            | Self::LoopbackOpen { .. }
            | Self::LoopbackData { .. }
            | Self::LoopbackClose { .. } => TransportLane::Bulk,
            Self::Output(_)
            | Self::PointerConstraint(_)
            | Self::TextInput(_)
            | Self::IdleNotify(_)
            | Self::KeyboardShortcutsInhibit(_)
            | Self::Toplevel(_)
            | Self::Popup(_)
            | Self::Selection(
                wayland::SelectionMessage::Offer { .. } | wayland::SelectionMessage::Read { .. },
            )
            | Self::Data(
                wayland::DataEvent::SourceEvent(_) | wayland::DataEvent::DestinationEvent(_),
            )
            | Self::Surface(_)
            | Self::SetCompressionMode(_)
            | Self::SetAdaptiveHybrid(_)
            | Self::SetTileCacheConfig(_)
            | Self::SetFileDndEnabled(_)
            | Self::SessionLocked(_)
            | Self::ToplevelIconSizes(_)
            | Self::ActivationTokenDone { .. }
            | Self::LocalShmSlotReleased { .. }
            | Self::LocalDmabufHostCaps(_)
            | Self::LocalDmabufBufferReleased { .. }
            | Self::OpenUrlResult(_)
            | Self::QueryServerInfo { .. }
            | Self::SetLogLevel { .. } => TransportLane::Primary,
        }
    }

    fn try_coalesce(&mut self, newer: Self) -> CoalesceOutcome<Self> {
        match (self, newer) {
            (Self::PointerFrame(older_evs), Self::PointerFrame(newer_evs)) => {
                if let (Some(older_sid), Some(newer_sid)) = (
                    single_surface_motion_only(older_evs),
                    single_surface_motion_only(&newer_evs),
                ) && older_sid == newer_sid
                {
                    let replaced = mem::replace(older_evs, newer_evs);
                    CoalesceOutcome::Coalesced(Some(Self::PointerFrame(replaced)))
                } else {
                    CoalesceOutcome::KeepSeparate(Self::PointerFrame(newer_evs))
                }
            },
            (Self::PointerRelativeMotion(older), Self::PointerRelativeMotion(newer)) => {
                if let Some(merged) = older.try_merge(newer) {
                    *older = merged;
                    CoalesceOutcome::Coalesced(None)
                } else {
                    CoalesceOutcome::KeepSeparate(Self::PointerRelativeMotion(newer))
                }
            },
            (_, newer) => CoalesceOutcome::KeepSeparate(newer),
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

/// Serializes a wire protocol object (`Request` or `Event`) into `buf` using `rkyv`.
pub fn serialize_object_into<T>(obj: &T, buf: AlignedVec) -> Result<AlignedVec>
where
    T: Serializable,
{
    rkyv::api::high::to_bytes_in::<_, RancorError>(obj, buf).location(loc!())
}

/// Validates and deserializes a wire protocol object (`Request` or `Event`) from `rkyv` bytes.
pub fn deserialize_object<T>(bytes: &[u8]) -> Result<T>
where
    T: Serializable,
    T::Archived: Deserialize<T, HighDeserializer<RancorError>>
        + for<'a> bytecheck::CheckBytes<HighValidator<'a, RancorError>>,
{
    rkyv::from_bytes(bytes).location(loc!())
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
            Self::RawBuffer(tiles) => {
                write!(f, "RawBuffer([{:?}])", tiles.uncompressed_size())
            },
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
            Self::RawBuffer(stream) => write!(f, "RawBuffer([{:?}])", stream.header),
            Self::VideoFrame(frame) => write!(f, "VideoFrame({frame:?})"),
        }
    }
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, IntoPrimitive, TryFromPrimitive)]
#[repr(u8)]
pub enum MessageType {
    Object,
    RawBuffer,
    VideoFrame,
    Displaced,
}

impl Framed for MessageType {
    fn framed_write<W: Write>(&self, stream: &mut W) -> Result<()> {
        let val: u8 = (*self).into();
        val.framed_write(stream)
    }

    fn framed_read<R: Read>(stream: &mut R) -> Result<Self> {
        Self::try_from(u8::framed_read(stream).location(loc!())?).location(loc!())
    }
}

#[cfg(not(target_arch = "wasm32"))]
trait Coalesce: Sized {
    fn try_coalesce(&mut self, newer: Self) -> CoalesceOutcome<Self> {
        CoalesceOutcome::KeepSeparate(newer)
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl<ST> Coalesce for SendType<ST>
where
    ST: Serializable,
    ST::Archived: Deserialize<ST, HighDeserializer<RancorError>>
        + for<'a> bytecheck::CheckBytes<HighValidator<'a, RancorError>>,
{
    fn try_coalesce(&mut self, newer: Self) -> CoalesceOutcome<Self> {
        match (self, newer) {
            (Self::Object(older), Self::Object(newer)) => match older.try_coalesce(newer) {
                CoalesceOutcome::Coalesced(displaced) => {
                    CoalesceOutcome::Coalesced(displaced.map(Self::Object))
                },
                CoalesceOutcome::KeepSeparate(returned) => {
                    CoalesceOutcome::KeepSeparate(Self::Object(returned))
                },
            },
            (_, newer) => CoalesceOutcome::KeepSeparate(newer),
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
                CoalesceOutcome::Coalesced(displaced) => {
                    drop(state);
                    drop(displaced);
                    return true;
                },
                CoalesceOutcome::KeepSeparate(returned) => {
                    item = returned;
                },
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
    mut item: T,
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
    if let Some(back) = state.bulk.back_mut() {
        match back.try_coalesce(item) {
            CoalesceOutcome::Coalesced(displaced) => {
                drop(state);
                drop(displaced);
                return true;
            },
            CoalesceOutcome::KeepSeparate(returned) => {
                item = returned;
            },
        }
    }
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
        })
    }

    fn begin_connection(
        &self,
        sender: ConnectionSender<T>,
        close_handle: Option<SessionCloseHandle>,
    ) -> u64 {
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
            let obj = RecvType::Object(rkyv::from_bytes(buf).location(loc!())?);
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
                match CompressedTileStream::read_from_stream_with_interleave(
                    &mut stream,
                    |tile_stream| {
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

/// High-water capacity cap for `write_loop`'s reusable rkyv serialization
/// buffer (`256 KiB` retains `<= 64 KiB` clipboard chunks at `128 KiB`
/// power-of-two capacity without reallocating, while dropping oversized buffers
/// so idle RSS does not stay inflated).
#[cfg(not(target_arch = "wasm32"))]
const MAX_RETAINED_SERIALIZE_BUF_BYTES: usize = 256 * 1024;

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
    let buf = rkyv::api::high::to_bytes_in::<_, RancorError>(obj, mem::take(serialize_buf))
        .location(loc!())?;
    let uncompressed_size = buf.len();
    tag.framed_write(stream).location(loc!())?;
    let compressed_size = compressor.write_framed(&buf, stream).location(loc!())?;
    if buf.capacity() <= MAX_RETAINED_SERIALIZE_BUF_BYTES {
        *serialize_buf = buf;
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
fn write_loop<W, ST>(stream: W, input_channel: PriorityReceiver<SendType<ST>>) -> Result<()>
where
    W: Write,
    ST: Serializable,
    ST::Archived: Deserialize<ST, HighDeserializer<RancorError>>
        + for<'a> bytecheck::CheckBytes<HighValidator<'a, RancorError>>,
{
    write_loop_with_displaced_hook(stream, input_channel, |_| {})
}

#[cfg(not(target_arch = "wasm32"))]
fn write_loop_with_displaced_hook<W, ST, F>(
    stream: W,
    input_channel: PriorityReceiver<SendType<ST>>,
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

    let mut compressor = ObjectCompressor::new(1).location(loc!())?;
    let mut serialize_buf = AlignedVec::new();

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
                    &mut compressor,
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
                            &mut compressor,
                            &mut stream,
                        )
                        .location(loc!())?;
                        uncompressed_size += next_uncomp;
                        compressed_size += next_comp;
                        batch_wire_bytes += next_comp + OBJECT_FRAME_OVERHEAD_BYTES;
                    }
                }
                (uncompressed_size, compressed_size)
            },
            SendType::RawBuffer(streaming_tiles) => {
                let uncompressed_size = streaming_tiles.uncompressed_size();
                MessageType::RawBuffer
                    .framed_write(&mut stream)
                    .location(loc!())?;
                let mut interleaved_count = 0usize;
                match streaming_tiles
                    .framed_write_with_interleave(
                        &mut stream,
                        Some(input_channel.high_notify_rx()),
                        |stream| {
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
                                            &mut compressor,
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
                        },
                    )
                    .location(loc!())?
                {
                    TileStreamWriteOutcome::Completed(compressed_size) => {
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
                    &mut compressor,
                )
                .location(loc!())?
                {
                    VideoFrameWaitOutcome::Frame(Some(frame)) => {
                        let wire_bytes = frame.wire_bytes() as usize;
                        MessageType::VideoFrame
                            .framed_write(&mut stream)
                            .location(loc!())?;
                        frame.framed_write(&mut stream).location(loc!())?;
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
    let handshake = match ClientHandshake::read_from(&mut stream) {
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
            remote_client_schema = %handshake.version,
            local_server_schema = %server_version,
            "Rejecting incoming wprsc connection due to incompatible serialization schema hash; ensure both wprsc and wprsd are built from compatible wprs versions.",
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
    let handshake = match ClientHandshake::read_from(&mut conn.primary.read) {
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
                                    local_fd_channel,
                                    supported_video_codecs: handshake.supported_video_codecs,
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
                                let read_thread = thread::spawn(move || {
                                    let exit = read_loop(
                                        conn_id,
                                        read_stream,
                                        read_tx,
                                        Some(&read_cancelled),
                                    );
                                    _ = ended_tx.send(ServerControlMsg::PeerReadEnded { conn_id });
                                    exit
                                });
                                let write_thread = thread::spawn(move || {
                                    let res = write_loop(write_stream, conn_rx);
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
                                    local_fd_channel: None,
                                    supported_video_codecs: handshake.supported_video_codecs,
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
                                        thread::spawn(move || {
                                            let exit = read_loop(
                                                conn_id,
                                                read_half,
                                                read_tx,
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
                                let write_threads = [
                                    thread::spawn(move || {
                                        let res = write_loop_with_displaced_hook(
                                            primary_write,
                                            primary_rx,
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
                                        write_loop(interactive_write, interactive_rx)
                                    }),
                                    thread::spawn(move || write_loop(bulk_write, bulk_rx)),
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

        let read_thread = scope.spawn(move || read_loop(1, read_stream, read_channel_tx, None));
        let write_thread = scope.spawn(move || write_loop(write_stream, write_channel_rx));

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
fn wait_for_multi_stream_read_exit(
    done_rx: &Receiver<TransportLane>,
    close_handle: &dyn MultiStreamClose,
    primary_drain_timeout: Duration,
) {
    let Ok(first_lane) = done_rx.recv() else {
        return;
    };
    if first_lane == TransportLane::Primary
        || close_handle.peer_close_code() == Some(MULTI_STREAM_CLOSE_DISPLACED)
    {
        return;
    }

    let deadline = Instant::now() + primary_drain_timeout;
    loop {
        if close_handle.peer_close_code() == Some(MULTI_STREAM_CLOSE_DISPLACED) {
            return;
        }
        let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
            return;
        };
        match done_rx.recv_timeout(remaining) {
            Ok(TransportLane::Primary)
            | Err(RecvTimeoutError::Timeout | RecvTimeoutError::Disconnected) => return,
            Ok(TransportLane::Interactive | TransportLane::Bulk) => {},
        }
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

        let p_read_tx = read_channel_tx.clone();
        let p_done = done_tx.clone();
        let p_read = conn.primary.read;
        let primary_read_thread = scope.spawn(move || {
            let exit = read_loop(1, p_read, p_read_tx, None);
            _ = p_done.send(TransportLane::Primary);
            exit
        });

        let i_read_tx = read_channel_tx.clone();
        let i_done = done_tx.clone();
        let i_read = conn.interactive.read;
        let interactive_read_thread = scope.spawn(move || {
            let exit = read_loop(1, i_read, i_read_tx, None);
            _ = i_done.send(TransportLane::Interactive);
            exit
        });

        let b_done = done_tx;
        let b_read = conn.bulk.read;
        let bulk_read_thread = scope.spawn(move || {
            let exit = read_loop(1, b_read, read_channel_tx, None);
            _ = b_done.send(TransportLane::Bulk);
            exit
        });

        let primary_write = conn.primary.write;
        let interactive_write = conn.interactive.write;
        let bulk_write = conn.bulk.write;
        let primary_write_thread = scope.spawn(move || write_loop(primary_write, primary_rx));
        let interactive_write_thread =
            scope.spawn(move || write_loop(interactive_write, interactive_rx));
        let bulk_write_thread = scope.spawn(move || write_loop(bulk_write, bulk_rx));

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

        let reason = if peer_displaced
            || close_handle.peer_close_code() == Some(MULTI_STREAM_CLOSE_DISPLACED)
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
        };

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
        allow_insecure_tcp: bool,
        options: ServerOptions,
    ) -> Result<(Self, Option<OwnedSocketPath>)> {
        let (listener, guard) =
            TransportListener::bind(endpoint, allow_insecure_tcp).location(loc!())?;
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
                    transport::enlarge_socket_buffer(&listener);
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
        Self::new_client_at_endpoint(&endpoint, false, options)
    }

    /// Connects a client [`Serializer`] to `endpoint` (`unix://`, `tcp://`,
    /// `vsock://`, or `quic://`) and completes the `wprs` wire handshake.
    pub fn new_client_at_endpoint(
        endpoint: &TransportEndpoint,
        allow_insecure_tcp: bool,
        options: ClientConnectOptions,
    ) -> std::result::Result<Self, DisconnectReason> {
        Self::new_client_at_endpoint_with_dialer(endpoint, allow_insecure_tcp, None, options)
    }

    /// Connects a client [`Serializer`] to `endpoint`, reusing `quic_dialer`
    /// (for 0-RTT TLS session ticket resumption across reconnects) when
    /// `endpoint` uses `quic://`.
    #[instrument(skip(endpoint, quic_dialer), fields(force = options.force, allow_local_shm = options.allow_local_shm, allow_insecure_tcp), level = "debug")]
    pub fn new_client_at_endpoint_with_dialer(
        endpoint: &TransportEndpoint,
        allow_insecure_tcp: bool,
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
            allow_insecure_tcp,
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

                let reply = ServerHandshake::read_from(&mut stream).map_err(|err| {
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

                let reply = ServerHandshake::read_from(&mut multi.primary.read).map_err(|err| {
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

/// Connects `wprsc` to `endpoint`, automatically falling back to
/// `fallback_endpoint` on an initial QUIC transport error (for example when
/// UDP is blocked by a firewall).
///
/// Handshake rejections (`AlreadyConnected`, `VersionMismatch`, `Displaced`)
/// are never masked by fallback. Returns the connected [`Serializer`] together
/// with the active [`TransportEndpoint`] that succeeded.
#[cfg(not(target_arch = "wasm32"))]
pub fn connect_client_with_fallback(
    endpoint: &TransportEndpoint,
    fallback_endpoint: Option<&TransportEndpoint>,
    allow_insecure_tcp: bool,
    quic_dialer: Option<&Arc<dyn MultiStreamDialer>>,
    connect_options: ClientConnectOptions,
) -> std::result::Result<(Serializer<Event, Request>, TransportEndpoint), DisconnectReason> {
    match Serializer::new_client_at_endpoint_with_dialer(
        endpoint,
        allow_insecure_tcp,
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
                Serializer::new_client_at_endpoint(fallback, allow_insecure_tcp, connect_options)?;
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

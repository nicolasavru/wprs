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

use std::collections::VecDeque;
use std::fmt;
use std::fmt::Debug;
use std::io::BufReader;
use std::io::BufWriter;
use std::io::Read;
use std::io::Write;
use std::mem;
use std::net::Shutdown;
use std::os::fd::AsFd;
use std::os::unix::net::UnixListener;
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::process;
use std::str;
use std::sync::Arc;
use std::sync::Condvar;
use std::sync::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use std::thread;
use std::thread::Scope;
use std::thread::ScopedJoinHandle;
use std::time::Duration;
use std::time::Instant;

use calloop::channel;
use calloop::channel::Channel;
use crossbeam_channel::Receiver;
#[cfg(test)]
use crossbeam_channel::RecvTimeoutError;
use crossbeam_channel::Sender;
#[cfg(test)]
use crossbeam_channel::TryRecvError;
use nix::sys::socket;
use nix::sys::socket::sockopt::RcvBuf;
use nix::sys::socket::sockopt::SndBuf;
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
use sysctl::Ctl;
use sysctl::Sysctl;

use crate::prelude::*;
use crate::utils;

pub mod framing;
pub mod geometry;
pub mod tablet;
#[cfg(test)]
mod tests;
pub mod wayland;
pub mod xdg_shell;

use framing::CompressedTileStream;
pub use framing::CompressionMode;
use framing::Framed;
pub use framing::JpegSubsamp;
use framing::ObjectCompressor;
use framing::ObjectDecompressor;
pub use framing::PendingVideoFrame;
use framing::StreamingCompressedTiles;
pub use framing::TileCacheConfig;
use framing::TileStreamMarker;
pub use framing::VideoCodec;
pub use framing::VideoColorSpace;
pub use framing::VideoFrame;

#[derive(Archive, Deserialize, Serialize, Debug, Copy, Clone, Hash, Eq, PartialEq)]
pub struct ClientId(pub u64);

impl ClientId {
    pub(crate) fn next() -> Self {
        static NEXT_CLIENT_ID: AtomicU64 = AtomicU64::new(1);
        let id = NEXT_CLIENT_ID.fetch_add(1, Ordering::Relaxed);
        assert!(id != 0, "ClientId counter overflowed u64");
        Self(id)
    }
}

#[derive(
    Debug, Default, Clone, Eq, PartialEq, Archive, Deserialize, Serialize, serde_derive::Serialize,
)]
pub struct Capabilities {
    pub xwayland: bool,
    /// Video codecs supported by this `wprsd` build.
    pub supported_video_codecs: Vec<VideoCodec>,
}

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
    HeartbeatAck { seq: u64, uplink_congested: bool },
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
    ToplevelIconSizes(Vec<u32>),
    ActivationTokenDone {
        request_id: u64,
        token: Option<String>,
    },
    FrameAck {
        seq: u64,
        queue_depth: u16,
        decode_us: u32,
        client_recv_us: u32,
    },
    Heartbeat {
        seq: u64,
        last_rtt_us: Option<u32>,
    },
    SessionLocked(bool),
    SetCompressionMode(CompressionMode),
    SetTileCacheConfig(TileCacheConfig),
    SetSupportedVideoCodecs(Vec<VideoCodec>),
}

const CHANNEL_SIZE: usize = 1024;

/// Token-bucket burst ceiling (`16 KiB`) for WAN-only slice pacing in
/// `write_loop` (`~12.8 ms` at `10 Mbps`, `~6.4 ms` at `20 Mbps`).
pub(crate) const WAN_PACER_BURST_BYTES: usize = 16 * 1024;

/// Maximum per-slice sleep emitted by [`TokenBucketPacer`] so a transient low
/// rate estimate never wedges `write_loop` across seconds.
const MAX_PACER_WAIT: Duration = Duration::from_secs(1);

/// Maximum number of recent in-flight frame timestamps / pacing delays cached
/// between `read_loop`/`write_loop` and the main event loop.
const MAX_RECENT_FRAME_META: usize = 64;

/// Flag bit stored in `AtomicU64` receive-completion timestamp slots once the
/// reader thread has stamped the low 32-bit wrapping microsecond counter.
const RECV_STAMP_VALID_BIT: u64 = 1u64 << 32;

/// Returns elapsed microseconds (`u64`) since the process-wide monotonic epoch.
#[inline]
pub(crate) fn monotonic_clock_us_u64() -> u64 {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    EPOCH.get_or_init(Instant::now).elapsed().as_micros() as u64
}

/// Returns wrapping elapsed microseconds since a process-wide monotonic epoch.
#[inline]
pub(crate) fn monotonic_clock_us() -> u32 {
    monotonic_clock_us_u64() as u32
}

/// Decodes a stamped wrapping microsecond timestamp from an `AtomicU64` slot,
/// returning `None` if the reader thread has not completed the frame yet.
#[inline]
pub(crate) fn load_recv_timestamp_us(slot: &AtomicU64) -> Option<u32> {
    let raw = slot.load(Ordering::Acquire);
    ((raw & RECV_STAMP_VALID_BIT) != 0).then_some(raw as u32)
}

#[inline]
fn encode_recv_timestamp_us(us: u32) -> u64 {
    u64::from(us) | RECV_STAMP_VALID_BIT
}

/// Bounded map of `frame_seq -> receive-completion timestamp slot` shared
/// between `read_loop` and `wprsc`'s decode pipeline.
#[derive(Default)]
struct FrameRecvTimestamps {
    count: AtomicUsize,
    entries: Mutex<VecDeque<(u64, Arc<AtomicU64>)>>,
}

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
#[derive(Default)]
struct FramePacingDelays {
    count: AtomicUsize,
    entries: Mutex<VecDeque<(u64, Duration, Instant)>>,
}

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
#[derive(Debug, Clone)]
pub(crate) struct TokenBucketPacer {
    tokens_bytes: f64,
    last_refill: Option<Instant>,
    burst_bytes: f64,
}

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

/// Maximum number of `High`-priority objects interleaved inside a single
/// `RawBuffer` tile stream. Keeping this strictly below `CHANNEL_SIZE` ensures
/// `read_loop` can never block on `output_channel` while `wprsc`'s main thread
/// is inside `handle_buffer` waiting for the remaining tiles of that frame.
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

pub trait Serializable:
    Sized
    + Debug
    + Send
    + Archive
    + for<'a> Serialize<HighSerializer<AlignedVec, ArenaHandle<'a>, RancorError>>
    + 'static
{
    fn priority(&self) -> OutboundPriority;

    /// Attempts to coalesce `newer` into `self` in place when both sit
    /// back-to-back in the same outbound priority lane. Returns `Ok(())` if
    /// `newer` was absorbed or `Err(newer)` if `newer` must be queued
    /// separately.
    fn try_coalesce(&mut self, newer: Self) -> std::result::Result<(), Self> {
        Err(newer)
    }
}

impl Serializable for Request {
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
            | Self::Data(wayland::DataRequest::TransferData(..)) => OutboundPriority::Bulk,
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
            | Self::Capabilities(_) => OutboundPriority::Normal,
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
            | Self::Data(wayland::DataEvent::TransferData(..)) => OutboundPriority::Bulk,
            // `wprsc` never sends `RawBuffer`s, so keeping all non-`Data` /
            // non-`TransferData` client->server events in `Normal` gives a
            // single strict-FIFO lane that preempts `Bulk` clipboard chunks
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
            | Self::ToplevelIconSizes(_)
            | Self::ActivationTokenDone { .. }
            | Self::FrameAck { .. }
            | Self::Heartbeat { .. }
            | Self::SessionLocked(_)
            | Self::SetCompressionMode(_)
            | Self::SetTileCacheConfig(_)
            | Self::SetSupportedVideoCodecs(_) => OutboundPriority::Normal,
        }
    }

    fn try_coalesce(&mut self, newer: Self) -> std::result::Result<(), Self> {
        match (self, newer) {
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

fn socket_buffer_limits() -> Result<(usize, usize)> {
    let rmem_max: usize = Ctl::new("net.core.rmem_max")
        .location(loc!())?
        .value_string()
        .location(loc!())?
        .parse()
        .location(loc!())?;
    let wmem_max: usize = Ctl::new("net.core.wmem_max")
        .location(loc!())?
        .value_string()
        .location(loc!())?
        .parse()
        .location(loc!())?;
    Ok((rmem_max, wmem_max))
}

fn enlarge_socket_buffer<F: AsFd>(fd: &F) {
    let (rmem_max, wmem_max) = warn_and_return!(socket_buffer_limits());

    socket::setsockopt(fd, RcvBuf, &rmem_max).warn_and_ignore(loc!());
    socket::setsockopt(fd, SndBuf, &wmem_max).warn_and_ignore(loc!());
}

#[derive(Debug, Clone, Eq, PartialEq)]
struct Version(String);

impl Version {
    fn new() -> Self {
        Self(env!("SERIALIZATION_TREE_HASH").to_string())
    }

    fn compare_and_warn(&self, other: &Self) {
        if self != other {
            warn!(
                "Self version is {:?}, while other version is {:?}. These versions may be incompatible; if you experience bugs (especially hanging or crashes), restart the server.",
                self, other
            );
        }
    }
}

impl Framed for Version {
    fn framed_write<W: Write>(&self, stream: &mut W) -> Result<()> {
        let bytes = self.0.as_bytes();
        bytes.len().framed_write(stream).location(loc!())?;
        stream.write_all(bytes).location(loc!())
    }

    fn framed_read<R: Read>(stream: &mut R) -> Result<Self> {
        let bytes = Vec::<u8>::framed_read(stream).location(loc!())?;
        Ok(Self(String::from_utf8(bytes).location(loc!())?))
    }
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
    Connected,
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
            Self::Connected => write!(f, "Connected"),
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
}

impl Framed for MessageType {
    fn framed_write<W: Write>(&self, stream: &mut W) -> Result<()> {
        u8::from(*self).framed_write(stream)
    }

    fn framed_read<R: Read>(stream: &mut R) -> Result<Self> {
        framing::read_tag(stream, "MessageType").location(loc!())
    }
}

trait Coalesce: Sized {
    fn try_coalesce(&mut self, newer: Self) -> std::result::Result<(), Self> {
        Err(newer)
    }
}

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

#[cfg(test)]
impl Coalesce for &'static str {}

#[cfg(test)]
impl Coalesce for u32 {}

struct PriorityQueueState<T> {
    high: VecDeque<T>,
    normal: VecDeque<T>,
    bulk: VecDeque<T>,
    sender_closed: bool,
    receiver_closed: bool,
}

struct PriorityQueueInner<T> {
    state: Mutex<PriorityQueueState<T>>,
    not_empty: Condvar,
    /// Exact count of queued `High` items, updated under `state` lock and
    /// checked lock-free in `try_recv_high()` at every tile boundary.
    high_len: AtomicUsize,
    /// Exact count of queued items across all lanes, updated under `state` lock
    /// and checked lock-free in `try_recv_if()` before flushing an `Object`
    /// batch.
    queued_len: AtomicUsize,
}

fn peek_next_locked<T>(state: &PriorityQueueState<T>) -> Option<&T> {
    state
        .high
        .front()
        .or_else(|| state.normal.front())
        .or_else(|| state.bulk.front())
}

fn pop_next_locked<T>(
    state: &mut PriorityQueueState<T>,
    high_len: &AtomicUsize,
    queued_len: &AtomicUsize,
) -> Option<T> {
    let item = if let Some(item) = state.high.pop_front() {
        high_len.store(state.high.len(), Ordering::SeqCst);
        item
    } else if let Some(item) = state.normal.pop_front() {
        item
    } else {
        state.bulk.pop_front()?
    };
    queued_len.store(
        state.high.len() + state.normal.len() + state.bulk.len(),
        Ordering::Release,
    );
    Some(item)
}

struct PrioritySender<T> {
    inner: Arc<PriorityQueueInner<T>>,
    high_notify_tx: Sender<()>,
}

impl<T: Coalesce> PrioritySender<T> {
    fn send(&self, priority: OutboundPriority, mut item: T) -> bool {
        let mut state = self.inner.state.lock().unwrap();
        if state.receiver_closed {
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

impl<T> Drop for PrioritySender<T> {
    fn drop(&mut self) {
        let mut state = self.inner.state.lock().unwrap();
        state.sender_closed = true;
        self.inner.not_empty.notify_all();
    }
}

pub(crate) struct PriorityReceiver<T> {
    inner: Arc<PriorityQueueInner<T>>,
    high_notify_rx: Receiver<()>,
}

impl<T> PriorityReceiver<T> {
    fn recv(&self) -> Option<T> {
        let mut state = self.inner.state.lock().unwrap();
        loop {
            if let Some(item) =
                pop_next_locked(&mut state, &self.inner.high_len, &self.inner.queued_len)
            {
                return Some(item);
            }
            if state.sender_closed {
                return None;
            }
            state = self.inner.not_empty.wait(state).unwrap();
        }
    }

    fn try_recv_if<F>(&self, predicate: F) -> Option<T>
    where
        F: FnOnce(&T) -> bool,
    {
        if self.inner.queued_len.load(Ordering::Acquire) == 0 {
            return None;
        }
        let mut state = self.inner.state.lock().unwrap();
        let next = peek_next_locked(&state)?;
        if !predicate(next) {
            return None;
        }
        pop_next_locked(&mut state, &self.inner.high_len, &self.inner.queued_len)
    }

    fn try_recv_high(&self) -> Option<T> {
        if self.inner.high_len.load(Ordering::SeqCst) == 0 {
            return None;
        }
        let mut state = self.inner.state.lock().unwrap();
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

    #[cfg(test)]
    pub(crate) fn empty() -> Self {
        priority_channel().1
    }

    #[cfg(test)]
    pub(crate) fn try_iter(&self) -> impl Iterator<Item = T> + '_ {
        std::iter::from_fn(|| self.try_recv().ok())
    }

    #[cfg(test)]
    pub(crate) fn try_recv(&self) -> std::result::Result<T, TryRecvError> {
        let mut state = self.inner.state.lock().unwrap();
        if let Some(item) =
            pop_next_locked(&mut state, &self.inner.high_len, &self.inner.queued_len)
        {
            return Ok(item);
        }
        if state.sender_closed {
            Err(TryRecvError::Disconnected)
        } else {
            Err(TryRecvError::Empty)
        }
    }

    #[cfg(test)]
    pub(crate) fn recv_timeout(
        &self,
        timeout: Duration,
    ) -> std::result::Result<T, RecvTimeoutError> {
        let deadline = Instant::now() + timeout;
        let mut state = self.inner.state.lock().unwrap();
        loop {
            if let Some(item) =
                pop_next_locked(&mut state, &self.inner.high_len, &self.inner.queued_len)
            {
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
                if let Some(item) =
                    pop_next_locked(&mut state, &self.inner.high_len, &self.inner.queued_len)
                {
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

impl<T> Drop for PriorityReceiver<T> {
    fn drop(&mut self) {
        let mut state = self.inner.state.lock().unwrap();
        state.receiver_closed = true;
    }
}

fn priority_channel<T>() -> (PrioritySender<T>, PriorityReceiver<T>) {
    let inner = Arc::new(PriorityQueueInner {
        state: Mutex::new(PriorityQueueState {
            high: VecDeque::new(),
            normal: VecDeque::new(),
            bulk: VecDeque::new(),
            sender_closed: false,
            receiver_closed: false,
        }),
        not_empty: Condvar::new(),
        high_len: AtomicUsize::new(0),
        queued_len: AtomicUsize::new(0),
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

enum ConnectionSession<T> {
    Disconnected,
    Pending {
        conn_id: u64,
        sender: PrioritySender<T>,
        stream: Option<UnixStream>,
    },
    Active {
        conn_id: u64,
        sender: PrioritySender<T>,
        stream: Option<UnixStream>,
    },
}

struct ConnectionState<T> {
    next_conn_id: u64,
    session: ConnectionSession<T>,
}

struct ConnectionSlot<T> {
    state: Mutex<ConnectionState<T>>,
    pacing_bps: Arc<AtomicU64>,
    pacing_delays: Arc<FramePacingDelays>,
    recv_timestamps: Arc<FrameRecvTimestamps>,
}

impl<T> ConnectionSlot<T> {
    fn new_server() -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(ConnectionState {
                next_conn_id: 0,
                session: ConnectionSession::Disconnected,
            }),
            pacing_bps: Arc::new(AtomicU64::new(0)),
            pacing_delays: Arc::new(FramePacingDelays::default()),
            recv_timestamps: Arc::new(FrameRecvTimestamps::default()),
        })
    }

    fn new_client(sender: PrioritySender<T>, stream: Option<UnixStream>) -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(ConnectionState {
                next_conn_id: 1,
                session: ConnectionSession::Active {
                    conn_id: 1,
                    sender,
                    stream,
                },
            }),
            pacing_bps: Arc::new(AtomicU64::new(0)),
            pacing_delays: Arc::new(FramePacingDelays::default()),
            recv_timestamps: Arc::new(FrameRecvTimestamps::default()),
        })
    }

    fn begin_connection(&self, sender: PrioritySender<T>, stream: Option<UnixStream>) -> u64 {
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
                    stream,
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
        let ConnectionSession::Pending { sender, stream, .. } =
            mem::replace(&mut guard.session, ConnectionSession::Disconnected)
        else {
            unreachable!();
        };
        guard.session = ConnectionSession::Active {
            conn_id,
            sender,
            stream,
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

    fn disconnect_active(&self) -> bool {
        let old_session = {
            let mut guard = self.state.lock().unwrap();
            if !matches!(guard.session, ConnectionSession::Active { .. }) {
                return false;
            }
            mem::replace(&mut guard.session, ConnectionSession::Disconnected)
        };
        if let ConnectionSession::Active {
            stream: Some(stream),
            ..
        } = old_session
        {
            // Ignore ENOTCONN when the peer already closed the socket.
            _ = stream.shutdown(Shutdown::Both);
        }
        true
    }
}

pub struct SerializerWriter<ST>(Arc<ConnectionSlot<SendType<ST>>>)
where
    ST: Serializable,
    ST::Archived: Deserialize<ST, HighDeserializer<RancorError>>
        + for<'a> bytecheck::CheckBytes<HighValidator<'a, RancorError>>;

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
            return sender.send(priority, msg);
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
            return sender.send(priority, msg);
        }
        false
    }

    #[cfg(test)]
    pub(crate) fn new_test_writer() -> (Self, PriorityReceiver<SendType<ST>>) {
        let (tx, rx) = priority_channel();
        (Self(ConnectionSlot::new_client(tx, None)), rx)
    }
}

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

fn read_and_forward_object<R, RT>(
    conn_id: u64,
    stream: &mut R,
    decompressor: &mut ObjectDecompressor,
    output_channel: &channel::SyncSender<(u64, RecvType<RT>)>,
) -> Result<()>
where
    R: Read,
    RT: Serializable,
    RT::Archived: Deserialize<RT, HighDeserializer<RancorError>>
        + for<'a> bytecheck::CheckBytes<HighValidator<'a, RancorError>>,
{
    decompressor
        .read_framed_with(stream, |buf| {
            let obj = RecvType::Object(
                debug_span!("deserialize")
                    .in_scope(|| rkyv::from_bytes(buf))
                    .location(loc!())?,
            );
            debug!("read obj: {obj:?}");
            output_channel
                .send((conn_id, obj))
                // The error type is not Send + Sync, which anyhow requires.
                .map_err(|e| anyhow!("{e}"))
                .location(loc!())?;
            Ok(())
        })
        .location(loc!())
}

fn read_loop<R, RT>(
    conn_id: u64,
    stream: R,
    output_channel: channel::SyncSender<(u64, RecvType<RT>)>,
    recv_timestamps: &FrameRecvTimestamps,
) -> Result<()>
where
    R: Read,
    RT: Serializable,
    RT::Archived: Deserialize<RT, HighDeserializer<RancorError>>
        + for<'a> bytecheck::CheckBytes<HighValidator<'a, RancorError>>,
{
    let mut stream = BufReader::with_capacity(256 * 1024, stream);
    let mut object_decompressor = ObjectDecompressor::new().location(loc!())?;

    Version::new().compare_and_warn(&Version::framed_read(&mut stream).location(loc!())?);

    loop {
        let message_type = MessageType::framed_read(&mut stream).location(loc!())?;
        debug!("read message_type: {:?}", message_type);

        // read_exact blocks waiting for data, so start the span afterward.
        let _span = debug_span!("serializer_read_loop").entered();

        match message_type {
            MessageType::Object => {
                read_and_forward_object(
                    conn_id,
                    &mut stream,
                    &mut object_decompressor,
                    &output_channel,
                )
                .location(loc!())?;
            },
            MessageType::RawBuffer => {
                let recv_done = Arc::new(AtomicU64::new(0));
                let recv_done_complete = Arc::clone(&recv_done);
                CompressedTileStream::read_from_stream_with_interleave_and_complete(
                    &mut stream,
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
                            &mut object_decompressor,
                            &output_channel,
                        )
                    },
                    || {
                        recv_done_complete.store(
                            encode_recv_timestamp_us(monotonic_clock_us()),
                            Ordering::Release,
                        );
                    },
                )
                .location(loc!())?;
            },
            MessageType::VideoFrame => {
                let frame = VideoFrame::framed_read(&mut stream).location(loc!())?;
                recv_timestamps.insert(
                    frame.frame_seq,
                    Arc::new(AtomicU64::new(encode_recv_timestamp_us(
                        monotonic_clock_us(),
                    ))),
                );
                let obj = RecvType::VideoFrame(frame);
                debug!("read obj: {obj:?}");
                output_channel
                    .send((conn_id, obj))
                    .map_err(|e| anyhow!("{e}"))
                    .location(loc!())?;
            },
        }
    }
}

/// High-water capacity cap for `write_loop`'s reusable rkyv serialization
/// buffer (`256 KiB` retains `<= 64 KiB` clipboard chunks at `128 KiB`
/// power-of-two capacity without reallocating, while dropping oversized buffers
/// so idle RSS does not stay inflated).
const MAX_RETAINED_SERIALIZE_BUF_BYTES: usize = 256 * 1024;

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
    if buf.capacity() <= MAX_RETAINED_SERIALIZE_BUF_BYTES {
        *serialize_buf = buf;
    }
    Ok((uncompressed_size, compressed_size))
}

/// Maximum buffered wire bytes of already-queued same-lane `Object`s batched
/// into a single `BufWriter::flush()` call in `write_loop`.
const MAX_BATCHED_OBJECT_BYTES: usize = 64 * 1024;

/// Minimum framing header overhead per serialized `MessageType::Object`
/// (`1 B` `MessageType` + `4 B` uncompressed length + `1 B` compression tag).
const OBJECT_FRAME_OVERHEAD_BYTES: usize = 6;

fn recv_video_frame_or_drain_high<W, ST>(
    frame_rx: &Receiver<Option<VideoFrame>>,
    stream: &mut W,
    input_channel: &PriorityReceiver<SendType<ST>>,
    serialize_buf: &mut AlignedVec,
    compressor: &mut ObjectCompressor,
) -> Result<Option<VideoFrame>>
where
    W: Write,
    ST: Serializable,
    ST::Archived: Deserialize<ST, HighDeserializer<RancorError>>
        + for<'a> bytecheck::CheckBytes<HighValidator<'a, RancorError>>,
{
    let mut high_notify = Some(input_channel.high_notify_rx());
    let mut drain_high = |stream: &mut W| -> Result<bool> {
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
        Ok(wrote_any)
    };
    loop {
        match frame_rx.try_recv() {
            Ok(frame) => return Ok(frame),
            Err(crossbeam_channel::TryRecvError::Disconnected) => return Ok(None),
            Err(crossbeam_channel::TryRecvError::Empty) => {},
        }
        if drain_high(stream).location(loc!())? {
            stream.flush().location(loc!())?;
        }
        let Some(notify_rx) = high_notify else {
            return Ok(frame_rx.recv().ok().flatten());
        };
        match notify_rx.try_recv() {
            Ok(()) | Err(crossbeam_channel::TryRecvError::Empty) => {},
            Err(crossbeam_channel::TryRecvError::Disconnected) => {
                high_notify = None;
                continue;
            },
        }
        if drain_high(stream).location(loc!())? {
            stream.flush().location(loc!())?;
        }
        crossbeam_channel::select! {
            recv(frame_rx) -> res => return Ok(res.ok().flatten()),
            recv(notify_rx) -> notify_res => {
                if notify_res.is_err() {
                    high_notify = None;
                }
                if drain_high(stream).location(loc!())? {
                    stream.flush().location(loc!())?;
                }
            },
        }
    }
}

fn pace_wait_with_high_drain<W, F>(
    wait: Duration,
    high_notify: &mut Option<&Receiver<()>>,
    stream: &mut W,
    drain_high: &mut F,
) -> Result<Duration>
where
    W: Write,
    F: FnMut(&mut W) -> Result<bool>,
{
    let start = Instant::now();
    let deadline = start + wait;
    loop {
        if drain_high(stream).location(loc!())? {
            stream.flush().location(loc!())?;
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
        if drain_high(stream).location(loc!())? {
            stream.flush().location(loc!())?;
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
    Ok(start.elapsed())
}

fn drain_high_objects<W, ST>(
    tag: MessageType,
    input_channel: &PriorityReceiver<SendType<ST>>,
    serialize_buf: &mut AlignedVec,
    compressor: &mut ObjectCompressor,
    stream: &mut W,
) -> Result<bool>
where
    W: Write,
    ST: Serializable,
    ST::Archived: Deserialize<ST, HighDeserializer<RancorError>>
        + for<'a> bytecheck::CheckBytes<HighValidator<'a, RancorError>>,
{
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
    Ok(wrote_any)
}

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
    let (_, wmem_max) = socket_buffer_limits().location(loc!())?;
    let mut stream = BufWriter::with_capacity(
        wmem_max, // match the socket's buffer size
        stream,
    );

    let mut object_compressor = ObjectCompressor::new(1).location(loc!())?;
    let mut serialize_buf = AlignedVec::new();
    let mut pacer = TokenBucketPacer::new(WAN_PACER_BURST_BYTES);

    Version::new().framed_write(&mut stream).location(loc!())?;
    stream.flush().location(loc!())?;

    while let Some(obj) = input_channel.recv() {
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
                            let _ = pace_wait_with_high_drain(
                                wait,
                                &mut notify,
                                &mut stream,
                                &mut drain_high,
                            )
                            .location(loc!())?;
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
                        frame_pacing_delay += pace_wait_with_high_drain(
                            pre_wait,
                            &mut notify,
                            &mut stream,
                            &mut drain_pre,
                        )
                        .location(loc!())?;
                        last_pace_end = Some(Instant::now());
                    }
                } else {
                    pacer.reset();
                }
                MessageType::RawBuffer
                    .framed_write(&mut stream)
                    .location(loc!())?;
                let mut interleaved_count = 0usize;
                let drain_interleaved = |stream: &mut BufWriter<W>| {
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
                    Ok(wrote_any)
                };
                let compressed_size = if initial_rate == 0 {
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
                                    frame_pacing_delay += pace_wait_with_high_drain(
                                        wait,
                                        &mut pace_notify,
                                        stream,
                                        drain_high,
                                    )
                                    .location(loc!())?;
                                    last_pace_end = Some(Instant::now());
                                }
                                Ok(())
                            },
                        )
                        .location(loc!())?
                };
                pacing_delays.record(frame_seq, frame_pacing_delay, last_pace_end);
                (uncompressed_size, compressed_size)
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
                    Some(frame) => {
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
                                frame_pacing_delay += pace_wait_with_high_drain(
                                    pre_wait,
                                    &mut notify,
                                    &mut stream,
                                    &mut drain_pre,
                                )
                                .location(loc!())?;
                                last_pace_end = Some(Instant::now());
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
                                // `16 KiB` slices without emitting objects.
                                if idx + 1 < total_chunks && !wait.is_zero() {
                                    let sleep_start = Instant::now();
                                    thread::sleep(wait);
                                    let sleep_end = Instant::now();
                                    frame_pacing_delay +=
                                        sleep_end.saturating_duration_since(sleep_start);
                                    last_pace_end = Some(sleep_end);
                                }
                            }
                            pacing_delays.record(frame_seq, frame_pacing_delay, last_pace_end);
                        }
                        wire_bytes
                    },
                    None => 0,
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
    Ok(())
}

fn spawn_rw_loops<'scope, ST, RT>(
    scope: &'scope Scope<'scope, '_>,
    conn_id: u64,
    stream: UnixStream,
    read_channel_tx: channel::SyncSender<(u64, RecvType<RT>)>,
    write_channel_rx: PriorityReceiver<SendType<ST>>,
    slot: &'scope ConnectionSlot<SendType<ST>>,
) -> Result<(
    ScopedJoinHandle<'scope, Result<()>>,
    ScopedJoinHandle<'scope, Result<()>>,
)>
where
    ST: Serializable,
    ST::Archived: Deserialize<ST, HighDeserializer<RancorError>>
        + for<'a> bytecheck::CheckBytes<HighValidator<'a, RancorError>>,
    RT: Serializable,
    RT::Archived: Deserialize<RT, HighDeserializer<RancorError>>
        + for<'a> bytecheck::CheckBytes<HighValidator<'a, RancorError>>,
{
    let read_stream = stream.try_clone().location(loc!())?;
    let recv_timestamps = &slot.recv_timestamps;
    let read_thread =
        scope.spawn(move || read_loop(conn_id, read_stream, read_channel_tx, recv_timestamps));

    let write_stream = stream.try_clone().location(loc!())?;
    let pacing_bps = &slot.pacing_bps;
    let pacing_delays = &slot.pacing_delays;
    let write_thread =
        scope.spawn(move || write_loop(write_stream, write_channel_rx, pacing_bps, pacing_delays));

    Ok((read_thread, write_thread))
}

fn accept_loop<ST, RT>(
    listener: UnixListener,
    read_channel_tx: channel::SyncSender<(u64, RecvType<RT>)>,
    slot: Arc<ConnectionSlot<SendType<ST>>>,
) where
    ST: Serializable,
    ST::Archived: Deserialize<ST, HighDeserializer<RancorError>>
        + for<'a> bytecheck::CheckBytes<HighValidator<'a, RancorError>>,
    RT: Serializable,
    RT::Archived: Deserialize<RT, HighDeserializer<RancorError>>
        + for<'a> bytecheck::CheckBytes<HighValidator<'a, RancorError>>,
{
    thread::scope(|scope| {
        loop {
            debug!("waiting for client connection");
            let (stream, _) = listener.accept().unwrap();
            info!("wprs client connected");
            let (conn_tx, conn_rx) = priority_channel();
            let conn_id = slot.begin_connection(conn_tx, stream.try_clone().ok());
            // Notify the server event loop immediately on `accept()` rather than
            // waiting for a client-initiated packet: over `ssh -L`, OpenSSH holds
            // client writes until remote `sshd` connects and confirms the channel,
            // so activating on `accept()` saves a full WAN round-trip on attach.
            if read_channel_tx
                .send((conn_id, RecvType::Connected))
                .is_err()
            {
                slot.end_connection(conn_id);
                break;
            }
            let (read_thread, write_thread) = spawn_rw_loops(
                scope,
                conn_id,
                stream.try_clone().unwrap(),
                read_channel_tx.clone(),
                conn_rx,
                &slot,
            )
            .unwrap();
            let read_thread_result = utils::join_unwrap(read_thread);
            debug!("read thread joined: {read_thread_result:?}");
            slot.end_connection(conn_id);
            // Shut down the socket before joining `write_thread` so a `write_all`
            // or `flush` blocked on a full send buffer wakes immediately with
            // `EPIPE`/`ESHUTDOWN` if the peer stopped reading. Ignore `ENOTCONN`
            // if the peer already closed.
            _ = stream.shutdown(Shutdown::Both);
            let write_thread_result = utils::join_unwrap(write_thread);
            debug!("write thread joined: {write_thread_result:?}");
            if read_channel_tx
                .send((conn_id, RecvType::Disconnected))
                .is_err()
            {
                break;
            }
        }
    });
}

fn client_loop<ST, RT>(
    stream: UnixStream,
    read_channel_tx: channel::SyncSender<(u64, RecvType<RT>)>,
    write_channel_rx: PriorityReceiver<SendType<ST>>,
    slot: Arc<ConnectionSlot<SendType<ST>>>,
    local_disconnect: Arc<AtomicBool>,
) -> Result<()>
where
    ST: Serializable,
    ST::Archived: Deserialize<ST, HighDeserializer<RancorError>>
        + for<'a> bytecheck::CheckBytes<HighValidator<'a, RancorError>>,
    RT: Serializable,
    RT::Archived: Deserialize<RT, HighDeserializer<RancorError>>
        + for<'a> bytecheck::CheckBytes<HighValidator<'a, RancorError>>,
{
    thread::scope(|scope| {
        let shutdown_stream = stream.try_clone().location(loc!())?;
        let (read_thread, write_thread) =
            spawn_rw_loops(scope, 1, stream, read_channel_tx, write_channel_rx, &slot)
                .location(loc!())?;

        // TODO: consider actually look at the error and not printing the reason
        // if was actually just a disconnection and not some other error.
        let result = utils::join_unwrap(read_thread);
        debug!("read thread joined: {:?}", result);
        let is_local_disconnect = local_disconnect.load(Ordering::Acquire);
        slot.end_connection(1);
        _ = shutdown_stream.shutdown(Shutdown::Both);
        let write_result = utils::join_unwrap(write_thread);
        debug!("write thread joined: {:?}", write_result);
        if is_local_disconnect {
            return Ok(());
        }
        eprintln!("server disconnected: {result:?}");
        process::exit(1);
    })
}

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
    slot: Arc<ConnectionSlot<SendType<ST>>>,
    local_disconnect: Arc<AtomicBool>,
}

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
        self.disconnect_active_connection();
    }
}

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
        let listener = utils::bind_user_socket(sock_path).location(loc!())?;
        enlarge_socket_buffer(&listener);

        let (reader_tx, reader_rx): (
            channel::SyncSender<(u64, RecvType<RT>)>,
            Channel<(u64, RecvType<RT>)>,
        ) = channel::sync_channel(CHANNEL_SIZE);
        let slot = ConnectionSlot::new_server();

        {
            let slot = slot.clone();
            thread::spawn(move || accept_loop(listener, reader_tx, slot));
        }

        Ok(Self {
            read_handle: Some(reader_rx),
            slot,
            local_disconnect: Arc::new(AtomicBool::new(false)),
        })
    }

    pub fn new_client<P: AsRef<Path>>(sock_path: P) -> Result<Self> {
        let stream = UnixStream::connect(sock_path).location(loc!())?;
        enlarge_socket_buffer(&stream);
        let client_stream = stream.try_clone().location(loc!())?;

        let (reader_tx, reader_rx): (
            channel::SyncSender<(u64, RecvType<RT>)>,
            Channel<(u64, RecvType<RT>)>,
        ) = channel::sync_channel(CHANNEL_SIZE);
        let (writer_tx, writer_rx) = priority_channel();
        let slot = ConnectionSlot::new_client(writer_tx, Some(client_stream));
        let local_disconnect = Arc::new(AtomicBool::new(false));

        {
            let slot = slot.clone();
            let local_disconnect = local_disconnect.clone();
            thread::spawn(move || {
                client_loop(stream, reader_tx, writer_rx, slot, local_disconnect)
            });
        }

        Ok(Self {
            read_handle: Some(reader_rx),
            slot,
            local_disconnect,
        })
    }

    pub fn disconnect_active_connection(&self) -> bool {
        self.local_disconnect.store(true, Ordering::Release);
        self.slot.disconnect_active()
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
    pub(crate) fn take_frame_recv_timestamp(&self, frame_seq: u64) -> Option<Arc<AtomicU64>> {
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
}

#[cfg(test)]
impl<ST, RT> Serializer<ST, RT>
where
    ST: Serializable,
    ST::Archived: Deserialize<ST, HighDeserializer<RancorError>>
        + for<'a> bytecheck::CheckBytes<HighValidator<'a, RancorError>>,
    RT: Serializable,
    RT::Archived: Deserialize<RT, HighDeserializer<RancorError>>
        + for<'a> bytecheck::CheckBytes<HighValidator<'a, RancorError>>,
{
    pub(crate) fn new_test_server() -> Self {
        Self {
            read_handle: None,
            slot: ConnectionSlot::new_server(),
            local_disconnect: Arc::new(AtomicBool::new(false)),
        }
    }

    pub(crate) fn new_test_client() -> (Self, PriorityReceiver<SendType<ST>>) {
        let (tx, rx) = priority_channel();
        (
            Self {
                read_handle: None,
                slot: ConnectionSlot::new_client(tx, None),
                local_disconnect: Arc::new(AtomicBool::new(false)),
            },
            rx,
        )
    }

    pub(crate) fn connect_test_client(&mut self) -> (u64, PriorityReceiver<SendType<ST>>) {
        let (tx, rx) = priority_channel();
        let conn_id = self.slot.begin_connection(tx, None);
        (conn_id, rx)
    }

    pub(crate) fn disconnect_test_client(&mut self, conn_id: u64) {
        self.slot.end_connection(conn_id);
    }
}

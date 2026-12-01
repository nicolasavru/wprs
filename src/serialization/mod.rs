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
use std::collections::hash_map::DefaultHasher;
use std::fmt;
use std::fmt::Debug;
use std::hash::Hash;
use std::hash::Hasher;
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
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use std::thread;
use std::thread::Scope;
use std::thread::ScopedJoinHandle;
#[cfg(test)]
use std::time::Duration;
#[cfg(test)]
use std::time::Instant;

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
use smithay::reexports::calloop::channel;
use smithay::reexports::calloop::channel::Channel;
use smithay::reexports::wayland_server::Client;
use smithay::reexports::wayland_server::backend;
use sysctl::Ctl;
use sysctl::Sysctl;

use crate::prelude::*;
use crate::utils;

pub mod framing;
pub mod geometry;
pub mod tuple;
pub mod wayland;
pub mod xdg_shell;

use framing::CompressedTileStream;
pub use framing::CompressionMode;
use framing::Framed;
pub use framing::JpegSubsamp;
use framing::ObjectCompressor;
use framing::ObjectDecompressor;
use framing::StreamingCompressedTiles;
use framing::TILE_STREAM_INTERLEAVED_OBJECT;
pub use framing::TileCacheConfig;

#[derive(Archive, Deserialize, Serialize, Debug, Copy, Clone, Hash, Eq, PartialEq)]
pub struct ClientId(pub u64);

impl ClientId {
    pub fn new(client: &Client) -> Self {
        Self(hash(&client.id()))
    }
}

impl From<backend::ClientId> for ClientId {
    fn from(client_id: backend::ClientId) -> Self {
        (&client_id).into()
    }
}

impl From<&backend::ClientId> for ClientId {
    fn from(client_id: &backend::ClientId) -> Self {
        Self(hash(client_id))
    }
}

#[derive(Debug, Clone, Eq, PartialEq, Archive, Deserialize, Serialize, serde_derive::Serialize)]
pub struct Capabilities {
    pub xwayland: bool,
}

// TODO: https://github.com/rust-lang/rfcs/pull/2593 - simplify all the enums.

#[derive(Debug, Clone, PartialEq, Archive, Deserialize, Serialize)]
pub enum Request {
    Surface(wayland::SurfaceRequest),
    CursorImage(wayland::CursorImage),
    Toplevel(xdg_shell::ToplevelRequest),
    Popup(xdg_shell::PopupRequest),
    Data(wayland::DataRequest),
    ClientDisconnected(ClientId),
    Capabilities(Capabilities),
    HeartbeatAck { seq: u64 },
}

#[derive(Debug, Clone, PartialEq, Archive, Deserialize, Serialize)]
pub enum Event {
    Output(wayland::OutputEvent),
    PointerFrame(Vec<wayland::PointerEvent>),
    KeyboardEvent(wayland::KeyboardEvent),
    Toplevel(xdg_shell::ToplevelEvent),
    Popup(xdg_shell::PopupEvent),
    Data(wayland::DataEvent),
    Surface(wayland::SurfaceEvent),
    SetCompressionMode(CompressionMode),
    SetTileCacheConfig(TileCacheConfig),
    FrameAck { seq: u64 },
    Heartbeat { seq: u64 },
}

// TODO: test that object ids with same value from different clients hash
// differently.
pub fn hash<T: Hash>(t: &T) -> u64 {
    let mut s = DefaultHasher::new();
    t.hash(&mut s);
    s.finish()
}

const CHANNEL_SIZE: usize = 1024;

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
    Debug
    + Send
    + Archive
    + for<'a> Serialize<HighSerializer<AlignedVec, ArenaHandle<'a>, RancorError>>
    + 'static
{
    fn priority(&self) -> OutboundPriority;

    /// Returns `true` if `newer` completely supersedes `self` when both sit
    /// back-to-back in the same outbound priority lane.
    fn can_coalesce_with(&self, _newer: &Self) -> bool {
        false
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
            Self::Data(wayland::DataRequest::TransferData(..)) => OutboundPriority::Bulk,
            Self::Surface(_)
            | Self::CursorImage(wayland::CursorImage {
                status: wayland::CursorImageStatus::Surface { .. },
                ..
            })
            | Self::Toplevel(_)
            | Self::Popup(_)
            | Self::Data(
                wayland::DataRequest::SourceRequest(_)
                | wayland::DataRequest::DestinationRequest(_),
            )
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
            Self::Data(wayland::DataEvent::TransferData(..)) => OutboundPriority::Bulk,
            // `wprsc` never sends `RawBuffer`s, so keeping all non-`TransferData`
            // client->server events in `Normal` gives a single strict-FIFO lane
            // that preempts `Bulk` clipboard chunks every `<= 64 KiB` without
            // triggering `High`'s tile-interleave atomic/notify path (`High`
            // stays strictly reserved for messages eligible to preempt
            // mid-`RawBuffer` at tile boundaries).
            Self::Output(_)
            | Self::PointerFrame(_)
            | Self::KeyboardEvent(_)
            | Self::Toplevel(_)
            | Self::Popup(_)
            | Self::Data(
                wayland::DataEvent::SourceEvent(_) | wayland::DataEvent::DestinationEvent(_),
            )
            | Self::Surface(_)
            | Self::SetCompressionMode(_)
            | Self::SetTileCacheConfig(_)
            | Self::FrameAck { .. }
            | Self::Heartbeat { .. } => OutboundPriority::Normal,
        }
    }

    fn can_coalesce_with(&self, newer: &Self) -> bool {
        let (Self::PointerFrame(older_evs), Self::PointerFrame(newer_evs)) = (self, newer) else {
            return false;
        };
        match (
            single_surface_motion_only(older_evs),
            single_surface_motion_only(newer_evs),
        ) {
            (Some(older_sid), Some(newer_sid)) => older_sid == newer_sid,
            _ => false,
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
        self.0.framed_write(stream)
    }

    fn framed_read<R: Read>(stream: &mut R) -> Result<Self> {
        Ok(Self(String::framed_read(stream).location(loc!())?))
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
            Self::RawBuffer(_) => OutboundPriority::Normal,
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
            Self::RawBuffer(stream) => write!(f, "RawBuffer([{:?}])", stream.header),
        }
    }
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, IntoPrimitive, TryFromPrimitive)]
#[repr(u8)]
pub enum MessageType {
    Object,
    RawBuffer,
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

trait Coalesce {
    fn can_coalesce_with(&self, _newer: &Self) -> bool {
        false
    }
}

impl<ST> Coalesce for SendType<ST>
where
    ST: Serializable,
    ST::Archived: Deserialize<ST, HighDeserializer<RancorError>>
        + for<'a> bytecheck::CheckBytes<HighValidator<'a, RancorError>>,
{
    fn can_coalesce_with(&self, newer: &Self) -> bool {
        match (self, newer) {
            (Self::Object(older), Self::Object(newer)) => older.can_coalesce_with(newer),
            _ => false,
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
    fn send(&self, priority: OutboundPriority, item: T) -> bool {
        let mut state = self.inner.state.lock().unwrap();
        if state.receiver_closed {
            return false;
        }
        let lane = match priority {
            OutboundPriority::High => &mut state.high,
            OutboundPriority::Normal => &mut state.normal,
            OutboundPriority::Bulk => &mut state.bulk,
        };
        if let Some(back) = lane.back_mut()
            && back.can_coalesce_with(&item)
        {
            let replaced = mem::replace(back, item);
            drop(state);
            drop(replaced);
            return true;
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
}

impl<T> ConnectionSlot<T> {
    fn new_server() -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(ConnectionState {
                next_conn_id: 0,
                session: ConnectionSession::Disconnected,
            }),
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
        })
    }

    fn begin_connection(&self, sender: PrioritySender<T>, stream: Option<UnixStream>) -> u64 {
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
            let obj = RecvType::Object(rkyv::from_bytes(buf).location(loc!())?);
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
) -> Result<()>
where
    R: Read,
    RT: Serializable,
    RT::Archived: Deserialize<RT, HighDeserializer<RancorError>>
        + for<'a> bytecheck::CheckBytes<HighValidator<'a, RancorError>>,
{
    let mut stream = BufReader::with_capacity(256 * 1024, stream);
    let mut decompressor = ObjectDecompressor::new().location(loc!())?;

    Version::new().compare_and_warn(&Version::framed_read(&mut stream).location(loc!())?);

    loop {
        let message_type = MessageType::framed_read(&mut stream).location(loc!())?;
        debug!("read message_type: {:?}", message_type);

        // read_exact blocks waiting for data, so start the span afterward.
        let _span = debug_span!("serializer_read_loop").entered();

        match message_type {
            MessageType::Object => {
                read_and_forward_object(conn_id, &mut stream, &mut decompressor, &output_channel)
                    .location(loc!())?;
            },
            MessageType::RawBuffer => {
                CompressedTileStream::read_from_stream_with_interleave(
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
                        read_and_forward_object(conn_id, stream, &mut decompressor, &output_channel)
                    },
                )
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
const MAX_BATCHED_OBJECT_BYTES: usize = 64 * 1024;

/// Minimum framing header overhead per serialized `MessageType::Object`
/// (`1 B` `MessageType` + `4 B` uncompressed length + `1 B` compression tag).
const OBJECT_FRAME_OVERHEAD_BYTES: usize = 6;

fn write_loop<W, ST>(stream: W, input_channel: PriorityReceiver<SendType<ST>>) -> Result<()>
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

    let mut compressor = ObjectCompressor::new(1).location(loc!())?;
    let mut serialize_buf = AlignedVec::new();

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
                let compressed_size = streaming_tiles
                    .framed_write_with_interleave(
                        &mut stream,
                        Some(input_channel.high_notify_rx()),
                        |stream| {
                            let mut wrote_any = false;
                            while interleaved_count < MAX_INTERLEAVED_OBJECTS_PER_RAW_BUFFER
                                && let Some(high_msg) = input_channel.try_recv_high()
                            {
                                match high_msg {
                                    SendType::Object(high_obj) => {
                                        write_serialized_object(
                                            TILE_STREAM_INTERLEAVED_OBJECT,
                                            &high_obj,
                                            &mut serialize_buf,
                                            &mut compressor,
                                            stream,
                                        )
                                        .location(loc!())?;
                                        interleaved_count += 1;
                                        wrote_any = true;
                                    },
                                    SendType::RawBuffer(_) => {
                                        unreachable!(
                                            "RawBuffer is always enqueued at Normal priority"
                                        );
                                    },
                                }
                            }
                            Ok(wrote_any)
                        },
                    )
                    .location(loc!())?;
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
    let read_thread = scope.spawn(move || read_loop(conn_id, read_stream, read_channel_tx));

    let write_stream = stream.try_clone().location(loc!())?;
    let write_thread = scope.spawn(move || write_loop(write_stream, write_channel_rx));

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
            let slot_stream = stream.try_clone().ok();
            let conn_id = slot.begin_connection(conn_tx, slot_stream);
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
            spawn_rw_loops(scope, 1, stream, read_channel_tx, write_channel_rx).location(loc!())?;

        // TODO: consider actually look at the error and not printing the reason
        // if was actually just a disconnection and not some other error.
        let result = utils::join_unwrap(read_thread);
        debug!("read thread joined: {:?}", result);
        let local_disconnect = !slot.is_connected();
        slot.end_connection(1);
        _ = shutdown_stream.shutdown(Shutdown::Both);
        let write_result = utils::join_unwrap(write_thread);
        debug!("write thread joined: {:?}", write_result);
        if local_disconnect {
            return Ok(());
        }
        eprintln!("server disconnected: {result:?}");
        process::exit(1);
    })
}

// TODO: can we create a separate thread to handle serialization/deserialization
// for each client? In principle, each client's stream is independent, but what
// about things like setting the cursor? Rather, which client do we associate
// that with? Any client?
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
        })
    }

    pub fn new_client<P: AsRef<Path>>(sock_path: P) -> Result<Self> {
        let stream = UnixStream::connect(sock_path).location(loc!())?;
        enlarge_socket_buffer(&stream);

        let (reader_tx, reader_rx): (
            channel::SyncSender<(u64, RecvType<RT>)>,
            Channel<(u64, RecvType<RT>)>,
        ) = channel::sync_channel(CHANNEL_SIZE);
        let (writer_tx, writer_rx) = priority_channel();
        let slot_stream = stream.try_clone().location(loc!())?;
        let slot = ConnectionSlot::new_client(writer_tx, Some(slot_stream));

        {
            let slot = slot.clone();
            thread::spawn(move || client_loop(stream, reader_tx, writer_rx, slot));
        }

        Ok(Self {
            read_handle: Some(reader_rx),
            slot,
        })
    }

    // TODO: https://github.com/rust-lang/rfcs/issues/1215 - Ideally this would
    // return an &mut, but we can't afford to tie up the entire serializer for,
    // well, ever. Change this to return an &mut once rust supports partial
    // borrowing of struct fields.
    // TODO: rename to receiver.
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
        }
    }

    pub(crate) fn new_test_client() -> (Self, PriorityReceiver<SendType<ST>>) {
        let (tx, rx) = priority_channel();
        (
            Self {
                read_handle: None,
                slot: ConnectionSlot::new_client(tx, None),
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

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use super::*;

    #[test]
    fn test_connection_slot_session_gating() {
        let slot: Arc<ConnectionSlot<SendType<u32>>> = ConnectionSlot::new_server();
        let writer = SerializerWriter(slot.clone());

        // 1. Detached server discards sends and reports disconnected.
        assert!(!slot.is_connected());
        assert!(!slot.is_active_connection(1));
        assert_eq!(writer.active_conn_id(), None);
        assert!(!writer.send(SendType::Object(10)));

        // 2. Pending session keeps `is_connected() == false` and discards pre-activation sends.
        let (tx1, rx1) = priority_channel();
        let c1 = slot.begin_connection(tx1, None);
        assert_eq!(c1, 1);
        assert!(!slot.is_connected());
        assert!(!slot.is_active_connection(c1));
        assert_eq!(writer.active_conn_id(), None);
        assert!(!writer.send(SendType::Object(20)));
        assert_matches!(rx1.try_recv(), Err(TryRecvError::Empty));

        // 3. Ending a pending connection before activation drops sender and rejects late activation.
        slot.end_connection(c1);
        assert_matches!(rx1.try_recv(), Err(TryRecvError::Disconnected));
        assert!(!slot.activate_connection(c1));
        assert!(!slot.is_connected());

        // 4. Activating `c2` delivers messages once and rejects duplicate activation.
        let (tx2, rx2) = priority_channel();
        let c2 = slot.begin_connection(tx2, None);
        assert_eq!(c2, 2);
        assert!(slot.activate_connection(c2));
        assert!(!slot.activate_connection(c2));
        assert!(slot.is_connected());
        assert!(slot.is_active_connection(c2));
        assert_eq!(writer.active_conn_id(), Some(c2));
        assert!(writer.send(SendType::Object(30)));
        assert!(!writer.send_on_connection(c1, SendType::Object(31)));
        assert!(writer.send_on_connection(c2, SendType::Object(32)));
        assert_matches!(rx2.try_recv(), Ok(SendType::Object(30)));
        assert_matches!(rx2.try_recv(), Ok(SendType::Object(32)));

        // 5. Rapid reconnect `c3` immediately closes `rx2`, ignores stale `c2`
        // calls, and buffers nothing until `c3` activates.
        let (tx3, rx3) = priority_channel();
        let c3 = slot.begin_connection(tx3, None);
        assert_eq!(c3, 3);
        assert!(!slot.is_connected());
        assert!(!slot.is_active_connection(c2));
        assert_matches!(rx2.try_recv(), Err(TryRecvError::Disconnected));
        assert!(!writer.send(SendType::Object(40)));
        assert_matches!(rx3.try_recv(), Err(TryRecvError::Empty));
        slot.end_connection(c2);
        assert!(!slot.activate_connection(c2));
        assert!(slot.activate_connection(c3));
        assert!(!slot.is_active_connection(c2));
        slot.end_connection(c2);
        assert!(slot.is_connected());
        assert!(slot.is_active_connection(c3));
        assert!(!writer.send_on_connection(c2, SendType::Object(49)));
        assert!(writer.send(SendType::Object(50)));
        assert_matches!(rx3.try_recv(), Ok(SendType::Object(50)));

        // 6. Ending `c3` drops `tx3` and leaves `writer.send` a safe no-op.
        slot.end_connection(c3);
        assert!(!slot.is_connected());
        assert!(!slot.is_active_connection(c3));
        assert_matches!(rx3.try_recv(), Err(TryRecvError::Disconnected));
        assert!(!writer.send(SendType::Object(60)));

        // 7. Client slot starts active immediately and supports `disconnect_active`.
        let (tx_client, rx_client) = priority_channel();
        let client_slot: Arc<ConnectionSlot<SendType<u32>>> =
            ConnectionSlot::new_client(tx_client, None);
        let client_writer = SerializerWriter(client_slot.clone());
        assert!(client_slot.is_connected());
        assert!(client_slot.is_active_connection(1));
        assert!(!client_slot.is_active_connection(2));
        assert_eq!(client_writer.active_conn_id(), Some(1));
        assert!(client_writer.send(SendType::Object(70)));
        assert_matches!(rx_client.try_recv(), Ok(SendType::Object(70)));
        assert!(client_slot.disconnect_active());
        assert!(!client_slot.disconnect_active());
        assert!(!client_slot.is_connected());
        assert_matches!(rx_client.try_recv(), Err(TryRecvError::Disconnected));
    }

    #[test]
    fn test_frame_ack_and_heartbeat_wire_roundtrip() {
        let requests = vec![
            Request::HeartbeatAck { seq: 0 },
            Request::HeartbeatAck { seq: 42 },
            Request::HeartbeatAck { seq: u64::MAX },
        ];
        let req_bytes = rkyv::to_bytes::<RancorError>(&requests).unwrap();
        let decoded_reqs = rkyv::from_bytes::<Vec<Request>, RancorError>(&req_bytes).unwrap();
        assert_eq!(decoded_reqs, requests);

        let events = vec![
            Event::SetTileCacheConfig(TileCacheConfig::DEFAULT),
            Event::SetTileCacheConfig(TileCacheConfig::DISABLED),
            Event::SetTileCacheConfig(TileCacheConfig::new(64 * 1024 * 1024, 32_768).unwrap()),
            Event::FrameAck { seq: 1 },
            Event::FrameAck { seq: 999_999 },
            Event::Heartbeat { seq: 1 },
            Event::Heartbeat { seq: u64::MAX },
        ];
        let ev_bytes = rkyv::to_bytes::<RancorError>(&events).unwrap();
        let decoded_evs = rkyv::from_bytes::<Vec<Event>, RancorError>(&ev_bytes).unwrap();
        assert_eq!(decoded_evs, events);
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_server_accept_and_reconnect_teardown() {
        let sock_path = std::env::temp_dir().join(format!(
            "wprs_accept_test_{}_{}.sock",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let mut server: Serializer<Request, Event> = Serializer::new_server(&sock_path).unwrap();
        let reader = server.reader().unwrap();

        let mut stream = UnixStream::connect(&sock_path).unwrap();
        stream
            .set_read_timeout(Some(std::time::Duration::from_secs(5)))
            .unwrap();
        let (conn_id, msg) = reader.recv().unwrap();
        assert_eq!(conn_id, 1);
        assert_matches!(msg, RecvType::Connected);
        assert!(server.activate_connection(conn_id));
        assert!(server.other_end_connected());

        // Drain the initial handshake version frame, then exercise server
        // `write_loop` framing + per-message `flush()` (without which this
        // small object stays buffered in `BufWriter` and hits the read
        // timeout).
        assert_eq!(Version::framed_read(&mut stream).unwrap(), Version::new());
        let expected_req = Request::ClientDisconnected(ClientId(7));
        server.writer().send(SendType::Object(expected_req.clone()));
        assert_eq!(
            MessageType::framed_read(&mut stream).unwrap(),
            MessageType::Object
        );
        let mut decompressor = ObjectDecompressor::new().unwrap();
        let mut decoded_req = None;
        decompressor
            .read_framed_with(&mut stream, |buf| {
                decoded_req = Some(rkyv::from_bytes::<Request, RancorError>(buf).location(loc!())?);
                Ok(())
            })
            .unwrap();
        assert_eq!(decoded_req, Some(expected_req));

        // Dropping `stream` ends `read_loop`, so `write_loop` (parked in
        // `recv()`) can only exit when `end_connection` drops the sender;
        // `(1, Disconnected)` followed by `(2, Connected)` arriving below
        // verifies `accept_loop` joined both threads and accepted the reconnect.
        drop(stream);
        let (disc_id, disc_msg) = reader.recv().unwrap();
        assert_eq!(disc_id, 1);
        assert_matches!(disc_msg, RecvType::Disconnected);

        let mut stream2 = UnixStream::connect(&sock_path).unwrap();
        let (conn_id2, msg2) = reader.recv().unwrap();
        assert_eq!(conn_id2, 2);
        assert_matches!(msg2, RecvType::Connected);
        assert!(server.activate_connection(conn_id2));
        assert!(server.other_end_connected());

        // Exercise `read_loop`'s `(conn_id, Object)` path on the reconnect
        // session so passing a stale/wrong `conn_id` to `spawn_rw_loops` fails.
        Version::new().framed_write(&mut stream2).unwrap();
        let expected_event = Event::Surface(wayland::SurfaceEvent {
            surface_id: wayland::WlSurfaceId(11),
            payload: wayland::SurfaceEventPayload::BufferResyncRequested,
        });
        let serialized_event = rkyv::to_bytes::<RancorError>(&expected_event).unwrap();
        MessageType::Object.framed_write(&mut stream2).unwrap();
        let mut compressor = ObjectCompressor::new(1).unwrap();
        compressor
            .write_framed(&serialized_event, &mut stream2)
            .unwrap();
        let (event_conn_id, event_msg) = reader.recv().unwrap();
        assert_eq!(event_conn_id, 2);
        assert_matches!(event_msg, RecvType::Object(ev) if ev == expected_event);

        // Force-disconnecting an active silent peer (`stream2` still open) via
        // `disconnect_active_connection` shuts down the socket so `accept_loop`
        // emits `(2, Disconnected)` and immediately accepts `stream3`.
        assert!(server.disconnect_active_connection());
        assert!(!server.other_end_connected());
        let (disc2_id, disc2_msg) = reader.recv().unwrap();
        assert_eq!(disc2_id, 2);
        assert_matches!(disc2_msg, RecvType::Disconnected);

        let stream3 = UnixStream::connect(&sock_path).unwrap();
        let (conn_id3, msg3) = reader.recv().unwrap();
        assert_eq!(conn_id3, 3);
        assert_matches!(msg3, RecvType::Connected);

        drop(stream2);
        drop(stream3);
        _ = std::fs::remove_file(&sock_path);
    }

    #[test]
    fn test_priority_queue_ordering_fast_path_and_shutdown() {
        let (tx, rx) = priority_channel::<&'static str>();
        assert_eq!(rx.try_recv_high(), None);
        assert_matches!(rx.try_recv(), Err(TryRecvError::Empty));
        assert_matches!(
            rx.recv_timeout(Duration::from_millis(2)),
            Err(RecvTimeoutError::Timeout)
        );

        // Interleave sends across all three lanes; strict High > Normal > Bulk
        // dequeue order and FIFO within each lane must hold.
        assert!(tx.send(OutboundPriority::Bulk, "b1"));
        assert!(tx.send(OutboundPriority::Normal, "n1"));
        assert!(tx.send(OutboundPriority::Bulk, "b2"));
        assert!(tx.send(OutboundPriority::High, "h1"));
        assert!(tx.send(OutboundPriority::Normal, "n2"));
        assert!(tx.send(OutboundPriority::High, "h2"));

        // `try_recv_high` drains only the High lane and returns None once empty
        // (leaving Normal and Bulk untouched and resetting `high_len` to 0).
        assert_eq!(rx.try_recv_high(), Some("h1"));
        assert_eq!(rx.try_recv_high(), Some("h2"));
        assert_eq!(rx.try_recv_high(), None);

        // Queue another High item and verify strict dequeue order.
        assert!(tx.send(OutboundPriority::High, "h3"));
        assert_eq!(rx.try_recv().unwrap(), "h3");
        assert_eq!(rx.try_recv().unwrap(), "n1");
        assert_eq!(rx.try_recv().unwrap(), "n2");
        assert_eq!(rx.try_recv().unwrap(), "b1");
        assert_eq!(rx.try_recv().unwrap(), "b2");
        assert_matches!(rx.try_recv(), Err(TryRecvError::Empty));

        // Blocking `recv()` wakes on send and exits cleanly after sender drops
        // (draining queued items first).
        let (tx2, rx2) = priority_channel::<u32>();
        let producer = thread::spawn(move || {
            thread::sleep(Duration::from_millis(5));
            assert!(tx2.send(OutboundPriority::Normal, 11));
            assert!(tx2.send(OutboundPriority::Bulk, 22));
            drop(tx2);
        });
        assert_eq!(rx2.recv(), Some(11));
        assert_eq!(rx2.recv(), Some(22));
        assert_eq!(rx2.recv(), None);
        assert_matches!(rx2.try_recv(), Err(TryRecvError::Disconnected));
        assert_matches!(
            rx2.recv_timeout(Duration::from_millis(5)),
            Err(RecvTimeoutError::Disconnected)
        );
        producer.join().unwrap();

        // Dropping receiver causes subsequent `send()` calls to return `false`.
        let (tx3, rx3) = priority_channel::<u32>();
        drop(rx3);
        assert!(!tx3.send(OutboundPriority::High, 1));
        assert!(!tx3.send(OutboundPriority::Normal, 2));
        assert!(!tx3.send(OutboundPriority::Bulk, 3));
    }

    #[test]
    fn test_request_and_event_priority_classification() {
        let client_surface = wayland::ClientSurface {
            client: ClientId(1),
            surface: wayland::WlSurfaceId(2),
        };
        assert_eq!(
            Request::HeartbeatAck { seq: 1 }.priority(),
            OutboundPriority::High
        );
        assert_eq!(
            Request::CursorImage(wayland::CursorImage {
                serial: 0,
                seq: 1,
                status: wayland::CursorImageStatus::Hidden,
            })
            .priority(),
            OutboundPriority::High
        );
        assert_eq!(
            Request::CursorImage(wayland::CursorImage {
                serial: 0,
                seq: 2,
                status: wayland::CursorImageStatus::Named("pointer".to_string()),
            })
            .priority(),
            OutboundPriority::High
        );
        assert_eq!(
            Request::CursorImage(wayland::CursorImage {
                serial: 0,
                seq: 3,
                status: wayland::CursorImageStatus::Surface {
                    client_surface,
                    hotspot: (0, 0).into(),
                },
            })
            .priority(),
            OutboundPriority::Normal
        );
        assert_eq!(
            Request::Surface(wayland::SurfaceRequest {
                client: ClientId(1),
                surface: wayland::WlSurfaceId(2),
                payload: wayland::SurfaceRequestPayload::Destroyed,
            })
            .priority(),
            OutboundPriority::Normal
        );
        assert_eq!(
            Request::Toplevel(xdg_shell::ToplevelRequest {
                client: ClientId(1),
                surface: wayland::WlSurfaceId(2),
                payload: xdg_shell::ToplevelRequestPayload::SetMaximized,
            })
            .priority(),
            OutboundPriority::Normal
        );
        assert_eq!(
            Request::Popup(xdg_shell::PopupRequest {
                client: ClientId(1),
                surface: wayland::WlSurfaceId(2),
                payload: xdg_shell::PopupRequestPayload::Destroyed,
            })
            .priority(),
            OutboundPriority::Normal
        );
        assert_eq!(
            Request::ClientDisconnected(ClientId(1)).priority(),
            OutboundPriority::Normal
        );
        assert_eq!(
            Request::Capabilities(Capabilities { xwayland: false }).priority(),
            OutboundPriority::Normal
        );
        assert_eq!(
            Request::Data(wayland::DataRequest::SourceRequest(
                wayland::DataSourceRequest::CancelDrag(1),
            ))
            .priority(),
            OutboundPriority::Normal
        );
        assert_eq!(
            Request::Data(wayland::DataRequest::DestinationRequest(
                wayland::DataDestinationRequest::DnDFinish { offer_id: 1 },
            ))
            .priority(),
            OutboundPriority::Normal
        );
        assert_eq!(
            Request::Data(wayland::DataRequest::TransferData(
                1,
                wayland::DataToTransfer::empty_eof(),
            ))
            .priority(),
            OutboundPriority::Bulk
        );

        let (_tx, rx) = crossbeam_channel::unbounded();
        let raw_buf = SendType::<Request>::RawBuffer(StreamingCompressedTiles {
            header: framing::RawBufferHeader {
                frame_seq: 1,
                client: ClientId(1),
                surface: wayland::WlSurfaceId(2),
                metadata: wayland::BufferMetadata {
                    width: 16,
                    height: 16,
                    stride: 64,
                    format: wayland::BufferFormat::Xrgb8888,
                },
                incremental: false,
                copy_rects: Vec::new(),
                reset_tile_cache: None,
                tile_rects: Vec::new(),
            },
            tiles: rx,
        });
        assert_eq!(raw_buf.priority(), OutboundPriority::Normal);

        assert_eq!(
            Event::Data(wayland::DataEvent::TransferData(
                1,
                wayland::DataToTransfer::empty_eof(),
            ))
            .priority(),
            OutboundPriority::Bulk
        );
        assert_eq!(
            Event::Output(wayland::OutputEvent::Destroy(wayland::OutputInfo {
                id: 1,
                model: String::new(),
                make: String::new(),
                location: (0, 0).into(),
                physical_size: (0, 0).into(),
                subpixel: wayland::Subpixel::Unknown,
                transform: wayland::Transform::Normal,
                scale_factor: 1,
                mode: wayland::Mode {
                    dimensions: (1920, 1080).into(),
                    refresh_rate: 60_000,
                    current: true,
                    preferred: true,
                },
                logical_position: None,
                logical_size: None,
                name: None,
                description: None,
            }))
            .priority(),
            OutboundPriority::Normal
        );
        assert_eq!(
            Event::PointerFrame(Vec::new()).priority(),
            OutboundPriority::Normal
        );
        assert_eq!(
            Event::KeyboardEvent(wayland::KeyboardEvent::Leave { serial: 1 }).priority(),
            OutboundPriority::Normal
        );
        assert_eq!(
            Event::FrameAck { seq: 1 }.priority(),
            OutboundPriority::Normal
        );
        assert_eq!(
            Event::Heartbeat { seq: 1 }.priority(),
            OutboundPriority::Normal
        );
        assert_eq!(
            Event::SetCompressionMode(CompressionMode::Lossless).priority(),
            OutboundPriority::Normal
        );
        assert_eq!(
            Event::SetTileCacheConfig(TileCacheConfig::DISABLED).priority(),
            OutboundPriority::Normal
        );
        assert_eq!(
            Event::Surface(wayland::SurfaceEvent {
                surface_id: wayland::WlSurfaceId(2),
                payload: wayland::SurfaceEventPayload::BufferResyncRequested,
            })
            .priority(),
            OutboundPriority::Normal
        );
        assert_eq!(
            Event::Toplevel(xdg_shell::ToplevelEvent::Close(xdg_shell::ToplevelClose {
                surface_id: wayland::WlSurfaceId(2),
            }))
            .priority(),
            OutboundPriority::Normal
        );
        assert_eq!(
            Event::Popup(xdg_shell::PopupEvent::Done(wayland::WlSurfaceId(2))).priority(),
            OutboundPriority::Normal
        );
        assert_eq!(
            Event::Data(wayland::DataEvent::SourceEvent(
                wayland::DataSourceEvent::DnDFinished { source_id: 1 },
            ))
            .priority(),
            OutboundPriority::Normal
        );
        assert_eq!(
            Event::Data(wayland::DataEvent::DestinationEvent(
                wayland::DataDestinationEvent::DnDLeave { offer_id: 1 },
            ))
            .priority(),
            OutboundPriority::Normal
        );
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_live_write_read_loop_tile_boundary_interleaving() {
        let (write_sock, read_sock) = UnixStream::pair().unwrap();
        read_sock
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let (tx, rx) = priority_channel::<SendType<Request>>();
        let (read_tx, read_rx): (
            channel::SyncSender<(u64, RecvType<Request>)>,
            Channel<(u64, RecvType<Request>)>,
        ) = channel::sync_channel(CHANNEL_SIZE);

        let write_handle = thread::spawn(move || write_loop(write_sock, rx));
        let read_handle = thread::spawn(move || read_loop(1, read_sock, read_tx));

        let tile_rects = vec![
            framing::TileRect {
                x: 0,
                y: 0,
                w: 16,
                h: 16,
            },
            framing::TileRect {
                x: 16,
                y: 0,
                w: 16,
                h: 16,
            },
            framing::TileRect {
                x: 32,
                y: 0,
                w: 16,
                h: 16,
            },
        ];
        let tile0 = framing::CompressedTile {
            tile_idx: 0,
            cache_put: None,
            payload: framing::TilePayload::Leaf(framing::LeafPayload::Solid([10, 20, 30, 0xFF])),
        };
        let tile1 = framing::CompressedTile {
            tile_idx: 1,
            cache_put: None,
            payload: framing::TilePayload::Leaf(framing::LeafPayload::Solid([40, 50, 60, 0xFF])),
        };
        let tile2 = framing::CompressedTile {
            tile_idx: 2,
            cache_put: None,
            payload: framing::TilePayload::Leaf(framing::LeafPayload::Solid([70, 80, 90, 0xFF])),
        };
        let header = framing::RawBufferHeader {
            frame_seq: 9,
            client: ClientId(3),
            surface: wayland::WlSurfaceId(4),
            metadata: wayland::BufferMetadata {
                width: 48,
                height: 16,
                stride: 48 * 4,
                format: wayland::BufferFormat::Xrgb8888,
            },
            incremental: false,
            copy_rects: Vec::new(),
            reset_tile_cache: None,
            tile_rects,
        };

        // Send only tile 0 initially so write_loop blocks waiting for tile 1.
        let (tiles_tx, tiles_rx) = crossbeam_channel::unbounded();
        tiles_tx.send(tile0.clone()).unwrap();
        assert!(tx.send(
            OutboundPriority::Normal,
            SendType::RawBuffer(StreamingCompressedTiles {
                header: header.clone(),
                tiles: tiles_rx,
            }),
        ));

        let (conn_id, first_msg) = read_rx.recv().unwrap();
        assert_eq!(conn_id, 1);
        let tile_stream = match first_msg {
            RecvType::RawBuffer(ts) => ts,
            other => panic!("expected RawBuffer, got {other:?}"),
        };
        assert_eq!(tile_stream.header, header);
        assert_eq!(
            tile_stream
                .tiles
                .recv_timeout(Duration::from_secs(2))
                .unwrap()
                .unwrap(),
            tile0
        );

        // With tile 1 STILL blocked (never sent yet), enqueue Bulk + two High
        // requests. Both High requests MUST arrive on `read_rx` BEFORE tile 1
        // is even sent!
        let bulk_req = Request::Data(wayland::DataRequest::TransferData(
            55,
            wayland::DataToTransfer::final_chunk(b"bulk-after-frame".to_vec()),
        ));
        let high_hb = Request::HeartbeatAck { seq: 77 };
        let high_cursor = Request::CursorImage(wayland::CursorImage {
            serial: 0,
            seq: 1,
            status: wayland::CursorImageStatus::Named("pointer".to_string()),
        });
        assert!(tx.send(bulk_req.priority(), SendType::Object(bulk_req.clone())));
        assert!(tx.send(high_hb.priority(), SendType::Object(high_hb.clone())));
        assert!(tx.send(
            high_cursor.priority(),
            SendType::Object(high_cursor.clone()),
        ));

        let (_, msg_a) = read_rx.recv().unwrap();
        assert_matches!(msg_a, RecvType::Object(req) if req == high_hb);
        let (_, msg_b) = read_rx.recv().unwrap();
        assert_matches!(msg_b, RecvType::Object(req) if req == high_cursor);

        // Now send the remaining two tiles and close the sender; the RawBuffer
        // must complete bit-exact, followed by the Bulk TransferData.
        tiles_tx.send(tile1.clone()).unwrap();
        tiles_tx.send(tile2.clone()).unwrap();
        drop(tiles_tx);

        assert_eq!(
            tile_stream
                .tiles
                .recv_timeout(Duration::from_secs(2))
                .unwrap()
                .unwrap(),
            tile1
        );
        assert_eq!(
            tile_stream
                .tiles
                .recv_timeout(Duration::from_secs(2))
                .unwrap()
                .unwrap(),
            tile2
        );
        assert!(tile_stream.tiles.recv().is_err());

        let (_, msg_c) = read_rx.recv().unwrap();
        assert_matches!(msg_c, RecvType::Object(req) if req == bulk_req);

        drop(tx);
        write_handle.join().unwrap().unwrap();
        // Peer write end closed cleanly -> read_loop returns EOF error and exits.
        assert!(read_handle.join().unwrap().is_err());
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_live_write_read_loop_strict_surface_fifo_ordering() {
        let (write_sock, read_sock) = UnixStream::pair().unwrap();
        read_sock
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let (tx, rx) = priority_channel::<SendType<Request>>();
        let (read_tx, read_rx): (
            channel::SyncSender<(u64, RecvType<Request>)>,
            Channel<(u64, RecvType<Request>)>,
        ) = channel::sync_channel(CHANNEL_SIZE);

        let client = ClientId(7);
        let surface = wayland::WlSurfaceId(11);
        let bulk0 = Request::Data(wayland::DataRequest::TransferData(
            1,
            wayland::DataToTransfer::chunk(b"chunk0".to_vec(), false),
        ));
        let bulk1 = Request::Data(wayland::DataRequest::TransferData(
            1,
            wayland::DataToTransfer::final_chunk(b"chunk1".to_vec()),
        ));
        let surf_destroy_1 = Request::Surface(wayland::SurfaceRequest {
            client,
            surface,
            payload: wayland::SurfaceRequestPayload::Destroyed,
        });
        let cursor_surface = Request::CursorImage(wayland::CursorImage {
            serial: 0,
            seq: 1,
            status: wayland::CursorImageStatus::Surface {
                client_surface: wayland::ClientSurface { client, surface },
                hotspot: (1, 2).into(),
            },
        });
        let toplevel_req = Request::Toplevel(xdg_shell::ToplevelRequest {
            client,
            surface,
            payload: xdg_shell::ToplevelRequestPayload::SetMaximized,
        });
        let client_disc = Request::ClientDisconnected(client);
        let high_ack = Request::HeartbeatAck { seq: 99 };

        let rect = framing::TileRect {
            x: 0,
            y: 0,
            w: 16,
            h: 16,
        };
        let tile = framing::CompressedTile {
            tile_idx: 0,
            cache_put: None,
            payload: framing::TilePayload::Leaf(framing::LeafPayload::Solid([1, 2, 3, 0xFF])),
        };
        let (tiles_tx, tiles_rx) = crossbeam_channel::unbounded();
        tiles_tx.send(tile.clone()).unwrap();
        drop(tiles_tx);
        let raw_buf = SendType::RawBuffer(StreamingCompressedTiles {
            header: framing::RawBufferHeader {
                frame_seq: 1,
                client,
                surface,
                metadata: wayland::BufferMetadata {
                    width: 16,
                    height: 16,
                    stride: 64,
                    format: wayland::BufferFormat::Xrgb8888,
                },
                incremental: false,
                copy_rects: Vec::new(),
                reset_tile_cache: None,
                tile_rects: vec![rect],
            },
            tiles: tiles_rx,
        });

        // Pre-populate all lanes BEFORE spawning `write_loop` so priority
        // arbitration is 100% deterministic.
        assert!(tx.send(bulk0.priority(), SendType::Object(bulk0.clone())));
        assert!(tx.send(
            toplevel_req.priority(),
            SendType::Object(toplevel_req.clone()),
        ));
        assert!(tx.send(raw_buf.priority(), raw_buf));
        assert!(tx.send(
            cursor_surface.priority(),
            SendType::Object(cursor_surface.clone()),
        ));
        assert!(tx.send(
            surf_destroy_1.priority(),
            SendType::Object(surf_destroy_1.clone()),
        ));
        assert!(tx.send(
            client_disc.priority(),
            SendType::Object(client_disc.clone()),
        ));
        assert!(tx.send(bulk1.priority(), SendType::Object(bulk1.clone())));
        assert!(tx.send(high_ack.priority(), SendType::Object(high_ack.clone())));
        drop(tx);

        let write_handle = thread::spawn(move || write_loop(write_sock, rx));
        let read_handle = thread::spawn(move || read_loop(1, read_sock, read_tx));

        // 1. High preempts everything.
        assert_matches!(read_rx.recv().unwrap().1, RecvType::Object(r) if r == high_ack);
        // 2. Normal lane arrives in EXACT FIFO order (Toplevel -> RawBuffer ->
        //    CursorImage(Surface) -> Surface(Destroyed) -> ClientDisconnected).
        assert_matches!(read_rx.recv().unwrap().1, RecvType::Object(r) if r == toplevel_req);
        match read_rx.recv().unwrap().1 {
            RecvType::RawBuffer(ts) => {
                let got: Vec<_> = ts.tiles.into_iter().collect::<Result<Vec<_>>>().unwrap();
                assert_eq!(got, vec![tile]);
            },
            other => panic!("expected RawBuffer, got {other:?}"),
        }
        assert_matches!(read_rx.recv().unwrap().1, RecvType::Object(r) if r == cursor_surface);
        assert_matches!(read_rx.recv().unwrap().1, RecvType::Object(r) if r == surf_destroy_1);
        assert_matches!(read_rx.recv().unwrap().1, RecvType::Object(r) if r == client_disc);
        // 3. Bulk chunks arrive last in EXACT FIFO order.
        assert_matches!(read_rx.recv().unwrap().1, RecvType::Object(r) if r == bulk0);
        assert_matches!(read_rx.recv().unwrap().1, RecvType::Object(r) if r == bulk1);

        write_handle.join().unwrap().unwrap();
        assert!(read_handle.join().unwrap().is_err());
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_live_write_read_loop_event_normal_preempts_bulk_chunks() {
        let (write_sock, read_sock) = UnixStream::pair().unwrap();
        read_sock
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let (tx, rx) = priority_channel::<SendType<Event>>();
        let (read_tx, read_rx): (
            channel::SyncSender<(u64, RecvType<Event>)>,
            Channel<(u64, RecvType<Event>)>,
        ) = channel::sync_channel(CHANNEL_SIZE);

        let bulk0 = Event::Data(wayland::DataEvent::TransferData(
            5,
            wayland::DataToTransfer::chunk(vec![0xAA; wayland::DATA_TRANSFER_CHUNK_BYTES], false),
        ));
        let bulk1 = Event::Data(wayland::DataEvent::TransferData(
            5,
            wayland::DataToTransfer::final_chunk(b"tail".to_vec()),
        ));
        let ptr_ev = Event::PointerFrame(Vec::new());
        let ack_ev = Event::FrameAck { seq: 12 };
        let hb_ev = Event::Heartbeat { seq: 3 };

        assert!(tx.send(bulk0.priority(), SendType::Object(bulk0.clone())));
        assert!(tx.send(bulk1.priority(), SendType::Object(bulk1.clone())));
        assert!(tx.send(ptr_ev.priority(), SendType::Object(ptr_ev.clone())));
        assert!(tx.send(ack_ev.priority(), SendType::Object(ack_ev.clone())));
        assert!(tx.send(hb_ev.priority(), SendType::Object(hb_ev.clone())));
        drop(tx);

        let write_handle = thread::spawn(move || write_loop(write_sock, rx));
        let read_handle = thread::spawn(move || read_loop(1, read_sock, read_tx));

        assert_matches!(read_rx.recv().unwrap().1, RecvType::Object(e) if e == ptr_ev);
        assert_matches!(read_rx.recv().unwrap().1, RecvType::Object(e) if e == ack_ev);
        assert_matches!(read_rx.recv().unwrap().1, RecvType::Object(e) if e == hb_ev);
        assert_matches!(read_rx.recv().unwrap().1, RecvType::Object(e) if e == bulk0);
        assert_matches!(read_rx.recv().unwrap().1, RecvType::Object(e) if e == bulk1);

        write_handle.join().unwrap().unwrap();
        assert!(read_handle.join().unwrap().is_err());
    }

    struct CountingWriter<W> {
        inner: W,
        write_calls: Arc<AtomicUsize>,
    }

    impl<W: Write> Write for CountingWriter<W> {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.write_calls.fetch_add(1, Ordering::Relaxed);
            self.inner.write(buf)
        }

        fn flush(&mut self) -> std::io::Result<()> {
            self.inner.flush()
        }
    }

    #[test]
    fn test_write_serialized_object_reuses_and_shrinks_aligned_vec() {
        let mut serialize_buf = AlignedVec::new();
        let mut comp = ObjectCompressor::new(1).unwrap();
        let mut wire = Vec::new();
        let mut expected = Vec::new();

        // 1. Small objects allocate once and reuse the exact same buffer.
        let first = Event::Heartbeat { seq: 1 };
        write_serialized_object(
            MessageType::Object,
            &first,
            &mut serialize_buf,
            &mut comp,
            &mut wire,
        )
        .unwrap();
        expected.push(first);
        let small_ptr = serialize_buf.as_ptr();
        let small_cap = serialize_buf.capacity();
        assert!(small_cap > 0 && small_cap <= MAX_RETAINED_SERIALIZE_BUF_BYTES);

        for seq in 2..=20u64 {
            let ev = Event::Heartbeat { seq };
            write_serialized_object(
                MessageType::Object,
                &ev,
                &mut serialize_buf,
                &mut comp,
                &mut wire,
            )
            .unwrap();
            expected.push(ev);
            assert_eq!(serialize_buf.as_ptr(), small_ptr);
            assert_eq!(serialize_buf.capacity(), small_cap);
        }

        // 2. Normal <= 64 KiB clipboard chunks grow to <= 256 KiB and reuse
        //    across consecutive chunks without reallocating.
        let chunk_a = Event::Data(wayland::DataEvent::TransferData(
            1,
            wayland::DataToTransfer::chunk(vec![0x5A; wayland::DATA_TRANSFER_CHUNK_BYTES], false),
        ));
        write_serialized_object(
            MessageType::Object,
            &chunk_a,
            &mut serialize_buf,
            &mut comp,
            &mut wire,
        )
        .unwrap();
        expected.push(chunk_a);
        let chunk_ptr = serialize_buf.as_ptr();
        let chunk_cap = serialize_buf.capacity();
        assert!(chunk_cap >= wayland::DATA_TRANSFER_CHUNK_BYTES);
        assert!(chunk_cap <= MAX_RETAINED_SERIALIZE_BUF_BYTES);

        let chunk_b = Event::Data(wayland::DataEvent::TransferData(
            1,
            wayland::DataToTransfer::final_chunk(vec![0x3C; wayland::DATA_TRANSFER_CHUNK_BYTES]),
        ));
        write_serialized_object(
            MessageType::Object,
            &chunk_b,
            &mut serialize_buf,
            &mut comp,
            &mut wire,
        )
        .unwrap();
        expected.push(chunk_b);
        assert_eq!(serialize_buf.as_ptr(), chunk_ptr);
        assert_eq!(serialize_buf.capacity(), chunk_cap);

        // 3. Oversized object (> MAX_RETAINED_SERIALIZE_BUF_BYTES) drops the
        //    oversized allocation so idle capacity returns to <= 64 KiB.
        let oversized = Event::Data(wayland::DataEvent::TransferData(
            2,
            wayland::DataToTransfer::final_chunk(vec![
                0xA5;
                MAX_RETAINED_SERIALIZE_BUF_BYTES + 4096
            ]),
        ));
        write_serialized_object(
            MessageType::Object,
            &oversized,
            &mut serialize_buf,
            &mut comp,
            &mut wire,
        )
        .unwrap();
        expected.push(oversized);
        assert!(serialize_buf.capacity() <= 64 * 1024);

        // 4. Subsequent small object stays small and all objects decode bit-exact.
        let tail = Event::Heartbeat { seq: 99 };
        write_serialized_object(
            MessageType::Object,
            &tail,
            &mut serialize_buf,
            &mut comp,
            &mut wire,
        )
        .unwrap();
        expected.push(tail);
        assert!(serialize_buf.capacity() > 0 && serialize_buf.capacity() <= 64 * 1024);

        let mut cursor = std::io::Cursor::new(&wire);
        let mut decomp = ObjectDecompressor::new().unwrap();
        let mut decoded = Vec::with_capacity(expected.len());
        for _ in 0..expected.len() {
            assert_eq!(
                MessageType::framed_read(&mut cursor).unwrap(),
                MessageType::Object
            );
            let ev = decomp
                .read_framed_with(&mut cursor, |buf| {
                    rkyv::from_bytes::<Event, RancorError>(buf).location(loc!())
                })
                .unwrap();
            decoded.push(ev);
        }
        assert_eq!(decoded, expected);
        assert_eq!(cursor.position() as usize, wire.len());
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_write_loop_zero_delay_batching_and_raw_buffer_boundary() {
        // 1. 10 queued Normal objects flush in a single `write()` syscall, and
        //    subsequent uncontended single objects flush immediately with zero delay.
        {
            let (write_sock, read_sock) = UnixStream::pair().unwrap();
            read_sock
                .set_read_timeout(Some(Duration::from_secs(5)))
                .unwrap();
            let write_calls = Arc::new(AtomicUsize::new(0));
            let counting = CountingWriter {
                inner: write_sock,
                write_calls: write_calls.clone(),
            };
            let (tx, rx) = priority_channel::<SendType<Request>>();
            let (read_tx, read_rx): (
                channel::SyncSender<(u64, RecvType<Request>)>,
                Channel<(u64, RecvType<Request>)>,
            ) = channel::sync_channel(CHANNEL_SIZE);

            let burst: Vec<Request> = (1..=10u64)
                .map(|i| {
                    Request::Toplevel(xdg_shell::ToplevelRequest {
                        client: ClientId(1),
                        surface: wayland::WlSurfaceId(i),
                        payload: xdg_shell::ToplevelRequestPayload::Move(xdg_shell::Move {
                            serial: i as u32,
                        }),
                    })
                })
                .collect();
            for req in &burst {
                assert!(tx.send(req.priority(), SendType::Object(req.clone())));
            }

            let write_handle = thread::spawn(move || write_loop(counting, rx));
            let read_handle = thread::spawn(move || read_loop(1, read_sock, read_tx));

            for expected in &burst {
                assert_matches!(read_rx.recv().unwrap().1, RecvType::Object(r) if r == *expected);
            }
            // 1 write for Version handshake + 1 batched write for all 10 objects.
            assert_eq!(write_calls.load(Ordering::Relaxed), 2);

            // Uncontended single objects flush immediately without waiting for
            // a follow-up message.
            let single1 = Request::HeartbeatAck { seq: 101 };
            assert!(tx.send(single1.priority(), SendType::Object(single1.clone())));
            assert_matches!(read_rx.recv().unwrap().1, RecvType::Object(r) if r == single1);
            assert_eq!(write_calls.load(Ordering::Relaxed), 3);

            let single2 = Request::HeartbeatAck { seq: 102 };
            assert!(tx.send(single2.priority(), SendType::Object(single2.clone())));
            assert_matches!(read_rx.recv().unwrap().1, RecvType::Object(r) if r == single2);
            assert_eq!(write_calls.load(Ordering::Relaxed), 4);

            drop(tx);
            write_handle.join().unwrap().unwrap();
            assert!(read_handle.join().unwrap().is_err());
        }

        // 2. Object -> RawBuffer -> Object stops batching before RawBuffer
        //    without reordering, and respects MAX_BATCHED_OBJECT_BYTES.
        {
            let (write_sock, read_sock) = UnixStream::pair().unwrap();
            read_sock
                .set_read_timeout(Some(Duration::from_secs(5)))
                .unwrap();
            let write_calls = Arc::new(AtomicUsize::new(0));
            let counting = CountingWriter {
                inner: write_sock,
                write_calls: write_calls.clone(),
            };
            let (tx, rx) = priority_channel::<SendType<Request>>();
            let (read_tx, read_rx): (
                channel::SyncSender<(u64, RecvType<Request>)>,
                Channel<(u64, RecvType<Request>)>,
            ) = channel::sync_channel(CHANNEL_SIZE);

            let req = |id: u64| {
                Request::Surface(wayland::SurfaceRequest {
                    client: ClientId(1),
                    surface: wayland::WlSurfaceId(id),
                    payload: wayland::SurfaceRequestPayload::Destroyed,
                })
            };
            let tile = framing::CompressedTile {
                tile_idx: 0,
                cache_put: None,
                payload: framing::TilePayload::Leaf(framing::LeafPayload::Solid([9, 8, 7, 0xFF])),
            };
            let (tiles_tx, tiles_rx) = crossbeam_channel::unbounded();
            tiles_tx.send(tile.clone()).unwrap();
            drop(tiles_tx);
            let raw_buf = SendType::RawBuffer(StreamingCompressedTiles {
                header: framing::RawBufferHeader {
                    frame_seq: 1,
                    client: ClientId(1),
                    surface: wayland::WlSurfaceId(99),
                    metadata: wayland::BufferMetadata {
                        width: 16,
                        height: 16,
                        stride: 64,
                        format: wayland::BufferFormat::Xrgb8888,
                    },
                    incremental: false,
                    copy_rects: Vec::new(),
                    reset_tile_cache: None,
                    tile_rects: vec![framing::TileRect {
                        x: 0,
                        y: 0,
                        w: 16,
                        h: 16,
                    }],
                },
                tiles: tiles_rx,
            });

            assert!(tx.send(OutboundPriority::Normal, SendType::Object(req(1))));
            assert!(tx.send(OutboundPriority::Normal, SendType::Object(req(2))));
            assert!(tx.send(raw_buf.priority(), raw_buf));
            assert!(tx.send(OutboundPriority::Normal, SendType::Object(req(3))));
            assert!(tx.send(OutboundPriority::Normal, SendType::Object(req(4))));
            drop(tx);

            let write_handle = thread::spawn(move || write_loop(counting, rx));
            let read_handle = thread::spawn(move || read_loop(1, read_sock, read_tx));

            assert_matches!(read_rx.recv().unwrap().1, RecvType::Object(r) if r == req(1));
            assert_matches!(read_rx.recv().unwrap().1, RecvType::Object(r) if r == req(2));
            match read_rx.recv().unwrap().1 {
                RecvType::RawBuffer(ts) => {
                    let got: Vec<_> = ts.tiles.into_iter().collect::<Result<Vec<_>>>().unwrap();
                    assert_eq!(got, vec![tile]);
                },
                other => panic!("expected RawBuffer, got {other:?}"),
            }
            assert_matches!(read_rx.recv().unwrap().1, RecvType::Object(r) if r == req(3));
            assert_matches!(read_rx.recv().unwrap().1, RecvType::Object(r) if r == req(4));

            write_handle.join().unwrap().unwrap();
            assert!(read_handle.join().unwrap().is_err());
            // Version (1) + [req(1), req(2)] (1) + RawBuffer header (1) + tile (1)
            // + [req(3), req(4)] (1) = 5 writes total.
            assert_eq!(write_calls.load(Ordering::Relaxed), 5);
        }

        // 3. Non-Bulk object does not batch behind Bulk clipboard chunks, and
        //    Bulk chunks each flush independently; large Normal bursts split
        //    at MAX_BATCHED_OBJECT_BYTES.
        {
            let (write_sock, read_sock) = UnixStream::pair().unwrap();
            read_sock
                .set_read_timeout(Some(Duration::from_secs(5)))
                .unwrap();
            let write_calls = Arc::new(AtomicUsize::new(0));
            let counting = CountingWriter {
                inner: write_sock,
                write_calls: write_calls.clone(),
            };
            let (tx, rx) = priority_channel::<SendType<Event>>();
            let (read_tx, read_rx): (
                channel::SyncSender<(u64, RecvType<Event>)>,
                Channel<(u64, RecvType<Event>)>,
            ) = channel::sync_channel(CHANNEL_SIZE);

            let hb = Event::Heartbeat { seq: 7 };
            let bulk0 = Event::Data(wayland::DataEvent::TransferData(
                1,
                wayland::DataToTransfer::chunk(vec![0x11; 1024], false),
            ));
            let bulk1 = Event::Data(wayland::DataEvent::TransferData(
                1,
                wayland::DataToTransfer::final_chunk(vec![0x22; 1024]),
            ));
            assert!(tx.send(bulk0.priority(), SendType::Object(bulk0.clone())));
            assert!(tx.send(bulk1.priority(), SendType::Object(bulk1.clone())));
            assert!(tx.send(hb.priority(), SendType::Object(hb.clone())));
            drop(tx);

            let write_handle = thread::spawn(move || write_loop(counting, rx));
            let read_handle = thread::spawn(move || read_loop(1, read_sock, read_tx));

            assert_matches!(read_rx.recv().unwrap().1, RecvType::Object(e) if e == hb);
            assert_matches!(read_rx.recv().unwrap().1, RecvType::Object(e) if e == bulk0);
            assert_matches!(read_rx.recv().unwrap().1, RecvType::Object(e) if e == bulk1);

            write_handle.join().unwrap().unwrap();
            assert!(read_handle.join().unwrap().is_err());
            // Version (1) + Heartbeat (1) + bulk0 (1) + bulk1 (1) = 4 writes.
            assert_eq!(write_calls.load(Ordering::Relaxed), 4);
        }

        // 4. Normal burst exceeding MAX_BATCHED_OBJECT_BYTES flushes in chunks
        //    rather than buffering unboundedly.
        {
            let (write_sock, read_sock) = UnixStream::pair().unwrap();
            read_sock
                .set_read_timeout(Some(Duration::from_secs(5)))
                .unwrap();
            let write_calls = Arc::new(AtomicUsize::new(0));
            let counting = CountingWriter {
                inner: write_sock,
                write_calls: write_calls.clone(),
            };
            let (tx, rx) = priority_channel::<SendType<Request>>();
            let (read_tx, read_rx): (
                channel::SyncSender<(u64, RecvType<Request>)>,
                Channel<(u64, RecvType<Request>)>,
            ) = channel::sync_channel(CHANNEL_SIZE);

            // 30 x ~3 KiB uncompressed (raw <= 4096 B) objects = ~90 KiB > 64 KiB cap.
            let mime = "x".repeat(3000);
            let burst: Vec<Request> = (0..30u32)
                .map(|i| {
                    Request::Data(wayland::DataRequest::SourceRequest(
                        wayland::DataSourceRequest::SetSelection(
                            wayland::DataSource::Selection,
                            wayland::SourceMetadata {
                                mime_types: vec![mime.clone()],
                                dnd_actions: i,
                            },
                        ),
                    ))
                })
                .collect();
            for req in &burst {
                assert!(tx.send(req.priority(), SendType::Object(req.clone())));
            }
            drop(tx);

            let write_handle = thread::spawn(move || write_loop(counting, rx));
            let read_handle = thread::spawn(move || read_loop(1, read_sock, read_tx));

            for expected in &burst {
                assert_matches!(read_rx.recv().unwrap().1, RecvType::Object(r) if r == *expected);
            }
            write_handle.join().unwrap().unwrap();
            assert!(read_handle.join().unwrap().is_err());
            let writes = write_calls.load(Ordering::Relaxed);
            // Version (1) + 2 batched flushes = 3 writes (well below 31, and > 2).
            assert_eq!(writes, 3);
        }
    }

    #[test]
    fn test_pointer_motion_coalescing_rules() {
        let s1 = wayland::WlSurfaceId(10);
        let s2 = wayland::WlSurfaceId(20);
        let motion = |surface_id, x: f64, y: f64| wayland::PointerEvent {
            surface_id,
            position: (x, y).into(),
            kind: wayland::PointerEventKind::Motion,
        };
        let motion_frame = |surface_id, x, y| Event::PointerFrame(vec![motion(surface_id, x, y)]);
        let press_frame = |surface_id, x, y, serial| {
            Event::PointerFrame(vec![wayland::PointerEvent {
                surface_id,
                position: (x, y).into(),
                kind: wayland::PointerEventKind::Press {
                    button: 0x110,
                    serial,
                },
            }])
        };
        let release_frame = |surface_id, x, y, serial| {
            Event::PointerFrame(vec![wayland::PointerEvent {
                surface_id,
                position: (x, y).into(),
                kind: wayland::PointerEventKind::Release {
                    button: 0x110,
                    serial,
                },
            }])
        };
        let enter_frame = |surface_id, x, y| {
            Event::PointerFrame(vec![wayland::PointerEvent {
                surface_id,
                position: (x, y).into(),
                kind: wayland::PointerEventKind::Enter { serial: 1 },
            }])
        };
        let leave_frame = |surface_id, x, y| {
            Event::PointerFrame(vec![wayland::PointerEvent {
                surface_id,
                position: (x, y).into(),
                kind: wayland::PointerEventKind::Leave { serial: 2 },
            }])
        };
        let axis_frame = |surface_id, x, y| {
            Event::PointerFrame(vec![wayland::PointerEvent {
                surface_id,
                position: (x, y).into(),
                kind: wayland::PointerEventKind::Axis {
                    horizontal: wayland::AxisScroll {
                        absolute: 0.0,
                        v120: 0,
                        relative_direction: Default::default(),
                        stop: false,
                    },
                    vertical: wayland::AxisScroll {
                        absolute: 15.0,
                        v120: 120,
                        relative_direction: Default::default(),
                        stop: false,
                    },
                    source: None,
                },
            }])
        };

        let drain_all = |rx: &PriorityReceiver<SendType<Event>>| -> Vec<Event> {
            let mut out = Vec::new();
            while let Ok(SendType::Object(ev)) = rx.try_recv() {
                out.push(ev);
            }
            out
        };

        // 1. Consecutive same-surface motion-only frames coalesce to the latest
        //    position while keeping queue depth O(1).
        let (tx, rx) = priority_channel::<SendType<Event>>();
        for i in 1..=50 {
            let ev = motion_frame(s1, f64::from(i), f64::from(i) * 2.0);
            assert!(tx.send(ev.priority(), SendType::Object(ev)));
        }
        assert_eq!(rx.inner.queued_len.load(Ordering::Acquire), 1);
        assert_eq!(drain_all(&rx), vec![motion_frame(s1, 50.0, 100.0)]);

        // Multi-motion older frame coalesces cleanly into a newer single-motion frame.
        let multi_older = Event::PointerFrame(vec![motion(s1, 1.0, 1.0), motion(s1, 2.0, 2.0)]);
        let single_newer = motion_frame(s1, 3.0, 4.0);
        assert!(tx.send(multi_older.priority(), SendType::Object(multi_older)));
        assert!(tx.send(
            single_newer.priority(),
            SendType::Object(single_newer.clone())
        ));
        assert_eq!(drain_all(&rx), vec![single_newer]);

        // 2. Different-surface motion frames (and multi-surface frames) do NOT coalesce.
        let m_s1 = motion_frame(s1, 1.0, 1.0);
        let m_s2 = motion_frame(s2, 2.0, 2.0);
        let multi_surf = Event::PointerFrame(vec![motion(s1, 3.0, 3.0), motion(s2, 4.0, 4.0)]);
        let m_s1_after = motion_frame(s1, 5.0, 5.0);
        for ev in [&m_s1, &m_s2, &multi_surf, &m_s1_after] {
            assert!(tx.send(ev.priority(), SendType::Object(ev.clone())));
        }
        assert_eq!(drain_all(&rx), vec![m_s1, m_s2, multi_surf, m_s1_after]);

        // 3. Motion -> Press -> Motion -> Release preserves exact pre-click and
        //    pre-release coordinates and never drops or merges across buttons.
        for i in 1..=20 {
            let ev = motion_frame(s1, f64::from(i), f64::from(i));
            assert!(tx.send(ev.priority(), SendType::Object(ev)));
        }
        let press = press_frame(s1, 20.0, 20.0, 10);
        assert!(tx.send(press.priority(), SendType::Object(press.clone())));
        for i in 21..=40 {
            let ev = motion_frame(s1, f64::from(i), f64::from(i));
            assert!(tx.send(ev.priority(), SendType::Object(ev)));
        }
        let release = release_frame(s1, 40.0, 40.0, 11);
        assert!(tx.send(release.priority(), SendType::Object(release.clone())));
        assert_eq!(
            drain_all(&rx),
            vec![
                motion_frame(s1, 20.0, 20.0),
                press,
                motion_frame(s1, 40.0, 40.0),
                release,
            ]
        );

        // 4. Enter, Leave, Axis, mixed Enter+Motion, empty PointerFrame, and
        //    intervening KeyboardEvent NEVER coalesce.
        let enter = enter_frame(s1, 1.0, 1.0);
        let m1 = motion_frame(s1, 2.0, 2.0);
        let axis1 = axis_frame(s1, 2.0, 2.0);
        let axis2 = axis_frame(s1, 2.0, 2.0);
        let mixed_enter_motion = Event::PointerFrame(vec![
            wayland::PointerEvent {
                surface_id: s1,
                position: (3.0, 3.0).into(),
                kind: wayland::PointerEventKind::Enter { serial: 3 },
            },
            motion(s1, 3.0, 3.0),
        ]);
        let m2 = motion_frame(s1, 4.0, 4.0);
        let kbd = Event::KeyboardEvent(wayland::KeyboardEvent::Leave { serial: 4 });
        let m3 = motion_frame(s1, 5.0, 5.0);
        let empty = Event::PointerFrame(Vec::new());
        let m4 = motion_frame(s1, 6.0, 6.0);
        let leave = leave_frame(s1, 6.0, 6.0);
        let non_coalescing = vec![
            enter,
            m1,
            axis1,
            axis2,
            mixed_enter_motion,
            m2,
            kbd,
            m3,
            empty,
            m4,
            leave,
        ];
        for ev in &non_coalescing {
            assert!(tx.send(ev.priority(), SendType::Object(ev.clone())));
        }
        assert_eq!(drain_all(&rx), non_coalescing);

        // 5. Request never coalesces.
        let (rtx, rrx) = priority_channel::<SendType<Request>>();
        let hb1 = Request::HeartbeatAck { seq: 1 };
        let hb2 = Request::HeartbeatAck { seq: 1 };
        assert!(rtx.send(hb1.priority(), SendType::Object(hb1.clone())));
        assert!(rtx.send(hb2.priority(), SendType::Object(hb2.clone())));
        assert_matches!(rrx.try_recv(), Ok(SendType::Object(r)) if r == hb1);
        assert_matches!(rrx.try_recv(), Ok(SendType::Object(r)) if r == hb2);
        assert_matches!(rrx.try_recv(), Err(TryRecvError::Empty));
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_live_write_read_loop_pointer_motion_coalescing_and_batching() {
        let (write_sock, read_sock) = UnixStream::pair().unwrap();
        read_sock
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let write_calls = Arc::new(AtomicUsize::new(0));
        let counting = CountingWriter {
            inner: write_sock,
            write_calls: write_calls.clone(),
        };
        let (tx, rx) = priority_channel::<SendType<Event>>();
        let (read_tx, read_rx): (
            channel::SyncSender<(u64, RecvType<Event>)>,
            Channel<(u64, RecvType<Event>)>,
        ) = channel::sync_channel(CHANNEL_SIZE);

        let s1 = wayland::WlSurfaceId(42);
        let motion = |x: f64| {
            Event::PointerFrame(vec![wayland::PointerEvent {
                surface_id: s1,
                position: (x, x * 2.0).into(),
                kind: wayland::PointerEventKind::Motion,
            }])
        };
        let press = Event::PointerFrame(vec![wayland::PointerEvent {
            surface_id: s1,
            position: (20.0, 40.0).into(),
            kind: wayland::PointerEventKind::Press {
                button: 0x110,
                serial: 1,
            },
        }]);
        let release = Event::PointerFrame(vec![wayland::PointerEvent {
            surface_id: s1,
            position: (40.0, 80.0).into(),
            kind: wayland::PointerEventKind::Release {
                button: 0x110,
                serial: 2,
            },
        }]);

        // Pre-populate Motion x 20 + Press + Motion x 20 + Release before
        // spawning write_loop.
        for i in 1..=20 {
            let ev = motion(f64::from(i));
            assert!(tx.send(ev.priority(), SendType::Object(ev)));
        }
        assert!(tx.send(press.priority(), SendType::Object(press.clone())));
        for i in 21..=40 {
            let ev = motion(f64::from(i));
            assert!(tx.send(ev.priority(), SendType::Object(ev)));
        }
        assert!(tx.send(release.priority(), SendType::Object(release.clone())));
        drop(tx);

        let write_handle = thread::spawn(move || write_loop(counting, rx));
        let read_handle = thread::spawn(move || read_loop(1, read_sock, read_tx));

        let expected = [motion(20.0), press, motion(40.0), release];
        for exp in &expected {
            assert_matches!(read_rx.recv().unwrap().1, RecvType::Object(ev) if ev == *exp);
        }

        write_handle.join().unwrap().unwrap();
        assert!(read_handle.join().unwrap().is_err());
        // 1 Version handshake write + 1 batched write for all 4 surviving events!
        assert_eq!(write_calls.load(Ordering::Relaxed), 2);
    }
}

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

use std::fmt;
use std::fmt::Debug;
use std::io::BufReader;
use std::io::BufWriter;
use std::io::Read;
use std::io::Write;
use std::mem;
use std::net::Shutdown;
use std::num::NonZeroUsize;
use std::os::fd::AsFd;
use std::os::unix::net::UnixListener;
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::process;
use std::str;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;
use std::thread;
use std::thread::Scope;
use std::thread::ScopedJoinHandle;

use calloop::channel;
use calloop::channel::Channel;
use crossbeam_channel::Receiver;
use crossbeam_channel::Sender;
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

use crate::arc_slice::ArcSlice;
use crate::prelude::*;
use crate::sharding_compression::CompressedShards;
use crate::sharding_compression::ShardingCompressor;
use crate::sharding_compression::ShardingDecompressor;
use crate::sharding_compression::StreamingCompressedShards;
use crate::utils;

pub mod framing;
pub mod geometry;
pub mod tablet;
#[cfg(test)]
mod tests;
pub mod wayland;
pub mod xdg_shell;

use framing::Framed;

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
    HeartbeatAck { seq: u64 },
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
    },
    Heartbeat {
        seq: u64,
    },
    SessionLocked(bool),
}

const CHANNEL_SIZE: usize = 1024;

pub trait Serializable:
    Debug
    + Send
    + Archive
    + for<'a> Serialize<HighSerializer<AlignedVec, ArenaHandle<'a>, RancorError>>
    + 'static
{
}

impl<T> Serializable for T where
    T: Debug
        + Send
        + Archive
        + for<'a> Serialize<HighSerializer<AlignedVec, ArenaHandle<'a>, RancorError>>
        + 'static
{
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
    RawBuffer {
        frame_seq: u64,
        shards: StreamingCompressedShards,
    },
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
            Self::RawBuffer { frame_seq, shards } => {
                write!(
                    f,
                    "RawBuffer(seq={frame_seq}, [{:?}])",
                    shards.uncompressed_size
                )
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
    RawBuffer { frame_seq: u64, data: Vec<u8> },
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
            Self::RawBuffer { frame_seq, data } => {
                write!(f, "RawBuffer(seq={frame_seq}, [{:?}])", data.len())
            },
        }
    }
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, IntoPrimitive, TryFromPrimitive)]
#[repr(u8)]
pub enum MessageType {
    Object = 0,
    RawBuffer = 1,
}

impl Framed for MessageType {
    fn framed_write<W: Write>(&self, stream: &mut W) -> Result<()> {
        u8::from(*self).framed_write(stream)
    }

    fn framed_read<R: Read>(stream: &mut R) -> Result<Self> {
        framing::read_tag(stream, "MessageType").location(loc!())
    }
}

enum ConnectionSession<T> {
    Disconnected,
    Pending {
        conn_id: u64,
        sender: Sender<T>,
        stream: Option<UnixStream>,
    },
    Active {
        conn_id: u64,
        sender: Sender<T>,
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

    fn new_client(sender: Sender<T>, stream: Option<UnixStream>) -> Arc<Self> {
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

    fn begin_connection(&self, sender: Sender<T>, stream: Option<UnixStream>) -> u64 {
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
            return sender.send(msg).is_ok();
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
            return sender.send(msg).is_ok();
        }
        false
    }

    #[cfg(test)]
    pub(crate) fn new_test_writer() -> (Self, Receiver<SendType<ST>>) {
        let (tx, rx) = crossbeam_channel::unbounded();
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

    // TODO: try tuning this based on the number of cpus the machine has.
    let mut decompressor =
        ShardingDecompressor::new(NonZeroUsize::new(8).unwrap()).location(loc!())?;

    Version::new().compare_and_warn(&Version::framed_read(&mut stream).location(loc!())?);

    loop {
        let message_type = MessageType::framed_read(&mut stream).location(loc!())?;
        debug!("read message_type: {:?}", message_type);

        // read_exact blocks waiting for data, so start the span afterward.
        let _span = debug_span!("serializer_read_loop").entered();

        match message_type {
            MessageType::Object => {
                CompressedShards::streaming_framed_decompress_with(
                    &mut stream,
                    &mut decompressor,
                    |buf| {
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
                    },
                )
                .location(loc!())?;
            },
            MessageType::RawBuffer => {
                let frame_seq = u64::framed_read(&mut stream).location(loc!())?;
                let obj = RecvType::RawBuffer {
                    frame_seq,
                    data: CompressedShards::streaming_framed_decompress_to_owned(
                        &mut stream,
                        &mut decompressor,
                    )
                    .location(loc!())?,
                };
                debug!("read obj: {obj:?}");
                output_channel
                    .send((conn_id, obj))
                    // The error type is not Send + Sync, which anyhow requires.
                    .map_err(|e| anyhow!("{e}"))
                    .location(loc!())?;
            },
        }
    }
}

fn write_loop<W, ST>(stream: W, input_channel: Receiver<SendType<ST>>) -> Result<()>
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

    // This compressor is only used for objects, not raw buffers, so it doesn't
    // need a lot of threads,
    let mut compressor =
        ShardingCompressor::new(NonZeroUsize::new(1).unwrap(), 1).location(loc!())?;

    Version::new().framed_write(&mut stream).location(loc!())?;
    stream.flush().location(loc!())?;

    while let Ok(obj) = input_channel.recv() {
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
                let serialized_data = ArcSlice::new(
                    debug_span!("serialize")
                        .in_scope(|| rkyv::to_bytes::<RancorError>(&obj))
                        .location(loc!())?,
                );

                let shards = compressor.compress(NonZeroUsize::new(1).unwrap(), serialized_data);
                MessageType::Object
                    .framed_write(&mut stream)
                    .location(loc!())?;
                shards.framed_write(&mut stream).location(loc!())?;
                (shards.uncompressed_size(), shards.size())
            },
            SendType::RawBuffer {
                frame_seq,
                shards: streaming_shards,
            } => {
                let uncompressed_size = streaming_shards.uncompressed_size;
                MessageType::RawBuffer
                    .framed_write(&mut stream)
                    .location(loc!())?;
                frame_seq.framed_write(&mut stream).location(loc!())?;
                let compressed_size = streaming_shards
                    .framed_write(&mut stream)
                    .location(loc!())?;
                (uncompressed_size, compressed_size)
            },
        };
        stream.flush().location(loc!())?;

        // metrics
        {
            let compression_ratio = uncompressed_size as f64 / compressed_size as f64;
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
    write_channel_rx: Receiver<SendType<ST>>,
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
            let (conn_tx, conn_rx) = crossbeam_channel::unbounded();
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
    write_channel_rx: Receiver<SendType<ST>>,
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
            spawn_rw_loops(scope, 1, stream, read_channel_tx, write_channel_rx).location(loc!())?;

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
        let (writer_tx, writer_rx): (Sender<SendType<ST>>, Receiver<SendType<ST>>) =
            crossbeam_channel::unbounded();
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

    pub(crate) fn new_test_client() -> (Self, Receiver<SendType<ST>>) {
        let (tx, rx) = crossbeam_channel::unbounded();
        (
            Self {
                read_handle: None,
                slot: ConnectionSlot::new_client(tx, None),
                local_disconnect: Arc::new(AtomicBool::new(false)),
            },
            rx,
        )
    }

    pub(crate) fn connect_test_client(&mut self) -> (u64, Receiver<SendType<ST>>) {
        let (tx, rx) = crossbeam_channel::unbounded();
        let conn_id = self.slot.begin_connection(tx, None);
        (conn_id, rx)
    }

    pub(crate) fn disconnect_test_client(&mut self, conn_id: u64) {
        self.slot.end_connection(conn_id);
    }
}

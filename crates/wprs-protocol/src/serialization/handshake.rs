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

//! Wire handshake, client-displacement policy, and structured disconnect reasons
//! for `wprsc <-> wprsd` transport sessions.

use std::error::Error;
use std::fmt;
#[cfg(not(target_arch = "wasm32"))]
use std::io;
use std::io::Read;
use std::io::Write;
#[cfg(not(target_arch = "wasm32"))]
use std::os::fd::OwnedFd;
#[cfg(not(target_arch = "wasm32"))]
use std::os::unix::net::UnixStream;
use std::str;
use std::time::Duration;
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;

use bytes::Buf;
use bytes::BufMut;
use num_enum::IntoPrimitive;
use num_enum::TryFromPrimitive;

use crate::prelude::*;
use crate::serialization::framing::TileCacheConfig;
use crate::serialization::wayland::VideoCodec;
#[cfg(not(target_arch = "wasm32"))]
use crate::transport::StreamReadHalf;
#[cfg(not(target_arch = "wasm32"))]
use crate::transport::TransportStream;

pub const HANDSHAKE_MAGIC: [u8; 4] = *b"WPRS";
pub const HANDSHAKE_PROTOCOL_VERSION: u8 = 2;
pub const HANDSHAKE_FLAG_FORCE: u8 = 0x01;
pub const HANDSHAKE_FLAG_LOCAL_SHM: u8 = 0x02;
pub const HANDSHAKE_FLAG_VIDEO_ONLY: u8 = 0x04;
pub const HANDSHAKE_FLAGS_VALID: u8 =
    HANDSHAKE_FLAG_FORCE | HANDSHAKE_FLAG_LOCAL_SHM | HANDSHAKE_FLAG_VIDEO_ONLY;
pub const HANDSHAKE_SERVER_FLAG_LOCAL_SHM_PROBE: u8 = 0x01;
pub const HANDSHAKE_SERVER_FLAGS_VALID: u8 = HANDSHAKE_SERVER_FLAG_LOCAL_SHM_PROBE;
const HANDSHAKE_HEADER_LEN: usize = 8;
const SERVER_HANDSHAKE_TRAILER_LEN: usize = 1;

/// Maximum number of video codec identifiers carried in [`ClientHandshake`].
pub const MAX_HANDSHAKE_VIDEO_CODECS: usize = 16;

/// Wire size of [`TileCacheResumeToken`]: 16-byte session ID + 8-byte
/// big-endian `last_applied_seq` + 8-byte big-endian `state_digest`.
pub const TILE_CACHE_RESUME_TOKEN_LEN: usize = 32;
const TILE_CACHE_CONFIG_WIRE_LEN: usize = TileCacheConfig::WIRE_LEN;
const CLIENT_HANDSHAKE_FIXED_TRAILER_LEN: usize =
    TILE_CACHE_RESUME_TOKEN_LEN + TILE_CACHE_CONFIG_WIRE_LEN + 1;
const MAX_CLIENT_HANDSHAKE_TRAILER_LEN: usize =
    CLIENT_HANDSHAKE_FIXED_TRAILER_LEN + MAX_HANDSHAKE_VIDEO_CODECS;

/// Maximum accepted length of a handshake schema version string in bytes.
/// Actual `SERIALIZATION_TREE_HASH` values are 64 ASCII hex bytes.
pub const MAX_HANDSHAKE_VERSION_BYTES: usize = 256;

/// Maximum time `wprsd` waits for an accepted socket to finish sending
/// [`ClientHandshake`] before closing only that incoming socket.
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
pub const SERVER_HANDSHAKE_READ_TIMEOUT: Duration = Duration::from_secs(5);

/// Maximum time `wprsd` waits to flush a handshake reply or a `Displaced`
/// notice to a peer before force-closing the socket.
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
pub const SERVER_CONTROL_WRITE_TIMEOUT: Duration = Duration::from_millis(200);

/// Maximum time `wprsc` waits for the initial handshake with `wprsd` to finish.
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
pub const CLIENT_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);

/// Upper bound on concurrent unvalidated incoming sockets performing a
/// handshake on `wprsd`.
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
pub const MAX_CONCURRENT_HANDSHAKES: usize = 16;

/// Minimal timeout-configuration surface required by [`DeadlineReader`].
#[cfg(not(target_arch = "wasm32"))]
pub(crate) trait ReadTimeout {
    fn set_read_timeout(&mut self, dur: Option<Duration>) -> io::Result<()>;
}

#[cfg(not(target_arch = "wasm32"))]
impl ReadTimeout for UnixStream {
    fn set_read_timeout(&mut self, dur: Option<Duration>) -> io::Result<()> {
        Self::set_read_timeout(self, dur)
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl ReadTimeout for TransportStream {
    fn set_read_timeout(&mut self, dur: Option<Duration>) -> io::Result<()> {
        Self::set_read_timeout(self, dur)
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl ReadTimeout for Box<dyn StreamReadHalf> {
    fn set_read_timeout(&mut self, dur: Option<Duration>) -> io::Result<()> {
        (**self).set_read_timeout(dur)
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl<T: ReadTimeout + ?Sized> ReadTimeout for &mut T {
    fn set_read_timeout(&mut self, dur: Option<Duration>) -> io::Result<()> {
        (**self).set_read_timeout(dur)
    }
}

/// [`Read`] adapter that enforces a single cumulative [`Instant`] deadline
/// across all underlying `read(2)` calls by shrinking `SO_RCVTIMEO` before each
/// read, preventing slow-trickle peers from bypassing per-syscall timeouts.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) struct DeadlineReader<R> {
    inner: R,
    deadline: Instant,
}

#[cfg(not(target_arch = "wasm32"))]
impl<R> DeadlineReader<R> {
    pub(crate) fn new(inner: R, deadline: Instant) -> Self {
        Self { inner, deadline }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl<R: Read + ReadTimeout> Read for DeadlineReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let Some(remaining) = self
            .deadline
            .checked_duration_since(Instant::now())
            .filter(|dur| !dur.is_zero())
        else {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "Handshake exceeded cumulative read deadline.",
            ));
        };
        if let Err(err) = self.inner.set_read_timeout(Some(remaining)) {
            // On Darwin/XNU, `setsockopt(SO_RCVTIMEO)` can return `EINVAL` once
            // the peer closes an `AF_UNIX` socket even while unread rejection
            // bytes (such as `ServerHandshake::already_connected`) remain
            // queued in the receive buffer. `remaining` is strictly positive
            // and bounded by the handshake timeout, and callers arm
            // `SO_RCVTIMEO` on the live socket beforehand, so continuing to
            // drain buffered bytes or EOF directly is safe and bounded.
            if !(cfg!(target_os = "macos") && err.kind() == io::ErrorKind::InvalidInput) {
                return Err(err);
            }
        }
        self.inner.read(buf)
    }
}

/// Server-side connection policy options for [`crate::serialization::Serializer`].
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct ServerOptions {
    /// Whether an incoming valid `wprsc` requesting displacement may disconnect
    /// an already-attached client (default: `true`).
    pub allow_force_disconnect: bool,
    /// Whether to probe for same-kernel `SCM_RIGHTS` `wl_shm` passthrough
    /// during handshake (default: `true` on Linux, `false` elsewhere).
    pub allow_local_shm: bool,
}

impl Default for ServerOptions {
    fn default() -> Self {
        Self {
            allow_force_disconnect: true,
            allow_local_shm: cfg!(target_os = "linux"),
        }
    }
}

/// 32-byte reconnect resume token sent in the wire handshake so a reconnecting
/// `wprsc` and running `wprsd` can verify bit-for-bit RAM tile-cache lockstep
/// before reusing cached tiles.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash, Default)]
pub struct TileCacheResumeToken {
    /// Server-minted 128-bit tile-cache session identifier (`[0; 16]` when none).
    pub session_id: [u8; 16],
    /// Monotonic cache sequence number last cleanly applied by `wprsc`.
    pub last_applied_seq: u64,
    /// O(1) incremental XOR state digest over `wprsc`'s occupied L2 slots at
    /// `last_applied_seq` (`0` when empty).
    pub state_digest: u64,
}

impl TileCacheResumeToken {
    /// Empty resume token indicating no reusable client tile cache.
    pub const NONE: Self = Self {
        session_id: [0u8; 16],
        last_applied_seq: 0,
        state_digest: 0,
    };

    /// Returns `true` when this token carries no session ID, sequence number,
    /// or state digest.
    #[inline]
    pub const fn is_none(self) -> bool {
        u128::from_ne_bytes(self.session_id) == 0
            && self.last_applied_seq == 0
            && self.state_digest == 0
    }

    /// Serializes the token into its exact 32-byte wire representation.
    #[inline]
    pub fn to_bytes(self) -> [u8; TILE_CACHE_RESUME_TOKEN_LEN] {
        let mut bytes = [0u8; TILE_CACHE_RESUME_TOKEN_LEN];
        let mut cur = bytes.as_mut_slice();
        cur.put_slice(&self.session_id);
        cur.put_u64(self.last_applied_seq);
        cur.put_u64(self.state_digest);
        assert_eq!(
            cur.remaining_mut(),
            0,
            "TileCacheResumeToken wire size mismatch"
        );
        bytes
    }

    /// Decodes a token from its exact 32-byte wire representation.
    #[inline]
    pub fn from_bytes(bytes: [u8; TILE_CACHE_RESUME_TOKEN_LEN]) -> Self {
        let mut cur = bytes.as_slice();
        let mut session_id = [0u8; 16];
        cur.copy_to_slice(&mut session_id);
        let last_applied_seq = cur.get_u64();
        let state_digest = cur.get_u64();
        assert_eq!(
            cur.remaining(),
            0,
            "TileCacheResumeToken wire size mismatch"
        );
        Self {
            session_id,
            last_applied_seq,
            state_digest,
        }
    }
}

/// Validated client attachment parameters extracted from the wire handshake
/// and delivered to `wprsd` via [`crate::serialization::RecvType::Connected`].
#[derive(Debug)]
pub struct ClientAttachInfo {
    /// 32-byte reconnect tile-cache resume token from the previous session.
    pub cache_resume: TileCacheResumeToken,
    /// Client's negotiated L2 RAM tile-cache budget.
    pub tile_cache_l2: TileCacheConfig,
    /// Video codecs the connected client advertised as decodable.
    pub supported_video_codecs: Vec<VideoCodec>,
    /// Dedicated non-blocking `SOCK_SEQPACKET` descriptor side-channel for
    /// same-kernel `SCM_RIGHTS` transfers, present only when the handshake
    /// probe succeeded.
    #[cfg(not(target_arch = "wasm32"))]
    pub local_fd_channel: Option<OwnedFd>,
    /// `true` when the peer connected over `AF_VSOCK` (used to enable
    /// `LinkEstimator::set_force_fast_link` immediately without warmup).
    pub is_vsock: bool,
    /// Whether the connected client requested video-only behavior (suppressing
    /// idle lossless `speshka` refreshes on video-encoded surfaces).
    pub video_only: bool,
}

impl Default for ClientAttachInfo {
    fn default() -> Self {
        Self {
            cache_resume: TileCacheResumeToken::NONE,
            tile_cache_l2: TileCacheConfig::DISABLED,
            supported_video_codecs: Vec::new(),
            #[cfg(not(target_arch = "wasm32"))]
            local_fd_channel: None,
            is_vsock: false,
            video_only: false,
        }
    }
}

/// Client-side connection options for [`crate::serialization::Serializer`].
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct ClientConnectOptions {
    /// Whether to displace an already-connected `wprsc` peer on `wprsd`
    /// (default: `true`; cleared by `--no-force`).
    pub force: bool,
    /// Client's desired L2 RAM tile-cache budget negotiated upfront in the
    /// handshake so `wprsd` validates and uses (or resumes) the cache on the
    /// very first initial-sync frame.
    pub tile_cache_l2: TileCacheConfig,
    /// Optional 32-byte reconnect resume token from the previous session.
    pub cache_resume: TileCacheResumeToken,
    /// Video codecs the client supports decoding (advertised to `wprsd` during
    /// handshake so `wprsd` never encodes unsupported codecs).
    pub supported_video_codecs: Vec<VideoCodec>,
    /// Whether to request same-kernel `SCM_RIGHTS` `wl_shm` passthrough during
    /// handshake (default: `true` on Linux, `false` elsewhere).
    pub allow_local_shm: bool,
    /// Whether to advertise the `video_only` capability during handshake so
    /// `wprsd` skips idle lossless `speshka` refreshes on video-encoded
    /// surfaces (requires at least one entry in `supported_video_codecs`).
    pub video_only: bool,
}

impl Default for ClientConnectOptions {
    fn default() -> Self {
        Self {
            force: true,
            tile_cache_l2: TileCacheConfig::DISABLED,
            cache_resume: TileCacheResumeToken::NONE,
            supported_video_codecs: Vec::new(),
            allow_local_shm: cfg!(target_os = "linux"),
            video_only: false,
        }
    }
}

/// Structured reason a `wprsc <-> wprsd` transport session ended or was
/// rejected during handshake.
#[derive(Debug, Clone, Eq, PartialEq)]
pub enum DisconnectReason {
    /// Disconnected cleanly by the local endpoint (normal shutdown).
    LocalClose,
    /// Superseded by a newer `wprsc` client connecting to `wprsd`.
    Displaced,
    /// Rejected during handshake because another `wprsc` client is already
    /// connected and displacement was disabled (`--no-force` or server policy).
    AlreadyConnected,
    /// Rejected during handshake because client and server serialization schema
    /// hashes differ.
    VersionMismatch {
        client_version: String,
        server_version: String,
    },
    /// Heartbeat stall timeout expired with no response from `wprsd`.
    StallTimeout,
    /// Peer closed the socket cleanly at a frame boundary without a
    /// displacement notice.
    PeerClosed,
    /// Underlying socket, handshake, framing, or deserialization error.
    TransportError(String),
}

impl DisconnectReason {
    /// Returns `true` if an auto-reconnect loop (`#96`) should attempt to
    /// reconnect after this disconnect, and `false` for terminal outcomes that
    /// must not retry (such as displacement, `--no-force` rejection, schema
    /// mismatch, or local shutdown).
    #[inline]
    pub const fn should_reconnect(&self) -> bool {
        match self {
            Self::LocalClose
            | Self::Displaced
            | Self::AlreadyConnected
            | Self::VersionMismatch { .. } => false,
            Self::StallTimeout | Self::PeerClosed | Self::TransportError(_) => true,
        }
    }
}

impl fmt::Display for DisconnectReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LocalClose => f.write_str("Connection closed locally."),
            Self::Displaced => f.write_str("Disconnected: displaced by a newer client connection."),
            Self::AlreadyConnected => {
                f.write_str("Another wprsc client is already connected to wprsd.")
            },
            Self::VersionMismatch {
                client_version,
                server_version,
            } => write!(
                f,
                "Incompatible serialization schema hash with wprsd (local client={client_version}, remote server={server_version}); ensure both wprsc and wprsd are built from compatible wprs versions."
            ),
            Self::StallTimeout => {
                f.write_str("Connection to wprsd timed out waiting for heartbeat ack.")
            },
            Self::PeerClosed => f.write_str("Server closed the connection."),
            Self::TransportError(msg) => write!(f, "Transport error: {msg}"),
        }
    }
}

impl Error for DisconnectReason {}

#[derive(Debug, Copy, Clone, Eq, PartialEq, IntoPrimitive, TryFromPrimitive)]
#[repr(u8)]
pub enum HandshakeStatus {
    Accepted = 0,
    AlreadyConnected = 1,
    VersionMismatch = 2,
}

#[derive(Debug, Clone, Eq, PartialEq)]
pub struct ClientHandshake {
    pub force: bool,
    pub local_shm: bool,
    pub video_only: bool,
    pub version: String,
    pub cache_resume: TileCacheResumeToken,
    pub tile_cache_l2: TileCacheConfig,
    pub supported_video_codecs: Vec<VideoCodec>,
}

#[derive(Debug, Clone, Eq, PartialEq)]
pub struct ServerHandshake {
    pub status: HandshakeStatus,
    pub server_version: String,
    pub local_shm_probe: bool,
}

fn write_handshake_frame_with_trailer<W: Write>(
    byte5: u8,
    version: &str,
    trailer: &[u8],
    stream: &mut W,
) -> Result<()> {
    let ver_bytes = version.as_bytes();
    if ver_bytes.is_empty() || ver_bytes.len() > MAX_HANDSHAKE_VERSION_BYTES {
        bail!(
            "Invalid handshake version length {}: expected 1..={MAX_HANDSHAKE_VERSION_BYTES}.",
            ver_bytes.len()
        );
    }
    assert!(
        trailer.len() <= MAX_CLIENT_HANDSHAKE_TRAILER_LEN,
        "Handshake trailer length {} exceeds maximum {MAX_CLIENT_HANDSHAKE_TRAILER_LEN}.",
        trailer.len(),
    );
    let mut buf = [0u8; HANDSHAKE_HEADER_LEN
        + MAX_HANDSHAKE_VERSION_BYTES
        + MAX_CLIENT_HANDSHAKE_TRAILER_LEN];
    let mut cur = buf.as_mut_slice();
    cur.put_slice(&HANDSHAKE_MAGIC);
    cur.put_u8(HANDSHAKE_PROTOCOL_VERSION);
    cur.put_u8(byte5);
    cur.put_u16(ver_bytes.len() as u16);
    cur.put_slice(ver_bytes);
    cur.put_slice(trailer);
    let remaining = cur.remaining_mut();
    let total_len = buf.len() - remaining;
    stream.write_all(&buf[..total_len]).location(loc!())
}

fn read_handshake_frame<R: Read>(stream: &mut R) -> Result<(u8, String)> {
    let mut hdr = [0u8; HANDSHAKE_HEADER_LEN];
    stream.read_exact(&mut hdr).location(loc!())?;
    let mut cur = hdr.as_slice();
    let mut magic = [0u8; 4];
    cur.copy_to_slice(&mut magic);
    if magic != HANDSHAKE_MAGIC {
        bail!("Invalid handshake magic: {magic:?}.");
    }
    let proto_ver = cur.get_u8();
    if proto_ver != HANDSHAKE_PROTOCOL_VERSION {
        bail!(
            "Unsupported handshake protocol version {proto_ver}: expected {HANDSHAKE_PROTOCOL_VERSION}."
        );
    }
    let byte5 = cur.get_u8();
    let version_len = usize::from(cur.get_u16());
    assert_eq!(cur.remaining(), 0, "Handshake header size mismatch");
    if version_len == 0 || version_len > MAX_HANDSHAKE_VERSION_BYTES {
        bail!(
            "Invalid handshake version length {version_len}: expected 1..={MAX_HANDSHAKE_VERSION_BYTES}."
        );
    }
    let mut ver_buf = [0u8; MAX_HANDSHAKE_VERSION_BYTES];
    stream
        .read_exact(&mut ver_buf[..version_len])
        .location(loc!())?;
    let version = str::from_utf8(&ver_buf[..version_len])
        .location(loc!())?
        .to_string();
    Ok((byte5, version))
}

fn validate_handshake_video_codecs(codecs: &[VideoCodec]) -> Result<()> {
    if codecs.len() > MAX_HANDSHAKE_VIDEO_CODECS {
        bail!(
            "Invalid handshake video codec count {}: expected 0..={MAX_HANDSHAKE_VIDEO_CODECS}.",
            codecs.len()
        );
    }
    for (idx, &codec) in codecs.iter().enumerate() {
        if codecs[idx + 1..].contains(&codec) {
            bail!("Duplicate video codec in client handshake: {codec:?}.");
        }
    }
    Ok(())
}

impl ClientHandshake {
    pub fn new(
        force: bool,
        local_shm: bool,
        version: impl Into<String>,
        cache_resume: TileCacheResumeToken,
        tile_cache_l2: TileCacheConfig,
        supported_video_codecs: Vec<VideoCodec>,
    ) -> Self {
        Self {
            force,
            local_shm,
            video_only: false,
            version: version.into(),
            cache_resume,
            tile_cache_l2,
            supported_video_codecs,
        }
    }

    #[inline]
    pub const fn with_video_only(mut self, video_only: bool) -> Self {
        self.video_only = video_only;
        self
    }

    pub fn write_to<W: Write>(&self, stream: &mut W) -> Result<()> {
        self.tile_cache_l2.validate().location(loc!())?;
        validate_handshake_video_codecs(&self.supported_video_codecs).location(loc!())?;
        if self.video_only && self.supported_video_codecs.is_empty() {
            bail!(
                "Invalid client handshake: video_only requires at least one supported video codec."
            );
        }
        let mut flags = 0u8;
        if self.force {
            flags |= HANDSHAKE_FLAG_FORCE;
        }
        if self.local_shm {
            flags |= HANDSHAKE_FLAG_LOCAL_SHM;
        }
        if self.video_only {
            flags |= HANDSHAKE_FLAG_VIDEO_ONLY;
        }
        let trailer_len = CLIENT_HANDSHAKE_FIXED_TRAILER_LEN + self.supported_video_codecs.len();
        let mut trailer = [0u8; MAX_CLIENT_HANDSHAKE_TRAILER_LEN];
        let mut cur = &mut trailer[..trailer_len];
        cur.put_slice(&self.cache_resume.to_bytes());
        self.tile_cache_l2.put_to(&mut cur);
        cur.put_u8(self.supported_video_codecs.len() as u8);
        for &codec in &self.supported_video_codecs {
            cur.put_u8(codec.into());
        }
        assert_eq!(
            cur.remaining_mut(),
            0,
            "ClientHandshake trailer size mismatch"
        );
        write_handshake_frame_with_trailer(flags, &self.version, &trailer[..trailer_len], stream)
    }

    pub fn read_from<R: Read>(stream: &mut R) -> Result<Self> {
        let (flags, version) = read_handshake_frame(stream).location(loc!())?;
        if (flags & !HANDSHAKE_FLAGS_VALID) != 0 {
            bail!("Invalid client handshake flags: 0x{flags:02x}.");
        }
        let mut fixed_trailer = [0u8; CLIENT_HANDSHAKE_FIXED_TRAILER_LEN];
        stream.read_exact(&mut fixed_trailer).location(loc!())?;
        let mut cur = fixed_trailer.as_slice();
        let mut token_bytes = [0u8; TILE_CACHE_RESUME_TOKEN_LEN];
        cur.copy_to_slice(&mut token_bytes);
        let cache_resume = TileCacheResumeToken::from_bytes(token_bytes);
        let tile_cache_l2 = TileCacheConfig::get_from(&mut cur).location(loc!())?;
        let codec_count = usize::from(cur.get_u8());
        assert_eq!(
            cur.remaining(),
            0,
            "ClientHandshake fixed trailer size mismatch"
        );
        if codec_count > MAX_HANDSHAKE_VIDEO_CODECS {
            bail!(
                "Invalid client handshake video codec count {codec_count}: expected 0..={MAX_HANDSHAKE_VIDEO_CODECS}."
            );
        }
        let mut codec_bytes = [0u8; MAX_HANDSHAKE_VIDEO_CODECS];
        stream
            .read_exact(&mut codec_bytes[..codec_count])
            .location(loc!())?;
        let mut supported_video_codecs = Vec::with_capacity(codec_count);
        for &tag in &codec_bytes[..codec_count] {
            let codec = VideoCodec::try_from(tag).with_context(loc!(), || {
                format!("Invalid client handshake video codec tag: {tag}.")
            })?;
            if supported_video_codecs.contains(&codec) {
                bail!("Duplicate video codec in client handshake: {codec:?}.");
            }
            supported_video_codecs.push(codec);
        }
        let video_only = (flags & HANDSHAKE_FLAG_VIDEO_ONLY) != 0;
        if video_only && supported_video_codecs.is_empty() {
            bail!(
                "Invalid client handshake: video_only requires at least one supported video codec."
            );
        }
        Ok(Self {
            force: (flags & HANDSHAKE_FLAG_FORCE) != 0,
            local_shm: (flags & HANDSHAKE_FLAG_LOCAL_SHM) != 0,
            video_only,
            version,
            cache_resume,
            tile_cache_l2,
            supported_video_codecs,
        })
    }
}

impl ServerHandshake {
    #[cfg(test)]
    pub fn accepted(server_version: impl Into<String>) -> Self {
        Self::accepted_with_local_shm_probe(server_version, false)
    }

    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub fn accepted_with_local_shm_probe(
        server_version: impl Into<String>,
        local_shm_probe: bool,
    ) -> Self {
        Self {
            status: HandshakeStatus::Accepted,
            server_version: server_version.into(),
            local_shm_probe,
        }
    }

    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub fn already_connected(server_version: impl Into<String>) -> Self {
        Self {
            status: HandshakeStatus::AlreadyConnected,
            server_version: server_version.into(),
            local_shm_probe: false,
        }
    }

    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub fn version_mismatch(server_version: impl Into<String>) -> Self {
        Self {
            status: HandshakeStatus::VersionMismatch,
            server_version: server_version.into(),
            local_shm_probe: false,
        }
    }

    pub fn write_to<W: Write>(&self, stream: &mut W) -> Result<()> {
        let server_flags = if self.local_shm_probe {
            HANDSHAKE_SERVER_FLAG_LOCAL_SHM_PROBE
        } else {
            0
        };
        write_handshake_frame_with_trailer(
            self.status.into(),
            &self.server_version,
            &[server_flags],
            stream,
        )
    }

    pub fn read_from<R: Read>(stream: &mut R) -> Result<Self> {
        let (status_byte, server_version) = read_handshake_frame(stream).location(loc!())?;
        let status = HandshakeStatus::try_from(status_byte).with_context(loc!(), || {
            format!("Invalid server handshake status tag: {status_byte}.")
        })?;
        let mut trailer = [0u8; SERVER_HANDSHAKE_TRAILER_LEN];
        stream.read_exact(&mut trailer).location(loc!())?;
        let server_flags = trailer[0];
        if (server_flags & !HANDSHAKE_SERVER_FLAGS_VALID) != 0 {
            bail!("Invalid server handshake flags: 0x{server_flags:02x}.");
        }
        let local_shm_probe = (server_flags & HANDSHAKE_SERVER_FLAG_LOCAL_SHM_PROBE) != 0;
        if local_shm_probe && status != HandshakeStatus::Accepted {
            bail!("Server handshake set local SHM probe flag on non-Accepted status {status:?}.");
        }
        Ok(Self {
            status,
            server_version,
            local_shm_probe,
        })
    }
}

/// Pure server-side decision for a validated incoming [`ClientHandshake`].
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum HandshakeDecision {
    /// Accept the incoming client immediately (no peer is currently connected).
    Accept,
    /// Displace the currently connected peer, then accept the incoming client.
    DisplaceAndAccept,
    /// Reject the incoming client with [`HandshakeStatus::AlreadyConnected`],
    /// leaving the existing peer untouched.
    RejectAlreadyConnected,
    /// Reject the incoming client with [`HandshakeStatus::VersionMismatch`],
    /// leaving any existing peer untouched.
    RejectVersionMismatch,
}

/// Evaluates whether an incoming validated client handshake should attach,
/// displace an existing client, or be rejected.
#[inline]
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
pub fn decide_handshake(
    client_version: &str,
    server_version: &str,
    client_force: bool,
    server_allow_force_disconnect: bool,
    has_active_peer: bool,
) -> HandshakeDecision {
    if client_version != server_version {
        return HandshakeDecision::RejectVersionMismatch;
    }
    if !has_active_peer {
        return HandshakeDecision::Accept;
    }
    if client_force && server_allow_force_disconnect {
        HandshakeDecision::DisplaceAndAccept
    } else {
        HandshakeDecision::RejectAlreadyConnected
    }
}

/// Pure lockstep decision for whether `wprsd` may preserve and resume its
/// warm RAM tile cache (either directly or after WAL rollback) for a
/// reconnecting `wprsc` peer.
///
/// Returns `true` only when every invariant proving bit-for-bit S3-FIFO state
/// equivalence holds:
/// 1. `has_live_cache` is `true` (server owns a quiescent, enabled
///    `ServerTileCache` with no pending in-band reset and no unresolved
///    in-flight Phase-B encode).
/// 2. The client's clamped L2 config is enabled and matches the server's active
///    clamped L2 config.
/// 3. `server_session_id` is non-zero and equals `resume.session_id`.
/// 4. `resume.last_applied_seq > 0` and `expected_digest` (the server's exact
///    digest at `resume.last_applied_seq`, either at tip or reachable via the
///    WAL undo ring) equals `Some(resume.state_digest)`.
#[inline]
pub fn decide_tile_cache_resume(
    has_live_cache: bool,
    server_config: TileCacheConfig,
    client_config: TileCacheConfig,
    server_session_id: [u8; 16],
    expected_digest: Option<u64>,
    resume: TileCacheResumeToken,
) -> bool {
    let client_clamped = client_config.clamped();
    let server_clamped = server_config.clamped();
    has_live_cache
        && client_clamped.is_enabled()
        && client_clamped == server_clamped
        && server_session_id != [0u8; 16]
        && resume.session_id == server_session_id
        && resume.last_applied_seq > 0
        && expected_digest == Some(resume.state_digest)
}

#[cfg(kani)]
#[path = "handshake_kani.rs"]
mod kani_proofs;

#[cfg(test)]
#[path = "handshake_tests.rs"]
mod tests;

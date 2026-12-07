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
use std::io::Read;
use std::io::Write;
use std::os::fd::OwnedFd;
use std::str;
use std::time::Duration;

use num_enum::IntoPrimitive;
use num_enum::TryFromPrimitive;

use crate::prelude::*;
use crate::serialization::framing::TileCacheConfig;

pub(crate) const HANDSHAKE_MAGIC: [u8; 4] = *b"WPRS";
pub(crate) const HANDSHAKE_PROTOCOL_VERSION: u8 = 2;
pub(crate) const HANDSHAKE_FLAG_FORCE: u8 = 0x01;
pub(crate) const HANDSHAKE_FLAG_LOCAL_SHM: u8 = 0x02;
pub(crate) const HANDSHAKE_FLAGS_VALID: u8 = HANDSHAKE_FLAG_FORCE | HANDSHAKE_FLAG_LOCAL_SHM;
pub(crate) const HANDSHAKE_SERVER_FLAG_LOCAL_SHM_PROBE: u8 = 0x01;
pub(crate) const HANDSHAKE_SERVER_FLAGS_VALID: u8 = HANDSHAKE_SERVER_FLAG_LOCAL_SHM_PROBE;
const HANDSHAKE_HEADER_LEN: usize = 8;
const SERVER_HANDSHAKE_TRAILER_LEN: usize = 1;

/// Wire size of [`TileCacheResumeToken`]: 16-byte session ID + 8-byte
/// big-endian `last_applied_seq`.
pub const TILE_CACHE_RESUME_TOKEN_LEN: usize = 24;
const TILE_CACHE_CONFIG_WIRE_LEN: usize = 8;
const CLIENT_HANDSHAKE_TRAILER_LEN: usize =
    TILE_CACHE_RESUME_TOKEN_LEN + TILE_CACHE_CONFIG_WIRE_LEN;

/// Maximum accepted length of a handshake schema version string in bytes.
/// Actual `SERIALIZATION_TREE_HASH` values are 64 ASCII hex bytes.
pub(crate) const MAX_HANDSHAKE_VERSION_BYTES: usize = 256;

/// Maximum time `wprsd` waits for an accepted socket to finish sending
/// [`ClientHandshake`] before closing only that incoming socket.
pub(crate) const SERVER_HANDSHAKE_READ_TIMEOUT: Duration = Duration::from_secs(5);

/// Maximum time `wprsd` waits to flush a handshake reply or a `Displaced`
/// notice to a peer before force-closing the socket.
pub(crate) const SERVER_CONTROL_WRITE_TIMEOUT: Duration = Duration::from_millis(200);

/// Maximum time `wprsc` waits for the initial handshake with `wprsd` to finish.
pub(crate) const CLIENT_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);

/// Upper bound on concurrent unvalidated incoming sockets performing a
/// handshake on `wprsd`.
pub(crate) const MAX_CONCURRENT_HANDSHAKES: usize = 16;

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

/// 24-byte reconnect resume token sent in the wire handshake so a reconnecting
/// `wprsc` and running `wprsd` can verify bit-for-bit RAM tile-cache lockstep
/// before reusing cached tiles.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash, Default)]
pub struct TileCacheResumeToken {
    /// Server-minted 128-bit tile-cache session identifier (`[0; 16]` when none).
    pub session_id: [u8; 16],
    /// Monotonic cache sequence number last cleanly applied by `wprsc`.
    pub last_applied_seq: u64,
}

impl TileCacheResumeToken {
    /// Empty resume token indicating no reusable client tile cache.
    pub const NONE: Self = Self {
        session_id: [0u8; 16],
        last_applied_seq: 0,
    };

    /// Returns `true` when this token carries no session ID or sequence number.
    #[inline]
    pub const fn is_none(self) -> bool {
        u128::from_ne_bytes(self.session_id) == 0 && self.last_applied_seq == 0
    }

    /// Serializes the token into its exact 24-byte wire representation.
    #[inline]
    pub fn to_bytes(self) -> [u8; TILE_CACHE_RESUME_TOKEN_LEN] {
        let mut bytes = [0u8; TILE_CACHE_RESUME_TOKEN_LEN];
        bytes[0..16].copy_from_slice(&self.session_id);
        bytes[16..24].copy_from_slice(&self.last_applied_seq.to_be_bytes());
        bytes
    }

    /// Decodes a token from its exact 24-byte wire representation.
    #[inline]
    pub fn from_bytes(bytes: [u8; TILE_CACHE_RESUME_TOKEN_LEN]) -> Self {
        let mut session_id = [0u8; 16];
        session_id.copy_from_slice(&bytes[0..16]);
        let last_applied_seq = u64::from_be_bytes(bytes[16..24].try_into().unwrap());
        Self {
            session_id,
            last_applied_seq,
        }
    }
}

/// Validated client attachment parameters extracted from the wire handshake
/// and delivered to `wprsd` via [`crate::serialization::RecvType::Connected`].
#[derive(Debug)]
pub struct ClientAttachInfo {
    /// 24-byte reconnect tile-cache resume token from the previous session.
    pub cache_resume: TileCacheResumeToken,
    /// Client's negotiated L2 RAM tile-cache budget.
    pub tile_cache_l2: TileCacheConfig,
    /// Dedicated non-blocking `SOCK_SEQPACKET` descriptor side-channel for
    /// same-kernel `SCM_RIGHTS` transfers, present only when the handshake
    /// probe succeeded.
    pub local_fd_channel: Option<OwnedFd>,
}

impl Default for ClientAttachInfo {
    fn default() -> Self {
        Self {
            cache_resume: TileCacheResumeToken::NONE,
            tile_cache_l2: TileCacheConfig::DISABLED,
            local_fd_channel: None,
        }
    }
}

/// Client-side connection options for [`crate::serialization::Serializer`].
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct ClientConnectOptions {
    /// Whether to displace an already-connected `wprsc` peer on `wprsd`
    /// (default: `true`; cleared by `--no-force`).
    pub force: bool,
    /// Client's desired L2 RAM tile-cache budget negotiated upfront in the
    /// handshake so `wprsd` validates and uses (or resumes) the cache on the
    /// very first initial-sync frame.
    pub tile_cache_l2: TileCacheConfig,
    /// Optional 24-byte reconnect resume token from the previous session.
    pub cache_resume: TileCacheResumeToken,
    /// Whether to request same-kernel `SCM_RIGHTS` `wl_shm` passthrough during
    /// handshake (default: `true` on Linux, `false` elsewhere).
    pub allow_local_shm: bool,
}

impl Default for ClientConnectOptions {
    fn default() -> Self {
        Self {
            force: true,
            tile_cache_l2: TileCacheConfig::DISABLED,
            cache_resume: TileCacheResumeToken::NONE,
            allow_local_shm: cfg!(target_os = "linux"),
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
                "Protocol version mismatch with wprsd (client={client_version}, server={server_version}); restart wprsd or update wprsc."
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
pub(crate) enum HandshakeStatus {
    Accepted = 0,
    AlreadyConnected = 1,
    VersionMismatch = 2,
}

#[derive(Debug, Clone, Eq, PartialEq)]
pub(crate) struct ClientHandshake {
    pub(crate) force: bool,
    pub(crate) local_shm: bool,
    pub(crate) version: String,
    pub(crate) cache_resume: TileCacheResumeToken,
    pub(crate) tile_cache_l2: TileCacheConfig,
}

#[derive(Debug, Clone, Eq, PartialEq)]
pub(crate) struct ServerHandshake {
    pub(crate) status: HandshakeStatus,
    pub(crate) server_version: String,
    pub(crate) local_shm_probe: bool,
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
        trailer.len() <= CLIENT_HANDSHAKE_TRAILER_LEN,
        "Handshake trailer length {} exceeds maximum {CLIENT_HANDSHAKE_TRAILER_LEN}.",
        trailer.len(),
    );
    let mut buf =
        [0u8; HANDSHAKE_HEADER_LEN + MAX_HANDSHAKE_VERSION_BYTES + CLIENT_HANDSHAKE_TRAILER_LEN];
    buf[0..4].copy_from_slice(&HANDSHAKE_MAGIC);
    buf[4] = HANDSHAKE_PROTOCOL_VERSION;
    buf[5] = byte5;
    buf[6..8].copy_from_slice(&(ver_bytes.len() as u16).to_be_bytes());
    let ver_end = HANDSHAKE_HEADER_LEN + ver_bytes.len();
    buf[HANDSHAKE_HEADER_LEN..ver_end].copy_from_slice(ver_bytes);
    let total_len = ver_end + trailer.len();
    buf[ver_end..total_len].copy_from_slice(trailer);
    stream.write_all(&buf[..total_len]).location(loc!())
}

fn read_handshake_frame<R: Read>(stream: &mut R) -> Result<(u8, String)> {
    let mut hdr = [0u8; HANDSHAKE_HEADER_LEN];
    stream.read_exact(&mut hdr).location(loc!())?;
    if hdr[0..4] != HANDSHAKE_MAGIC {
        bail!("Invalid handshake magic: {:?}.", &hdr[0..4]);
    }
    if hdr[4] != HANDSHAKE_PROTOCOL_VERSION {
        bail!(
            "Unsupported handshake protocol version {}: expected {HANDSHAKE_PROTOCOL_VERSION}.",
            hdr[4]
        );
    }
    let version_len = usize::from(u16::from_be_bytes([hdr[6], hdr[7]]));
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
    Ok((hdr[5], version))
}

impl ClientHandshake {
    pub(crate) fn new(
        force: bool,
        local_shm: bool,
        version: impl Into<String>,
        cache_resume: TileCacheResumeToken,
        tile_cache_l2: TileCacheConfig,
    ) -> Self {
        Self {
            force,
            local_shm,
            version: version.into(),
            cache_resume,
            tile_cache_l2,
        }
    }

    pub(crate) fn write_to<W: Write>(&self, stream: &mut W) -> Result<()> {
        self.tile_cache_l2.validate().location(loc!())?;
        let mut flags = 0u8;
        if self.force {
            flags |= HANDSHAKE_FLAG_FORCE;
        }
        if self.local_shm {
            flags |= HANDSHAKE_FLAG_LOCAL_SHM;
        }
        let mut trailer = [0u8; CLIENT_HANDSHAKE_TRAILER_LEN];
        trailer[0..TILE_CACHE_RESUME_TOKEN_LEN].copy_from_slice(&self.cache_resume.to_bytes());
        trailer[TILE_CACHE_RESUME_TOKEN_LEN..TILE_CACHE_RESUME_TOKEN_LEN + 4]
            .copy_from_slice(&self.tile_cache_l2.l2_budget_bytes.to_be_bytes());
        trailer[TILE_CACHE_RESUME_TOKEN_LEN + 4..CLIENT_HANDSHAKE_TRAILER_LEN]
            .copy_from_slice(&self.tile_cache_l2.max_slots.to_be_bytes());
        write_handshake_frame_with_trailer(flags, &self.version, &trailer, stream)
    }

    pub(crate) fn read_from<R: Read>(stream: &mut R) -> Result<Self> {
        let (flags, version) = read_handshake_frame(stream).location(loc!())?;
        if (flags & !HANDSHAKE_FLAGS_VALID) != 0 {
            bail!("Invalid client handshake flags: 0x{flags:02x}.");
        }
        let mut trailer = [0u8; CLIENT_HANDSHAKE_TRAILER_LEN];
        stream.read_exact(&mut trailer).location(loc!())?;
        let token_bytes: [u8; TILE_CACHE_RESUME_TOKEN_LEN] =
            trailer[0..TILE_CACHE_RESUME_TOKEN_LEN].try_into().unwrap();
        let cache_resume = TileCacheResumeToken::from_bytes(token_bytes);
        let tile_cache_l2 = TileCacheConfig {
            l2_budget_bytes: u32::from_be_bytes(
                trailer[TILE_CACHE_RESUME_TOKEN_LEN..TILE_CACHE_RESUME_TOKEN_LEN + 4]
                    .try_into()
                    .unwrap(),
            ),
            max_slots: u32::from_be_bytes(
                trailer[TILE_CACHE_RESUME_TOKEN_LEN + 4..CLIENT_HANDSHAKE_TRAILER_LEN]
                    .try_into()
                    .unwrap(),
            ),
        };
        tile_cache_l2.validate().location(loc!())?;
        Ok(Self {
            force: (flags & HANDSHAKE_FLAG_FORCE) != 0,
            local_shm: (flags & HANDSHAKE_FLAG_LOCAL_SHM) != 0,
            version,
            cache_resume,
            tile_cache_l2,
        })
    }
}

impl ServerHandshake {
    #[cfg(test)]
    pub(crate) fn accepted(server_version: impl Into<String>) -> Self {
        Self::accepted_with_local_shm_probe(server_version, false)
    }

    pub(crate) fn accepted_with_local_shm_probe(
        server_version: impl Into<String>,
        local_shm_probe: bool,
    ) -> Self {
        Self {
            status: HandshakeStatus::Accepted,
            server_version: server_version.into(),
            local_shm_probe,
        }
    }

    pub(crate) fn already_connected(server_version: impl Into<String>) -> Self {
        Self {
            status: HandshakeStatus::AlreadyConnected,
            server_version: server_version.into(),
            local_shm_probe: false,
        }
    }

    pub(crate) fn version_mismatch(server_version: impl Into<String>) -> Self {
        Self {
            status: HandshakeStatus::VersionMismatch,
            server_version: server_version.into(),
            local_shm_probe: false,
        }
    }

    pub(crate) fn write_to<W: Write>(&self, stream: &mut W) -> Result<()> {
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

    pub(crate) fn read_from<R: Read>(stream: &mut R) -> Result<Self> {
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
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) enum HandshakeDecision {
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
pub(crate) fn decide_handshake(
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
/// warm RAM tile cache for a reconnecting `wprsc` peer.
///
/// Returns `true` only when every invariant proving bit-for-bit S3-FIFO state
/// equivalence holds:
/// 1. `has_live_cache` is `true` (server owns a quiescent, enabled
///    `ServerTileCache` with no pending in-band reset and no in-flight Phase-B
///    encode whose commit outcome is unresolved).
/// 2. The client's clamped L2 config is enabled and matches the server's active
///    clamped L2 config.
/// 3. `server_session_id` is non-zero and equals `resume.session_id`.
/// 4. `server_committed_seq > 0` and equals `resume.last_applied_seq`.
#[inline]
pub(crate) fn decide_tile_cache_resume(
    has_live_cache: bool,
    server_config: TileCacheConfig,
    client_config: TileCacheConfig,
    server_session_id: [u8; 16],
    server_committed_seq: u64,
    resume: TileCacheResumeToken,
) -> bool {
    let client_clamped = client_config.clamped();
    let server_clamped = server_config.clamped();
    has_live_cache
        && client_clamped.is_enabled()
        && client_clamped == server_clamped
        && server_session_id != [0u8; 16]
        && resume.session_id == server_session_id
        && server_committed_seq > 0
        && resume.last_applied_seq == server_committed_seq
}

#[cfg(test)]
#[path = "handshake_tests.rs"]
mod tests;

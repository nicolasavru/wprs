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

//! Optional WebTransport (HTTP/3 over QUIC) listener bridging 3 reliable
//! bidirectional streams (`Primary`, `Interactive`, `Bulk`) to `wprsd`'s Unix
//! socket and unreliable QUIC datagrams to `audiofwdd`'s Unix socket.
//!
//! Security and reliability invariants:
//! - TLS 1.3-only via `aws-lc-rs` with post-quantum `X25519MLKEM768` preferred,
//!   stateless RFC 5077 tickets, and no in-memory session cache.
//! - Self-signed identities use ECDSA P-256 with `[now - 5 min, now + 13 days]`
//!   validity (within Chrome's `serverCertificateHashes` 14-day ceiling with a
//!   5-minute clock-skew margin) and rotate automatically via
//!   `Endpoint::reload_config(cfg, false)` without disrupting active sessions.
//! - `Endpoint::accept()` is always cancelled via `tokio::select!` before
//!   calling `Endpoint::close(...)` (preventing upstream `expect` abort).
//! - Every incoming connection acquires a slot from `ProxyState`'s shared
//!   concurrency/per-IP limiter, enforces a bounded handshake deadline, and
//!   validates path, `:authority` allowlist, `Origin`, and session cookie
//!   *before* calling `SessionRequest::accept()`.
//! - Custom QUIC transport bounds concurrent streams, enables 10 s keep-alives
//!   with 30 s idle timeout, sets `initial_rtt(50 ms)`, and bounds the datagram
//!   receive buffer to 32 KiB for low-latency audio.
//! - `accept_bi()`, `accept_uni()`, and `receive_datagram()` are drained
//!   continuously so `wtransport`'s bounded 1-slot `Driver` channels never
//!   stall, and shutdown/revocation/displacement tear down via
//!   `Connection::close` / `SendStream::reset` (bounded control finish timeout)
//!   rather than hanging indefinitely in `SendStream::finish().await`.

use std::collections::BTreeSet;
use std::collections::HashMap;
use std::future::Future;
use std::net::IpAddr;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::RwLock;
use std::time::Duration;

use anyhow::Context;
use anyhow::Result;
use anyhow::bail;
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use bytes::BufMut;
use bytes::Bytes;
use bytes::BytesMut;
use http::HeaderMap;
use http::HeaderName;
use http::HeaderValue;
use rustls_pki_types::CertificateDer;
use rustls_pki_types::PrivateKeyDer;
use rustls_pki_types::PrivatePkcs8KeyDer;
use tokio::io::AsyncRead;
use tokio::io::AsyncReadExt;
use tokio::io::AsyncWriteExt;
use tokio::net::UnixStream;
use tokio::sync::mpsc;
use tokio::sync::watch;
use tokio::task::JoinSet;
use tracing::debug;
use tracing::info;
use tracing::warn;
use wprs_protocol::serialization::HandshakeStatus;
use wprs_protocol::serialization::MessageType;
use wprs_protocol::serialization::framing::BufferFormat;
use wprs_protocol::serialization::framing::Framed;
use wprs_protocol::serialization::framing::MAX_INTERLEAVED_OBJECTS_PER_RAW_BUFFER;
use wprs_protocol::serialization::framing::MAX_VIDEO_FRAME_PAYLOAD_BYTES;
use wprs_protocol::serialization::framing::ObjectDecompressor;
use wprs_protocol::serialization::framing::RawBufferHeader;
use wprs_protocol::serialization::framing::TileCacheConfig;
use wprs_protocol::serialization::framing::TileRect;
use wprs_protocol::serialization::framing::TileStreamMarker;
use wprs_protocol::serialization::framing::VIDEO_FRAME_HEADER_LEN;
use wprs_protocol::serialization::framing::peek_compressed_tile_len;
use wprs_protocol::serialization::framing::peek_object_payload_len;
use wprs_protocol::serialization::framing::peek_raw_buffer_header_len;
use wprs_protocol::serialization::peek_request_transport_lane;
use wprs_protocol::transport::MULTI_STREAM_CLOSE_DISPLACED;
use wprs_protocol::transport::TransportLane;
use wtransport::Connection;
use wtransport::Endpoint;
use wtransport::Identity;
use wtransport::RecvStream;
use wtransport::SendStream;
use wtransport::ServerConfig;
use wtransport::VarInt;
use wtransport::endpoint::IncomingSession;
use wtransport::endpoint::SessionRequest;
use wtransport::endpoint::endpoint_side;
use wtransport::error::SendDatagramError;
use wtransport::quinn;
use wtransport::tls::Sha256Digest;
use wtransport::tls::WEBTRANSPORT_ALPN;
use wtransport::tls::self_signed::time as wt_time;

use crate::origin::AllowedHosts;
use crate::origin::validate_wt_authority_and_origin;
use crate::server::ProxyState;
use crate::tls::build_tls13_server_config;
use crate::tls::load_pem_certs_and_key;
use crate::ws_bridge::AudioShedQueue;

/// Default automatic rotation cadence for self-signed WebTransport certificates
/// (11 days, comfortably ahead of the 13-day validity expiry).
pub const DEFAULT_CERT_ROTATION_INTERVAL: Duration = Duration::from_secs(11 * 24 * 60 * 60);

/// Default deadline for an incoming QUIC + HTTP/3 WebTransport `CONNECT`
/// handshake before the connection is dropped.
pub const DEFAULT_WT_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);

const WT_MAX_CONCURRENT_BIDI_STREAMS: u32 = 8;
const WT_MAX_CONCURRENT_UNI_STREAMS: u32 = 4;
const WT_KEEP_ALIVE_INTERVAL: Duration = Duration::from_secs(10);
const WT_MAX_IDLE_TIMEOUT: Duration = Duration::from_secs(30);
const WT_INITIAL_RTT: Duration = Duration::from_millis(50);
const WT_DATAGRAM_RECV_BUF_BYTES: usize = 32 * 1024;

const WT_SELF_SIGNED_SKEW_MARGIN_MINS: i64 = 5;
const WT_SELF_SIGNED_VALIDITY_DAYS: i64 = 13;

const WT_LANE_SETUP_TIMEOUT: Duration = Duration::from_secs(10);
const WT_CLIENT_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(5);
const WT_SERVER_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);
const WT_STREAM_WRITE_TIMEOUT: Duration = Duration::from_secs(30);
const WT_CONTROL_FINISH_TIMEOUT: Duration = Duration::from_millis(200);
const WT_GRACEFUL_SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(5);

const LANE_PRIORITY_INTERACTIVE: i32 = 10;
const LANE_PRIORITY_PRIMARY: i32 = 0;
const LANE_PRIORITY_BULK: i32 = -10;

const WT_CLOSE_NORMAL: u32 = 0;
const WT_CLOSE_DISPLACED: u32 = MULTI_STREAM_CLOSE_DISPLACED;
const WT_CLOSE_SESSION_REVOKED: u32 = 4001;
const WT_CLOSE_PROTOCOL_ERROR: u32 = 4002;
const WT_CLOSE_BACKEND_ERROR: u32 = 4003;

const WT_INTERACTIVE_QUEUE_CAP: usize = 64;
const WT_PRIMARY_QUEUE_CAP: usize = 64;
const WT_BULK_QUEUE_CAP: usize = 16;
const WT_VIDEO_STREAM_CHUNK_BYTES: usize = 64 * 1024;

// Wire handshake framing constants matching `wprs-protocol/src/serialization/handshake.rs`.
const HANDSHAKE_MAGIC: [u8; 4] = *b"WPRS";
const HANDSHAKE_PROTOCOL_VERSION: u8 = 2;
const HANDSHAKE_HEADER_LEN: usize = 8;
const HANDSHAKE_FLAG_FORCE: u8 = 0x01;
const HANDSHAKE_FLAG_LOCAL_SHM: u8 = 0x02;
const HANDSHAKE_FLAGS_VALID: u8 = HANDSHAKE_FLAG_FORCE | HANDSHAKE_FLAG_LOCAL_SHM;
const HANDSHAKE_SERVER_FLAG_LOCAL_SHM_PROBE: u8 = 0x01;
const HANDSHAKE_SERVER_FLAGS_VALID: u8 = HANDSHAKE_SERVER_FLAG_LOCAL_SHM_PROBE;
const MAX_HANDSHAKE_VERSION_BYTES: usize = 256;
const MAX_HANDSHAKE_VIDEO_CODECS: usize = 16;
const CLIENT_HANDSHAKE_FIXED_TRAILER_LEN: usize = 32 + TileCacheConfig::WIRE_LEN + 1;

// `audiofwd` wire framing constants (`audiofwd/src/protocol.rs`).
const AUDIOFWD_MAGIC: &[u8; 9] = b"AUDIOFWD\x01";
const AUDIOFWD_FRAME_HEADER_LEN: usize = 3;
const AUDIOFWD_MAX_PAYLOAD_LEN: usize = 4096;
const AUDIOFWD_MIN_KIND: u8 = 0x01;
const AUDIOFWD_MAX_KIND: u8 = 0x08;

/// Live metadata exposed by `GET /api/session` so browser clients can connect
/// to the proxy's WebTransport endpoint (and supply `serverCertificateHashes`
/// when a self-signed certificate is in use).
#[derive(Debug)]
pub struct WtEndpointInfo {
    port: u16,
    cert_hash: RwLock<Option<String>>,
}

impl WtEndpointInfo {
    /// Creates a new [`WtEndpointInfo`] for UDP `port` and optional base64
    /// SHA-256 leaf certificate hash (`None` when CA-signed PEM certs are used).
    pub fn new(port: u16, cert_hash: Option<String>) -> Self {
        Self {
            port,
            cert_hash: RwLock::new(cert_hash),
        }
    }

    /// Returns the bound UDP port advertised as `wtPort`.
    pub fn port(&self) -> u16 {
        self.port
    }

    /// Returns the active base64 SHA-256 leaf certificate digest (`wtCertHash`),
    /// or `None` when using CA-signed certificates.
    pub fn cert_hash(&self) -> Option<String> {
        self.cert_hash.read().unwrap().clone()
    }

    /// Atomically updates the advertised self-signed certificate digest after a
    /// live `Endpoint::reload_config` rotation.
    pub fn set_cert_hash(&self, hash: Option<String>) {
        *self.cert_hash.write().unwrap() = hash;
    }
}

/// TLS identity mode for [`WebTransportServer`].
#[derive(Debug, Clone)]
pub enum WtIdentitySource {
    /// Ephemeral ECDSA P-256 self-signed certificate (`[now - 5m, now + 13d]`)
    /// rotated automatically every `rotation_interval` via
    /// `Endpoint::reload_config(cfg, false)` and advertised via `wtCertHash`.
    SelfSigned {
        sans: Vec<String>,
        rotation_interval: Duration,
    },
    /// CA-signed PEM certificate chain and private key (`--tls-cert`/`--tls-key`);
    /// omits `wtCertHash` from `/api/session`.
    PemFiles {
        cert_path: PathBuf,
        key_path: PathBuf,
    },
}

/// Configuration for [`WebTransportServer::bind`].
#[derive(Debug, Clone)]
pub struct WtServerOptions {
    pub bind_addr: SocketAddr,
    pub identity: WtIdentitySource,
    pub http_origin_port: Option<u16>,
    pub http_tls_active: bool,
    pub handshake_timeout: Duration,
}

/// Encodes a 32-byte certificate SHA-256 digest as standard base64 for
/// `/api/session`'s `wtCertHash` (`WebTransportOptions.serverCertificateHashes`).
pub fn encode_cert_hash_base64(digest: &Sha256Digest) -> String {
    STANDARD.encode(digest.as_ref())
}

/// Collects normalized SAN entries (unbracketed IPv6 literals, IPv4 literals,
/// and DNS hostnames) for a self-signed WebTransport certificate.
pub fn collect_self_signed_sans(allowed_hosts: &AllowedHosts, bind_ip: IpAddr) -> Vec<String> {
    let mut sans = BTreeSet::new();
    sans.insert("localhost".to_string());
    sans.insert("127.0.0.1".to_string());
    sans.insert("::1".to_string());

    for host in allowed_hosts.explicit_hosts() {
        let stripped = host
            .strip_prefix('[')
            .and_then(|s| s.strip_suffix(']'))
            .unwrap_or(host);
        if !stripped.is_empty() {
            sans.insert(stripped.to_string());
        }
    }

    if !bind_ip.is_unspecified() {
        sans.insert(bind_ip.to_string());
    }

    sans.into_iter().collect()
}

/// Generates a fresh ECDSA P-256 self-signed WebTransport identity valid for
/// `[now - 5 minutes, now + 13 days]` (strictly under Chrome's 14-day
/// `serverCertificateHashes` ceiling with clock-skew margin).
pub fn generate_self_signed_wt_identity(
    sans: &[String],
) -> Result<(
    Vec<CertificateDer<'static>>,
    PrivateKeyDer<'static>,
    Sha256Digest,
)> {
    let now = wt_time::OffsetDateTime::now_utc();
    let not_before = now - wt_time::Duration::minutes(WT_SELF_SIGNED_SKEW_MARGIN_MINS);
    let not_after = now + wt_time::Duration::days(WT_SELF_SIGNED_VALIDITY_DAYS);

    let identity = Identity::self_signed_builder()
        .subject_alt_names(sans)
        .validity_period(not_before, not_after)
        .build()
        .context("Failed to generate self-signed WebTransport ECDSA P-256 identity.")?;

    let leaf = identity
        .certificate_chain()
        .as_slice()
        .first()
        .context("Self-signed identity produced an empty certificate chain.")?;
    let digest = leaf.hash();
    let certs: Vec<CertificateDer<'static>> = identity
        .certificate_chain()
        .as_slice()
        .iter()
        .map(|cert| CertificateDer::from(cert.der().to_vec()))
        .collect();
    let key = PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(
        identity.private_key().secret_der().to_vec(),
    ));
    Ok((certs, key, digest))
}

fn build_wt_transport_config() -> Result<quinn::TransportConfig> {
    let mut transport = quinn::TransportConfig::default();
    transport.max_concurrent_bidi_streams(WT_MAX_CONCURRENT_BIDI_STREAMS.into());
    transport.max_concurrent_uni_streams(WT_MAX_CONCURRENT_UNI_STREAMS.into());
    transport.keep_alive_interval(Some(WT_KEEP_ALIVE_INTERVAL));
    let idle = quinn::IdleTimeout::try_from(WT_MAX_IDLE_TIMEOUT)
        .context("Invalid WebTransport max_idle_timeout.")?;
    transport.max_idle_timeout(Some(idle));
    transport.initial_rtt(WT_INITIAL_RTT);
    transport.datagram_receive_buffer_size(Some(WT_DATAGRAM_RECV_BUF_BYTES));
    Ok(transport)
}

fn build_wt_server_config(
    bind_addr: SocketAddr,
    identity: &WtIdentitySource,
) -> Result<(ServerConfig, Option<Sha256Digest>)> {
    let (certs, key, cert_digest) = match identity {
        WtIdentitySource::SelfSigned { sans, .. } => {
            let (certs, key, digest) = generate_self_signed_wt_identity(sans)?;
            (certs, key, Some(digest))
        },
        WtIdentitySource::PemFiles {
            cert_path,
            key_path,
        } => {
            let (certs, key) = load_pem_certs_and_key(cert_path, key_path)?;
            (certs, key, None)
        },
    };

    let tls_config = build_tls13_server_config(certs, key, vec![WEBTRANSPORT_ALPN.to_vec()])?;
    let transport_config = build_wt_transport_config()?;
    let server_config = ServerConfig::builder()
        .with_bind_address(bind_addr)
        .with_custom_tls_and_transport(tls_config, transport_config)
        .build();
    Ok((server_config, cert_digest))
}

fn wt_headers_to_http_map(headers: &HashMap<String, String>) -> HeaderMap {
    let mut map = HeaderMap::new();
    for (name, value) in headers {
        if name.starts_with(':') {
            continue;
        }
        if let (Ok(header_name), Ok(header_val)) = (
            HeaderName::from_bytes(name.as_bytes()),
            HeaderValue::from_str(value),
        ) {
            map.append(header_name, header_val);
        }
    }
    map
}

fn is_allowed_wt_path(raw_path: &str) -> bool {
    let path = raw_path.split('?').next().unwrap_or("");
    path == "/wt" || path == "/"
}

fn lane_priority(lane: TransportLane) -> i32 {
    match lane {
        TransportLane::Interactive => LANE_PRIORITY_INTERACTIVE,
        TransportLane::Primary => LANE_PRIORITY_PRIMARY,
        TransportLane::Bulk => LANE_PRIORITY_BULK,
    }
}

/// Validates an incoming WebTransport audio datagram carrying `audiofwd` wire
/// bytes (`AUDIOFWD\x01` optionally followed by framed messages, or one or more
/// `[kind: u8][len: u16 BE][payload]` frames).
///
/// Returns `(had_magic_prefix, framed_tail)` on success.
pub(crate) fn validate_audio_datagram_payload(raw: &[u8]) -> Result<(bool, &[u8])> {
    if raw.is_empty() {
        bail!("Rejected empty WebTransport audio datagram.");
    }
    let (has_magic, frames) = match raw.strip_prefix(AUDIOFWD_MAGIC) {
        Some(rest) => (true, rest),
        None => (false, raw),
    };
    if !has_magic && frames.is_empty() {
        bail!("Audio datagram contains no frames.");
    }
    let mut pos = 0usize;
    while pos < frames.len() {
        if frames.len() - pos < AUDIOFWD_FRAME_HEADER_LEN {
            bail!(
                "Truncated audiofwd frame header in datagram ({} trailing bytes).",
                frames.len() - pos
            );
        }
        let kind = frames[pos];
        if !(AUDIOFWD_MIN_KIND..=AUDIOFWD_MAX_KIND).contains(&kind) {
            bail!("Invalid audiofwd frame kind 0x{kind:02x} in datagram.");
        }
        let payload_len = usize::from(u16::from_be_bytes([frames[pos + 1], frames[pos + 2]]));
        if payload_len > AUDIOFWD_MAX_PAYLOAD_LEN {
            bail!(
                "Audio datagram payload length {payload_len} exceeds limit {AUDIOFWD_MAX_PAYLOAD_LEN}."
            );
        }
        let next = pos + AUDIOFWD_FRAME_HEADER_LEN + payload_len;
        if next > frames.len() {
            bail!(
                "Truncated audiofwd frame payload in datagram: expected {payload_len} bytes, got {}.",
                frames.len() - pos - AUDIOFWD_FRAME_HEADER_LEN
            );
        }
        pos = next;
    }
    Ok((has_magic, frames))
}

/// Reusable async byte reader preserving exact raw wire slices while enforcing
/// `wprs-protocol` framing boundaries without re-encoding payloads.
pub(crate) struct BufferedAsyncReader<R> {
    inner: R,
    buf: BytesMut,
}

impl<R: AsyncRead + Unpin> BufferedAsyncReader<R> {
    pub(crate) fn new(inner: R) -> Self {
        Self {
            inner,
            buf: BytesMut::with_capacity(64 * 1024),
        }
    }

    async fn read_more(&mut self) -> Result<usize> {
        if self.buf.capacity() - self.buf.len() < 4096 {
            self.buf.reserve(64 * 1024);
        }
        let n = self.inner.read_buf(&mut self.buf).await?;
        Ok(n)
    }

    /// Reads until at least `n` bytes are buffered. Returns `Ok(false)` strictly
    /// when EOF occurs cleanly with zero buffered bytes at a message boundary.
    async fn ensure_at_least(&mut self, n: usize, allow_clean_eof: bool) -> Result<bool> {
        while self.buf.len() < n {
            let read = self.read_more().await?;
            if read == 0 {
                if allow_clean_eof && self.buf.is_empty() {
                    return Ok(false);
                }
                bail!(
                    "Unexpected EOF reading framed stream (needed {n} bytes, had {}).",
                    self.buf.len()
                );
            }
        }
        Ok(true)
    }

    async fn read_u8_or_eof(&mut self) -> Result<Option<u8>> {
        if !self.ensure_at_least(1, true).await? {
            return Ok(None);
        }
        Ok(Some(self.buf.split_to(1)[0]))
    }

    async fn read_exact_bytes(&mut self, len: usize) -> Result<Bytes> {
        self.ensure_at_least(len, false).await?;
        Ok(self.buf.split_to(len).freeze())
    }

    /// Reads and validates an exact raw `ClientHandshake` wire frame, rejecting
    /// `HANDSHAKE_FLAG_LOCAL_SHM` because Unix FD passing cannot cross
    /// WebTransport.
    pub(crate) async fn read_client_handshake_raw(&mut self) -> Result<Bytes> {
        self.ensure_at_least(HANDSHAKE_HEADER_LEN, false).await?;
        if self.buf[..4] != HANDSHAKE_MAGIC {
            bail!("Invalid client handshake magic.");
        }
        let proto_ver = self.buf[4];
        if proto_ver != HANDSHAKE_PROTOCOL_VERSION {
            bail!(
                "Unsupported client handshake protocol version {proto_ver}: expected {HANDSHAKE_PROTOCOL_VERSION}."
            );
        }
        let flags = self.buf[5];
        if (flags & !HANDSHAKE_FLAGS_VALID) != 0 {
            bail!("Invalid client handshake flags: 0x{flags:02x}.");
        }
        if (flags & HANDSHAKE_FLAG_LOCAL_SHM) != 0 {
            bail!("Client handshake over WebTransport cannot request local_shm FD passing.");
        }
        let version_len = usize::from(u16::from_be_bytes([self.buf[6], self.buf[7]]));
        if version_len == 0 || version_len > MAX_HANDSHAKE_VERSION_BYTES {
            bail!(
                "Invalid client handshake version length {version_len}: expected 1..={MAX_HANDSHAKE_VERSION_BYTES}."
            );
        }
        let fixed_end = HANDSHAKE_HEADER_LEN + version_len + CLIENT_HANDSHAKE_FIXED_TRAILER_LEN;
        self.ensure_at_least(fixed_end, false).await?;
        if std::str::from_utf8(&self.buf[HANDSHAKE_HEADER_LEN..HANDSHAKE_HEADER_LEN + version_len])
            .is_err()
        {
            bail!("Client handshake version string is not valid UTF-8.");
        }
        let codec_count = usize::from(self.buf[fixed_end - 1]);
        if codec_count > MAX_HANDSHAKE_VIDEO_CODECS {
            bail!(
                "Invalid client handshake video codec count {codec_count}: expected 0..={MAX_HANDSHAKE_VIDEO_CODECS}."
            );
        }
        let total_len = fixed_end + codec_count;
        self.read_exact_bytes(total_len).await
    }

    /// Reads and validates an exact raw `ServerHandshake` wire frame, returning
    /// `(status_byte, raw_bytes)`.
    pub(crate) async fn read_server_handshake_raw(&mut self) -> Result<(u8, Bytes)> {
        self.ensure_at_least(HANDSHAKE_HEADER_LEN, false).await?;
        if self.buf[..4] != HANDSHAKE_MAGIC {
            bail!("Invalid server handshake magic.");
        }
        let proto_ver = self.buf[4];
        if proto_ver != HANDSHAKE_PROTOCOL_VERSION {
            bail!(
                "Unsupported server handshake protocol version {proto_ver}: expected {HANDSHAKE_PROTOCOL_VERSION}."
            );
        }
        let status = self.buf[5];
        HandshakeStatus::try_from(status)
            .with_context(|| format!("Invalid server handshake status tag: {status}."))?;
        let version_len = usize::from(u16::from_be_bytes([self.buf[6], self.buf[7]]));
        if version_len == 0 || version_len > MAX_HANDSHAKE_VERSION_BYTES {
            bail!(
                "Invalid server handshake version length {version_len}: expected 1..={MAX_HANDSHAKE_VERSION_BYTES}."
            );
        }
        let total_len = HANDSHAKE_HEADER_LEN + version_len + 1;
        self.ensure_at_least(total_len, false).await?;
        if std::str::from_utf8(&self.buf[HANDSHAKE_HEADER_LEN..HANDSHAKE_HEADER_LEN + version_len])
            .is_err()
        {
            bail!("Server handshake version string is not valid UTF-8.");
        }
        let server_flags = self.buf[total_len - 1];
        if (server_flags & !HANDSHAKE_SERVER_FLAGS_VALID) != 0 {
            bail!("Invalid server handshake flags: 0x{server_flags:02x}.");
        }
        if (server_flags & HANDSHAKE_SERVER_FLAG_LOCAL_SHM_PROBE) != 0 {
            bail!("Unexpected local_shm_probe flag on WebTransport server handshake.");
        }
        let raw = self.buf.split_to(total_len).freeze();
        Ok((status, raw))
    }

    /// Reads one exact framed `MessageType::Object` (or
    /// `TileStreamMarker::InterleavedObject`) body starting immediately after
    /// the 1-byte type/marker tag.
    pub(crate) async fn read_object_body_raw(&mut self) -> Result<Bytes> {
        loop {
            if let Some(len) = peek_object_payload_len(&self.buf)? {
                return Ok(self.buf.split_to(len).freeze());
            }
            if self.read_more().await? == 0 {
                bail!("Unexpected EOF reading framed object body.");
            }
        }
    }

    /// Reads one exact `RawBufferHeader` starting immediately after
    /// `MessageType::RawBuffer`, returning both the parsed header (for
    /// per-tile length peeking) and the exact raw wire bytes.
    pub(crate) async fn read_raw_buffer_header_raw(&mut self) -> Result<(RawBufferHeader, Bytes)> {
        loop {
            if let Some(len) = peek_raw_buffer_header_len(&self.buf)? {
                let raw = self.buf.split_to(len).freeze();
                let mut cursor = raw.as_ref();
                let header = RawBufferHeader::framed_read(&mut cursor)
                    .context("Failed to parse RawBufferHeader.")?;
                if !cursor.is_empty() {
                    bail!(
                        "RawBufferHeader peek length {len} left {} trailing bytes.",
                        cursor.len()
                    );
                }
                return Ok((header, raw));
            }
            if self.read_more().await? == 0 {
                bail!("Unexpected EOF reading RawBufferHeader.");
            }
        }
    }

    /// Reads one exact `CompressedTile` starting immediately after
    /// `TileStreamMarker::Tile`.
    pub(crate) async fn read_compressed_tile_raw(
        &mut self,
        tile_rects: &[TileRect],
        has_alpha: bool,
    ) -> Result<Bytes> {
        loop {
            if let Some(len) = peek_compressed_tile_len(&self.buf, tile_rects, has_alpha)? {
                return Ok(self.buf.split_to(len).freeze());
            }
            if self.read_more().await? == 0 {
                bail!("Unexpected EOF reading CompressedTile.");
            }
        }
    }

    /// Reads one exact 76-byte `VideoFrame` header starting immediately after
    /// `MessageType::VideoFrame`, validating `payload_len` and returning
    /// `(payload_len, raw_header_bytes)`.
    pub(crate) async fn read_video_frame_header_raw(&mut self) -> Result<(usize, Bytes)> {
        let header = self.read_exact_bytes(VIDEO_FRAME_HEADER_LEN).await?;
        let payload_len = u32::from_be_bytes([
            header[VIDEO_FRAME_HEADER_LEN - 4],
            header[VIDEO_FRAME_HEADER_LEN - 3],
            header[VIDEO_FRAME_HEADER_LEN - 2],
            header[VIDEO_FRAME_HEADER_LEN - 1],
        ]) as usize;
        if payload_len == 0 || payload_len > MAX_VIDEO_FRAME_PAYLOAD_BYTES {
            bail!(
                "Invalid VideoFrame payload length {payload_len}: expected 1..={MAX_VIDEO_FRAME_PAYLOAD_BYTES}."
            );
        }
        Ok((payload_len, header))
    }

    /// Reads one complete client-to-server framed wire message (`Object` or
    /// `Displaced`) from a WebTransport lane stream. Returns `Ok(None)` on clean
    /// stream EOF.
    pub(crate) async fn read_client_message_raw(&mut self) -> Result<Option<Bytes>> {
        let Some(tag_byte) = self.read_u8_or_eof().await? else {
            return Ok(None);
        };
        let msg_type = MessageType::try_from(tag_byte)
            .with_context(|| format!("Invalid client MessageType tag: {tag_byte}."))?;
        match msg_type {
            MessageType::Object => {
                let body = self.read_object_body_raw().await?;
                let mut frame = BytesMut::with_capacity(1 + body.len());
                frame.put_u8(tag_byte);
                frame.put_slice(&body);
                Ok(Some(frame.freeze()))
            },
            MessageType::Displaced => Ok(Some(Bytes::from_static(&[MessageType::Displaced as u8]))),
            MessageType::RawBuffer | MessageType::VideoFrame => {
                bail!("Unexpected client-to-server {msg_type:?} frame over WebTransport.");
            },
        }
    }
}

fn prepend_tag(tag: u8, body: &[u8]) -> Bytes {
    let mut out = BytesMut::with_capacity(1 + body.len());
    out.put_u8(tag);
    out.put_slice(body);
    out.freeze()
}

/// Outbound command queued for a single WebTransport lane writer task.
enum LaneSendItem {
    Chunk(Bytes),
    FinishControl,
}

async fn run_lane_writer(
    mut send: SendStream,
    mut rx: mpsc::Receiver<LaneSendItem>,
    lane: TransportLane,
) -> Result<()> {
    send.set_priority(lane_priority(lane));
    while let Some(item) = rx.recv().await {
        match item {
            LaneSendItem::Chunk(bytes) => {
                match tokio::time::timeout(WT_STREAM_WRITE_TIMEOUT, send.write_all(&bytes)).await {
                    Ok(Ok(())) => {},
                    Ok(Err(err)) => return Err(err.into()),
                    Err(_) => {
                        let _ = send.reset(VarInt::from_u32(WT_CLOSE_BACKEND_ERROR));
                        bail!("Timed out writing WebTransport {lane:?} lane.");
                    },
                }
            },
            LaneSendItem::FinishControl => {
                // Bounded finish so a dead/displaced browser cannot hang
                // waiting for peer ACK (`wtransport#285`).
                if tokio::time::timeout(WT_CONTROL_FINISH_TIMEOUT, send.finish())
                    .await
                    .is_err()
                {
                    let _ = send.reset(VarInt::from_u32(WT_CLOSE_DISPLACED));
                }
                return Ok(());
            },
        }
    }
    let _ = send.reset(VarInt::from_u32(WT_CLOSE_NORMAL));
    Ok(())
}

struct AcceptedLanes {
    primary: (SendStream, RecvStream),
    interactive: (SendStream, RecvStream),
    bulk: (SendStream, RecvStream),
}

async fn accept_three_lanes(conn: &Connection) -> Result<AcceptedLanes> {
    let mut primary = None;
    let mut interactive = None;
    let mut bulk = None;

    let mut pending = JoinSet::new();
    for _ in 0..3 {
        let (send, mut recv) = conn
            .accept_bi()
            .await
            .context("WebTransport connection closed while waiting for 3 lane streams.")?;
        pending.spawn(async move {
            let mut lane_byte = [0u8; 1];
            recv.read_exact(&mut lane_byte)
                .await
                .context("Failed to read 1-byte TransportLane prefix from WebTransport stream.")?;
            let lane = TransportLane::try_from(lane_byte[0])?;
            Ok::<_, anyhow::Error>((lane, send, recv))
        });
    }

    while let Some(joined) = pending.join_next().await {
        let (lane, mut send, recv) =
            joined.context("WebTransport lane header task panicked.")??;
        let slot = match lane {
            TransportLane::Primary => &mut primary,
            TransportLane::Interactive => &mut interactive,
            TransportLane::Bulk => &mut bulk,
        };
        if slot.is_some() {
            let _ = send.reset(VarInt::from_u32(WT_CLOSE_PROTOCOL_ERROR));
            bail!("Duplicate WebTransport lane {lane:?} opened by client.");
        }
        *slot = Some((send, recv));
    }

    Ok(AcceptedLanes {
        primary: primary.expect("3 unique lanes accepted"),
        interactive: interactive.expect("3 unique lanes accepted"),
        bulk: bulk.expect("3 unique lanes accepted"),
    })
}

async fn send_lane_chunk(tx: &mpsc::Sender<LaneSendItem>, bytes: Bytes) -> Result<()> {
    tx.send(LaneSendItem::Chunk(bytes))
        .await
        .map_err(|_| anyhow::anyhow!("WebTransport lane writer task closed."))
}

/// Core `wprsd` Unix -> 3-lane WebTransport demux loop.
///
/// Streams `RawBuffer` and `VideoFrame` payloads raw zero-copy onto `Primary`,
/// unwraps `TileStreamMarker::InterleavedObject` onto `Interactive`, and peeks
/// `MessageType::Object` lanes via `peek_request_transport_lane` without
/// deserializing owned payloads.
async fn pump_unix_to_lanes<R: AsyncRead + Unpin>(
    reader: &mut BufferedAsyncReader<R>,
    primary_tx: &mpsc::Sender<LaneSendItem>,
    interactive_tx: &mpsc::Sender<LaneSendItem>,
    bulk_tx: &mpsc::Sender<LaneSendItem>,
) -> Result<bool> {
    let mut decompressor = ObjectDecompressor::new()
        .context("Failed to initialize ObjectDecompressor for WebTransport lane peek.")?;

    while let Some(tag_byte) = reader.read_u8_or_eof().await? {
        let msg_type = MessageType::try_from(tag_byte)
            .with_context(|| format!("Invalid server MessageType tag from wprsd: {tag_byte}."))?;
        match msg_type {
            MessageType::Object => {
                let body = reader.read_object_body_raw().await?;
                let lane = peek_request_transport_lane(&mut decompressor, &body)?;
                let wire = prepend_tag(MessageType::Object as u8, &body);
                let target = match lane {
                    TransportLane::Interactive => interactive_tx,
                    TransportLane::Primary => primary_tx,
                    TransportLane::Bulk => bulk_tx,
                };
                send_lane_chunk(target, wire).await?;
            },
            MessageType::RawBuffer => {
                let (header, raw_header) = reader.read_raw_buffer_header_raw().await?;
                let n_tiles = header.tile_rects.len();
                let has_alpha = header.metadata.format == BufferFormat::Argb8888;
                send_lane_chunk(
                    primary_tx,
                    prepend_tag(MessageType::RawBuffer as u8, &raw_header),
                )
                .await?;

                let mut received_tiles = 0usize;
                let mut interleaved = 0usize;
                while received_tiles < n_tiles {
                    let Some(marker_byte) = reader.read_u8_or_eof().await? else {
                        bail!(
                            "Unexpected EOF inside RawBuffer stream after {received_tiles}/{n_tiles} tiles."
                        );
                    };
                    let marker = TileStreamMarker::try_from(marker_byte).with_context(|| {
                        format!("Invalid TileStreamMarker byte from wprsd: {marker_byte}.")
                    })?;
                    match marker {
                        TileStreamMarker::Tile => {
                            let raw_tile = reader
                                .read_compressed_tile_raw(&header.tile_rects, has_alpha)
                                .await?;
                            send_lane_chunk(
                                primary_tx,
                                prepend_tag(TileStreamMarker::Tile as u8, &raw_tile),
                            )
                            .await?;
                            received_tiles += 1;
                        },
                        TileStreamMarker::InterleavedObject => {
                            interleaved += 1;
                            if interleaved > MAX_INTERLEAVED_OBJECTS_PER_RAW_BUFFER {
                                bail!(
                                    "Interleaved object count {interleaved} exceeded limit {MAX_INTERLEAVED_OBJECTS_PER_RAW_BUFFER}."
                                );
                            }
                            let body = reader.read_object_body_raw().await?;
                            let lane = peek_request_transport_lane(&mut decompressor, &body)?;
                            let wire = prepend_tag(MessageType::Object as u8, &body);
                            let target = match lane {
                                TransportLane::Interactive => interactive_tx,
                                TransportLane::Primary => primary_tx,
                                TransportLane::Bulk => bulk_tx,
                            };
                            send_lane_chunk(target, wire).await?;
                        },
                        TileStreamMarker::Displaced => {
                            send_lane_chunk(
                                primary_tx,
                                Bytes::from_static(&[TileStreamMarker::Displaced as u8]),
                            )
                            .await?;
                            let _ = primary_tx.send(LaneSendItem::FinishControl).await;
                            return Ok(true);
                        },
                    }
                }
            },
            MessageType::VideoFrame => {
                let (mut remaining, header) = reader.read_video_frame_header_raw().await?;
                send_lane_chunk(
                    primary_tx,
                    prepend_tag(MessageType::VideoFrame as u8, &header),
                )
                .await?;
                while remaining > 0 {
                    let take = remaining.min(WT_VIDEO_STREAM_CHUNK_BYTES);
                    let chunk = reader.read_exact_bytes(take).await?;
                    send_lane_chunk(primary_tx, chunk).await?;
                    remaining -= take;
                }
            },
            MessageType::Displaced => {
                send_lane_chunk(
                    primary_tx,
                    Bytes::from_static(&[MessageType::Displaced as u8]),
                )
                .await?;
                let _ = primary_tx.send(LaneSendItem::FinishControl).await;
                return Ok(true);
            },
        }
    }

    Ok(false)
}

async fn run_client_lane_reader(mut recv: RecvStream, tx: mpsc::Sender<Bytes>) -> Result<()> {
    let mut reader = BufferedAsyncReader::new(&mut recv);
    while let Some(msg) = reader.read_client_message_raw().await? {
        if tx.send(msg).await.is_err() {
            break;
        }
    }
    Ok(())
}

/// Continuously drains `receive_datagram()` (so `wtransport::Driver`'s 1-slot
/// datagram channel never stalls) and lazily bridges valid `audiofwd` frames
/// to/from `audiofwd_socket` when configured.
async fn run_audio_datagram_bridge(conn: Connection, audiofwd_socket: Option<PathBuf>) {
    let Some(audio_path) = audiofwd_socket else {
        while conn.receive_datagram().await.is_ok() {}
        return;
    };

    let mut unix_write_opt: Option<tokio::net::unix::OwnedWriteHalf> = None;
    let mut reader_task: Option<tokio::task::JoinHandle<()>> = None;

    while let Ok(dgram) = conn.receive_datagram().await {
        let payload = dgram.payload();
        let (has_magic, frames) = match validate_audio_datagram_payload(&payload) {
            Ok(parsed) => parsed,
            Err(err) => {
                debug!(error = %err, "Dropping malformed WebTransport audio datagram.");
                continue;
            },
        };

        if unix_write_opt.is_none() {
            match UnixStream::connect(&audio_path).await {
                Ok(stream) => {
                    let (mut unix_read, mut unix_write) = stream.into_split();
                    if let Err(err) = tokio::time::timeout(
                        WT_STREAM_WRITE_TIMEOUT,
                        unix_write.write_all(AUDIOFWD_MAGIC),
                    )
                    .await
                    {
                        debug!(error = %err, "Timed out writing AUDIOFWD magic to audiofwdd.");
                        continue;
                    }
                    let conn_out = conn.clone();
                    reader_task = Some(tokio::spawn(async move {
                        let mut read_buf = BytesMut::with_capacity(8 * 1024);
                        let mut queue = AudioShedQueue::new();
                        loop {
                            if read_buf.capacity() < 4096 {
                                read_buf.reserve(8 * 1024);
                            }
                            match unix_read.read_buf(&mut read_buf).await {
                                Ok(0) | Err(_) => break,
                                Ok(_) => {
                                    let raw = read_buf.split();
                                    queue.push_bytes(&raw);
                                    while let Some(frame) = queue.pop_next() {
                                        if let Some(max_size) = conn_out.max_datagram_size()
                                            && frame.len() > max_size
                                        {
                                            debug!(
                                                frame_len = frame.len(),
                                                max_size,
                                                "Dropping oversized audiofwd datagram exceeding QUIC MTU."
                                            );
                                            continue;
                                        }
                                        match conn_out.send_datagram(frame) {
                                            Ok(()) => {},
                                            Err(
                                                SendDatagramError::TooLarge
                                                | SendDatagramError::UnsupportedByPeer,
                                            ) => {},
                                            Err(SendDatagramError::NotConnected) => return,
                                        }
                                    }
                                },
                            }
                        }
                    }));
                    unix_write_opt = Some(unix_write);
                },
                Err(err) => {
                    debug!(
                        path = %audio_path.display(),
                        error = %err,
                        "audiofwdd Unix socket unavailable for WebTransport audio datagrams."
                    );
                    continue;
                },
            }
        }

        if frames.is_empty() && has_magic {
            continue;
        }
        if let Some(unix_write) = unix_write_opt.as_mut() {
            match tokio::time::timeout(WT_STREAM_WRITE_TIMEOUT, unix_write.write_all(frames)).await
            {
                Ok(Ok(())) => {},
                Ok(Err(_)) | Err(_) => {
                    unix_write_opt = None;
                    if let Some(handle) = reader_task.take() {
                        handle.abort();
                    }
                },
            }
        }
    }

    if let Some(handle) = reader_task.take() {
        handle.abort();
    }
}

async fn wait_flag_true(rx: &mut watch::Receiver<bool>) {
    if *rx.borrow() {
        return;
    }
    while rx.changed().await.is_ok() {
        if *rx.borrow() {
            return;
        }
    }
    std::future::pending::<()>().await;
}

async fn wait_optional_cancel(cancel: &mut Option<watch::Receiver<bool>>) {
    match cancel {
        Some(rx) => wait_flag_true(rx).await,
        None => std::future::pending::<()>().await,
    }
}

async fn serve_wt_session(
    conn: Connection,
    state: Arc<ProxyState>,
    mut cancel_rx: Option<watch::Receiver<bool>>,
    mut shutdown_rx: watch::Receiver<bool>,
) -> Result<()> {
    // Drain datagrams from the very beginning so `Driver`'s 1-slot datagram
    // queue never blocks even before the 3 bidi lanes finish opening.
    let dgram_task = tokio::spawn(run_audio_datagram_bridge(
        conn.clone(),
        state.audiofwd_socket.clone(),
    ));
    let uni_drain_task = tokio::spawn({
        let conn = conn.clone();
        async move {
            while let Ok(recv) = conn.accept_uni().await {
                recv.stop(VarInt::from_u32(WT_CLOSE_PROTOCOL_ERROR));
            }
        }
    });

    let lanes = match tokio::time::timeout(WT_LANE_SETUP_TIMEOUT, accept_three_lanes(&conn)).await {
        Ok(Ok(lanes)) => lanes,
        Ok(Err(err)) => {
            conn.close(VarInt::from_u32(WT_CLOSE_PROTOCOL_ERROR), b"lane setup");
            dgram_task.abort();
            uni_drain_task.abort();
            return Err(err);
        },
        Err(_) => {
            conn.close(VarInt::from_u32(WT_CLOSE_PROTOCOL_ERROR), b"lane timeout");
            dgram_task.abort();
            uni_drain_task.abort();
            bail!("Timed out waiting for client to open 3 WebTransport lanes.");
        },
    };

    // Continuously drain any extra bidi streams after the 3 protocol lanes are
    // established so `Driver`'s 1-slot `ready_bi_wt_streams` channel cannot stall.
    let extra_bi_drain_task = tokio::spawn({
        let conn = conn.clone();
        async move {
            while let Ok((mut send, recv)) = conn.accept_bi().await {
                let _ = send.reset(VarInt::from_u32(WT_CLOSE_PROTOCOL_ERROR));
                recv.stop(VarInt::from_u32(WT_CLOSE_PROTOCOL_ERROR));
            }
        }
    });

    // Connect to `wprs.sock` BEFORE triggering `maybe_auto_start_desktop()` so
    // systemd socket-activated `wprsd.socket` starts `wprsd` and binds
    // `wprsd-ctrl.sock` before auto-start queries surface count (`P4`).
    let unix_stream = match UnixStream::connect(&state.wprsd_socket).await {
        Ok(stream) => stream,
        Err(err) => {
            conn.close(VarInt::from_u32(WT_CLOSE_BACKEND_ERROR), b"wprsd offline");
            dgram_task.abort();
            uni_drain_task.abort();
            extra_bi_drain_task.abort();
            return Err(err).with_context(|| {
                format!(
                    "Failed to connect to wprsd Unix socket {}.",
                    state.wprsd_socket.display()
                )
            });
        },
    };

    if let Some(ctrl) = &state.session_control
        && let Err(err) = ctrl.maybe_auto_start_desktop().await
    {
        warn!(error = %err, "Desktop auto-start failed after WebTransport connect.");
    }

    let (unix_read, mut unix_write) = unix_stream.into_split();
    let mut unix_reader = BufferedAsyncReader::new(unix_read);

    let (mut primary_send, mut primary_recv) = lanes.primary;
    let (interactive_send, interactive_recv) = lanes.interactive;
    let (bulk_send, bulk_recv) = lanes.bulk;
    primary_send.set_priority(lane_priority(TransportLane::Primary));

    // Handshake phase on `Primary` before starting concurrent 3-lane forwarding.
    let mut primary_reader = BufferedAsyncReader::new(&mut primary_recv);
    let client_hs = match tokio::time::timeout(
        WT_CLIENT_HANDSHAKE_TIMEOUT,
        primary_reader.read_client_handshake_raw(),
    )
    .await
    {
        Ok(Ok(bytes)) => bytes,
        Ok(Err(err)) => {
            conn.close(VarInt::from_u32(WT_CLOSE_PROTOCOL_ERROR), b"bad handshake");
            dgram_task.abort();
            uni_drain_task.abort();
            extra_bi_drain_task.abort();
            return Err(err);
        },
        Err(_) => {
            conn.close(
                VarInt::from_u32(WT_CLOSE_PROTOCOL_ERROR),
                b"handshake timeout",
            );
            dgram_task.abort();
            uni_drain_task.abort();
            extra_bi_drain_task.abort();
            bail!("Timed out reading ClientHandshake over WebTransport Primary lane.");
        },
    };

    if let Err(err) =
        tokio::time::timeout(WT_STREAM_WRITE_TIMEOUT, unix_write.write_all(&client_hs)).await
    {
        conn.close(VarInt::from_u32(WT_CLOSE_BACKEND_ERROR), b"wprsd write");
        dgram_task.abort();
        uni_drain_task.abort();
        extra_bi_drain_task.abort();
        bail!("Timed out writing ClientHandshake to wprsd: {err}.");
    }

    let (hs_status, server_hs) = match tokio::time::timeout(
        WT_SERVER_HANDSHAKE_TIMEOUT,
        unix_reader.read_server_handshake_raw(),
    )
    .await
    {
        Ok(Ok(pair)) => pair,
        Ok(Err(err)) => {
            conn.close(VarInt::from_u32(WT_CLOSE_BACKEND_ERROR), b"bad server hs");
            dgram_task.abort();
            uni_drain_task.abort();
            extra_bi_drain_task.abort();
            return Err(err);
        },
        Err(_) => {
            conn.close(
                VarInt::from_u32(WT_CLOSE_BACKEND_ERROR),
                b"server hs timeout",
            );
            dgram_task.abort();
            uni_drain_task.abort();
            extra_bi_drain_task.abort();
            bail!("Timed out reading ServerHandshake from wprsd.");
        },
    };

    if let Err(err) =
        tokio::time::timeout(WT_STREAM_WRITE_TIMEOUT, primary_send.write_all(&server_hs)).await
    {
        conn.close(VarInt::from_u32(WT_CLOSE_BACKEND_ERROR), b"wt hs write");
        dgram_task.abort();
        uni_drain_task.abort();
        extra_bi_drain_task.abort();
        bail!("Timed out writing ServerHandshake to WebTransport Primary lane: {err}.");
    }

    if hs_status != HandshakeStatus::Accepted as u8 {
        let _ = tokio::time::timeout(WT_CONTROL_FINISH_TIMEOUT, primary_send.finish()).await;
        conn.close(VarInt::from_u32(WT_CLOSE_NORMAL), b"handshake rejected");
        dgram_task.abort();
        uni_drain_task.abort();
        extra_bi_drain_task.abort();
        return Ok(());
    }

    // Spawn per-lane WT writers (`wprsd` -> WT).
    let (primary_out_tx, primary_out_rx) = mpsc::channel(WT_PRIMARY_QUEUE_CAP);
    let (interactive_out_tx, interactive_out_rx) = mpsc::channel(WT_INTERACTIVE_QUEUE_CAP);
    let (bulk_out_tx, bulk_out_rx) = mpsc::channel(WT_BULK_QUEUE_CAP);

    let primary_writer_task = tokio::spawn(run_lane_writer(
        primary_send,
        primary_out_rx,
        TransportLane::Primary,
    ));
    let interactive_writer_task = tokio::spawn(run_lane_writer(
        interactive_send,
        interactive_out_rx,
        TransportLane::Interactive,
    ));
    let bulk_writer_task =
        tokio::spawn(run_lane_writer(bulk_send, bulk_out_rx, TransportLane::Bulk));

    // Spawn per-lane WT readers (WT -> `wprsd` Unix) feeding priority-selected
    // writer task (`Interactive > Primary > Bulk`).
    let (in_interactive_tx, mut in_interactive_rx) =
        mpsc::channel::<Bytes>(WT_INTERACTIVE_QUEUE_CAP);
    let (in_primary_tx, mut in_primary_rx) = mpsc::channel::<Bytes>(WT_PRIMARY_QUEUE_CAP);
    let (in_bulk_tx, mut in_bulk_rx) = mpsc::channel::<Bytes>(WT_BULK_QUEUE_CAP);

    // Move already-buffered post-handshake bytes on `primary_reader` directly
    // into the `Primary` reader task.
    let primary_in_buf = primary_reader.buf;
    let primary_reader_task = tokio::spawn(async move {
        let mut reader = BufferedAsyncReader {
            inner: primary_recv,
            buf: primary_in_buf,
        };
        while let Some(msg) = reader.read_client_message_raw().await? {
            if in_primary_tx.send(msg).await.is_err() {
                break;
            }
        }
        Ok::<(), anyhow::Error>(())
    });
    let interactive_reader_task =
        tokio::spawn(run_client_lane_reader(interactive_recv, in_interactive_tx));
    let bulk_reader_task = tokio::spawn(run_client_lane_reader(bulk_recv, in_bulk_tx));

    let mut unix_writer_task = tokio::spawn(async move {
        let mut interactive_open = true;
        let mut primary_open = true;
        let mut bulk_open = true;

        while primary_open {
            let next_msg = tokio::select! {
                biased;
                maybe = in_interactive_rx.recv(), if interactive_open => {
                    match maybe {
                        Some(msg) => Some(msg),
                        None => {
                            interactive_open = false;
                            None
                        },
                    }
                },
                maybe = in_primary_rx.recv(), if primary_open => {
                    match maybe {
                        Some(msg) => Some(msg),
                        None => {
                            primary_open = false;
                            None
                        },
                    }
                },
                maybe = in_bulk_rx.recv(), if bulk_open => {
                    match maybe {
                        Some(msg) => Some(msg),
                        None => {
                            bulk_open = false;
                            None
                        },
                    }
                },
            };
            if let Some(msg) = next_msg {
                match tokio::time::timeout(WT_STREAM_WRITE_TIMEOUT, unix_write.write_all(&msg))
                    .await
                {
                    Ok(Ok(())) => {},
                    Ok(Err(err)) => return Err(anyhow::Error::from(err)),
                    Err(_) => bail!("Timed out writing WebTransport lane message to wprsd."),
                }
            }
        }
        let _ = unix_write.shutdown().await;
        Ok(())
    });

    let mut unix_to_lanes_task = tokio::spawn(async move {
        pump_unix_to_lanes(
            &mut unix_reader,
            &primary_out_tx,
            &interactive_out_tx,
            &bulk_out_tx,
        )
        .await
    });

    let close_code: u32;
    let close_reason: &[u8];
    let session_res: Result<()>;

    tokio::select! {
        _ = wait_optional_cancel(&mut cancel_rx) => {
            close_code = WT_CLOSE_SESSION_REVOKED;
            close_reason = b"session revoked";
            session_res = Ok(());
        },
        _ = wait_flag_true(&mut shutdown_rx) => {
            close_code = WT_CLOSE_NORMAL;
            close_reason = b"shutdown";
            session_res = Ok(());
        },
        _ = conn.closed() => {
            close_code = WT_CLOSE_NORMAL;
            close_reason = b"peer closed";
            session_res = Ok(());
        },
        res = &mut unix_to_lanes_task => {
            match res {
                Ok(Ok(true)) => {
                    // Wait boundedly for `Primary` writer to finish delivering
                    // `Displaced`, then close cleanly without hanging.
                    let _ = tokio::time::timeout(WT_CONTROL_FINISH_TIMEOUT, primary_writer_task).await;
                    close_code = WT_CLOSE_DISPLACED;
                    close_reason = b"displaced";
                    session_res = Ok(());
                    conn.close(VarInt::from_u32(close_code), close_reason);
                    unix_writer_task.abort();
                    interactive_writer_task.abort();
                    bulk_writer_task.abort();
                    primary_reader_task.abort();
                    interactive_reader_task.abort();
                    bulk_reader_task.abort();
                    dgram_task.abort();
                    uni_drain_task.abort();
                    extra_bi_drain_task.abort();
                    return session_res;
                },
                Ok(Ok(false)) => {
                    close_code = WT_CLOSE_NORMAL;
                    close_reason = b"backend closed";
                    session_res = Ok(());
                },
                Ok(Err(err)) => {
                    close_code = WT_CLOSE_BACKEND_ERROR;
                    close_reason = b"backend error";
                    session_res = Err(err);
                },
                Err(err) => {
                    close_code = WT_CLOSE_BACKEND_ERROR;
                    close_reason = b"internal error";
                    session_res = Err(anyhow::anyhow!("WebTransport Unix pump panicked: {err}."));
                },
            }
        },
        res = &mut unix_writer_task => {
            match res {
                Ok(Ok(())) => {
                    close_code = WT_CLOSE_NORMAL;
                    close_reason = b"client closed";
                    session_res = Ok(());
                },
                Ok(Err(err)) => {
                    close_code = WT_CLOSE_BACKEND_ERROR;
                    close_reason = b"unix write error";
                    session_res = Err(err);
                },
                Err(err) => {
                    close_code = WT_CLOSE_BACKEND_ERROR;
                    close_reason = b"internal error";
                    session_res = Err(anyhow::anyhow!("WebTransport Unix writer panicked: {err}."));
                },
            }
        },
    }

    conn.close(VarInt::from_u32(close_code), close_reason);
    unix_to_lanes_task.abort();
    unix_writer_task.abort();
    primary_writer_task.abort();
    interactive_writer_task.abort();
    bulk_writer_task.abort();
    primary_reader_task.abort();
    interactive_reader_task.abort();
    bulk_reader_task.abort();
    dgram_task.abort();
    uni_drain_task.abort();
    extra_bi_drain_task.abort();
    session_res
}

async fn handle_incoming_wt_session(
    incoming: IncomingSession,
    state: Arc<ProxyState>,
    http_origin_port: Option<u16>,
    http_tls_active: bool,
    handshake_timeout: Duration,
    shutdown_rx: watch::Receiver<bool>,
) {
    let peer_addr = incoming.remote_address();
    let session_request: SessionRequest =
        match tokio::time::timeout(handshake_timeout, incoming).await {
            Ok(Ok(req)) => req,
            Ok(Err(err)) => {
                debug!(peer = %peer_addr, error = %err, "WebTransport handshake failed.");
                return;
            },
            Err(_) => {
                debug!(peer = %peer_addr, "WebTransport incoming handshake timed out.");
                return;
            },
        };

    if !is_allowed_wt_path(session_request.path()) {
        debug!(
            peer = %peer_addr,
            path = %session_request.path(),
            "Rejected WebTransport request for unknown path."
        );
        session_request.not_found().await;
        return;
    }

    if let Err(err) = validate_wt_authority_and_origin(
        session_request.authority(),
        session_request.origin(),
        &state.allowed_hosts,
        http_origin_port,
        http_tls_active,
        state.trust_proxy,
    ) {
        debug!(
            peer = %peer_addr,
            authority = %session_request.authority(),
            origin = ?session_request.origin(),
            error = %err,
            "Rejected WebTransport request failing Host/Origin validation."
        );
        session_request.forbidden().await;
        return;
    }

    let headers = wt_headers_to_http_map(session_request.headers());
    let Some((_, cancel_rx)) = state.authenticated_session(&headers) else {
        debug!(peer = %peer_addr, "Rejected unauthenticated WebTransport session request.");
        session_request.forbidden().await;
        return;
    };

    let conn = match session_request.accept().await {
        Ok(conn) => conn,
        Err(err) => {
            debug!(peer = %peer_addr, error = %err, "Failed to accept WebTransport session.");
            return;
        },
    };

    if let Err(err) = serve_wt_session(conn, state, cancel_rx, shutdown_rx).await {
        debug!(peer = %peer_addr, error = %err, "WebTransport session ended with error.");
    }
}

/// Optional WebTransport (HTTP/3) server sharing authentication, Origin/Host
/// allowlists, and connection admission limits with `wprs-web-proxy`.
pub struct WebTransportServer {
    endpoint: Arc<Endpoint<endpoint_side::Server>>,
    info: Arc<WtEndpointInfo>,
    opts: WtServerOptions,
}

impl WebTransportServer {
    /// Binds a WebTransport UDP endpoint with TLS 1.3-only + PQC `X25519MLKEM768`
    /// and bounded QUIC transport parameters.
    pub fn bind(opts: WtServerOptions) -> Result<Self> {
        let (server_config, digest) = build_wt_server_config(opts.bind_addr, &opts.identity)?;
        let endpoint = Endpoint::server(server_config).with_context(|| {
            format!(
                "Failed to bind WebTransport UDP listener on {}.",
                opts.bind_addr
            )
        })?;
        let bound_addr = endpoint
            .local_addr()
            .context("Failed to query bound WebTransport UDP address.")?;
        let cert_hash = digest.as_ref().map(encode_cert_hash_base64);
        let info = Arc::new(WtEndpointInfo::new(bound_addr.port(), cert_hash));
        Ok(Self {
            endpoint: Arc::new(endpoint),
            info,
            opts,
        })
    }

    /// Returns the shared [`WtEndpointInfo`] handle advertised by
    /// `GET /api/session`.
    pub fn info(&self) -> Arc<WtEndpointInfo> {
        Arc::clone(&self.info)
    }

    /// Returns the actual bound UDP socket address (including ephemeral port).
    pub fn local_addr(&self) -> std::io::Result<SocketAddr> {
        self.endpoint.local_addr()
    }

    /// Rotates the self-signed ECDSA P-256 certificate in place via
    /// `Endpoint::reload_config(cfg, false)` without rebinding the UDP socket
    /// or disrupting existing WebTransport sessions.
    ///
    /// Returns `Ok(Some(new_base64_hash))` in self-signed mode, or `Ok(None)`
    /// when CA-signed PEM files are configured.
    pub fn rotate_self_signed_now(&self) -> Result<Option<String>> {
        if !matches!(self.opts.identity, WtIdentitySource::SelfSigned { .. }) {
            return Ok(None);
        }
        let (new_config, digest) =
            build_wt_server_config(self.opts.bind_addr, &self.opts.identity)?;
        self.endpoint
            .reload_config(new_config, false)
            .context("Failed to reload rotated WebTransport TLS identity.")?;
        let new_hash = digest.as_ref().map(encode_cert_hash_base64);
        self.info.set_cert_hash(new_hash.clone());
        Ok(new_hash)
    }

    /// Serves incoming WebTransport connections until `shutdown` resolves.
    ///
    /// Cancels `endpoint.accept()` via `tokio::select!` *before* calling
    /// `endpoint.close(...)` so shutdown never triggers upstream `expect`
    /// panics.
    pub async fn serve<F>(self, state: Arc<ProxyState>, shutdown: F) -> Result<()>
    where
        F: Future<Output = ()>,
    {
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let mut tasks = JoinSet::new();

        let rotation_interval = match &self.opts.identity {
            WtIdentitySource::SelfSigned {
                rotation_interval, ..
            } => Some(*rotation_interval),
            WtIdentitySource::PemFiles { .. } => None,
        };
        let mut rotate_tick = rotation_interval.map(|interval| {
            let mut ticker = tokio::time::interval(interval);
            ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            ticker
        });
        if let Some(ticker) = rotate_tick.as_mut() {
            // Consume the immediate zero-delay first tick.
            ticker.tick().await;
        }

        let http_origin_port = self.opts.http_origin_port;
        let http_tls_active = self.opts.http_tls_active;
        let handshake_timeout = self.opts.handshake_timeout;

        tokio::pin!(shutdown);
        loop {
            while tasks.try_join_next().is_some() {}

            let rotate_fut = async {
                match rotate_tick.as_mut() {
                    Some(ticker) => {
                        ticker.tick().await;
                    },
                    None => std::future::pending::<()>().await,
                }
            };

            tokio::select! {
                _ = &mut shutdown => {
                    break;
                },
                _ = rotate_fut => {
                    match self.rotate_self_signed_now() {
                        Ok(Some(_)) => {
                            info!("Rotated self-signed WebTransport TLS certificate.");
                        },
                        Ok(None) => {},
                        Err(err) => {
                            warn!(error = %err, "Failed to rotate self-signed WebTransport TLS certificate.");
                        },
                    }
                },
                incoming = self.endpoint.accept() => {
                    let peer_ip = incoming.remote_address().ip();
                    let Some(slot_guard) = state.try_acquire_connection(peer_ip) else {
                        debug!(peer = %peer_ip, "Rejected WebTransport connection: concurrency limit reached.");
                        incoming.refuse();
                        continue;
                    };
                    let state = Arc::clone(&state);
                    let conn_shutdown = shutdown_rx.clone();
                    tasks.spawn(async move {
                        let _guard = slot_guard;
                        handle_incoming_wt_session(
                            incoming,
                            state,
                            http_origin_port,
                            http_tls_active,
                            handshake_timeout,
                            conn_shutdown,
                        )
                        .await;
                    });
                },
            }
        }

        // `endpoint.accept()` is now dropped; safe to close endpoint cleanly.
        let _ = shutdown_tx.send(true);
        self.endpoint
            .close(VarInt::from_u32(WT_CLOSE_NORMAL), b"shutdown");
        let _ = tokio::time::timeout(WT_GRACEFUL_SHUTDOWN_TIMEOUT, async {
            while tasks.join_next().await.is_some() {}
        })
        .await;
        tasks.abort_all();
        Ok(())
    }
}

#[cfg(test)]
#[path = "webtransport_tests.rs"]
mod tests;

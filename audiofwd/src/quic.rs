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

//! Opt-in mutually authenticated `iroh` QUIC audio transport (`--features quic`).
//!
//! Uses RFC 7250 Raw Public Keys (`EndpointId` + fail-closed `AuthorizedClients`
//! allowlist), `presets::Minimal` with `RelayMode::Disabled`, TLS 1.3 with
//! `aws-lc-rs` post-quantum `X25519MLKEM768`, one reliable priority
//! bidirectional control/fallback stream, and unreliable QUIC datagrams for
//! `Frame::AudioPacket` media frames (zero head-of-line blocking on packet
//! loss).

#![forbid(unsafe_code)]

use std::collections::HashSet;
use std::env;
use std::ffi::OsStr;
use std::fmt;
use std::fs;
use std::fs::DirBuilder;
use std::fs::OpenOptions;
use std::io;
use std::io::Write;
use std::net::SocketAddr;
use std::net::ToSocketAddrs;
use std::os::unix::fs::DirBuilderExt;
use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::UnixStream as StdUnixStream;
use std::path::Path;
use std::path::PathBuf;
use std::process;
use std::sync::Arc;
use std::sync::RwLock;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;
use std::time::Duration;

use anyhow::Context;
use anyhow::Result;
use anyhow::anyhow;
use anyhow::bail;
use iroh::Endpoint;
use iroh::EndpointAddr;
pub use iroh::EndpointId;
use iroh::RelayMode;
pub use iroh::SecretKey;
use iroh::TransportAddr;
use iroh::endpoint::AckFrequencyConfig;
use iroh::endpoint::AfterHandshakeOutcome;
use iroh::endpoint::ConnectOptions;
use iroh::endpoint::Connection;
use iroh::endpoint::EndpointHooks;
use iroh::endpoint::IdleTimeout;
use iroh::endpoint::Incoming;
use iroh::endpoint::NetReportConfig;
use iroh::endpoint::PortmapperConfig;
use iroh::endpoint::QuicTransportConfig;
use iroh::endpoint::RecvStream;
use iroh::endpoint::SendDatagramError;
use iroh::endpoint::SendStream;
use iroh::endpoint::VarInt;
use iroh::endpoint::presets;
use tokio::io::AsyncReadExt;
use tokio::io::AsyncWriteExt;
use tokio::net::UnixStream as TokioUnixStream;
use tokio::runtime::Builder as TokioRuntimeBuilder;
use tokio::runtime::Runtime;
use tokio::sync::Notify;
use tokio::sync::Semaphore;
use tokio::sync::mpsc;
use tracing::debug;
use tracing::info;
use tracing::warn;

use crate::protocol::AUDIO_PACKET_HEADER_LEN;
use crate::protocol::FRAME_HEADER_LEN;
use crate::protocol::KIND_AUDIO_PACKET;
use crate::protocol::MAGIC_HEADER;
use crate::protocol::MAX_PAYLOAD_LEN;
use crate::protocol::decode_audio_datagram;

#[cfg(test)]
#[path = "quic_tests.rs"]
mod tests;

/// Application-Layer Protocol Negotiation identifier for `audiofwd` over QUIC.
pub const WPRS_AUDIO_QUIC_ALPN: &[u8] = b"wprs/audio/1";

/// QUIC datagram receive and send buffer cap (`32 KiB`).
pub const AUDIO_DATAGRAM_BUFFER_BYTES: usize = 32 * 1024;

const UNAUTHORIZED_CLOSE_CODE: u32 = 403;
const PROTOCOL_ERROR_CLOSE_CODE: u32 = 400;
const CONTROL_STREAM_PRIORITY: i32 = 10;
const DEFAULT_QUIC_KEEPALIVE: Duration = Duration::from_secs(5);
const DEFAULT_QUIC_IDLE_TIMEOUT: Duration = Duration::from_secs(30);
const DEFAULT_QUIC_INITIAL_RTT: Duration = Duration::from_millis(50);
const DEFAULT_QUIC_MAX_ACK_DELAY: Duration = Duration::from_millis(2);
const DEFAULT_CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
const SERVER_ACCEPT_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(5);
const ENDPOINT_CLOSE_TIMEOUT: Duration = Duration::from_millis(500);
const STREAM_FINISH_TIMEOUT: Duration = Duration::from_millis(200);
const MAX_CONCURRENT_ACCEPTS: usize = 16;
const CONTROL_CHANNEL_CAPACITY: usize = 32;
const DATAGRAM_CHANNEL_CAPACITY: usize = 16;

/// Transport telemetry snapshot for a QUIC audio bridge.
#[derive(Debug, Copy, Clone, Default, Eq, PartialEq)]
pub struct QuicBridgeStats {
    pub datagrams_sent: u64,
    pub datagrams_received: u64,
    pub reliable_audio_fallbacks_sent: u64,
    pub reliable_audio_fallbacks_received: u64,
    pub invalid_datagrams_dropped: u64,
}

#[derive(Debug, Default)]
struct QuicBridgeCounters {
    datagrams_sent: AtomicU64,
    datagrams_received: AtomicU64,
    reliable_audio_fallbacks_sent: AtomicU64,
    reliable_audio_fallbacks_received: AtomicU64,
    invalid_datagrams_dropped: AtomicU64,
}

impl QuicBridgeCounters {
    fn snapshot(&self) -> QuicBridgeStats {
        QuicBridgeStats {
            datagrams_sent: self.datagrams_sent.load(Ordering::Relaxed),
            datagrams_received: self.datagrams_received.load(Ordering::Relaxed),
            reliable_audio_fallbacks_sent: self
                .reliable_audio_fallbacks_sent
                .load(Ordering::Relaxed),
            reliable_audio_fallbacks_received: self
                .reliable_audio_fallbacks_received
                .load(Ordering::Relaxed),
            invalid_datagrams_dropped: self.invalid_datagrams_dropped.load(Ordering::Relaxed),
        }
    }
}

/// Shared multi-threaded Tokio runtime dedicated to `iroh` QUIC audio I/O.
struct QuicRuntime {
    runtime: Runtime,
}

impl fmt::Debug for QuicRuntime {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("QuicRuntime").finish_non_exhaustive()
    }
}

impl QuicRuntime {
    fn new(thread_name: &'static str) -> Result<Arc<Self>> {
        let runtime = TokioRuntimeBuilder::new_multi_thread()
            .worker_threads(2)
            .thread_name(thread_name)
            .enable_all()
            .build()
            .context("Failed to initialize Tokio runtime for QUIC audio transport.")?;
        Ok(Arc::new(Self { runtime }))
    }

    fn handle(&self) -> &tokio::runtime::Handle {
        self.runtime.handle()
    }
}

fn parse_hex_32(raw: &str) -> Result<[u8; 32]> {
    let trimmed = raw.trim();
    if trimmed.len() != 64 || !trimmed.is_ascii() {
        bail!(
            "Invalid 32-byte hex value: expected 64 ASCII hexadecimal characters (got {}).",
            trimmed.len(),
        );
    }
    let bytes = trimmed.as_bytes();
    let mut out = [0u8; 32];
    for i in 0..32 {
        let hi = hex_nibble(bytes[2 * i])?;
        let lo = hex_nibble(bytes[2 * i + 1])?;
        out[i] = (hi << 4) | lo;
    }
    Ok(out)
}

fn hex_nibble(b: u8) -> Result<u8> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => bail!("Invalid hexadecimal byte 0x{b:02x}."),
    }
}

fn format_hex_32(bytes: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Parses a 64-character hexadecimal string into a validated Ed25519
/// [`EndpointId`].
pub fn parse_endpoint_id(raw: &str) -> Result<EndpointId> {
    let bytes = parse_hex_32(raw)?;
    EndpointId::from_bytes(&bytes)
        .map_err(|err| anyhow!("Invalid Ed25519 QUIC EndpointId {raw:?}: {err}"))
}

/// Formats an [`EndpointId`] as 64 lowercase hexadecimal characters.
pub fn format_endpoint_id(id: EndpointId) -> String {
    format_hex_32(id.as_bytes())
}

/// Parsed `<HOST:PORT>` pair supporting IPv4, bracketed IPv6, and DNS hostnames.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct QuicHostPort {
    pub host: String,
    pub port: u16,
}

impl fmt::Display for QuicHostPort {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.host.contains(':') {
            write!(f, "[{}]:{}", self.host, self.port)
        } else {
            write!(f, "{}:{}", self.host, self.port)
        }
    }
}

/// Parses a `<HOST:PORT>` (or `[IPv6]:PORT`) endpoint string.
pub fn parse_host_port(raw: &str, allow_zero_port: bool) -> Result<QuicHostPort> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.bytes().any(|b| b.is_ascii_control() || b == b' ') {
        bail!(
            "Invalid QUIC host:port {raw:?}: must be non-empty without whitespace or control chars."
        );
    }
    let (host, port_str) = if let Some(rest) = trimmed.strip_prefix('[') {
        let Some((ipv6, after)) = rest.split_once("]:") else {
            bail!("Invalid IPv6 QUIC address {raw:?}: expected '[addr]:port'.");
        };
        (ipv6, after)
    } else {
        let Some((h, p)) = trimmed.rsplit_once(':') else {
            bail!("Invalid QUIC address {raw:?}: expected 'host:port'.");
        };
        if h.contains(':') {
            bail!("Invalid IPv6 QUIC address {raw:?}: wrap IPv6 literals in '[...]:port'.");
        }
        (h, p)
    };
    if host.is_empty() {
        bail!("Invalid QUIC address {raw:?}: host must not be empty.");
    }
    let port: u16 = port_str
        .parse()
        .with_context(|| format!("Invalid QUIC port in {raw:?}."))?;
    if !allow_zero_port && port == 0 {
        bail!("Invalid QUIC address {raw:?}: port must be non-zero.");
    }
    Ok(QuicHostPort {
        host: host.to_string(),
        port,
    })
}

/// Parsed `--quic-connect <ENDPOINT_ID@HOST:PORT>` client target.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct QuicConnectTarget {
    pub endpoint_id: EndpointId,
    pub addr: QuicHostPort,
}

impl fmt::Display for QuicConnectTarget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}@{}", format_endpoint_id(self.endpoint_id), self.addr)
    }
}

/// Parses `<ENDPOINT_ID@HOST:PORT>` into a validated [`QuicConnectTarget`].
pub fn parse_quic_connect_target(raw: &str) -> Result<QuicConnectTarget> {
    let trimmed = raw.trim();
    let Some((id_part, addr_part)) = trimmed.split_once('@') else {
        bail!("Invalid --quic-connect target {raw:?}: expected '<ENDPOINT_ID>@<HOST:PORT>'.");
    };
    let endpoint_id = parse_endpoint_id(id_part)
        .with_context(|| format!("Invalid EndpointId in --quic-connect target {raw:?}."))?;
    let addr = parse_host_port(addr_part, false)?;
    Ok(QuicConnectTarget { endpoint_id, addr })
}

fn resolve_host_port(entry: &QuicHostPort) -> Result<Vec<SocketAddr>> {
    let mut resolved = Vec::new();
    let iter = (entry.host.as_str(), entry.port)
        .to_socket_addrs()
        .with_context(|| format!("Failed to resolve QUIC UDP address {entry}."))?;
    for sock_addr in iter {
        if !resolved.contains(&sock_addr) {
            resolved.push(sock_addr);
        }
    }
    if resolved.is_empty() {
        bail!("QUIC UDP address {entry} resolved to no socket addresses.");
    }
    Ok(resolved)
}

fn default_xdg_dir(env_key: &str, home_subpath: &str) -> Result<PathBuf> {
    if let Some(dir) = env::var_os(env_key).filter(|d| !d.is_empty()) {
        return Ok(PathBuf::from(dir).join("audiofwd"));
    }
    let home = env::var_os("HOME")
        .filter(|h| !h.is_empty())
        .ok_or_else(|| anyhow!("Neither {env_key} nor HOME is set."))?;
    Ok(PathBuf::from(home).join(home_subpath).join("audiofwd"))
}

/// Returns the default persistent QUIC server key path
/// (`$XDG_STATE_HOME/audiofwd/quic-server.key`).
pub fn default_server_key_path() -> Result<PathBuf> {
    default_xdg_dir("XDG_STATE_HOME", ".local/state")
        .map(|d| d.join("quic-server.key"))
        .context("Unable to determine default QUIC server key path; pass --quic-key <PATH>.")
}

/// Returns the default persistent QUIC client key path
/// (`$XDG_STATE_HOME/audiofwd/quic-client.key`).
pub fn default_client_key_path() -> Result<PathBuf> {
    default_xdg_dir("XDG_STATE_HOME", ".local/state")
        .map(|d| d.join("quic-client.key"))
        .context("Unable to determine default QUIC client key path; pass --quic-key <PATH>.")
}

/// Returns the default static `authorized_clients` allowlist path
/// (`$XDG_CONFIG_HOME/audiofwd/authorized_clients`).
pub fn default_authorized_clients_path() -> Result<PathBuf> {
    default_xdg_dir("XDG_CONFIG_HOME", ".config")
        .map(|d| d.join("authorized_clients"))
        .context(
            "Unable to determine default QUIC authorized_clients path; pass --quic-authorized-clients <PATH>.",
        )
}

fn read_verified_secret_key(path: &Path) -> Result<SecretKey> {
    let meta = fs::symlink_metadata(path)
        .with_context(|| format!("Failed to stat QUIC private key file {}.", path.display()))?;
    if !meta.file_type().is_file() {
        bail!(
            "Refusing to load QUIC private key {}: path must be a regular file (not a symlink or directory).",
            path.display(),
        );
    }
    let mode = meta.permissions().mode() & 0o777;
    if (mode & 0o077) != 0 {
        bail!(
            "Refusing to load QUIC private key {} with insecure permissions {:04o}: run `chmod 600 {}`.",
            path.display(),
            mode,
            path.display(),
        );
    }
    let contents = fs::read_to_string(path)
        .with_context(|| format!("Failed to read QUIC private key file {}.", path.display()))?;
    // Never include file contents in errors so secret material cannot leak.
    let bytes = parse_hex_32(contents.trim()).map_err(|_| {
        anyhow!(
            "Invalid QUIC private key in {}: expected 64 hexadecimal characters (32-byte Ed25519 seed).",
            path.display(),
        )
    })?;
    Ok(SecretKey::from_bytes(&bytes))
}

fn create_secret_key_atomic_no_clobber(path: &Path, key: &SecretKey) -> io::Result<bool> {
    static NEXT_TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

    let parent = path.parent().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "QUIC private key path has no parent directory.",
        )
    })?;
    let file_name = path
        .file_name()
        .and_then(OsStr::to_str)
        .filter(|name| !name.is_empty())
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "QUIC private key path has no valid UTF-8 file name.",
            )
        })?;

    if !parent.as_os_str().is_empty() {
        DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(parent)?;
    }

    let mut encoded = format_hex_32(&key.to_bytes());
    encoded.push('\n');

    let pid = process::id();
    let (mut file, tmp_path) = loop {
        let seq = NEXT_TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_path = parent.join(format!(".{file_name}.{pid}.{seq}.tmp"));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&tmp_path)
        {
            Ok(file) => break (file, tmp_path),
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(err),
        }
    };

    let write_res = (|| -> io::Result<()> {
        file.set_permissions(fs::Permissions::from_mode(0o600))?;
        file.write_all(encoded.as_bytes())?;
        file.sync_all()?;
        Ok(())
    })();
    drop(file);

    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }

    match fs::hard_link(&tmp_path, path) {
        Ok(()) => {
            let _ = fs::remove_file(&tmp_path);
            Ok(true)
        },
        Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {
            let _ = fs::remove_file(&tmp_path);
            Ok(false)
        },
        Err(err) if err.kind() == io::ErrorKind::Unsupported => {
            if let Err(rename_err) = fs::rename(&tmp_path, path) {
                let _ = fs::remove_file(&tmp_path);
                return Err(rename_err);
            }
            Ok(true)
        },
        Err(err) => {
            let _ = fs::remove_file(&tmp_path);
            Err(err)
        },
    }
}

/// Loads a persistent Ed25519 [`SecretKey`] from `path` or atomically creates
/// one with `0o600` permissions on first use, rejecting symlinks and
/// group/world-accessible key files.
pub fn load_or_create_secret_key(path: &Path) -> Result<SecretKey> {
    match fs::symlink_metadata(path) {
        Ok(_) => read_verified_secret_key(path),
        Err(err) if err.kind() == io::ErrorKind::NotFound => {
            let generated = SecretKey::generate();
            let created =
                create_secret_key_atomic_no_clobber(path, &generated).with_context(|| {
                    format!("Failed to persist QUIC private key to {}.", path.display())
                })?;
            if created {
                Ok(generated)
            } else {
                read_verified_secret_key(path)
            }
        },
        Err(err) => Err(err)
            .with_context(|| format!("Failed to stat QUIC private key file {}.", path.display())),
    }
}

/// Thread-safe, fail-closed Ed25519 peer allowlist for `audiofwdd --quic-listen`.
#[derive(Debug, Clone, Default)]
pub struct AuthorizedClients {
    ids: Arc<RwLock<HashSet<EndpointId>>>,
}

impl AuthorizedClients {
    /// Creates an empty fail-closed allowlist (rejecting all peers until entries
    /// are added).
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an allowlist populated with `ids`.
    pub fn from_ids(ids: impl IntoIterator<Item = EndpointId>) -> Self {
        Self {
            ids: Arc::new(RwLock::new(ids.into_iter().collect())),
        }
    }

    /// Parses an `authorized_clients` file (one 64-hex `EndpointId` per line;
    /// `#` comments and blank lines are ignored).
    pub fn load_file(path: &Path, missing_ok: bool) -> Result<Self> {
        let contents = match fs::read_to_string(path) {
            Ok(text) => text,
            Err(err) if missing_ok && err.kind() == io::ErrorKind::NotFound => {
                return Ok(Self::new());
            },
            Err(err) => {
                return Err(err).with_context(|| {
                    format!(
                        "Failed to read QUIC authorized_clients file {}.",
                        path.display(),
                    )
                });
            },
        };
        let mut ids = HashSet::new();
        for (idx, raw_line) in contents.lines().enumerate() {
            let line_num = idx + 1;
            let stripped = raw_line.split('#').next().unwrap_or("").trim();
            if stripped.is_empty() {
                continue;
            }
            let id = parse_endpoint_id(stripped).with_context(|| {
                format!("Malformed EndpointId at {}:{line_num}.", path.display())
            })?;
            ids.insert(id);
        }
        Ok(Self::from_ids(ids))
    }

    /// Adds a peer `EndpointId` to the allowlist.
    pub fn insert(&self, id: EndpointId) {
        self.ids
            .write()
            .expect("allowlist rwlock poisoned")
            .insert(id);
    }

    /// Returns `true` iff `id` is authorized.
    pub fn is_authorized(&self, id: &EndpointId) -> bool {
        self.ids
            .read()
            .expect("allowlist rwlock poisoned")
            .contains(id)
    }

    /// Returns the number of authorized peer `EndpointId`s.
    pub fn len(&self) -> usize {
        self.ids.read().expect("allowlist rwlock poisoned").len()
    }

    /// Returns `true` when no peers are authorized.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[derive(Debug, Clone)]
struct AuthorizedClientsHook {
    allowed: AuthorizedClients,
}

impl EndpointHooks for AuthorizedClientsHook {
    async fn after_handshake(&self, conn: &Connection) -> AfterHandshakeOutcome {
        let remote = conn.remote_id();
        if self.allowed.is_authorized(&remote) {
            AfterHandshakeOutcome::Accept
        } else {
            warn!(
                remote_id = %remote,
                "Rejecting unauthorized QUIC audio client at TLS 1.3 handshake.",
            );
            AfterHandshakeOutcome::Reject {
                error_code: VarInt::from_u32(UNAUTHORIZED_CLOSE_CODE),
                reason: b"unauthorized".to_vec(),
            }
        }
    }
}

/// Returns the explicit `aws-lc-rs` TLS 1.3 crypto provider (preferring hybrid
/// post-quantum `X25519MLKEM768`) passed to every `iroh` endpoint.
pub(crate) fn quic_crypto_provider() -> Arc<rustls::crypto::CryptoProvider> {
    Arc::new(rustls::crypto::aws_lc_rs::default_provider())
}

fn build_net_report_config() -> NetReportConfig {
    let mut cfg = NetReportConfig::minimal();
    cfg.captive_portal_check = false;
    cfg
}

pub(crate) fn build_audio_transport_config(is_server: bool) -> QuicTransportConfig {
    let mut ack_freq = AckFrequencyConfig::default();
    ack_freq.max_ack_delay(Some(DEFAULT_QUIC_MAX_ACK_DELAY));
    QuicTransportConfig::builder()
        .keep_alive_interval(DEFAULT_QUIC_KEEPALIVE)
        .max_idle_timeout(Some(
            IdleTimeout::try_from(DEFAULT_QUIC_IDLE_TIMEOUT).expect("30s fits in QUIC IdleTimeout"),
        ))
        .default_path_max_idle_timeout(DEFAULT_QUIC_IDLE_TIMEOUT)
        .initial_rtt(DEFAULT_QUIC_INITIAL_RTT)
        .ack_frequency_config(Some(ack_freq))
        .max_concurrent_uni_streams(VarInt::from_u32(0))
        .max_concurrent_bidi_streams(VarInt::from_u32(if is_server { 1 } else { 0 }))
        .datagram_receive_buffer_size(Some(AUDIO_DATAGRAM_BUFFER_BYTES))
        .datagram_send_buffer_size(AUDIO_DATAGRAM_BUFFER_BYTES)
        .build()
}

async fn read_framed_message<R: AsyncReadExt + Unpin>(
    reader: &mut R,
) -> io::Result<Option<(u8, Vec<u8>)>> {
    let mut hdr = [0u8; FRAME_HEADER_LEN];
    match reader.read_exact(&mut hdr).await {
        Ok(_) => {},
        Err(err) if err.kind() == io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(err) => return Err(err),
    }
    let kind = hdr[0];
    let payload_len = usize::from(u16::from_be_bytes([hdr[1], hdr[2]]));
    if payload_len > MAX_PAYLOAD_LEN {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "Frame kind 0x{kind:02x} payload length {payload_len} exceeds {MAX_PAYLOAD_LEN}."
            ),
        ));
    }
    let mut payload = vec![0u8; payload_len];
    reader.read_exact(&mut payload).await?;
    Ok(Some((kind, payload)))
}

fn encode_raw_frame(kind: u8, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(FRAME_HEADER_LEN + payload.len());
    out.push(kind);
    out.extend_from_slice(&(payload.len() as u16).to_be_bytes());
    out.extend_from_slice(payload);
    out
}

async fn bridge_quic_connection(
    conn: Connection,
    mut control_send: SendStream,
    mut control_recv: RecvStream,
    local_unix: StdUnixStream,
    counters: Arc<QuicBridgeCounters>,
    shutdown: Arc<Notify>,
) {
    if let Err(err) = local_unix.set_nonblocking(true) {
        warn!("Failed to set QUIC bridge Unix socket non-blocking: {err}");
        conn.close(VarInt::from_u32(PROTOCOL_ERROR_CLOSE_CODE), b"local io");
        return;
    }
    let tokio_unix = match TokioUnixStream::from_std(local_unix) {
        Ok(stream) => stream,
        Err(err) => {
            warn!("Failed to register QUIC bridge Unix socket with Tokio: {err}");
            conn.close(VarInt::from_u32(PROTOCOL_ERROR_CLOSE_CODE), b"local io");
            return;
        },
    };
    let _ = control_send.set_priority(CONTROL_STREAM_PRIORITY);
    let (mut unix_read, mut unix_write) = tokio_unix.into_split();

    let out_conn = conn.clone();
    let out_counters = Arc::clone(&counters);
    let out_shutdown = Arc::clone(&shutdown);
    let mut outbound_task = tokio::spawn(async move {
        let mut magic = [0u8; MAGIC_HEADER.len()];
        let magic_ok = tokio::select! {
            () = out_shutdown.notified() => return,
            res = unix_read.read_exact(&mut magic) => res.is_ok(),
        };
        if !magic_ok || &magic != MAGIC_HEADER {
            return;
        }
        if control_send.write_all(MAGIC_HEADER).await.is_err() {
            return;
        }

        loop {
            let maybe_frame = tokio::select! {
                () = out_shutdown.notified() => break,
                res = read_framed_message(&mut unix_read) => match res {
                    Ok(frame) => frame,
                    Err(err) => {
                        debug!("QUIC outbound bridge Unix read error: {err}");
                        break;
                    },
                },
            };
            let Some((kind, payload)) = maybe_frame else {
                break;
            };

            if kind == KIND_AUDIO_PACKET {
                if payload.len() <= AUDIO_PACKET_HEADER_LEN || payload.len() > MAX_PAYLOAD_LEN {
                    debug!(
                        len = payload.len(),
                        "Dropping malformed outbound AudioPacket."
                    );
                    break;
                }
                let sent_dgram = if out_conn
                    .max_datagram_size()
                    .is_some_and(|max| payload.len() <= max)
                {
                    match out_conn.send_datagram(payload.clone().into()) {
                        Ok(()) => {
                            out_counters.datagrams_sent.fetch_add(1, Ordering::Relaxed);
                            true
                        },
                        Err(
                            SendDatagramError::TooLarge
                            | SendDatagramError::UnsupportedByPeer
                            | SendDatagramError::Disabled,
                        ) => false,
                        Err(SendDatagramError::ConnectionLost(_)) => break,
                    }
                } else {
                    false
                };
                if sent_dgram {
                    continue;
                }
                out_counters
                    .reliable_audio_fallbacks_sent
                    .fetch_add(1, Ordering::Relaxed);
            }

            let wire = encode_raw_frame(kind, &payload);
            if control_send.write_all(&wire).await.is_err() {
                break;
            }
        }

        let _ = control_send.finish();
        let _ = tokio::time::timeout(STREAM_FINISH_TIMEOUT, control_send.stopped()).await;
    });

    let in_conn = conn.clone();
    let in_counters = Arc::clone(&counters);
    let in_shutdown = Arc::clone(&shutdown);
    let mut inbound_task = tokio::spawn(async move {
        // Forward `MAGIC_HEADER` and the first control frame (`ClientHello` /
        // `ServerHello` / `Error`) before opening the datagram path so
        // reordered datagrams can never preempt the handshake.
        let mut magic = [0u8; MAGIC_HEADER.len()];
        let magic_ok = tokio::select! {
            () = in_shutdown.notified() => return,
            res = control_recv.read_exact(&mut magic) => res.is_ok(),
        };
        if !magic_ok || &magic != MAGIC_HEADER {
            return;
        }
        if unix_write.write_all(MAGIC_HEADER).await.is_err() {
            return;
        }

        let first_frame = tokio::select! {
            () = in_shutdown.notified() => return,
            res = read_framed_message(&mut control_recv) => match res {
                Ok(Some(frame)) => frame,
                _ => return,
            },
        };
        let first_wire = encode_raw_frame(first_frame.0, &first_frame.1);
        if unix_write.write_all(&first_wire).await.is_err() {
            return;
        }

        let (ctrl_tx, mut ctrl_rx) = mpsc::channel::<Vec<u8>>(CONTROL_CHANNEL_CAPACITY);
        let (dgram_tx, mut dgram_rx) = mpsc::channel::<Vec<u8>>(DATAGRAM_CHANNEL_CAPACITY);

        let ctrl_counters = Arc::clone(&in_counters);
        let ctrl_reader = tokio::spawn(async move {
            while let Ok(Some((kind, payload))) = read_framed_message(&mut control_recv).await {
                if kind == KIND_AUDIO_PACKET {
                    ctrl_counters
                        .reliable_audio_fallbacks_received
                        .fetch_add(1, Ordering::Relaxed);
                }
                let wire = encode_raw_frame(kind, &payload);
                if ctrl_tx.send(wire).await.is_err() {
                    break;
                }
            }
        });

        let dgram_counters = Arc::clone(&in_counters);
        let dgram_reader = tokio::spawn(async move {
            loop {
                let dgram = match in_conn.read_datagram().await {
                    Ok(bytes) => bytes,
                    Err(_) => break,
                };
                if decode_audio_datagram(&dgram).is_err() {
                    dgram_counters
                        .invalid_datagrams_dropped
                        .fetch_add(1, Ordering::Relaxed);
                    continue;
                }
                dgram_counters
                    .datagrams_received
                    .fetch_add(1, Ordering::Relaxed);
                let wire = encode_raw_frame(KIND_AUDIO_PACKET, &dgram);
                // Shed stale datagrams if the local Unix socket stalls rather
                // than backpressuring QUIC datagram reception.
                let _ = dgram_tx.try_send(wire);
            }
        });

        loop {
            let next_wire = tokio::select! {
                biased;
                () = in_shutdown.notified() => break,
                maybe_ctrl = ctrl_rx.recv() => match maybe_ctrl {
                    Some(bytes) => bytes,
                    None => break,
                },
                maybe_dgram = dgram_rx.recv() => match maybe_dgram {
                    Some(bytes) => bytes,
                    None => match ctrl_rx.recv().await {
                        Some(bytes) => bytes,
                        None => break,
                    },
                },
            };
            if unix_write.write_all(&next_wire).await.is_err() {
                break;
            }
        }

        ctrl_reader.abort();
        dgram_reader.abort();
    });

    tokio::select! {
        _ = &mut outbound_task => {
            inbound_task.abort();
        },
        _ = &mut inbound_task => {
            outbound_task.abort();
        },
        () = shutdown.notified() => {
            outbound_task.abort();
            inbound_task.abort();
        },
    }

    conn.close(VarInt::from_u32(0), b"closed");
}

/// Configuration for [`QuicAudioServerBridge`].
#[derive(Debug, Clone)]
pub struct QuicAudioServerConfig {
    pub secret_key: SecretKey,
    pub authorized_clients: AuthorizedClients,
}

impl QuicAudioServerConfig {
    /// Loads (or creates with `0o600` permissions) the server Ed25519 keypair
    /// and loads the static `authorized_clients` allowlist.
    pub fn load(key_path: Option<&Path>, authorized_clients_path: Option<&Path>) -> Result<Self> {
        let resolved_key = match key_path {
            Some(path) => path.to_path_buf(),
            None => default_server_key_path()?,
        };
        let secret_key = load_or_create_secret_key(&resolved_key)?;
        let (auth_path, missing_ok) = match authorized_clients_path {
            Some(path) => (path.to_path_buf(), false),
            None => (default_authorized_clients_path()?, true),
        };
        let authorized_clients = AuthorizedClients::load_file(&auth_path, missing_ok)?;
        if authorized_clients.is_empty() {
            warn!(
                allowlist = %auth_path.display(),
                "QUIC authorized_clients allowlist is empty; all incoming QUIC audio clients will be rejected.",
            );
        }
        Ok(Self {
            secret_key,
            authorized_clients,
        })
    }
}

async fn handle_incoming_audio_quic(
    incoming: Incoming,
    authorized: AuthorizedClients,
    target_unix_socket: PathBuf,
    counters: Arc<QuicBridgeCounters>,
    shutdown: Arc<Notify>,
) {
    let accepting = match incoming.accept() {
        Ok(accepting) => accepting,
        Err(err) => {
            debug!("Dropping invalid incoming QUIC audio packet: {err}");
            return;
        },
    };
    let conn = match tokio::time::timeout(SERVER_ACCEPT_HANDSHAKE_TIMEOUT, accepting).await {
        Ok(Ok(conn)) => conn,
        Ok(Err(err)) => {
            debug!("Incoming QUIC audio handshake did not complete: {err}");
            return;
        },
        Err(_) => {
            debug!("Incoming QUIC audio handshake timed out.");
            return;
        },
    };

    let remote_id = conn.remote_id();
    if !authorized.is_authorized(&remote_id) {
        warn!(
            remote_id = %remote_id,
            "Rejecting unauthorized QUIC audio client after handshake.",
        );
        conn.close(VarInt::from_u32(UNAUTHORIZED_CLOSE_CODE), b"unauthorized");
        return;
    }

    let (control_send, control_recv) =
        match tokio::time::timeout(SERVER_ACCEPT_HANDSHAKE_TIMEOUT, conn.accept_bi()).await {
            Ok(Ok(pair)) => pair,
            Ok(Err(err)) => {
                debug!(%remote_id, "Failed to accept QUIC audio control stream: {err}");
                conn.close(
                    VarInt::from_u32(PROTOCOL_ERROR_CLOSE_CODE),
                    b"control stream failed",
                );
                return;
            },
            Err(_) => {
                debug!(%remote_id, "Timed out waiting for QUIC audio control stream.");
                conn.close(
                    VarInt::from_u32(PROTOCOL_ERROR_CLOSE_CODE),
                    b"control stream timeout",
                );
                return;
            },
        };

    let local_unix = match StdUnixStream::connect(&target_unix_socket) {
        Ok(stream) => stream,
        Err(err) => {
            warn!(
                socket = %target_unix_socket.display(),
                "Failed to connect QUIC audio bridge to local audiofwdd Unix socket: {err}",
            );
            conn.close(
                VarInt::from_u32(PROTOCOL_ERROR_CLOSE_CODE),
                b"backend unavailable",
            );
            return;
        },
    };

    info!(
        remote_id = %format_endpoint_id(remote_id),
        max_datagram = ?conn.max_datagram_size(),
        "Accepted authenticated QUIC audio client.",
    );
    bridge_quic_connection(
        conn,
        control_send,
        control_recv,
        local_unix,
        counters,
        shutdown,
    )
    .await;
}

/// Server-side `iroh` QUIC audio bridge accepting mutually authenticated
/// `wprs/audio/1` connections and bridging their control stream + unreliable
/// audio datagrams into `audiofwdd`'s local Unix socket.
pub struct QuicAudioServerBridge {
    runtime: Arc<QuicRuntime>,
    endpoint: Endpoint,
    bound_addrs: Vec<SocketAddr>,
    counters: Arc<QuicBridgeCounters>,
    closed: Arc<AtomicBool>,
    shutdown: Arc<Notify>,
}

impl fmt::Debug for QuicAudioServerBridge {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("QuicAudioServerBridge")
            .field("endpoint_id", &self.endpoint.id())
            .field("bound_addrs", &self.bound_addrs)
            .finish()
    }
}

impl QuicAudioServerBridge {
    /// Binds the QUIC server endpoint on `listen_addr` and starts accepting
    /// connections, forwarding each authorized session into `target_unix_socket`.
    pub fn bind(
        listen_addr: &QuicHostPort,
        server_config: QuicAudioServerConfig,
        target_unix_socket: PathBuf,
    ) -> Result<Self> {
        let resolved_addrs = resolve_host_port(listen_addr)?;
        let runtime = QuicRuntime::new("audiofwdd-quic")?;
        let secret_key = server_config.secret_key;
        let authorized_clients = server_config.authorized_clients;

        let endpoint = runtime.handle().block_on(async {
            let mut builder = Endpoint::builder(presets::Minimal)
                .crypto_provider(quic_crypto_provider())
                .secret_key(secret_key)
                .portmapper_config(PortmapperConfig::Disabled)
                .net_report_config(build_net_report_config())
                .relay_mode(RelayMode::Disabled)
                .transport_config(build_audio_transport_config(true))
                .alpns(vec![WPRS_AUDIO_QUIC_ALPN.to_vec()])
                .hooks(AuthorizedClientsHook {
                    allowed: authorized_clients.clone(),
                })
                .clear_ip_transports();

            let mut bound_v4 = false;
            let mut bound_v6 = false;
            for addr in &resolved_addrs {
                match addr {
                    SocketAddr::V4(_) if !bound_v4 => {
                        builder = builder.bind_addr(*addr).map_err(|err| {
                            anyhow!("Failed to bind QUIC audio IPv4 address {addr}: {err}")
                        })?;
                        bound_v4 = true;
                    },
                    SocketAddr::V6(_) if !bound_v6 => {
                        builder = builder.bind_addr(*addr).map_err(|err| {
                            anyhow!("Failed to bind QUIC audio IPv6 address {addr}: {err}")
                        })?;
                        bound_v6 = true;
                    },
                    _ => {},
                }
            }

            builder
                .bind()
                .await
                .map_err(|err| anyhow!("Failed to bind iroh QUIC audio server endpoint: {err}"))
        })?;

        let bound_addrs = endpoint.bound_sockets();
        let counters = Arc::new(QuicBridgeCounters::default());
        let closed = Arc::new(AtomicBool::new(false));
        let shutdown = Arc::new(Notify::new());

        let task_ep = endpoint.clone();
        let task_closed = Arc::clone(&closed);
        let task_shutdown = Arc::clone(&shutdown);
        let task_counters = Arc::clone(&counters);
        let accept_sem = Arc::new(Semaphore::new(MAX_CONCURRENT_ACCEPTS));
        runtime.handle().spawn(async move {
            loop {
                let incoming = tokio::select! {
                    () = task_shutdown.notified() => break,
                    res = task_ep.accept() => match res {
                        Some(inc) => inc,
                        None => break,
                    },
                };
                if task_closed.load(Ordering::Acquire) {
                    break;
                }
                let Ok(permit) = Arc::clone(&accept_sem).try_acquire_owned() else {
                    warn!("Refusing incoming QUIC audio connection: concurrent handshake limit reached.");
                    incoming.refuse();
                    continue;
                };
                let auth = authorized_clients.clone();
                let unix_path = target_unix_socket.clone();
                let ctr = Arc::clone(&task_counters);
                let stop = Arc::clone(&task_shutdown);
                tokio::spawn(async move {
                    let _permit = permit;
                    handle_incoming_audio_quic(incoming, auth, unix_path, ctr, stop).await;
                });
            }
        });

        Ok(Self {
            runtime,
            endpoint,
            bound_addrs,
            counters,
            closed,
            shutdown,
        })
    }

    /// Returns this server's Ed25519 [`EndpointId`].
    pub fn endpoint_id(&self) -> EndpointId {
        self.endpoint.id()
    }

    /// Returns the local UDP socket addresses bound by this endpoint.
    pub fn bound_addrs(&self) -> &[SocketAddr] {
        &self.bound_addrs
    }

    /// Returns a snapshot of datagram and reliable-fallback bridge counters.
    pub fn stats(&self) -> QuicBridgeStats {
        self.counters.snapshot()
    }
}

impl Drop for QuicAudioServerBridge {
    fn drop(&mut self) {
        if self.closed.swap(true, Ordering::AcqRel) {
            return;
        }
        self.shutdown.notify_waiters();
        let endpoint = self.endpoint.clone();
        self.runtime.handle().block_on(async {
            let _ = tokio::time::timeout(ENDPOINT_CLOSE_TIMEOUT, endpoint.close()).await;
        });
    }
}

/// Client-side reusable `iroh` QUIC audio bridge dialing a remote
/// [`QuicAudioServerBridge`] and returning a local `UnixStream` bridged to the
/// QUIC control stream + unreliable audio datagrams.
pub struct QuicAudioClientBridge {
    runtime: Arc<QuicRuntime>,
    endpoint: Endpoint,
    target: QuicConnectTarget,
    counters: Arc<QuicBridgeCounters>,
    closed: Arc<AtomicBool>,
    shutdown: Arc<Notify>,
}

impl fmt::Debug for QuicAudioClientBridge {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("QuicAudioClientBridge")
            .field("endpoint_id", &self.endpoint.id())
            .field("target", &self.target)
            .finish()
    }
}

impl QuicAudioClientBridge {
    /// Creates a reusable client QUIC endpoint configured with `secret_key`
    /// targeting `target`.
    pub fn new(secret_key: SecretKey, target: QuicConnectTarget) -> Result<Self> {
        let runtime = QuicRuntime::new("audiofwd-quic")?;
        let endpoint = runtime.handle().block_on(async {
            Endpoint::builder(presets::Minimal)
                .crypto_provider(quic_crypto_provider())
                .secret_key(secret_key)
                .portmapper_config(PortmapperConfig::Disabled)
                .net_report_config(build_net_report_config())
                .relay_mode(RelayMode::Disabled)
                .transport_config(build_audio_transport_config(false))
                .bind()
                .await
                .map_err(|err| anyhow!("Failed to bind iroh QUIC audio client endpoint: {err}"))
        })?;
        Ok(Self {
            runtime,
            endpoint,
            target,
            counters: Arc::new(QuicBridgeCounters::default()),
            closed: Arc::new(AtomicBool::new(false)),
            shutdown: Arc::new(Notify::new()),
        })
    }

    /// Loads (or creates with `0o600` permissions) the client Ed25519 keypair
    /// and constructs a [`QuicAudioClientBridge`] targeting `target`.
    pub fn load(key_path: Option<&Path>, target: QuicConnectTarget) -> Result<Self> {
        let resolved_key = match key_path {
            Some(path) => path.to_path_buf(),
            None => default_client_key_path()?,
        };
        let secret_key = load_or_create_secret_key(&resolved_key)?;
        Self::new(secret_key, target)
    }

    /// Returns this client's Ed25519 [`EndpointId`].
    pub fn endpoint_id(&self) -> EndpointId {
        self.endpoint.id()
    }

    /// Returns a snapshot of datagram and reliable-fallback bridge counters.
    pub fn stats(&self) -> QuicBridgeStats {
        self.counters.snapshot()
    }

    /// Connects to the configured remote QUIC audio server, opens the priority
    /// control bidirectional stream, spawns the datagram/control bridge task,
    /// and returns the local `UnixStream` endpoint for [`crate::client::run_client_on_stream`].
    pub fn connect(&self) -> Result<StdUnixStream> {
        self.connect_with_timeout(DEFAULT_CONNECT_TIMEOUT)
    }

    /// Connects to the configured remote QUIC audio server with an explicit
    /// handshake `timeout`.
    pub fn connect_with_timeout(&self, timeout: Duration) -> Result<StdUnixStream> {
        let addrs: Vec<TransportAddr> = resolve_host_port(&self.target.addr)?
            .into_iter()
            .map(TransportAddr::Ip)
            .collect();
        let remote_addr = EndpointAddr::from_parts(self.target.endpoint_id, addrs);
        let ep = self.endpoint.clone();

        let (conn, control_send, control_recv) = self.runtime.handle().block_on(async move {
            tokio::time::timeout(timeout, async {
                let connecting = ep
                    .connect_with_opts(remote_addr, WPRS_AUDIO_QUIC_ALPN, ConnectOptions::new())
                    .await
                    .map_err(|err| anyhow!("QUIC audio connect_with_opts failed: {err}"))?;
                let conn = connecting
                    .await
                    .map_err(|err| anyhow!("QUIC audio handshake failed: {err}"))?;
                let (send, recv) = conn
                    .open_bi()
                    .await
                    .map_err(|err| anyhow!("Failed to open QUIC audio control stream: {err}"))?;
                Ok::<_, anyhow::Error>((conn, send, recv))
            })
            .await
            .map_err(|_| anyhow!("QUIC audio connection timed out after {timeout:?}."))?
        })?;

        let (client_end, bridge_end) = StdUnixStream::pair()
            .context("Failed to create local UnixStream pair for QUIC audio bridge.")?;
        let counters = Arc::clone(&self.counters);
        let shutdown = Arc::clone(&self.shutdown);
        self.runtime.handle().spawn(async move {
            bridge_quic_connection(
                conn,
                control_send,
                control_recv,
                bridge_end,
                counters,
                shutdown,
            )
            .await;
        });

        Ok(client_end)
    }
}

impl Drop for QuicAudioClientBridge {
    fn drop(&mut self) {
        if self.closed.swap(true, Ordering::AcqRel) {
            return;
        }
        self.shutdown.notify_waiters();
        let endpoint = self.endpoint.clone();
        self.runtime.handle().block_on(async {
            let _ = tokio::time::timeout(ENDPOINT_CLOSE_TIMEOUT, endpoint.close()).await;
        });
    }
}

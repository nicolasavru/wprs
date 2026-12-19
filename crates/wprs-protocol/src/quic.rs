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

//! Opt-in mutually authenticated QUIC transport (`--features quic`) backed by
//! `iroh`.
//!
//! Uses RFC 7250 Raw Public Keys (`EndpointId` + `AuthorizedClients` allowlist),
//! `RelayMode::Disabled` by default (`presets::Minimal`, zero third-party
//! traffic unless explicitly opted in), 3 independent reliable ordered
//! bidirectional streams (`Primary`, `Interactive`, `Bulk`), 0-RTT reconnect
//! with graceful 1-RTT fallback, and connection migration across interface
//! changes.

use std::collections::HashMap;
use std::collections::HashSet;
use std::ffi::OsStr;
use std::fmt;
use std::fs;
use std::fs::DirBuilder;
use std::fs::OpenOptions;
use std::io;
use std::io::Read;
use std::io::Write;
use std::net::SocketAddr;
use std::net::ToSocketAddrs;
use std::os::unix::fs::DirBuilderExt;
use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::path::PathBuf;
use std::process;
use std::str::FromStr;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::RwLock;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;
use std::time::Duration;
use std::time::Instant;

use iroh::Endpoint;
use iroh::EndpointAddr;
pub use iroh::EndpointId;
use iroh::RelayMap;
use iroh::RelayMode;
use iroh::RelayUrl;
pub use iroh::SecretKey;
use iroh::TransportAddr;
use iroh::endpoint::AckFrequencyConfig;
use iroh::endpoint::AfterHandshakeOutcome;
use iroh::endpoint::ConnectOptions;
use iroh::endpoint::Connection;
use iroh::endpoint::ConnectionError;
use iroh::endpoint::ConnectionState;
use iroh::endpoint::EndpointHooks;
use iroh::endpoint::IdleTimeout;
use iroh::endpoint::Incoming;
use iroh::endpoint::IncomingAddr;
use iroh::endpoint::NetReportConfig;
use iroh::endpoint::OutgoingZeroRttConnection;
use iroh::endpoint::PathId;
use iroh::endpoint::PathStats;
use iroh::endpoint::PortmapperConfig;
use iroh::endpoint::QuicTransportConfig;
use iroh::endpoint::ReadError;
use iroh::endpoint::RecvStream;
use iroh::endpoint::SendStream;
use iroh::endpoint::VarInt;
use iroh::endpoint::WriteError;
use iroh::endpoint::ZeroRttStatus;
use iroh::endpoint::presets;
use iroh_mdns_address_lookup::MdnsAddressLookup;
use tokio::runtime::Builder as TokioRuntimeBuilder;
use tokio::runtime::Runtime;
use tokio::sync::Notify;
use tokio::sync::mpsc;

use crate::args;
use crate::control_server::WprsdQuicBootstrapResponse;
use crate::prelude::*;
use crate::state_dir;
use crate::transport;
use crate::transport::BiStreamHalves;
use crate::transport::MultiStreamClose;
use crate::transport::MultiStreamConnection;
use crate::transport::MultiStreamDialer;
use crate::transport::MultiStreamListener;
use crate::transport::MultiStreamListenerClose;
use crate::transport::QuicEndpoint;
use crate::transport::QuicHandshakeDecision;
use crate::transport::QuicHandshakeLimiter;
use crate::transport::QuicHandshakeSource;
use crate::transport::QuicHostPort;
use crate::transport::QuicRelaySetting;
use crate::transport::StreamReadHalf;
use crate::transport::StreamWriteHalf;
use crate::transport::TransportEndpoint;
use crate::transport::TransportLane;
use crate::transport::TransportLinkStats;

/// Application-Layer Protocol Negotiation identifier for `wprs` over QUIC.
pub const WPRS_QUIC_ALPN: &[u8] = b"wprs/quic/1";

/// Alias for [`TransportLane`] representing the 3 independent reliable QUIC
/// bidirectional streams (`Primary = 0`, `Interactive = 1`, `Bulk = 2`).
pub type QuicLane = TransportLane;

/// Default TTL in seconds for one-shot SSH `quic_bootstrap` authorizations.
pub const DEFAULT_BOOTSTRAP_TTL_SECS: u64 = 300;

/// Minimum allowed TTL in seconds for one-shot `quic_bootstrap` entries.
pub const MIN_BOOTSTRAP_TTL_SECS: u64 = 1;

/// Maximum allowed TTL in seconds for one-shot `quic_bootstrap` entries.
pub const MAX_BOOTSTRAP_TTL_SECS: u64 = 3600;

/// Upper bound on concurrent live ephemeral `quic_bootstrap` authorizations.
pub const MAX_EPHEMERAL_CLIENTS: usize = 64;

const UNAUTHORIZED_CLOSE_CODE: u32 = 403;
const PROTOCOL_ERROR_CLOSE_CODE: u32 = 400;
const DEFAULT_QUIC_KEEPALIVE: Duration = Duration::from_secs(5);
const DEFAULT_QUIC_IDLE_TIMEOUT: Duration = Duration::from_secs(30);
const DEFAULT_QUIC_INITIAL_RTT: Duration = Duration::from_millis(50);
const DEFAULT_QUIC_MAX_ACK_DELAY: Duration = Duration::from_millis(2);
const QUIC_RECEIVE_WINDOW_BYTES: u32 = 16 * 1024 * 1024;
const QUIC_STREAM_RECEIVE_WINDOW_BYTES: u32 = 8 * 1024 * 1024;
const QUIC_SEND_WINDOW_BYTES: u64 = 16 * 1024 * 1024;
const SERVER_ACCEPT_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(5);
const MAX_CONCURRENT_QUIC_ACCEPTS: usize = 32;
const MAX_PER_SOURCE_QUIC_ACCEPTS: usize = 4;
const QUIC_RETRY_THRESHOLD: usize = MAX_CONCURRENT_QUIC_ACCEPTS / 2;
const ENDPOINT_CLOSE_TIMEOUT: Duration = Duration::from_millis(500);
const DEFAULT_STREAM_FINISH_TIMEOUT: Duration = Duration::from_millis(200);

const LANE_PRIORITY_INTERACTIVE: i32 = 10;
const LANE_PRIORITY_PRIMARY: i32 = 0;
const LANE_PRIORITY_BULK: i32 = -10;

/// Shared multi-threaded Tokio runtime dedicated to `iroh` QUIC I/O.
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
            .context(
                loc!(),
                "Failed to initialize Tokio runtime for QUIC transport.",
            )?;
        Ok(Arc::new(Self { runtime }))
    }

    fn handle(&self) -> &tokio::runtime::Handle {
        self.runtime.handle()
    }
}

/// Parses a 64-character hexadecimal string into a validated Ed25519
/// [`EndpointId`].
pub fn parse_endpoint_id(raw: &str) -> Result<EndpointId> {
    let bytes = transport::parse_quic_endpoint_id_bytes(raw).location(loc!())?;
    EndpointId::from_bytes(&bytes)
        .map_err(|err| anyhow!("Invalid Ed25519 QUIC EndpointId {raw:?}: {err}"))
        .location(loc!())
}

/// Formats an [`EndpointId`] as 64 lowercase hexadecimal characters.
pub fn format_endpoint_id(id: EndpointId) -> String {
    transport::format_hex_32(id.as_bytes())
}

/// Returns the default persistent QUIC server key path
/// (`$XDG_STATE_HOME/wprs/quic-server.key`).
pub fn default_server_key_path() -> Result<PathBuf> {
    state_dir::default_wprs_state_dir()
        .map(|dir| dir.join("quic-server.key"))
        .context(
            loc!(),
            "Unable to determine state directory for QUIC server key; pass --quic-key <PATH>.",
        )
}

/// Returns the default persistent QUIC client key path
/// (`$XDG_STATE_HOME/wprs/quic-client.key`).
pub fn default_client_key_path() -> Result<PathBuf> {
    state_dir::default_wprs_state_dir()
        .map(|dir| dir.join("quic-client.key"))
        .context(
            loc!(),
            "Unable to determine state directory for QUIC client key; pass --quic-key <PATH>.",
        )
}

/// Returns the default static `authorized_clients` allowlist path
/// (`$XDG_CONFIG_HOME/wprs/authorized_clients`).
pub fn default_authorized_clients_path() -> PathBuf {
    args::default_config_file_dir().join("authorized_clients")
}

fn read_verified_secret_key(path: &Path) -> Result<SecretKey> {
    let meta = fs::symlink_metadata(path).with_context(loc!(), || {
        format!("Failed to stat QUIC private key file {}.", path.display())
    })?;
    if !meta.file_type().is_file() {
        bail!(
            "Refusing to load QUIC private key {}: path must be a regular file (not a symlink or directory).",
            path.display()
        );
    }
    let mode = meta.permissions().mode() & 0o777;
    if (mode & 0o077) != 0 {
        bail!(
            "Refusing to load QUIC private key {} with insecure permissions {:04o}: private keys must not be accessible by group or others (run `chmod 600 {}`).",
            path.display(),
            mode,
            path.display()
        );
    }
    let contents = fs::read_to_string(path).with_context(loc!(), || {
        format!("Failed to read QUIC private key file {}.", path.display())
    })?;
    let trimmed = contents.trim();
    // Never include the raw file contents in error output so partial secret
    // material cannot leak into logs or terminal output.
    let bytes = transport::parse_quic_endpoint_id_bytes(trimmed).map_err(|_| {
        anyhow!(
            "Invalid QUIC private key in {}: expected 64 hexadecimal characters (32-byte Ed25519 seed).",
            path.display()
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

    let mut encoded = transport::format_hex_32(&key.to_bytes());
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

    let link_res = fs::hard_link(&tmp_path, path);
    match link_res {
        Ok(()) => {
            let _ = fs::remove_file(&tmp_path);
            Ok(true)
        },
        Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {
            let _ = fs::remove_file(&tmp_path);
            Ok(false)
        },
        Err(err) if err.kind() == io::ErrorKind::Unsupported => {
            // Fallback for filesystems without hard links (for example FAT/FUSE).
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
/// one with `0o600` permissions on first use.
///
/// Fails loudly if an existing key file is not a regular file, has group/world
/// permission bits set (`mode & 0o077 != 0`), or contains malformed key data.
pub fn load_or_create_secret_key(path: &Path) -> Result<SecretKey> {
    match fs::symlink_metadata(path) {
        Ok(_) => read_verified_secret_key(path),
        Err(err) if err.kind() == io::ErrorKind::NotFound => {
            let generated = SecretKey::generate();
            let created = create_secret_key_atomic_no_clobber(path, &generated)
                .with_context(loc!(), || {
                    format!("Failed to persist QUIC private key to {}.", path.display())
                })?;
            if created {
                Ok(generated)
            } else {
                // Another process created the key concurrently; load and verify it.
                read_verified_secret_key(path)
            }
        },
        Err(err) => Err(err).with_context(loc!(), || {
            format!("Failed to stat QUIC private key file {}.", path.display())
        }),
    }
}

/// Loads (or creates on first use) the Ed25519 keypair at `path` and returns
/// its 64-character lowercase hexadecimal [`EndpointId`].
pub fn load_or_create_endpoint_id(path: &Path) -> Result<String> {
    let key = load_or_create_secret_key(path).location(loc!())?;
    Ok(format_endpoint_id(key.public()))
}

#[derive(Debug, Default)]
struct AuthorizedClientsState {
    static_ids: HashSet<EndpointId>,
    ephemeral: HashMap<EndpointId, Instant>,
}

/// Thread-safe, fail-closed QUIC peer allowlist combining static entries from
/// `authorized_clients` and dynamic TTL-bounded entries granted by one-shot SSH
/// `quic_bootstrap`.
#[derive(Debug, Clone, Default)]
pub struct AuthorizedClients {
    state: Arc<RwLock<AuthorizedClientsState>>,
}

impl AuthorizedClients {
    /// Creates an empty fail-closed allowlist (denying all peers until entries
    /// are added).
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an allowlist pre-populated with static `EndpointId`s.
    pub fn from_ids(ids: impl IntoIterator<Item = EndpointId>) -> Self {
        Self {
            state: Arc::new(RwLock::new(AuthorizedClientsState {
                static_ids: ids.into_iter().collect(),
                ephemeral: HashMap::new(),
            })),
        }
    }

    /// Parses a static `authorized_clients` file (one 64-hex `EndpointId` per
    /// line; `#` comments and blank lines are ignored).
    ///
    /// When `missing_ok` is `true` (default path), a non-existent file yields
    /// an empty fail-closed allowlist. When `missing_ok` is `false` (explicit
    /// `--quic-authorized-clients`), a missing file fails loudly. Malformed
    /// lines always fail loudly.
    pub fn load_file(path: &Path, missing_ok: bool) -> Result<Self> {
        let contents = match fs::read_to_string(path) {
            Ok(text) => text,
            Err(err) if missing_ok && err.kind() == io::ErrorKind::NotFound => {
                return Ok(Self::new());
            },
            Err(err) => {
                return Err(err).with_context(loc!(), || {
                    format!(
                        "Failed to read QUIC authorized_clients file {}.",
                        path.display()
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
            let id = parse_endpoint_id(stripped).with_context(loc!(), || {
                format!("Malformed EndpointId at {}:{line_num}.", path.display())
            })?;
            ids.insert(id);
        }
        Ok(Self::from_ids(ids))
    }

    /// Permanently adds a static peer `EndpointId` to this allowlist.
    pub fn insert_static(&self, id: EndpointId) {
        self.state.write().unwrap().static_ids.insert(id);
    }

    /// Authorizes `id` for `ttl` (clamped/validated against
    /// `MIN_BOOTSTRAP_TTL_SECS..=MAX_BOOTSTRAP_TTL_SECS`).
    pub fn authorize_ephemeral(&self, id: EndpointId, ttl: Duration) -> Result<Duration> {
        let secs = ttl.as_secs();
        if ttl.subsec_nanos() != 0
            || !(MIN_BOOTSTRAP_TTL_SECS..=MAX_BOOTSTRAP_TTL_SECS).contains(&secs)
        {
            bail!(
                "Invalid QUIC bootstrap TTL {ttl:?}: expected an integer number of seconds in {MIN_BOOTSTRAP_TTL_SECS}..={MAX_BOOTSTRAP_TTL_SECS}."
            );
        }
        self.authorize_ephemeral_at(id, ttl, Instant::now())
    }

    pub(crate) fn authorize_ephemeral_at(
        &self,
        id: EndpointId,
        ttl: Duration,
        now: Instant,
    ) -> Result<Duration> {
        let mut guard = self.state.write().unwrap();
        guard.ephemeral.retain(|_, exp| *exp > now);
        if !guard.ephemeral.contains_key(&id) && guard.ephemeral.len() >= MAX_EPHEMERAL_CLIENTS {
            bail!(
                "Too many active ephemeral QUIC bootstrap authorizations (limit: {MAX_EPHEMERAL_CLIENTS})."
            );
        }
        guard.ephemeral.insert(id, now + ttl);
        Ok(ttl)
    }

    /// Returns `true` iff `id` is present in the static allowlist or has an
    /// unexpired ephemeral authorization at `Instant::now()`.
    pub fn is_authorized(&self, id: &EndpointId) -> bool {
        self.is_authorized_at(id, Instant::now())
    }

    pub(crate) fn is_authorized_at(&self, id: &EndpointId, now: Instant) -> bool {
        let expired_entry = {
            let guard = self.state.read().unwrap();
            if guard.static_ids.contains(id) {
                return true;
            }
            match guard.ephemeral.get(id) {
                Some(&exp) if exp > now => return true,
                Some(_) => true,
                None => false,
            }
        };
        if expired_entry {
            let mut guard = self.state.write().unwrap();
            guard.ephemeral.retain(|_, exp| *exp > now);
            return guard.static_ids.contains(id)
                || guard.ephemeral.get(id).is_some_and(|&exp| exp > now);
        }
        false
    }

    /// Returns the number of static entries in the allowlist.
    pub fn static_count(&self) -> usize {
        self.state.read().unwrap().static_ids.len()
    }

    /// Prunes expired entries and returns the number of active ephemeral
    /// entries.
    pub fn active_ephemeral_count(&self) -> usize {
        let now = Instant::now();
        let mut guard = self.state.write().unwrap();
        guard.ephemeral.retain(|_, exp| *exp > now);
        guard.ephemeral.len()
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
                "Rejecting unauthorized QUIC client at TLS 1.3 handshake.",
            );
            AfterHandshakeOutcome::Reject {
                error_code: VarInt::from_u32(UNAUTHORIZED_CLOSE_CODE),
                reason: b"unauthorized".to_vec(),
            }
        }
    }
}

/// Returns the `aws-lc-rs` TLS crypto provider (preferring hybrid post-quantum
/// `X25519MLKEM768`) passed explicitly to every `iroh` endpoint so feature
/// unification cannot silently switch back to `ring`.
pub(crate) fn quic_crypto_provider() -> Arc<rustls::crypto::CryptoProvider> {
    Arc::new(rustls::crypto::aws_lc_rs::default_provider())
}

pub(crate) fn build_net_report_config(relay_enabled: bool) -> NetReportConfig {
    let mut cfg = if relay_enabled {
        NetReportConfig::default()
    } else {
        NetReportConfig::minimal()
    };
    // Never issue unencrypted `http://<relay>/generate_204` captive-portal
    // probes when a relay is configured; HTTPS relay probes remain enabled so
    // UDP-blocked networks can still select a home relay.
    cfg.captive_portal_check = false;
    cfg
}

pub(crate) fn build_transport_config(is_server: bool) -> QuicTransportConfig {
    let mut ack_freq = AckFrequencyConfig::default();
    ack_freq.max_ack_delay(Some(DEFAULT_QUIC_MAX_ACK_DELAY));
    // Intentionally stay on `noq-proto`'s default `CubicConfig`: in
    // `noq-proto 1.6.0`, `Bbr3` (also not re-exported by `iroh 1.6.0`)
    // hardcodes `SpaceKind::Data` across Initial/Handshake/Data packet spaces
    // (unsorted `binary_search_by_key`), updates its model before
    // `on_end_acks` / RTT update / loss detection (leaving stale rate samples
    // paired with the next packet's `is_app_limited`), and never decays peak
    // `max_bw` while app-limited.
    QuicTransportConfig::builder()
        .keep_alive_interval(DEFAULT_QUIC_KEEPALIVE)
        .max_idle_timeout(Some(
            IdleTimeout::try_from(DEFAULT_QUIC_IDLE_TIMEOUT).expect("30s fits in QUIC IdleTimeout"),
        ))
        .default_path_max_idle_timeout(DEFAULT_QUIC_IDLE_TIMEOUT)
        .initial_rtt(DEFAULT_QUIC_INITIAL_RTT)
        .ack_frequency_config(Some(ack_freq))
        .max_concurrent_uni_streams(VarInt::from_u32(0))
        .max_concurrent_bidi_streams(VarInt::from_u32(if is_server { 3 } else { 0 }))
        .datagram_receive_buffer_size(None)
        .receive_window(VarInt::from_u32(QUIC_RECEIVE_WINDOW_BYTES))
        .stream_receive_window(VarInt::from_u32(QUIC_STREAM_RECEIVE_WINDOW_BYTES))
        .send_window(QUIC_SEND_WINDOW_BYTES)
        .build()
}

fn resolve_relay_mode(setting: &QuicRelaySetting) -> Result<(RelayMode, Option<String>, bool)> {
    match setting {
        QuicRelaySetting::Disabled => Ok((RelayMode::Disabled, None, false)),
        QuicRelaySetting::Default => Ok((iroh::endpoint::default_relay_mode(), None, true)),
        QuicRelaySetting::Custom(raw_url) => {
            let relay_url = RelayUrl::from_str(raw_url)
                .with_context(loc!(), || format!("Invalid QUIC relay URL {raw_url:?}."))?;
            Ok((
                RelayMode::Custom(RelayMap::from(relay_url)),
                Some(raw_url.clone()),
                false,
            ))
        },
    }
}

fn resolve_host_ports(addrs: &[QuicHostPort]) -> Result<Vec<SocketAddr>> {
    let mut resolved = Vec::new();
    for entry in addrs {
        let iter = (entry.host.as_str(), entry.port)
            .to_socket_addrs()
            .with_context(loc!(), || {
                format!("Failed to resolve QUIC UDP address {entry}.")
            })?;
        let mut count = 0usize;
        for sock_addr in iter {
            if !resolved.contains(&sock_addr) {
                resolved.push(sock_addr);
            }
            count += 1;
        }
        if count == 0 {
            bail!("QUIC UDP address {entry} resolved to no socket addresses.");
        }
    }
    Ok(resolved)
}

fn set_lane_priority(send: &SendStream, lane: QuicLane) {
    let priority = match lane {
        QuicLane::Primary => LANE_PRIORITY_PRIMARY,
        QuicLane::Interactive => LANE_PRIORITY_INTERACTIVE,
        QuicLane::Bulk => LANE_PRIORITY_BULK,
    };
    // Best-effort hint; closed streams fail on subsequent writes.
    let _ = send.set_priority(priority);
}

fn map_read_error(err: ReadError) -> io::Error {
    match err {
        ReadError::ConnectionLost(conn_err) => io::Error::new(
            io::ErrorKind::ConnectionReset,
            format!("QUIC connection lost while reading stream: {conn_err}"),
        ),
        ReadError::Reset(code) => io::Error::new(
            io::ErrorKind::ConnectionReset,
            format!("QUIC stream reset by peer (code {code})."),
        ),
        ReadError::ClosedStream => {
            io::Error::new(io::ErrorKind::BrokenPipe, "QUIC receive stream closed.")
        },
        ReadError::ZeroRttRejected => io::Error::new(
            io::ErrorKind::ConnectionReset,
            "QUIC 0-RTT stream rejected by peer.",
        ),
    }
}

fn map_write_error(err: WriteError) -> io::Error {
    match err {
        WriteError::Stopped(code) => io::Error::new(
            io::ErrorKind::BrokenPipe,
            format!("QUIC stream stopped by peer (code {code})."),
        ),
        WriteError::ConnectionLost(conn_err) => io::Error::new(
            io::ErrorKind::ConnectionReset,
            format!("QUIC connection lost while writing stream: {conn_err}"),
        ),
        WriteError::ClosedStream => {
            io::Error::new(io::ErrorKind::BrokenPipe, "QUIC send stream closed.")
        },
        WriteError::ZeroRttRejected => io::Error::new(
            io::ErrorKind::ConnectionReset,
            "QUIC 0-RTT stream rejected by peer.",
        ),
    }
}

/// Sync [`Read`] bridge wrapping an `iroh` QUIC [`RecvStream`].
struct QuicReadHalf {
    recv: RecvStream,
    runtime: Arc<QuicRuntime>,
    read_timeout: Option<Duration>,
}

impl Read for QuicReadHalf {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        let read_timeout = self.read_timeout;
        let recv = &mut self.recv;
        self.runtime.handle().block_on(async {
            let res = match read_timeout {
                Some(dur) => match tokio::time::timeout(dur, recv.read(buf)).await {
                    Ok(inner) => inner,
                    Err(_) => {
                        return Err(io::Error::new(
                            io::ErrorKind::TimedOut,
                            "QUIC stream read timed out.",
                        ));
                    },
                },
                None => recv.read(buf).await,
            };
            match res {
                Ok(Some(n)) => Ok(n),
                Ok(None) => Ok(0),
                Err(err) => {
                    if let ReadError::ConnectionLost(ConnectionError::ApplicationClosed(close)) =
                        &err
                        && close.error_code == VarInt::from_u32(0)
                    {
                        // Treat a clean application close (code 0) at EOF identically
                        // to a clean TCP/Unix FIN so `read_loop` reports `PeerClosed`.
                        return Ok(0);
                    }
                    Err(map_read_error(err))
                },
            }
        })
    }
}

impl StreamReadHalf for QuicReadHalf {
    fn set_read_timeout(&mut self, dur: Option<Duration>) -> io::Result<()> {
        self.read_timeout = dur;
        Ok(())
    }
}

/// Sync [`Write`] bridge wrapping an `iroh` QUIC [`SendStream`].
struct QuicWriteHalf {
    send: SendStream,
    runtime: Arc<QuicRuntime>,
    write_timeout: Option<Duration>,
}

impl Write for QuicWriteHalf {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        let write_timeout = self.write_timeout;
        let send = &mut self.send;
        self.runtime.handle().block_on(async {
            let res = match write_timeout {
                Some(dur) => match tokio::time::timeout(dur, send.write(buf)).await {
                    Ok(inner) => inner,
                    Err(_) => {
                        return Err(io::Error::new(
                            io::ErrorKind::TimedOut,
                            "QUIC stream write timed out.",
                        ));
                    },
                },
                None => send.write(buf).await,
            };
            res.map_err(map_write_error)
        })
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl StreamWriteHalf for QuicWriteHalf {
    fn set_write_timeout(&mut self, dur: Option<Duration>) -> io::Result<()> {
        self.write_timeout = dur;
        Ok(())
    }

    fn finish_stream(&mut self) -> io::Result<()> {
        let _ = self.send.finish();
        let wait_timeout = self.write_timeout.unwrap_or(DEFAULT_STREAM_FINISH_TIMEOUT);
        let send = &self.send;
        self.runtime.handle().block_on(async {
            let _ = tokio::time::timeout(wait_timeout, send.stopped()).await;
        });
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct QuicPathCounters {
    pub(crate) path_id: PathId,
    pub(crate) congestion_events: u64,
    pub(crate) non_probe_lost_packets: u64,
}

pub(crate) fn path_stats_to_link_stats(
    path_id: PathId,
    stats: &PathStats,
    prev: &mut Option<QuicPathCounters>,
) -> TransportLinkStats {
    let non_probe_lost = stats.lost_packets.saturating_sub(stats.lost_plpmtud_probes);
    let congestion_signal = match *prev {
        Some(last) if last.path_id == path_id => {
            stats.congestion_events > last.congestion_events
                || non_probe_lost > last.non_probe_lost_packets
        },
        _ => false,
    };
    *prev = Some(QuicPathCounters {
        path_id,
        congestion_events: stats.congestion_events,
        non_probe_lost_packets: non_probe_lost,
    });
    TransportLinkStats {
        rtt: (!stats.rtt.is_zero()).then_some(stats.rtt),
        min_rtt: None,
        delivery_rate_bps: None,
        bandwidth_ceiling_bps: stats.bandwidth_estimate.filter(|&bps| bps > 0),
        congestion_signal,
        notsent_bytes: None,
    }
}

/// Connection-level shutdown handle shared across all 3 QUIC streams.
struct QuicConnectionHandle {
    conn: Connection,
    last_path_counters: Mutex<Option<QuicPathCounters>>,
    _runtime: Arc<QuicRuntime>,
}

impl fmt::Debug for QuicConnectionHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("QuicConnectionHandle")
            .field("remote_id", &self.conn.remote_id())
            .finish()
    }
}

impl MultiStreamClose for QuicConnectionHandle {
    fn close(&self, code: u32, reason: &[u8]) {
        self.conn.close(VarInt::from_u32(code), reason);
    }

    fn peer_close_code(&self) -> Option<u32> {
        match self.conn.close_reason() {
            Some(ConnectionError::ApplicationClosed(close)) => {
                u32::try_from(close.error_code.into_inner()).ok()
            },
            _ => None,
        }
    }

    fn poll_link_stats(&self) -> Option<TransportLinkStats> {
        let paths = self.conn.paths();
        let path = paths
            .iter()
            .find(iroh::endpoint::Path::is_selected)
            .or_else(|| paths.iter().next())?;
        let stats = path.stats();
        let mut prev = self.last_path_counters.lock().unwrap();
        Some(path_stats_to_link_stats(path.id(), &stats, &mut prev))
    }
}

struct OpenedLaneStreams {
    primary: (SendStream, RecvStream),
    interactive: (SendStream, RecvStream),
    bulk: (SendStream, RecvStream),
}

fn into_multi_stream_connection(
    conn: Connection,
    lanes: OpenedLaneStreams,
    runtime: Arc<QuicRuntime>,
    used_0rtt: bool,
) -> MultiStreamConnection {
    let wrap = |(send, recv): (SendStream, RecvStream)| BiStreamHalves {
        read: Box::new(QuicReadHalf {
            recv,
            runtime: Arc::clone(&runtime),
            read_timeout: None,
        }),
        write: Box::new(QuicWriteHalf {
            send,
            runtime: Arc::clone(&runtime),
            write_timeout: None,
        }),
    };
    MultiStreamConnection {
        primary: wrap(lanes.primary),
        interactive: wrap(lanes.interactive),
        bulk: wrap(lanes.bulk),
        close_handle: Arc::new(QuicConnectionHandle {
            conn,
            last_path_counters: Mutex::new(None),
            _runtime: runtime,
        }),
        used_0rtt,
    }
}

async fn write_client_lane_headers(
    mut lanes: OpenedLaneStreams,
    initial_primary_payload: &[u8],
) -> Result<OpenedLaneStreams> {
    set_lane_priority(&lanes.primary.0, QuicLane::Primary);
    let mut primary_init = Vec::with_capacity(1 + initial_primary_payload.len());
    primary_init.push(QuicLane::Primary as u8);
    primary_init.extend_from_slice(initial_primary_payload);
    lanes
        .primary
        .0
        .write_all(&primary_init)
        .await
        .map_err(|err| anyhow!("Failed to write QUIC Primary stream header/handshake: {err}"))
        .location(loc!())?;

    set_lane_priority(&lanes.interactive.0, QuicLane::Interactive);
    lanes
        .interactive
        .0
        .write_all(&[QuicLane::Interactive as u8])
        .await
        .map_err(|err| anyhow!("Failed to write QUIC Interactive stream header: {err}"))
        .location(loc!())?;

    set_lane_priority(&lanes.bulk.0, QuicLane::Bulk);
    lanes
        .bulk
        .0
        .write_all(&[QuicLane::Bulk as u8])
        .await
        .map_err(|err| anyhow!("Failed to write QUIC Bulk stream header: {err}"))
        .location(loc!())?;

    Ok(lanes)
}

async fn open_remaining_client_lanes<S: ConnectionState>(
    conn: &Connection<S>,
    mut existing: Vec<(SendStream, RecvStream)>,
    initial_primary_payload: &[u8],
) -> Result<OpenedLaneStreams> {
    while existing.len() < 3 {
        let idx = existing.len();
        let pair = conn
            .open_bi()
            .await
            .map_err(|err| anyhow!("Failed to open QUIC lane stream ({idx}): {err}"))
            .location(loc!())?;
        existing.push(pair);
    }
    let mut iter = existing.into_iter();
    let lanes = OpenedLaneStreams {
        primary: iter.next().expect("3 streams opened"),
        interactive: iter.next().expect("3 streams opened"),
        bulk: iter.next().expect("3 streams opened"),
    };
    write_client_lane_headers(lanes, initial_primary_payload).await
}

async fn open_client_lanes<S: ConnectionState>(
    conn: &Connection<S>,
    initial_primary_payload: &[u8],
) -> Result<OpenedLaneStreams> {
    open_remaining_client_lanes(conn, Vec::with_capacity(3), initial_primary_payload).await
}

/// Finishes lane setup for an outgoing 0-RTT connection once either all 3
/// streams were opened during 0-RTT (`first_1rtt.is_none()`) or the handshake
/// completed before all 3 streams could be opened (`first_1rtt.is_some()`).
///
/// In `noq`, once the background connection driver processes a 0-RTT rejection,
/// `open_bi()` immediately returns live 1-RTT streams (`!recv.is_0rtt()`) even
/// through `OutgoingZeroRttConnection`. Dropping a live 1-RTT stream sends a
/// FIN while keeping the peer's stream open against the server's
/// `max_concurrent_bidi_streams = 3` limit, deadlocking a retry. Stopping on
/// the first `!recv.is_0rtt()` stream before writing any lane byte lets us
/// cleanly drop only genuine 0-RTT streams and reuse the unwritten 1-RTT stream
/// once `handshake_completed()` settles.
async fn finish_0rtt_client_lanes(
    zrtt: OutgoingZeroRttConnection,
    mut early_0rtt: Vec<(SendStream, RecvStream)>,
    first_1rtt: Option<(SendStream, RecvStream)>,
    initial_primary_payload: &[u8],
) -> Result<(Connection, OpenedLaneStreams, bool)> {
    if let Some(first_post_hs) = first_1rtt {
        match zrtt.handshake_completed().await {
            Ok(ZeroRttStatus::Accepted(conn)) => {
                early_0rtt.push(first_post_hs);
                let lanes =
                    open_remaining_client_lanes(&conn, early_0rtt, initial_primary_payload).await?;
                debug!(
                    remote_id = %conn.remote_id(),
                    "QUIC 0-RTT reconnect accepted after handshake completed during lane open.",
                );
                Ok((conn, lanes, true))
            },
            Ok(ZeroRttStatus::Rejected(conn)) => {
                // Every handle in `early_0rtt` has `is_0rtt() == true`, so
                // dropping them after 0-RTT rejection is a wire no-op; reuse
                // the unwritten 1-RTT stream as Primary.
                drop(early_0rtt);
                debug!(
                    remote_id = %conn.remote_id(),
                    "QUIC 0-RTT rejected during lane open; reusing unwritten 1-RTT stream.",
                );
                let mut streams = Vec::with_capacity(3);
                streams.push(first_post_hs);
                let lanes =
                    open_remaining_client_lanes(&conn, streams, initial_primary_payload).await?;
                Ok((conn, lanes, false))
            },
            Err(err) => Err(anyhow!("QUIC 0-RTT handshake failed: {err}")),
        }
    } else {
        let mut iter = early_0rtt.into_iter();
        let early_streams = OpenedLaneStreams {
            primary: iter.next().expect("3 0-RTT streams opened"),
            interactive: iter.next().expect("3 0-RTT streams opened"),
            bulk: iter.next().expect("3 0-RTT streams opened"),
        };
        let early_lanes = write_client_lane_headers(early_streams, initial_primary_payload).await;
        match zrtt.handshake_completed().await {
            Ok(ZeroRttStatus::Accepted(conn)) => {
                let lanes = early_lanes?;
                debug!(
                    remote_id = %conn.remote_id(),
                    "QUIC 0-RTT reconnect accepted.",
                );
                Ok((conn, lanes, true))
            },
            Ok(ZeroRttStatus::Rejected(conn)) => {
                drop(early_lanes);
                debug!(
                    remote_id = %conn.remote_id(),
                    "QUIC 0-RTT rejected by server; retrying streams on 1-RTT connection.",
                );
                let lanes = open_client_lanes(&conn, initial_primary_payload).await?;
                Ok((conn, lanes, false))
            },
            Err(err) => Err(anyhow!("QUIC 0-RTT handshake failed: {err}")),
        }
    }
}

async fn establish_0rtt_client_lanes(
    zrtt: OutgoingZeroRttConnection,
    initial_primary_payload: &[u8],
) -> Result<(Connection, OpenedLaneStreams, bool)> {
    let mut early_0rtt = Vec::with_capacity(3);
    let mut first_1rtt = None;
    while early_0rtt.len() < 3 {
        let idx = early_0rtt.len();
        let pair = zrtt
            .open_bi()
            .await
            .map_err(|err| anyhow!("Failed to open QUIC 0-RTT lane stream ({idx}): {err}"))
            .location(loc!())?;
        if pair.1.is_0rtt() {
            early_0rtt.push(pair);
        } else {
            first_1rtt = Some(pair);
            break;
        }
    }
    finish_0rtt_client_lanes(zrtt, early_0rtt, first_1rtt, initial_primary_payload).await
}

async fn accept_server_lanes(conn: &Connection) -> Result<OpenedLaneStreams> {
    let mut primary = None;
    let mut interactive = None;
    let mut bulk = None;

    for _ in 0..3 {
        let (send, mut recv) = conn
            .accept_bi()
            .await
            .map_err(|err| anyhow!("Failed to accept QUIC bidirectional stream: {err}"))
            .location(loc!())?;
        let mut lane_byte = [0u8; 1];
        recv.read_exact(&mut lane_byte)
            .await
            .map_err(|err| anyhow!("Failed to read QUIC stream lane header byte: {err}"))
            .location(loc!())?;
        let lane = match QuicLane::try_from(lane_byte[0]) {
            Ok(lane) => lane,
            Err(err) => {
                conn.close(VarInt::from_u32(PROTOCOL_ERROR_CLOSE_CODE), b"invalid lane");
                return Err(err);
            },
        };
        set_lane_priority(&send, lane);
        let slot = match lane {
            QuicLane::Primary => &mut primary,
            QuicLane::Interactive => &mut interactive,
            QuicLane::Bulk => &mut bulk,
        };
        if slot.is_some() {
            conn.close(
                VarInt::from_u32(PROTOCOL_ERROR_CLOSE_CODE),
                b"duplicate lane",
            );
            bail!("Client opened duplicate QUIC stream for lane {lane:?}.");
        }
        *slot = Some((send, recv));
    }

    Ok(OpenedLaneStreams {
        primary: primary.expect("3 distinct lanes populated"),
        interactive: interactive.expect("3 distinct lanes populated"),
        bulk: bulk.expect("3 distinct lanes populated"),
    })
}

/// Shared handle allowing `wprsd`'s control socket to inspect live QUIC server
/// metadata and issue TTL-bounded one-shot `quic_bootstrap` authorizations.
#[derive(Debug, Clone)]
pub struct QuicBootstrapHandle {
    endpoint: Endpoint,
    endpoint_id: EndpointId,
    authorized_clients: AuthorizedClients,
    bound_addrs: Vec<SocketAddr>,
    relay_url: Option<String>,
    use_home_relay: bool,
    mdns: bool,
}

impl QuicBootstrapHandle {
    /// Returns the server's 64-char lowercase hex `EndpointId`.
    pub fn endpoint_id_hex(&self) -> String {
        format_endpoint_id(self.endpoint_id)
    }

    /// Returns the bound local UDP listening socket addresses formatted as
    /// `host:port` strings.
    pub fn direct_addr_strings(&self) -> Vec<String> {
        self.bound_addrs.iter().map(ToString::to_string).collect()
    }

    /// Returns a reference to the live [`AuthorizedClients`] allowlist.
    pub fn authorized_clients(&self) -> &AuthorizedClients {
        &self.authorized_clients
    }

    /// Authorizes `client_id_raw` for `ttl_s` (defaulting to
    /// [`DEFAULT_BOOTSTRAP_TTL_SECS`]) and returns the bootstrap connection
    /// metadata for `wprs`.
    pub fn authorize_bootstrap(
        &self,
        client_id_raw: &str,
        ttl_s: Option<u64>,
    ) -> Result<WprsdQuicBootstrapResponse> {
        let client_id = parse_endpoint_id(client_id_raw).location(loc!())?;
        let ttl_secs = ttl_s.unwrap_or(DEFAULT_BOOTSTRAP_TTL_SECS);
        let granted = self
            .authorized_clients
            .authorize_ephemeral(client_id, Duration::from_secs(ttl_secs))
            .location(loc!())?;
        info!(
            client_id = %format_endpoint_id(client_id),
            expires_in_s = granted.as_secs(),
            "Authorized ephemeral QUIC client via control bootstrap.",
        );
        let relay_url = if self.use_home_relay {
            self.endpoint
                .addr()
                .relay_urls()
                .next()
                .map(ToString::to_string)
        } else {
            self.relay_url.clone()
        };
        Ok(WprsdQuicBootstrapResponse {
            endpoint_id: self.endpoint_id_hex(),
            direct_addrs: self.direct_addr_strings(),
            relay_url,
            mdns: self.mdns,
            expires_in_s: granted.as_secs(),
        })
    }
}

/// Configuration for binding a server-side [`QuicListener`].
#[derive(Debug, Clone)]
pub struct QuicServerConfig {
    pub secret_key: SecretKey,
    pub authorized_clients: AuthorizedClients,
}

impl QuicServerConfig {
    /// Loads (or atomically creates with `0o600` permissions) the server
    /// keypair and loads the static `authorized_clients` allowlist.
    pub fn load(key_path: Option<&Path>, authorized_clients_path: Option<&Path>) -> Result<Self> {
        let resolved_key_path = match key_path {
            Some(path) => path.to_path_buf(),
            None => default_server_key_path().location(loc!())?,
        };
        let secret_key = load_or_create_secret_key(&resolved_key_path).location(loc!())?;
        let (auth_path, missing_ok) = match authorized_clients_path {
            Some(path) => (path.to_path_buf(), false),
            None => (default_authorized_clients_path(), true),
        };
        let authorized_clients =
            AuthorizedClients::load_file(&auth_path, missing_ok).location(loc!())?;
        Ok(Self {
            secret_key,
            authorized_clients,
        })
    }
}

struct QuicListenerCloseHandle {
    closed: Arc<AtomicBool>,
    shutdown_notify: Arc<Notify>,
    endpoint: Endpoint,
    runtime: Arc<QuicRuntime>,
}

impl fmt::Debug for QuicListenerCloseHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("QuicListenerCloseHandle")
            .field("endpoint_id", &self.endpoint.id())
            .finish()
    }
}

impl MultiStreamListenerClose for QuicListenerCloseHandle {
    fn close(&self) {
        if self.closed.swap(true, Ordering::AcqRel) {
            return;
        }
        self.shutdown_notify.notify_waiters();
        let endpoint = self.endpoint.clone();
        self.runtime.handle().block_on(async {
            let _ = tokio::time::timeout(ENDPOINT_CLOSE_TIMEOUT, endpoint.close()).await;
        });
    }
}

/// Server-side `iroh` QUIC listener accepting mutually authenticated 3-stream
/// `wprsc` connections.
pub struct QuicListener {
    runtime: Arc<QuicRuntime>,
    endpoint: Endpoint,
    bootstrap: QuicBootstrapHandle,
    local_endpoint: TransportEndpoint,
    close_handle: Arc<QuicListenerCloseHandle>,
    accepted_rx: Mutex<mpsc::Receiver<MultiStreamConnection>>,
}

impl fmt::Debug for QuicListener {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("QuicListener")
            .field("local_endpoint", &self.local_endpoint)
            .finish()
    }
}

async fn handle_incoming_quic_connection(
    incoming: Incoming,
    authorized: AuthorizedClients,
    runtime: Arc<QuicRuntime>,
    accepted_tx: mpsc::Sender<MultiStreamConnection>,
) {
    let accepting = match incoming.accept() {
        Ok(accepting) => accepting,
        Err(err) => {
            debug!("Dropping invalid incoming QUIC packet: {err}");
            return;
        },
    };
    let zrtt = accepting.into_0rtt();
    if let Ok(remote_id) = zrtt.remote_id()
        && !authorized.is_authorized(&remote_id)
    {
        warn!(
            remote_id = %remote_id,
            "Rejecting unauthorized QUIC client during 0-RTT accept.",
        );
        zrtt.close(VarInt::from_u32(UNAUTHORIZED_CLOSE_CODE), b"unauthorized");
        return;
    }

    let conn =
        match tokio::time::timeout(SERVER_ACCEPT_HANDSHAKE_TIMEOUT, zrtt.handshake_completed())
            .await
        {
            Ok(Ok(conn)) => conn,
            Ok(Err(err)) => {
                debug!("Incoming QUIC handshake did not complete: {err}");
                return;
            },
            Err(_) => {
                debug!("Incoming QUIC TLS handshake timed out.");
                zrtt.close(VarInt::from_u32(PROTOCOL_ERROR_CLOSE_CODE), b"timeout");
                return;
            },
        };

    let remote_id = conn.remote_id();
    if !authorized.is_authorized(&remote_id) {
        warn!(
            remote_id = %remote_id,
            "Rejecting unauthorized QUIC client before accepting streams.",
        );
        conn.close(VarInt::from_u32(UNAUTHORIZED_CLOSE_CODE), b"unauthorized");
        return;
    }

    let lanes =
        match tokio::time::timeout(SERVER_ACCEPT_HANDSHAKE_TIMEOUT, accept_server_lanes(&conn))
            .await
        {
            Ok(Ok(lanes)) => lanes,
            Ok(Err(err)) => {
                debug!(%remote_id, "Failed to accept 3 QUIC lanes from peer: {err:#}");
                conn.close(
                    VarInt::from_u32(PROTOCOL_ERROR_CLOSE_CODE),
                    b"stream setup failed",
                );
                return;
            },
            Err(_) => {
                debug!(%remote_id, "Timed out waiting for peer to open 3 QUIC lanes.");
                conn.close(
                    VarInt::from_u32(PROTOCOL_ERROR_CLOSE_CODE),
                    b"stream setup timeout",
                );
                return;
            },
        };

    let multi_conn = into_multi_stream_connection(conn, lanes, runtime, false);
    if accepted_tx.send(multi_conn).await.is_err() {
        debug!("QUIC listener closed before accepted connection could be delivered.");
    }
}

impl QuicListener {
    /// Binds a QUIC server listener on `quic_endpoint` using `server_config`.
    pub fn bind(quic_endpoint: &QuicEndpoint, server_config: QuicServerConfig) -> Result<Self> {
        let server_id_hex = format_endpoint_id(server_config.secret_key.public());
        if let Some(expected_id) = quic_endpoint.endpoint_id.as_deref()
            && !expected_id.eq_ignore_ascii_case(&server_id_hex)
        {
            bail!(
                "QUIC bind endpoint specifies EndpointId {expected_id}, which does not match loaded server keypair {server_id_hex}."
            );
        }

        let (relay_mode, relay_url, use_home_relay) =
            resolve_relay_mode(&quic_endpoint.relay).location(loc!())?;
        let relay_enabled = !matches!(relay_mode, RelayMode::Disabled);
        let resolved_addrs = resolve_host_ports(&quic_endpoint.addrs).location(loc!())?;
        let runtime = QuicRuntime::new("wprsd-quic").location(loc!())?;

        let secret_key = server_config.secret_key;
        let authorized_clients = server_config.authorized_clients;
        let mdns = quic_endpoint.mdns;

        let endpoint = runtime.handle().block_on(async {
            let mut builder = Endpoint::builder(presets::Minimal)
                .crypto_provider(quic_crypto_provider())
                .secret_key(secret_key)
                .portmapper_config(PortmapperConfig::Disabled)
                .net_report_config(build_net_report_config(relay_enabled))
                .relay_mode(relay_mode)
                .transport_config(build_transport_config(true))
                .alpns(vec![WPRS_QUIC_ALPN.to_vec()])
                .hooks(AuthorizedClientsHook {
                    allowed: authorized_clients.clone(),
                });

            if mdns {
                builder = builder.address_lookup(MdnsAddressLookup::builder());
            }

            if !resolved_addrs.is_empty() {
                builder = builder.clear_ip_transports();
                let mut bound_v4 = false;
                let mut bound_v6 = false;
                for addr in &resolved_addrs {
                    match addr {
                        SocketAddr::V4(_) if !bound_v4 => {
                            builder = builder.bind_addr(*addr).map_err(|err| {
                                anyhow!("Failed to configure QUIC IPv4 bind address {addr}: {err}")
                            })?;
                            bound_v4 = true;
                        },
                        SocketAddr::V6(_) if !bound_v6 => {
                            builder = builder.bind_addr(*addr).map_err(|err| {
                                anyhow!("Failed to configure QUIC IPv6 bind address {addr}: {err}")
                            })?;
                            bound_v6 = true;
                        },
                        _ => {
                            debug!(
                                %addr,
                                "Skipping additional resolved QUIC bind address for already-bound address family.",
                            );
                        },
                    }
                }
            }

            builder
                .bind()
                .await
                .map_err(|err| anyhow!("Failed to bind iroh QUIC server endpoint: {err}"))
        })?;

        let bound_sockets = endpoint.bound_sockets();
        let bound_host_ports: Vec<QuicHostPort> = bound_sockets
            .iter()
            .map(|sock| QuicHostPort {
                host: sock.ip().to_string(),
                port: sock.port(),
            })
            .collect();
        let local_endpoint = TransportEndpoint::Quic(QuicEndpoint {
            endpoint_id: Some(format_endpoint_id(endpoint.id())),
            addrs: bound_host_ports,
            relay: quic_endpoint.relay.clone(),
            mdns,
        });

        let bootstrap = QuicBootstrapHandle {
            endpoint: endpoint.clone(),
            endpoint_id: endpoint.id(),
            authorized_clients: authorized_clients.clone(),
            bound_addrs: bound_sockets,
            relay_url,
            use_home_relay,
            mdns,
        };

        let closed = Arc::new(AtomicBool::new(false));
        let shutdown_notify = Arc::new(Notify::new());
        let (accepted_tx, accepted_rx) = mpsc::channel(16);

        {
            let task_endpoint = endpoint.clone();
            let task_closed = Arc::clone(&closed);
            let task_shutdown = Arc::clone(&shutdown_notify);
            let task_runtime = Arc::clone(&runtime);
            let limiter = QuicHandshakeLimiter::new(
                MAX_CONCURRENT_QUIC_ACCEPTS,
                MAX_PER_SOURCE_QUIC_ACCEPTS,
                QUIC_RETRY_THRESHOLD,
            );
            runtime.handle().spawn(async move {
                loop {
                    let incoming = tokio::select! {
                        () = task_shutdown.notified() => break,
                        res = task_endpoint.accept() => match res {
                            Some(inc) => inc,
                            None => break,
                        },
                    };
                    if task_closed.load(Ordering::Acquire) {
                        break;
                    }
                    let source = match incoming.remote_addr() {
                        IncomingAddr::Ip(addr) => QuicHandshakeSource::from_ip(addr.ip()),
                        IncomingAddr::Relay { endpoint_id, .. } => {
                            QuicHandshakeSource::RelayPeer(*endpoint_id.as_bytes())
                        },
                        _ => QuicHandshakeSource::Other,
                    };
                    let permit = match limiter.try_admit(source, incoming.remote_addr_validated()) {
                        QuicHandshakeDecision::Allow(permit) => permit,
                        QuicHandshakeDecision::Retry => {
                            if let Err(err) = incoming.retry() {
                                debug!("Failed to send QUIC Retry token under handshake load: {err}");
                            }
                            continue;
                        },
                        QuicHandshakeDecision::RejectPerSourceLimit => {
                            warn!(
                                limit = MAX_PER_SOURCE_QUIC_ACCEPTS,
                                "Refusing incoming QUIC connection: per-source concurrent handshake limit reached.",
                            );
                            incoming.refuse();
                            continue;
                        },
                        QuicHandshakeDecision::RejectGlobalLimit => {
                            warn!(
                                limit = MAX_CONCURRENT_QUIC_ACCEPTS,
                                "Refusing incoming QUIC connection: too many concurrent handshakes.",
                            );
                            incoming.refuse();
                            continue;
                        },
                    };
                    let authorized = authorized_clients.clone();
                    let rt = Arc::clone(&task_runtime);
                    let tx = accepted_tx.clone();
                    tokio::spawn(async move {
                        let _permit = permit;
                        handle_incoming_quic_connection(incoming, authorized, rt, tx).await;
                    });
                }
            });
        }

        let close_handle = Arc::new(QuicListenerCloseHandle {
            closed,
            shutdown_notify,
            endpoint: endpoint.clone(),
            runtime: Arc::clone(&runtime),
        });

        Ok(Self {
            runtime,
            endpoint,
            bootstrap,
            local_endpoint,
            close_handle,
            accepted_rx: Mutex::new(accepted_rx),
        })
    }

    /// Returns the shared bootstrap handle for `wprsd`'s control socket and
    /// telemetry.
    pub fn bootstrap_handle(&self) -> QuicBootstrapHandle {
        self.bootstrap.clone()
    }

    /// Returns this server's `EndpointId`.
    pub fn endpoint_id(&self) -> EndpointId {
        self.endpoint.id()
    }

    /// Notifies the underlying `iroh` endpoint of a network interface change so
    /// active connections migrate cleanly across Wi-Fi/Ethernet/VPN switches.
    pub fn network_change(&self) {
        let endpoint = self.endpoint.clone();
        self.runtime.handle().block_on(async {
            let _ = tokio::time::timeout(ENDPOINT_CLOSE_TIMEOUT, endpoint.network_change()).await;
        });
    }
}

impl Drop for QuicListener {
    fn drop(&mut self) {
        self.close_handle.close();
    }
}

impl MultiStreamListener for QuicListener {
    fn local_endpoint(&self) -> io::Result<TransportEndpoint> {
        Ok(self.local_endpoint.clone())
    }

    fn accept(&self) -> io::Result<MultiStreamConnection> {
        let mut rx = self.accepted_rx.lock().unwrap();
        let accepted = self.runtime.handle().block_on(rx.recv());
        accepted.ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::ConnectionAborted,
                "QUIC listener has been closed.",
            )
        })
    }

    fn close_handle(&self) -> Arc<dyn MultiStreamListenerClose> {
        Arc::clone(&self.close_handle) as Arc<dyn MultiStreamListenerClose>
    }
}

/// Reusable client-side `iroh` QUIC endpoint preserving the TLS 1.3 session
/// ticket cache across reconnects so subsequent reconnects complete in 0-RTT.
pub struct QuicClientEndpoint {
    runtime: Arc<QuicRuntime>,
    endpoint: Endpoint,
    relay: QuicRelaySetting,
    mdns: bool,
}

impl fmt::Debug for QuicClientEndpoint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("QuicClientEndpoint")
            .field("endpoint_id", &self.endpoint.id())
            .field("relay", &self.relay)
            .field("mdns", &self.mdns)
            .finish()
    }
}

impl QuicClientEndpoint {
    /// Creates a persistent client QUIC endpoint with the explicit `secret_key`,
    /// `relay` mode, and `mdns` setting.
    pub fn new(secret_key: SecretKey, relay: QuicRelaySetting, mdns: bool) -> Result<Arc<Self>> {
        let (relay_mode, _, _) = resolve_relay_mode(&relay).location(loc!())?;
        let relay_enabled = !matches!(relay_mode, RelayMode::Disabled);
        let runtime = QuicRuntime::new("wprsc-quic").location(loc!())?;

        let endpoint = runtime.handle().block_on(async {
            let mut builder = Endpoint::builder(presets::Minimal)
                .crypto_provider(quic_crypto_provider())
                .secret_key(secret_key)
                .portmapper_config(PortmapperConfig::Disabled)
                .net_report_config(build_net_report_config(relay_enabled))
                .relay_mode(relay_mode)
                .transport_config(build_transport_config(false));

            if mdns {
                builder = builder.address_lookup(MdnsAddressLookup::builder());
            }

            builder
                .bind()
                .await
                .map_err(|err| anyhow!("Failed to bind iroh QUIC client endpoint: {err}"))
        })?;

        Ok(Arc::new(Self {
            runtime,
            endpoint,
            relay,
            mdns,
        }))
    }

    /// Loads (or creates with `0o600` permissions) the persistent client
    /// keypair and builds a [`QuicClientEndpoint`] configured for `endpoint`.
    pub fn connect_default_for_endpoint(
        endpoint: &QuicEndpoint,
        key_path: Option<&Path>,
    ) -> Result<Arc<Self>> {
        let resolved_key_path = match key_path {
            Some(path) => path.to_path_buf(),
            None => default_client_key_path().location(loc!())?,
        };
        let secret_key = load_or_create_secret_key(&resolved_key_path).location(loc!())?;
        Self::new(secret_key, endpoint.relay.clone(), endpoint.mdns)
    }

    /// Returns this client endpoint's Ed25519 [`EndpointId`].
    pub fn endpoint_id(&self) -> EndpointId {
        self.endpoint.id()
    }

    /// Notifies the underlying `iroh` endpoint of a network interface change so
    /// active QUIC connections migrate smoothly across Wi-Fi/Ethernet/VPN
    /// transitions.
    pub fn network_change(&self) {
        let endpoint = self.endpoint.clone();
        self.runtime.handle().block_on(async {
            let _ = tokio::time::timeout(ENDPOINT_CLOSE_TIMEOUT, endpoint.network_change()).await;
        });
    }

    fn build_remote_addr(endpoint: &QuicEndpoint) -> Result<EndpointAddr> {
        let id_str = endpoint
            .endpoint_id
            .as_deref()
            .context(loc!(), "QUIC client endpoint is missing peer EndpointId.")?;
        let peer_id = parse_endpoint_id(id_str).location(loc!())?;
        let mut addrs: Vec<TransportAddr> = resolve_host_ports(&endpoint.addrs)
            .location(loc!())?
            .into_iter()
            .map(TransportAddr::Ip)
            .collect();
        if let QuicRelaySetting::Custom(raw_url) = &endpoint.relay {
            let relay_url = RelayUrl::from_str(raw_url)
                .with_context(loc!(), || format!("Invalid QUIC relay URL {raw_url:?}."))?;
            addrs.push(TransportAddr::Relay(relay_url));
        }
        Ok(EndpointAddr::from_parts(peer_id, addrs))
    }
}

impl Drop for QuicClientEndpoint {
    fn drop(&mut self) {
        let endpoint = self.endpoint.clone();
        self.runtime.handle().block_on(async {
            let _ = tokio::time::timeout(ENDPOINT_CLOSE_TIMEOUT, endpoint.close()).await;
        });
    }
}

impl MultiStreamDialer for QuicClientEndpoint {
    fn connect(
        &self,
        endpoint: &QuicEndpoint,
        initial_primary_payload: &[u8],
        timeout: Duration,
    ) -> Result<MultiStreamConnection> {
        endpoint.validate_for_client().location(loc!())?;
        let remote_addr = Self::build_remote_addr(endpoint).location(loc!())?;
        let ep = self.endpoint.clone();
        let runtime = Arc::clone(&self.runtime);

        let (conn, lanes, used_0rtt) = self.runtime.handle().block_on(async move {
            tokio::time::timeout(timeout, async {
                let connecting = ep
                    .connect_with_opts(remote_addr, WPRS_QUIC_ALPN, ConnectOptions::new())
                    .await
                    .map_err(|err| anyhow!("QUIC connect_with_opts failed: {err}"))?;

                match connecting.into_0rtt() {
                    Ok(zrtt) => establish_0rtt_client_lanes(zrtt, initial_primary_payload).await,
                    Err(connecting) => {
                        let conn = connecting
                            .await
                            .map_err(|err| anyhow!("QUIC 1-RTT handshake failed: {err}"))?;
                        let lanes = open_client_lanes(&conn, initial_primary_payload).await?;
                        debug!(
                            remote_id = %conn.remote_id(),
                            "QUIC 1-RTT connection established.",
                        );
                        Ok((conn, lanes, false))
                    },
                }
            })
            .await
            .map_err(|_| anyhow!("QUIC connection attempt timed out after {timeout:?}."))?
        })?;

        Ok(into_multi_stream_connection(
            conn, lanes, runtime, used_0rtt,
        ))
    }

    fn network_change(&self) {
        Self::network_change(self);
    }
}

#[cfg(test)]
#[path = "quic_tests.rs"]
mod tests;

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

//! Out-of-band newline-delimited control server and client helpers.
//!
//! Clients send single newline-terminated commands (capped at
//! [`MAX_CONTROL_LINE_BYTES`]) and receive newline-terminated JSON responses
//! containing `{ "status": "Ok" | "Err", "payload": "..." }`.

use std::fs::DirBuilder;
use std::io;
use std::io::BufRead;
use std::io::BufReader;
use std::io::BufWriter;
use std::io::Read;
use std::io::Write;
use std::net::Shutdown;
use std::os::unix::fs::DirBuilderExt;
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::sync::Arc;
use std::sync::Condvar;
use std::sync::Mutex;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use std::thread;
use std::time::Duration;
use std::time::Instant;

use crate::prelude::*;
use crate::serialization;
use crate::serialization::Capabilities;
use crate::serialization::CompressionMode;
use crate::serialization::LogTarget;
use crate::serialization::framing::serde_compression_mode;
use crate::utils;
use crate::utils::OwnedSocketPath;

/// Maximum permitted byte length of a single newline-delimited control request
/// or response line (including the trailing `\n`).
pub const MAX_CONTROL_LINE_BYTES: usize = 256 * 1024;

pub use crate::constants::MAX_SERVER_INFO_JSON_BYTES;

/// Maximum number of concurrent control socket client handler threads.
const MAX_CONCURRENT_CONTROL_CLIENTS: usize = 32;

/// Write timeout used when replying with an error frame before closing a
/// misbehaving control connection.
const ERROR_REPLY_WRITE_TIMEOUT: Duration = Duration::from_secs(2);

/// Idle read/write timeout applied to each accepted control client stream so
/// stalled connections cannot hold all `MAX_CONCURRENT_CONTROL_CLIENTS` slots.
pub const CONTROL_IO_TIMEOUT: Duration = Duration::from_secs(10);

/// Build, protocol schema, SIMD tier, and Cargo feature metadata reported by
/// `--build-info` and live telemetry snapshots.
#[derive(Debug, Clone, Eq, PartialEq, serde_derive::Deserialize, serde_derive::Serialize)]
pub struct BuildInfo {
    pub version: String,
    pub schema_hash: String,
    pub simd_tier: String,
    pub features: Vec<String>,
}

fn compiled_features() -> Vec<String> {
    [
        (cfg!(feature = "quic"), "quic"),
        (cfg!(feature = "tracy"), "tracy"),
    ]
    .into_iter()
    .filter(|&(enabled, _)| enabled)
    .map(|(_, name)| name.to_string())
    .collect()
}

impl BuildInfo {
    /// Captures build, wire schema, active runtime SIMD tier, and the
    /// protocol crate's compiled Cargo features.
    pub fn current() -> Self {
        Self {
            version: env!("CARGO_PKG_VERSION").to_string(),
            schema_hash: serialization::serialization_version().to_string(),
            simd_tier: speshka::detected_simd_tier().to_string(),
            features: compiled_features(),
        }
    }

    /// Captures build metadata using an explicit binary-level Cargo feature
    /// list (for example `av1`, `dbus`, `dmabuf`, `quic`, `tracy`).
    pub fn with_features(features: &[&str]) -> Self {
        Self {
            version: env!("CARGO_PKG_VERSION").to_string(),
            schema_hash: serialization::serialization_version().to_string(),
            simd_tier: speshka::detected_simd_tier().to_string(),
            features: features.iter().map(|&f| f.to_string()).collect(),
        }
    }
}

/// Read-only diagnostics snapshot for `wprsd`'s same-kernel `SCM_RIGHTS` SHM
/// passthrough pool.
#[derive(
    Debug, Copy, Clone, Default, Eq, PartialEq, serde_derive::Deserialize, serde_derive::Serialize,
)]
pub struct LocalShmServerStats {
    pub active: bool,
    pub pool_id: u32,
    pub pool_size_bytes: usize,
    pub frames_sent: u64,
    pub partial_damage_frames: u64,
    pub slot_reuses: u64,
    pub pool_resizes: u64,
    pub slots_busy: usize,
    pub slots_released: u64,
    pub speshka_fallbacks: u64,
    pub reclaimed_bytes: u64,
}

/// Observable diagnostics for the active session's zero-copy same-kernel
/// `dmabuf` passthrough path.
#[derive(
    Debug, Default, Copy, Clone, Eq, PartialEq, serde_derive::Deserialize, serde_derive::Serialize,
)]
pub struct LocalDmabufServerStats {
    pub active: bool,
    pub supports_explicit_sync: bool,
    pub host_format_count: usize,
    pub cached_buffers: usize,
    pub cached_timelines: usize,
    pub held_commits: usize,
    pub frames_sent: u64,
    pub buffers_imported: u64,
    pub timelines_imported: u64,
    pub buffers_released: u64,
    pub gles_readbacks_dispatched: u64,
}

/// Selects which daemon(s) receive a `wprsc` control-socket log-level reload.
#[derive(
    Debug, Copy, Clone, Default, Eq, PartialEq, serde_derive::Deserialize, serde_derive::Serialize,
)]
#[serde(rename_all = "snake_case")]
pub enum LogScope {
    #[default]
    Both,
    Client,
    Server,
}

/// Active runtime `tracing` filter directives for `stderr` and any configured
/// `--log-file`.
#[derive(
    Debug, Clone, Default, Eq, PartialEq, serde_derive::Deserialize, serde_derive::Serialize,
)]
pub struct LogLevels {
    pub stderr: String,
    pub file: Option<String>,
}

/// Response payload returned by `wprsc` for [`WprscControlRequest::SetLogLevel`].
#[derive(Debug, Clone, Eq, PartialEq, serde_derive::Deserialize, serde_derive::Serialize)]
pub struct SetLogLevelResponse {
    pub client: Option<LogLevels>,
    pub server: Option<LogLevels>,
}

/// Action requested by [`WprscControlRequest::SetDebugOverlay`].
#[derive(
    Debug, Copy, Clone, Default, Eq, PartialEq, serde_derive::Deserialize, serde_derive::Serialize,
)]
#[serde(rename_all = "snake_case")]
pub enum DebugOverlayAction {
    On,
    Off,
    #[default]
    Toggle,
}

/// Response payload returned by `wprsc` for
/// [`WprscControlRequest::SetDebugOverlay`].
#[derive(Debug, Copy, Clone, Eq, PartialEq, serde_derive::Deserialize, serde_derive::Serialize)]
pub struct SetDebugOverlayResponse {
    pub enabled: bool,
}

/// Action requested by [`WprscControlRequest::SetFullscreen`].
#[derive(
    Debug, Copy, Clone, Default, Eq, PartialEq, serde_derive::Deserialize, serde_derive::Serialize,
)]
#[serde(rename_all = "snake_case")]
pub enum FullscreenAction {
    On,
    Off,
    #[default]
    Toggle,
}

/// Response payload returned by `wprsc` for
/// [`WprscControlRequest::SetFullscreen`].
#[derive(Debug, Copy, Clone, Eq, PartialEq, serde_derive::Deserialize, serde_derive::Serialize)]
pub struct SetFullscreenResponse {
    pub enabled: bool,
    pub updated_toplevels: usize,
}

/// State transition reported by `wprsc` for [`WprscControlRequest::Reattach`].
#[derive(Debug, Copy, Clone, Eq, PartialEq, serde_derive::Deserialize, serde_derive::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ReattachState {
    Reattaching,
    AlreadyConnected,
    AlreadyConnecting,
}

/// Response payload returned by `wprsc` for [`WprscControlRequest::Reattach`].
#[derive(Debug, Copy, Clone, Eq, PartialEq, serde_derive::Deserialize, serde_derive::Serialize)]
pub struct ReattachResponse {
    pub state: ReattachState,
}

/// Live or final status snapshot of `wprsc`'s opt-in wire-stream recorder.
#[derive(
    Debug, Clone, Default, Eq, PartialEq, serde_derive::Deserialize, serde_derive::Serialize,
)]
pub struct WireRecordStatus {
    pub active: bool,
    pub path: Option<String>,
    pub frames_recorded: u64,
    pub video_frames_recorded: u64,
    pub bytes_written: u64,
    pub dropped_frames: u64,
    pub awaiting_sync: bool,
    pub last_error: Option<String>,
}

/// Typed newline-delimited JSON requests accepted on `wprsc`'s control socket.
#[derive(Debug, Clone, Eq, PartialEq, serde_derive::Deserialize, serde_derive::Serialize)]
#[serde(tag = "cmd", rename_all = "snake_case")]
pub enum WprscControlRequest {
    Caps,
    Info {
        #[serde(default)]
        include_server: bool,
    },
    SetCompressionMode {
        #[serde(with = "serde_compression_mode")]
        mode: CompressionMode,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        adaptive_hybrid: Option<bool>,
    },
    SetLogLevel {
        filter: String,
        #[serde(default)]
        target: LogTarget,
        #[serde(default)]
        scope: LogScope,
    },
    SetDebugOverlay {
        #[serde(default)]
        action: DebugOverlayAction,
    },
    SetFullscreen {
        #[serde(default)]
        action: FullscreenAction,
    },
    Reattach {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        force: Option<bool>,
    },
    StartWireRecord {
        path: String,
    },
    StopWireRecord,
}

/// Response payload returned by `wprsd` for
/// [`WprsdControlRequest::QuicBootstrap`].
#[derive(Debug, Clone, Eq, PartialEq, serde_derive::Deserialize, serde_derive::Serialize)]
pub struct WprsdQuicBootstrapResponse {
    pub endpoint_id: String,
    pub direct_addrs: Vec<String>,
    pub relay_url: Option<String>,
    pub mdns: bool,
    pub expires_in_s: u64,
}

/// Typed newline-delimited JSON requests accepted on `wprsd`'s control socket.
#[derive(Debug, Clone, Eq, PartialEq, serde_derive::Deserialize, serde_derive::Serialize)]
#[serde(tag = "cmd", rename_all = "snake_case")]
pub enum WprsdControlRequest {
    OpenUrl {
        url: String,
    },
    Info,
    SetCompressionMode {
        #[serde(with = "serde_compression_mode")]
        mode: CompressionMode,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        adaptive_hybrid: Option<bool>,
    },
    SetLogLevel {
        filter: String,
        #[serde(default)]
        target: LogTarget,
    },
    QuicBootstrap {
        client_id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        ttl_s: Option<u64>,
    },
}

/// Summary of `wprsd`'s raw active and dormant compressed per-surface shadow
/// buffers.
#[derive(
    Debug, Copy, Clone, Default, Eq, PartialEq, serde_derive::Deserialize, serde_derive::Serialize,
)]
pub struct ShadowBufferSummary {
    pub raw_surfaces: usize,
    pub raw_bytes: usize,
    pub dormant_surfaces: usize,
    pub dormant_compressed_bytes: usize,
    pub dormant_uncompressed_bytes: usize,
}

/// Read-only diagnostics snapshot for `wprsd`'s metadata-only S3-FIFO tile
/// cache directory.
#[derive(
    Debug, Copy, Clone, Default, Eq, PartialEq, serde_derive::Deserialize, serde_derive::Serialize,
)]
pub struct ServerTileCacheSummary {
    pub enabled: bool,
    pub entries: usize,
    pub max_entries: usize,
    pub l2_bytes: usize,
    pub l2_budget_bytes: usize,
    pub small_entries: usize,
    pub main_entries: usize,
    pub ghost_entries: usize,
    pub hits: u64,
    pub misses: u64,
    pub puts: u64,
    pub evictions: u64,
    pub resumed: bool,
    pub committed_seq: u64,
}

/// Read-only diagnostics snapshot for `wprsc`'s decoded L1 and compressed L2
/// tile cache.
#[derive(
    Debug, Copy, Clone, Default, Eq, PartialEq, serde_derive::Deserialize, serde_derive::Serialize,
)]
pub struct ClientTileCacheSummary {
    pub enabled: bool,
    pub l1_entries: usize,
    pub l1_bytes: usize,
    pub l1_budget_bytes: usize,
    pub l2_entries: usize,
    pub l2_max_entries: usize,
    pub l2_bytes: usize,
    pub l2_budget_bytes: usize,
    pub small_entries: usize,
    pub main_entries: usize,
    pub resumed: bool,
    pub last_applied_seq: u64,
}

/// Read-only diagnostics snapshot for `wprsd`'s link RTT / bandwidth estimator
/// and adaptive video/hybrid state.
#[derive(
    Debug, Copy, Clone, Default, PartialEq, serde_derive::Deserialize, serde_derive::Serialize,
)]
pub struct LinkEstimatorSummary {
    pub samples: u64,
    pub min_rtt_ms: Option<f64>,
    pub ewma_rtt_ms: Option<f64>,
    pub queue_delay_ms: f64,
    pub ewma_bps: Option<u64>,
    pub target_framerate_hz: u32,
    pub video_active_surfaces: usize,
}

/// Cumulative idle-refresh and video-mode frame counters on `wprsd`.
#[derive(
    Debug, Copy, Clone, Default, Eq, PartialEq, serde_derive::Deserialize, serde_derive::Serialize,
)]
pub struct FrameCountersSummary {
    pub idle_refresh_frames: u64,
    pub idle_refresh_tiles: u64,
    pub video_frames_encoded: u64,
    pub video_idle_lossless_refreshes: u64,
}

/// Read-only live telemetry snapshot returned by `wprsd` for
/// [`WprsdControlRequest::Info`] and [`Event::QueryServerInfo`].
///
/// [`Event::QueryServerInfo`]: crate::serialization::Event::QueryServerInfo
#[derive(Debug, Clone, PartialEq, serde_derive::Deserialize, serde_derive::Serialize)]
pub struct WprsdInfo {
    pub build: BuildInfo,
    pub pid: u32,
    pub wayland_display: Option<String>,
    pub xwayland_backend: String,
    pub xwayland_display: Option<u32>,
    #[serde(default)]
    pub xwayland_xauthority: Option<String>,
    pub dmabuf_mode: String,
    pub dmabuf_backend: String,
    pub dmabuf_explicit_sync: bool,
    #[serde(default)]
    pub hw_video_encode_codecs: Vec<String>,
    pub connected: bool,
    #[serde(with = "serde_compression_mode")]
    pub compression_mode: CompressionMode,
    #[serde(with = "serde_compression_mode")]
    pub effective_compression_mode: CompressionMode,
    pub adaptive_hybrid_enabled: bool,
    pub adaptive_tier: Option<usize>,
    pub video_mode_enabled: bool,
    pub peer_supports_av1: bool,
    #[serde(default)]
    pub av1_encoders_active: usize,
    #[serde(default)]
    pub av1_encoders_max: usize,
    #[serde(default)]
    pub client_video_only: bool,
    pub session_locked: bool,
    pub file_dnd_enabled: bool,
    pub in_flight_frames: usize,
    pub max_in_flight_frames: usize,
    pub deferred_surfaces: usize,
    pub deferred_surface_ids: Vec<u64>,
    pub surface_count: usize,
    pub shadow_buffers: ShadowBufferSummary,
    pub tile_cache: ServerTileCacheSummary,
    pub link_estimator: LinkEstimatorSummary,
    pub frame_counters: FrameCountersSummary,
    pub local_shm: LocalShmServerStats,
    pub local_dmabuf: LocalDmabufServerStats,
    #[serde(default)]
    pub log_levels: Option<LogLevels>,
    #[serde(default)]
    pub quic_endpoint_id: Option<String>,
    #[serde(default)]
    pub quic_listen_addrs: Vec<String>,
}

/// Mapping from a remote Wayland surface on `wprsd` to its host `wl_surface`
/// protocol ID and active buffer transport on `wprsc`.
#[derive(Debug, Clone, Eq, PartialEq, serde_derive::Deserialize, serde_derive::Serialize)]
pub struct SurfaceIdMapping {
    pub client_id: u64,
    pub remote_surface_id: u64,
    pub host_object_id: u32,
    pub role: String,
    pub size: Option<[i32; 2]>,
    pub buffer_kind: String,
}

/// Read-only live telemetry snapshot returned by `wprsc` for
/// [`WprscControlRequest::Info`].
#[derive(Debug, Clone, PartialEq, serde_derive::Deserialize, serde_derive::Serialize)]
pub struct WprscInfo {
    pub build: BuildInfo,
    pub pid: u32,
    pub connected: bool,
    pub transport_closed: bool,
    pub local_fd_channel_active: bool,
    pub session_locked: bool,
    #[serde(with = "serde_compression_mode")]
    pub compression_mode: CompressionMode,
    pub capabilities: Option<Capabilities>,
    pub tile_cache: ClientTileCacheSummary,
    pub local_shm_pools: usize,
    pub local_dmabuf_buffers: usize,
    pub local_dmabuf_timelines: usize,
    pub surfaces: Vec<SurfaceIdMapping>,
    pub server_info: Option<WprsdInfo>,
    pub server_info_error: Option<String>,
    #[serde(default)]
    pub log_levels: Option<LogLevels>,
    #[serde(default)]
    pub debug_overlay: bool,
    #[serde(default)]
    pub adaptive_hybrid_override: Option<bool>,
    #[serde(default)]
    pub wire_record: Option<WireRecordStatus>,
    #[serde(default)]
    pub transport_kind: Option<String>,
    #[serde(default)]
    pub quic_used_0rtt: Option<bool>,
    #[serde(default)]
    pub fullscreen: bool,
    #[serde(default)]
    pub ungrab_chord: String,
    #[serde(default)]
    pub shortcuts_inhibited_toplevels: usize,
    #[serde(default)]
    pub escaped_toplevels: usize,
    #[serde(default)]
    pub hw_video_decode_codecs: Vec<String>,
    #[serde(default)]
    pub standby: bool,
    #[serde(default)]
    pub output_count: usize,
}

struct ControlReplySlot<T> {
    result: Option<Result<T>>,
    receiver_dropped: bool,
    sender_dropped: bool,
}

/// One-shot reply sender passed from a control socket handler thread into a
/// daemon's `calloop` event loop.
pub struct ControlReplySender<T> {
    inner: Arc<(Mutex<ControlReplySlot<T>>, Condvar)>,
}

impl<T> ControlReplySender<T> {
    /// Returns `true` if the waiting receiver has already dropped or timed out.
    pub fn is_closed(&self) -> bool {
        self.inner.0.lock().unwrap().receiver_dropped
    }

    /// Delivers `result` to the waiting receiver and wakes it immediately.
    pub fn send(self, result: Result<T>) {
        let mut guard = self.inner.0.lock().unwrap();
        guard.result = Some(result);
        guard.sender_dropped = true;
        drop(guard);
        self.inner.1.notify_one();
    }
}

impl<T> Drop for ControlReplySender<T> {
    fn drop(&mut self) {
        let mut guard = self.inner.0.lock().unwrap();
        if !guard.sender_dropped {
            guard.sender_dropped = true;
            drop(guard);
            self.inner.1.notify_one();
        }
    }
}

/// One-shot reply receiver paired with [`ControlReplySender`].
pub struct ControlReplyReceiver<T> {
    inner: Arc<(Mutex<ControlReplySlot<T>>, Condvar)>,
}

impl<T> ControlReplyReceiver<T> {
    /// Returns the delivered result without blocking if already available.
    pub fn try_recv(&self) -> Option<Result<T>> {
        let mut guard = self.inner.0.lock().unwrap();
        if let Some(res) = guard.result.take() {
            return Some(res);
        }
        if guard.sender_dropped {
            return Some(Err(anyhow!(
                "Control request was closed before a reply was sent."
            )));
        }
        None
    }

    /// Waits up to `timeout` for the daemon event loop to deliver a reply.
    pub fn recv_timeout(&self, timeout: Duration) -> Result<T> {
        let deadline = Instant::now() + timeout;
        let mut guard = self.inner.0.lock().unwrap();
        loop {
            if let Some(res) = guard.result.take() {
                return res;
            }
            if guard.sender_dropped {
                bail!("Control request was closed before a reply was sent.");
            }
            let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                bail!("Timed out waiting for control request reply.");
            };
            let (next_guard, wait_res) = self.inner.1.wait_timeout(guard, remaining).unwrap();
            guard = next_guard;
            if wait_res.timed_out() {
                if let Some(res) = guard.result.take() {
                    return res;
                }
                if guard.sender_dropped {
                    bail!("Control request was closed before a reply was sent.");
                }
                bail!("Timed out waiting for control request reply.");
            }
        }
    }
}

impl<T> Drop for ControlReplyReceiver<T> {
    fn drop(&mut self) {
        self.inner.0.lock().unwrap().receiver_dropped = true;
    }
}

/// Creates a paired one-shot channel for awaiting control command replies from
/// a daemon's `calloop` event loop.
pub fn control_reply_channel<T>() -> (ControlReplySender<T>, ControlReplyReceiver<T>) {
    let inner = Arc::new((
        Mutex::new(ControlReplySlot {
            result: None,
            receiver_dropped: false,
            sender_dropped: false,
        }),
        Condvar::new(),
    ));
    (
        ControlReplySender {
            inner: Arc::clone(&inner),
        },
        ControlReplyReceiver { inner },
    )
}

#[derive(Debug, Clone, Eq, PartialEq, serde_derive::Deserialize, serde_derive::Serialize)]
enum Status {
    Ok,
    Err,
}

#[derive(Debug, Clone, Eq, PartialEq, serde_derive::Deserialize, serde_derive::Serialize)]
struct Response {
    status: Status,
    payload: String,
}

impl From<Result<String>> for Response {
    fn from(result: Result<String>) -> Self {
        match result {
            Ok(payload) => Self {
                status: Status::Ok,
                payload,
            },
            Err(payload) => Self {
                status: Status::Err,
                payload: payload.to_string(),
            },
        }
    }
}

struct ActiveClientGuard {
    counter: Arc<AtomicUsize>,
}

impl ActiveClientGuard {
    fn try_acquire(counter: &Arc<AtomicUsize>) -> Option<Self> {
        let mut current = counter.load(Ordering::Acquire);
        loop {
            if current >= MAX_CONCURRENT_CONTROL_CLIENTS {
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
                        counter: Arc::clone(counter),
                    });
                },
                Err(observed) => current = observed,
            }
        }
    }
}

impl Drop for ActiveClientGuard {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::AcqRel);
    }
}

fn read_bounded_line<R: BufRead>(reader: &mut R, max_bytes: usize) -> Result<Option<String>> {
    let mut buf = Vec::new();
    let limit = u64::try_from(max_bytes)
        .unwrap_or(u64::MAX)
        .saturating_add(1);
    let read_bytes = reader
        .by_ref()
        .take(limit)
        .read_until(b'\n', &mut buf)
        .context(loc!(), "Error reading from control stream.")?;
    if read_bytes == 0 {
        return Ok(None);
    }
    if buf.len() > max_bytes {
        bail!("Control message exceeds maximum length of {max_bytes} bytes.");
    }
    if buf.last() == Some(&b'\n') {
        buf.pop();
    }
    let line = String::from_utf8(buf).context(loc!(), "Control message is not valid UTF-8.")?;
    Ok(Some(line))
}

fn write_response<W: Write>(writer: &mut W, resp: &Response) -> Result<()> {
    let mut encoded = serde_json::to_string(resp)
        .context(loc!(), "Failed to serialize control server response.")?;
    encoded.push('\n');
    writer.write_all(encoded.as_bytes()).location(loc!())?;
    writer.flush().location(loc!())?;
    Ok(())
}

fn is_timeout_error(err: &anyhow::Error) -> bool {
    err.chain().any(|cause| {
        cause.downcast_ref::<io::Error>().is_some_and(|io_err| {
            matches!(
                io_err.kind(),
                io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
            )
        })
    })
}

fn control_handler_with_timeout<F: Fn(&str) -> Result<String>>(
    stream: UnixStream,
    handler: F,
    io_timeout: Duration,
) -> Result<()> {
    stream
        .set_read_timeout(Some(io_timeout))
        .context(loc!(), "Failed to set control stream read timeout.")?;
    stream
        .set_write_timeout(Some(io_timeout))
        .context(loc!(), "Failed to set control stream write timeout.")?;
    let read_stream = stream
        .try_clone()
        .context(loc!(), "Failed to clone control stream.")?;
    let mut reader = BufReader::new(read_stream);
    let mut writer = BufWriter::new(stream);
    loop {
        let input = match read_bounded_line(&mut reader, MAX_CONTROL_LINE_BYTES) {
            Ok(Some(line)) => line,
            Ok(None) => {
                debug!("Got EOF on control stream.");
                return Ok(());
            },
            Err(err) if is_timeout_error(&err) => {
                debug!(
                    timeout = ?io_timeout,
                    "Closing idle control stream after read timeout.",
                );
                return Ok(());
            },
            Err(err) => {
                // Best-effort structured error reply before tearing down a
                // malformed or oversized connection.
                let _ = writer
                    .get_ref()
                    .set_write_timeout(Some(ERROR_REPLY_WRITE_TIMEOUT));
                let resp = Response {
                    status: Status::Err,
                    payload: err.to_string(),
                };
                let _ = write_response(&mut writer, &resp);
                return Err(err);
            },
        };
        debug!("Read {} bytes from control stream.", input.len());
        let resp: Response = handler(&input).into();
        write_response(&mut writer, &resp).location(loc!())?;
    }
}

/// Sends a single newline-delimited command to a control server listening at
/// `sock_path`, reads the bounded JSON response, and returns its payload or
/// error message.
pub fn send_request<P: AsRef<Path>>(sock_path: P, line: &str, timeout: Duration) -> Result<String> {
    if line.contains('\n') {
        bail!("Control request must be a single line without newlines.");
    }
    if line.len().saturating_add(1) > MAX_CONTROL_LINE_BYTES {
        bail!("Control request exceeds maximum length of {MAX_CONTROL_LINE_BYTES} bytes.");
    }

    let path = sock_path.as_ref();
    let mut stream = UnixStream::connect(path).with_context(loc!(), || {
        format!("Failed to connect to control socket {}.", path.display())
    })?;
    stream.set_read_timeout(Some(timeout)).location(loc!())?;
    stream.set_write_timeout(Some(timeout)).location(loc!())?;

    let mut wire = Vec::with_capacity(line.len() + 1);
    wire.extend_from_slice(line.as_bytes());
    wire.push(b'\n');
    stream
        .write_all(&wire)
        .context(loc!(), "Failed to write request to control socket.")?;
    stream
        .flush()
        .context(loc!(), "Failed to flush control socket request.")?;

    let mut reader = BufReader::new(stream);
    let resp_line = read_bounded_line(&mut reader, MAX_CONTROL_LINE_BYTES)
        .location(loc!())?
        .context(
            loc!(),
            "Control server closed connection without a response.",
        )?;
    let resp: Response = serde_json::from_str(&resp_line)
        .context(loc!(), "Failed to parse control server response.")?;
    match resp.status {
        Status::Ok => Ok(resp.payload),
        Status::Err => Err(anyhow!("{}", resp.payload)),
    }
}

/// Starts a control server with a handler function, returning an inode-safe
/// [`OwnedSocketPath`] guard that unlinks `sock_path` when dropped.
///
/// The handler function should accept a single command and return a
/// `Result<String>` for the response. The input commands will not contain the
/// terminating newline (it is automatically stripped) and the returned response
/// does not need to contain the terminating newline (it is automatically
/// appended).
pub fn start<P, F>(sock_path: P, handler: F) -> Result<OwnedSocketPath>
where
    P: AsRef<Path>,
    F: Fn(&str) -> Result<String> + Send + Sync + Clone + 'static,
{
    start_with_io_timeout(sock_path, handler, CONTROL_IO_TIMEOUT)
}

fn start_with_io_timeout<P, F>(
    sock_path: P,
    handler: F,
    io_timeout: Duration,
) -> Result<OwnedSocketPath>
where
    P: AsRef<Path>,
    F: Fn(&str) -> Result<String> + Send + Sync + Clone + 'static,
{
    let path = sock_path.as_ref();
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(parent)
            .location(loc!())?;
    }
    let (listener, socket_guard) = utils::bind_user_socket_owned(path).location(loc!())?;
    let active_clients = Arc::new(AtomicUsize::new(0));

    thread::spawn(move || -> Result<()> {
        loop {
            let accept_result = listener.accept();
            let (stream, _) = log_and_continue!(accept_result);
            let Some(guard) = ActiveClientGuard::try_acquire(&active_clients) else {
                warn!(
                    limit = MAX_CONCURRENT_CONTROL_CLIENTS,
                    "Dropping control connection: too many concurrent clients.",
                );
                // Best-effort teardown when shedding excess control clients.
                let _ = stream.shutdown(Shutdown::Both);
                continue;
            };
            let handler = handler.clone();
            thread::spawn(move || {
                let _guard = guard;
                control_handler_with_timeout(stream, handler, io_timeout).log_and_ignore(loc!());
            });
        }
    });
    Ok(socket_guard)
}

#[cfg(test)]
#[path = "control_server_tests.rs"]
mod tests;

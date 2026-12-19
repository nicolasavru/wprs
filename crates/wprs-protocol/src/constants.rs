use std::time::Duration;

// limit used to avoid overwhelming wayland connection
pub const SENT_DAMAGE_LIMIT: usize = 256;

/// Maximum number of unacknowledged `RawBuffer` frames `wprsd` allows in flight
/// to `wprsc` at once. Allows encode + wire + decode pipelining at 60 FPS over
/// typical WAN RTTs while bounding queued wire memory under link stalls.
pub const MAX_IN_FLIGHT_FRAMES: usize = 3;

/// Interval between `Event::Heartbeat` probes sent by `wprsc` and stall checks
/// run by `wprsd`.
pub const HEARTBEAT_INTERVAL: Duration = Duration::from_secs(5);

/// Duration an unacknowledged heartbeat may remain outstanding before `wprsc`
/// suppresses blind keyboard and pointer input until the link recovers.
pub const STALE_INPUT_THRESHOLD: Duration = Duration::from_secs(5);

/// Duration without peer response or activity before `wprsc` or `wprsd` treats
/// the connection as stalled and closes it cleanly.
pub const STALL_TIMEOUT: Duration = Duration::from_secs(20);

/// Interval between periodic sweeps that compress dormant surface shadow
/// buffers on `wprsd`.
pub const DORMANT_SHADOW_SWEEP_INTERVAL: Duration = Duration::from_secs(5);

/// Idle duration without active buffer updates before a large surface shadow
/// buffer is eligible for dormant Zstd compression.
pub const DORMANT_SHADOW_IDLE_TIMEOUT: Duration = Duration::from_secs(30);

/// Maximum number of dormant shadow buffers attempted per sweep tick so
/// aging-out multi-window sessions never stall the Wayland event loop.
pub const MAX_DORMANT_COMPRESS_PER_TICK: usize = 2;

/// Baseline RTT floor (10 ms) above which `wprsd` and `wprsc` treat the link
/// as WAN-constrained for progressive idle-sharpening budgets and `16 KiB`
/// outbound `Bulk` transfer chunking.
pub const WAN_CONSTRAINED_MIN_RTT: Duration = Duration::from_millis(10);

/// Maximum permitted byte length of a `Request::ServerInfo` JSON payload
/// accepted by `wprsc` from `wprsd`.
pub const MAX_SERVER_INFO_JSON_BYTES: usize = 128 * 1024;

/// Maximum file payload bytes carried per wire `FileDropMessage::FileChunk`.
pub const FILE_DND_CHUNK_BYTES: usize = 64 * 1024;

/// Maximum number of files permitted in a single cross-machine file drop.
pub const MAX_FILE_DND_FILE_COUNT: usize = 32;

/// Maximum size in bytes of any individual dropped file (64 MiB).
pub const MAX_FILE_DND_FILE_BYTES: u64 = 64 * 1024 * 1024;

/// Maximum aggregate size in bytes across all files in a single drop (128 MiB).
pub const MAX_FILE_DND_TOTAL_BYTES: u64 = 128 * 1024 * 1024;

/// Maximum accepted length in bytes for both raw and canonicalized open-URL
/// strings.
pub const MAX_OPEN_URL_LEN: usize = 8192;

/// Maximum length in bytes of an `OpenUrlResult` error message transmitted over
/// the wire or returned over a control socket.
pub const MAX_OPEN_URL_ERROR_LEN: usize = 512;

/// Maximum permitted byte length of a runtime log filter specification.
pub const MAX_LOG_FILTER_BYTES: usize = 4096;

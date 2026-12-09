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

//! Optional, decoupled StatusNotifierItem (`org.kde.StatusNotifierItem` +
//! `com.canonical.dbusmenu`) tray model, icon renderer, session poller, and
//! D-Bus service.
//!
//! All domain logic (session discovery, health classification, ARGB32 icon
//! rendering, tooltip and clipboard snapshot formatting, menu construction, and
//! safety confirmation guards) lives outside the `dbus` Cargo feature so it is
//! unconditionally tested across all feature configurations and under Miri.
//! Only `dbus` depends on `zbus`.

use std::fmt::Write as _;

use wprs_proto::control_server::WprscInfo;
use wprs_proto::serialization::CompressionMode;
use wprs_proto::serialization::JpegSubsamp;
use wprs_proto::serialization::LogTarget;

use crate::tray::sessions::SessionRecord;

#[cfg(feature = "dbus")]
pub mod dbus;
pub mod icons;
pub mod menu;
pub mod sessions;
#[cfg(test)]
mod tests;

/// Health classification for a single discovered `wprsc` session.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum SessionHealth {
    Connected,
    Paused,
    Reconnecting,
    Error,
}

impl SessionHealth {
    /// Human-readable lowercase health status label.
    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Connected => "connected",
            Self::Paused => "paused",
            Self::Reconnecting => "reconnecting",
            Self::Error => "error",
        }
    }

    /// Compact single-character glyph prefixed to per-host submenu labels.
    #[inline]
    pub const fn glyph(self) -> &'static str {
        match self {
            Self::Connected => "●",
            Self::Paused => "⏸",
            Self::Reconnecting => "↻",
            Self::Error => "✕",
        }
    }
}

/// Aggregated tray icon status across all discovered sessions.
///
/// Priority ordering when multiple sessions exist:
/// `Error > Reconnecting > Paused > Connected > Idle`.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum TrayStatus {
    Idle,
    Connected,
    Paused,
    Reconnecting,
    Error,
}

impl TrayStatus {
    /// Converts a single session's [`SessionHealth`] into its corresponding
    /// [`TrayStatus`].
    #[inline]
    pub const fn from_health(health: SessionHealth) -> Self {
        match health {
            SessionHealth::Connected => Self::Connected,
            SessionHealth::Paused => Self::Paused,
            SessionHealth::Reconnecting => Self::Reconnecting,
            SessionHealth::Error => Self::Error,
        }
    }

    /// Numeric aggregation precedence (`Error > Reconnecting > Paused > Connected > Idle`).
    #[inline]
    pub const fn priority(self) -> u8 {
        match self {
            Self::Idle => 0,
            Self::Connected => 1,
            Self::Paused => 2,
            Self::Reconnecting => 3,
            Self::Error => 4,
        }
    }

    /// Human-readable lowercase status summary.
    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::Connected => "connected",
            Self::Paused => "paused",
            Self::Reconnecting => "reconnecting",
            Self::Error => "error",
        }
    }

    /// Standard `org.kde.StatusNotifierItem.Status` string (`"Passive"`,
    /// `"Active"`, or `"NeedsAttention"`).
    #[inline]
    pub const fn as_sni_status(self) -> &'static str {
        match self {
            Self::Idle => "Passive",
            Self::Connected | Self::Paused | Self::Reconnecting => "Active",
            Self::Error => "NeedsAttention",
        }
    }
}

/// Effective compression mode radio selection shown in a host's submenu.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum ActiveMode {
    Lossless,
    HybridFixed,
    Adaptive,
    Video,
}

/// Point-in-time probed state of a single recorded `wprsc` session.
#[derive(Debug, Clone, PartialEq)]
pub struct SessionSnapshot {
    pub record: SessionRecord,
    pub health: SessionHealth,
    pub info: Option<WprscInfo>,
    pub probe_error: Option<String>,
    pub supervisor_alive: Option<bool>,
}

impl SessionSnapshot {
    /// Stable identifier for this session across polls.
    pub fn session_key(&self) -> &str {
        if self.record.destination_hash.is_empty() {
            &self.record.destination
        } else {
            &self.record.destination_hash
        }
    }

    /// Returns `true` when `wprsc`'s control socket responded during the poll.
    #[inline]
    pub const fn is_reachable(&self) -> bool {
        self.info.is_some()
    }
}

/// Aggregated point-in-time state displayed by the tray icon and menu.
#[derive(Debug, Clone, PartialEq)]
pub struct TraySnapshot {
    pub status: TrayStatus,
    pub sessions: Vec<SessionSnapshot>,
}

impl TraySnapshot {
    /// Builds a [`TraySnapshot`] from probed session entries and computes the
    /// aggregate [`TrayStatus`].
    pub fn from_sessions(sessions: Vec<SessionSnapshot>) -> Self {
        let status = aggregate_tray_status(&sessions);
        Self { status, sessions }
    }
}

/// Aggregates overall [`TrayStatus`] across all sessions with precedence
/// `Error > Reconnecting > Paused > Connected > Idle`.
pub fn aggregate_tray_status(sessions: &[SessionSnapshot]) -> TrayStatus {
    let mut overall = TrayStatus::Idle;
    for session in sessions {
        let candidate = TrayStatus::from_health(session.health);
        if candidate.priority() > overall.priority() {
            overall = candidate;
        }
    }
    overall
}

/// Counts mapped top-level windows in [`WprscInfo::surfaces`].
///
/// Accepts both `"toplevel"` (emitted by `wprsc`) and `"xdg_toplevel"`.
pub fn toplevel_window_count(info: &WprscInfo) -> usize {
    info.surfaces
        .iter()
        .filter(|surface| matches!(surface.role.as_str(), "toplevel" | "xdg_toplevel"))
        .count()
}

/// Resolves which compression mode radio option (`Lossless`, `Hybrid (fixed)`,
/// `Adaptive`, or `AV1`) is active for `info`.
pub fn active_mode_for_info(info: &WprscInfo) -> ActiveMode {
    match info.compression_mode {
        CompressionMode::Lossless => ActiveMode::Lossless,
        CompressionMode::Hybrid { .. } => {
            let adaptive_enabled = info
                .server_info
                .as_ref()
                .map(|server| server.adaptive_hybrid_enabled)
                .or(info.adaptive_hybrid_override)
                .unwrap_or(true);
            if adaptive_enabled {
                ActiveMode::Adaptive
            } else {
                ActiveMode::HybridFixed
            }
        },
        CompressionMode::Video => ActiveMode::Video,
    }
}

/// Returns `true` when `filter`'s global default level is `debug` or `trace`.
pub fn is_debug_filter(filter: &str) -> bool {
    filter.split(',').next().is_some_and(|first| {
        let trimmed = first.trim();
        trimmed.eq_ignore_ascii_case("debug") || trimmed.eq_ignore_ascii_case("trace")
    })
}

/// Returns `true` when `DEBUG` (or `TRACE`) logging is active on the session's
/// `stderr` filter.
pub fn is_debug_logging_active(info: &WprscInfo) -> bool {
    if let Some(levels) = info.log_levels.as_ref() {
        return is_debug_filter(&levels.stderr);
    }
    info.server_info
        .as_ref()
        .and_then(|server| server.log_levels.as_ref())
        .is_some_and(|levels| is_debug_filter(&levels.stderr))
}

/// Selects [`LogTarget::All`] if either daemon has a `--log-file` configured,
/// or [`LogTarget::Stderr`] otherwise.
pub fn debug_log_target(info: &WprscInfo) -> LogTarget {
    let has_file_log = info
        .log_levels
        .as_ref()
        .is_some_and(|levels| levels.file.is_some())
        || info
            .server_info
            .as_ref()
            .and_then(|server| server.log_levels.as_ref())
            .is_some_and(|levels| levels.file.is_some());
    if has_file_log {
        LogTarget::All
    } else {
        LogTarget::Stderr
    }
}

fn format_subsamp(subsamp: JpegSubsamp) -> &'static str {
    match subsamp {
        JpegSubsamp::Sub444 => "4:4:4",
        JpegSubsamp::Sub422 => "4:2:2",
        JpegSubsamp::Sub420 => "4:2:0",
    }
}

/// Formats a [`CompressionMode`] into a concise display label (for example
/// `"Lossless"` or `"Hybrid Q90 4:4:4"`).
pub fn format_compression_mode(mode: CompressionMode) -> String {
    match mode {
        CompressionMode::Lossless => "Lossless".to_string(),
        CompressionMode::Hybrid { quality, subsamp } => {
            format!("Hybrid Q{} {}", quality.get(), format_subsamp(subsamp))
        },
        CompressionMode::Video => "AV1".to_string(),
    }
}

/// Formats the active codec mode and adaptive tier for a session (for example
/// `"Lossless"`, `"Hybrid Q90 4:4:4"`, `"Adaptive T0 Q90 4:4:4"`, or `"AV1"`).
pub fn format_session_mode_summary(info: &WprscInfo) -> String {
    match active_mode_for_info(info) {
        ActiveMode::Lossless => "Lossless".to_string(),
        ActiveMode::Video => "AV1".to_string(),
        ActiveMode::HybridFixed => {
            let mode = info
                .server_info
                .as_ref()
                .map_or(info.compression_mode, |server| {
                    server.effective_compression_mode
                });
            format_compression_mode(mode)
        },
        ActiveMode::Adaptive => {
            let effective = info
                .server_info
                .as_ref()
                .map_or(info.compression_mode, |server| {
                    server.effective_compression_mode
                });
            let tier = info
                .server_info
                .as_ref()
                .and_then(|server| server.adaptive_tier);
            match effective {
                CompressionMode::Lossless => "Lossless".to_string(),
                CompressionMode::Video => "AV1".to_string(),
                CompressionMode::Hybrid { quality, subsamp } => match tier {
                    Some(tier_idx) => format!(
                        "Adaptive T{tier_idx} Q{} {}",
                        quality.get(),
                        format_subsamp(subsamp),
                    ),
                    None => format!("Adaptive Q{} {}", quality.get(), format_subsamp(subsamp)),
                },
            }
        },
    }
}

/// Formats a link bandwidth estimate in bits per second as `Mbps`, `Kbps`, or
/// `bps`.
pub fn format_bitrate(bps: u64) -> String {
    if bps >= 1_000_000 {
        format!("{:.1} Mbps", bps as f64 / 1_000_000.0)
    } else if bps >= 1_000 {
        format!("{:.1} Kbps", bps as f64 / 1_000.0)
    } else {
        format!("{bps} bps")
    }
}

/// Formats the server tile-cache hit rate as a percentage when at least one
/// lookup (`hits + misses > 0`) has been recorded.
pub fn format_cache_hit_rate(hits: u64, misses: u64) -> Option<String> {
    let total = hits.saturating_add(misses);
    if total == 0 {
        return None;
    }
    let pct = (hits as f64 * 100.0) / total as f64;
    Some(format!("{pct:.1}%"))
}

fn format_tooltip_session_line(session: &SessionSnapshot) -> String {
    let mut parts = vec![session.health.label().to_string()];
    if let Some(info) = session.info.as_ref() {
        let windows = toplevel_window_count(info);
        parts.push(format!("{windows} win"));
        parts.push(format_session_mode_summary(info));
        if let Some(server) = info.server_info.as_ref() {
            if let Some(rtt_ms) = server.link_estimator.ewma_rtt_ms {
                parts.push(format!("RTT {rtt_ms:.1} ms"));
            }
            if let Some(bps) = server.link_estimator.ewma_bps {
                parts.push(format_bitrate(bps));
            }
            if let Some(hit_rate) =
                format_cache_hit_rate(server.tile_cache.hits, server.tile_cache.misses)
            {
                parts.push(format!("cache {hit_rate}"));
            }
        } else if let Some(err) = info.server_info_error.as_deref() {
            parts.push(err.to_string());
        }
    } else if let Some(err) = session.probe_error.as_deref() {
        parts.push(err.to_string());
    }
    format!("{}: {}", session.record.destination, parts.join(" · "))
}

/// Builds the StatusNotifierItem `(title, description)` hover tooltip for
/// `snapshot`.
pub fn format_tooltip(snapshot: &TraySnapshot) -> (String, String) {
    let count = snapshot.sessions.len();
    let title = if count == 0 {
        "wprs — idle".to_string()
    } else {
        let noun = if count == 1 { "session" } else { "sessions" };
        format!("wprs — {count} {noun} ({})", snapshot.status.label())
    };

    if count == 0 {
        return (title, "No active wprs sessions.".to_string());
    }

    let description = snapshot
        .sessions
        .iter()
        .map(format_tooltip_session_line)
        .collect::<Vec<_>>()
        .join("\n");
    (title, description)
}

fn format_bytes(bytes: usize) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    if bytes as f64 >= MIB {
        format!("{:.1} MiB", bytes as f64 / MIB)
    } else if bytes as f64 >= KIB {
        format!("{:.1} KiB", bytes as f64 / KIB)
    } else {
        format!("{bytes} B")
    }
}

/// Formats a rich, human-readable telemetry snapshot for clipboard copying via
/// `"Copy wprs info"`.
pub fn format_copy_info(session: &SessionSnapshot) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "wprs session: {}", session.record.destination);
    let _ = writeln!(
        out,
        "status: {}  transport: {}  supervisor: {}",
        session.health.label(),
        session.record.transport,
        session.record.supervisor,
    );
    if let Some(unit) = session.record.unit_name.as_deref() {
        let _ = writeln!(out, "unit: {unit}");
    }
    if let Some(pid) = session.record.pid {
        let _ = writeln!(out, "recorded pid: {pid}");
    }
    let _ = writeln!(
        out,
        "control socket: {}",
        session.record.control_socket_path
    );

    let Some(info) = session.info.as_ref() else {
        if let Some(alive) = session.supervisor_alive {
            let _ = writeln!(out, "supervisor alive: {alive}");
        }
        if let Some(err) = session.probe_error.as_deref() {
            let _ = writeln!(out, "probe error: {err}");
        }
        return out;
    };

    let windows = toplevel_window_count(info);
    let _ = writeln!(out);
    let _ = writeln!(out, "Client (wprsc)");
    let _ = writeln!(
        out,
        "  pid={}  connected={}  transport_closed={}  locked={}  version={}  simd={}",
        info.pid,
        info.connected,
        info.transport_closed,
        info.session_locked,
        info.build.version,
        info.build.simd_tier,
    );
    let _ = writeln!(
        out,
        "  windows={}  surfaces={}  mode={}  overlay={}",
        windows,
        info.surfaces.len(),
        format_session_mode_summary(info),
        if info.debug_overlay { "on" } else { "off" },
    );
    if let Some(levels) = info.log_levels.as_ref() {
        let file = levels.file.as_deref().unwrap_or("-");
        let _ = writeln!(out, "  log: stderr={}  file={file}", levels.stderr);
    }

    let _ = writeln!(out);
    let _ = writeln!(out, "Server (wprsd)");
    if let Some(server) = info.server_info.as_ref() {
        let _ = writeln!(
            out,
            "  pid={}  connected={}  wayland={}  surfaces={}  version={}  simd={}",
            server.pid,
            server.connected,
            server.wayland_display.as_deref().unwrap_or("-"),
            server.surface_count,
            server.build.version,
            server.build.simd_tier,
        );
        let tier = server
            .adaptive_tier
            .map_or_else(|| "-".to_string(), |t| format!("T{t}"));
        let _ = writeln!(
            out,
            "  mode={}  effective={}  adaptive={} ({tier})",
            format_compression_mode(server.compression_mode),
            format_compression_mode(server.effective_compression_mode),
            server.adaptive_hybrid_enabled,
        );
        let rtt = server
            .link_estimator
            .ewma_rtt_ms
            .map_or_else(|| "-".to_string(), |ms| format!("{ms:.1} ms"));
        let bw = server
            .link_estimator
            .ewma_bps
            .map_or_else(|| "-".to_string(), format_bitrate);
        let _ = writeln!(
            out,
            "  rtt={rtt}  queue={:.1} ms  bw={bw}  target_fps={}  in_flight={}/{}",
            server.link_estimator.queue_delay_ms,
            server.link_estimator.target_framerate_hz,
            server.in_flight_frames,
            server.max_in_flight_frames,
        );
        let hit_rate = format_cache_hit_rate(server.tile_cache.hits, server.tile_cache.misses)
            .unwrap_or_else(|| "-".to_string());
        let _ = writeln!(
            out,
            "  tile_cache: enabled={}  entries={}/{}  l2={}/{}  hits={}  misses={}  hit_rate={hit_rate}",
            server.tile_cache.enabled,
            server.tile_cache.entries,
            server.tile_cache.max_entries,
            format_bytes(server.tile_cache.l2_bytes),
            format_bytes(server.tile_cache.l2_budget_bytes),
            server.tile_cache.hits,
            server.tile_cache.misses,
        );
        if let Some(levels) = server.log_levels.as_ref() {
            let file = levels.file.as_deref().unwrap_or("-");
            let _ = writeln!(out, "  log: stderr={}  file={file}", levels.stderr);
        }
    } else if let Some(err) = info.server_info_error.as_deref() {
        let _ = writeln!(out, "  unreachable ({err})");
    } else {
        let _ = writeln!(out, "  not queried");
    }

    out
}

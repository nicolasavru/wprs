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

//! Pure `com.canonical.dbusmenu` tree model, deterministic menu IDs, safety
//! confirmation guard for `Restart wprsd`, and per-session `DEBUG Logging`
//! filter memory.

use std::collections::BTreeMap;
use std::collections::HashMap;
use std::collections::HashSet;
use std::path::PathBuf;

use wprs_protocol::control_server::DebugOverlayAction;
use wprs_protocol::control_server::LogScope;
use wprs_protocol::serialization::CompressionMode;
use wprs_protocol::serialization::LogTarget;

use crate::tray::ActiveMode;
use crate::tray::SessionSnapshot;
use crate::tray::TraySnapshot;
use crate::tray::active_mode_for_info;
use crate::tray::debug_log_target;
use crate::tray::format_bitrate;
use crate::tray::format_cache_hit_rate;
use crate::tray::format_copy_info;
use crate::tray::format_session_mode_summary;
use crate::tray::is_debug_filter;
use crate::tray::is_debug_logging_active;
use crate::tray::toplevel_window_count;

/// DBusMenu root node ID (`0` per `com.canonical.dbusmenu`).
pub const ROOT_MENU_ID: i32 = 0;
/// Disabled root status summary header item ID.
pub const HEADER_MENU_ID: i32 = 1;
/// Separator directly below the root header.
pub const TOP_SEPARATOR_ID: i32 = 2;
/// Disabled placeholder shown when zero sessions are discovered.
pub const IDLE_PLACEHOLDER_ID: i32 = 3;
/// Separator directly above the global footer actions.
pub const BOTTOM_SEPARATOR_ID: i32 = 4;
/// Global `"Refresh Now"` action ID.
pub const REFRESH_NOW_ID: i32 = 5;
/// Global `"Quit Tray"` action ID.
pub const QUIT_TRAY_ID: i32 = 6;

/// Size of the reserved deterministic ID stride allocated per session.
const SESSION_ID_STRIDE: i32 = 32;
/// First session base ID (kept well clear of global static IDs `0..=6`).
const SESSION_ID_MIN_BASE: i32 = 1024;
/// Number of distinct session ID slots before linear probing wraps.
const SESSION_ID_SLOT_COUNT: u32 = 65_536;

/// Structural kind of a DBusMenu item.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum MenuItemKind {
    Standard,
    Separator,
}

/// Optional radio or checkmark toggle state for a standard DBusMenu item.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum MenuToggle {
    Radio(bool),
    Checkmark(bool),
}

impl MenuToggle {
    /// Standard `com.canonical.dbusmenu` `toggle-type` property value.
    #[inline]
    pub const fn toggle_type(self) -> &'static str {
        match self {
            Self::Radio(_) => "radio",
            Self::Checkmark(_) => "checkmark",
        }
    }

    /// Standard `com.canonical.dbusmenu` `toggle-state` property value (`1` = on,
    /// `0` = off).
    #[inline]
    pub const fn toggle_state(self) -> i32 {
        match self {
            Self::Radio(checked) | Self::Checkmark(checked) => {
                if checked {
                    1
                } else {
                    0
                }
            },
        }
    }
}

/// Pure, transport-agnostic representation of a DBusMenu node.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct MenuNode {
    pub id: i32,
    pub kind: MenuItemKind,
    pub label: String,
    pub enabled: bool,
    pub toggle: Option<MenuToggle>,
    pub children: Vec<Self>,
}

impl MenuNode {
    fn root(children: Vec<Self>) -> Self {
        Self {
            id: ROOT_MENU_ID,
            kind: MenuItemKind::Standard,
            label: String::new(),
            enabled: true,
            toggle: None,
            children,
        }
    }

    fn separator(id: i32) -> Self {
        Self {
            id,
            kind: MenuItemKind::Separator,
            label: String::new(),
            enabled: true,
            toggle: None,
            children: Vec::new(),
        }
    }

    fn info_row(id: i32, label: String) -> Self {
        Self {
            id,
            kind: MenuItemKind::Standard,
            label,
            enabled: false,
            toggle: None,
            children: Vec::new(),
        }
    }

    fn action_item(id: i32, label: String, enabled: bool) -> Self {
        Self {
            id,
            kind: MenuItemKind::Standard,
            label,
            enabled,
            toggle: None,
            children: Vec::new(),
        }
    }

    fn toggle_item(id: i32, label: String, enabled: bool, toggle: MenuToggle) -> Self {
        Self {
            id,
            kind: MenuItemKind::Standard,
            label,
            enabled,
            toggle: Some(toggle),
            children: Vec::new(),
        }
    }

    fn submenu(id: i32, label: String, children: Vec<Self>) -> Self {
        Self {
            id,
            kind: MenuItemKind::Standard,
            label,
            enabled: true,
            toggle: None,
            children,
        }
    }

    /// Recursively locates a node by its integer DBusMenu `id`.
    pub fn find(&self, id: i32) -> Option<&Self> {
        if self.id == id {
            return Some(self);
        }
        for child in &self.children {
            if let Some(found) = child.find(id) {
                return Some(found);
            }
        }
        None
    }

    /// Appends all nodes in pre-order traversal to `out`.
    pub fn collect_all<'a>(&'a self, out: &mut Vec<&'a Self>) {
        out.push(self);
        for child in &self.children {
            child.collect_all(out);
        }
    }
}

/// Side-effecting action triggered when a user clicks an interactive menu item.
#[derive(Debug, Clone, Eq, PartialEq)]
pub enum MenuAction {
    SetCompressionMode {
        session_key: String,
        control_socket_path: PathBuf,
        mode: CompressionMode,
        adaptive_hybrid: Option<bool>,
    },
    SetDebugOverlay {
        session_key: String,
        control_socket_path: PathBuf,
        action: DebugOverlayAction,
    },
    SetDebugLogging {
        session_key: String,
        control_socket_path: PathBuf,
        enable: bool,
        current_stderr_filter: Option<String>,
        target: LogTarget,
        scope: LogScope,
    },
    CopyInfo {
        destination: String,
        text: String,
    },
    Detach {
        destination: String,
        supervisor: String,
        unit_name: Option<String>,
    },
    RestartWprsd {
        destination: String,
        transport: String,
    },
    RefreshNow,
    QuitTray,
}

/// Complete built DBusMenu tree paired with its click-action lookup table.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct MenuModel {
    pub root: MenuNode,
    pub actions: BTreeMap<i32, MenuAction>,
}

/// Deterministic FNV-1a 32-bit hash used solely for stable menu ID allocation.
fn stable_key_hash(key: &str) -> u32 {
    let mut hash: u32 = 0x811c_9dc5;
    for byte in key.as_bytes() {
        hash ^= u32::from(*byte);
        hash = hash.wrapping_mul(0x0100_0193);
    }
    hash
}

fn allocate_session_base_id(session_key: &str, used_bases: &mut HashSet<i32>) -> i32 {
    let start_slot = stable_key_hash(session_key) % SESSION_ID_SLOT_COUNT;
    for probe in 0..SESSION_ID_SLOT_COUNT {
        let slot = (start_slot + probe) % SESSION_ID_SLOT_COUNT;
        let base = SESSION_ID_MIN_BASE + (slot as i32) * SESSION_ID_STRIDE;
        if used_bases.insert(base) {
            return base;
        }
    }
    unreachable!("session ID slot table cannot be exhausted")
}

fn format_root_header(snapshot: &TraySnapshot) -> String {
    let count = snapshot.sessions.len();
    if count == 0 {
        "wprs — idle".to_string()
    } else {
        let noun = if count == 1 { "session" } else { "sessions" };
        format!("wprs — {count} {noun} ({})", snapshot.status.label())
    }
}

fn format_host_submenu_label(session: &SessionSnapshot) -> String {
    let glyph = session.health.glyph();
    let dest = &session.record.destination;
    if let Some(info) = session.info.as_ref() {
        let windows = toplevel_window_count(info);
        let mode = format_session_mode_summary(info);
        format!("{glyph} {dest} ({windows} win · {mode})")
    } else {
        format!("{glyph} {dest} ({})", session.health.label())
    }
}

fn format_host_summary_lines(session: &SessionSnapshot) -> Vec<String> {
    let mut lines = Vec::new();
    let Some(info) = session.info.as_ref() else {
        let detail = session.probe_error.as_deref().unwrap_or("unreachable");
        lines.push(format!(
            "{} · {} · {detail}",
            session.record.transport,
            session.health.label(),
        ));
        return lines;
    };

    let windows = toplevel_window_count(info);
    let win_word = if windows == 1 { "window" } else { "windows" };
    lines.push(format!(
        "{} · {} · {windows} {win_word} · {}",
        session.record.transport,
        session.health.label(),
        format_session_mode_summary(info),
    ));

    if let Some(server) = info.server_info.as_ref() {
        let mut metrics = Vec::new();
        if let Some(rtt_ms) = server.link_estimator.ewma_rtt_ms {
            metrics.push(format!("RTT {rtt_ms:.1} ms"));
        }
        if let Some(bps) = server.link_estimator.ewma_bps {
            metrics.push(format_bitrate(bps));
        }
        if let Some(hit_rate) =
            format_cache_hit_rate(server.tile_cache.hits, server.tile_cache.misses)
        {
            metrics.push(format!("cache {hit_rate}"));
        }
        if !metrics.is_empty() {
            lines.push(metrics.join(" · "));
        }
    } else if let Some(err) = info.server_info_error.as_deref() {
        lines.push(format!("Server: {err}"));
    }

    lines
}

fn build_host_submenu(
    session: &SessionSnapshot,
    base_id: i32,
    actions: &mut BTreeMap<i32, MenuAction>,
) -> MenuNode {
    let reachable = session.is_reachable();
    let session_key = session.session_key().to_string();
    let control_socket_path = PathBuf::from(&session.record.control_socket_path);

    let mut children = Vec::new();
    let summary_lines = format_host_summary_lines(session);
    for (idx, line) in summary_lines.into_iter().take(2).enumerate() {
        children.push(MenuNode::info_row(base_id + 1 + idx as i32, line));
    }
    children.push(MenuNode::separator(base_id + 3));

    // Mode radio group.
    let active_mode = session.info.as_ref().map(active_mode_for_info);
    let lossless_id = base_id + 4;
    let hybrid_fixed_id = base_id + 5;
    let adaptive_id = base_id + 6;
    let av1_id = base_id + 18;
    children.push(MenuNode::toggle_item(
        lossless_id,
        "Lossless".to_string(),
        reachable,
        MenuToggle::Radio(active_mode == Some(ActiveMode::Lossless)),
    ));
    children.push(MenuNode::toggle_item(
        hybrid_fixed_id,
        "Hybrid (fixed)".to_string(),
        reachable,
        MenuToggle::Radio(active_mode == Some(ActiveMode::HybridFixed)),
    ));
    children.push(MenuNode::toggle_item(
        adaptive_id,
        "Adaptive".to_string(),
        reachable,
        MenuToggle::Radio(active_mode == Some(ActiveMode::Adaptive)),
    ));
    children.push(MenuNode::toggle_item(
        av1_id,
        "AV1".to_string(),
        reachable,
        MenuToggle::Radio(active_mode == Some(ActiveMode::Video)),
    ));
    if reachable {
        actions.insert(
            lossless_id,
            MenuAction::SetCompressionMode {
                session_key: session_key.clone(),
                control_socket_path: control_socket_path.clone(),
                mode: CompressionMode::Lossless,
                adaptive_hybrid: None,
            },
        );
        actions.insert(
            hybrid_fixed_id,
            MenuAction::SetCompressionMode {
                session_key: session_key.clone(),
                control_socket_path: control_socket_path.clone(),
                mode: CompressionMode::hybrid_default(),
                adaptive_hybrid: Some(false),
            },
        );
        actions.insert(
            adaptive_id,
            MenuAction::SetCompressionMode {
                session_key: session_key.clone(),
                control_socket_path: control_socket_path.clone(),
                mode: CompressionMode::hybrid_default(),
                adaptive_hybrid: Some(true),
            },
        );
        actions.insert(
            av1_id,
            MenuAction::SetCompressionMode {
                session_key: session_key.clone(),
                control_socket_path: control_socket_path.clone(),
                mode: CompressionMode::Video,
                adaptive_hybrid: None,
            },
        );
    }

    children.push(MenuNode::separator(base_id + 7));

    // Checkmark toggles: Debug Overlay & DEBUG Logging.
    let overlay_enabled = session.info.as_ref().is_some_and(|info| info.debug_overlay);
    let debug_logging_enabled = session.info.as_ref().is_some_and(is_debug_logging_active);
    let overlay_id = base_id + 8;
    let debug_log_id = base_id + 9;
    children.push(MenuNode::toggle_item(
        overlay_id,
        "Debug Overlay".to_string(),
        reachable,
        MenuToggle::Checkmark(overlay_enabled),
    ));
    children.push(MenuNode::toggle_item(
        debug_log_id,
        "DEBUG Logging".to_string(),
        reachable,
        MenuToggle::Checkmark(debug_logging_enabled),
    ));
    if let Some(info) = session.info.as_ref() {
        actions.insert(
            overlay_id,
            MenuAction::SetDebugOverlay {
                session_key: session_key.clone(),
                control_socket_path: control_socket_path.clone(),
                action: if overlay_enabled {
                    DebugOverlayAction::Off
                } else {
                    DebugOverlayAction::On
                },
            },
        );
        let scope = if info.connected && !info.transport_closed {
            LogScope::Both
        } else {
            LogScope::Client
        };
        actions.insert(
            debug_log_id,
            MenuAction::SetDebugLogging {
                session_key,
                control_socket_path,
                enable: !debug_logging_enabled,
                current_stderr_filter: info.log_levels.as_ref().map(|levels| levels.stderr.clone()),
                target: debug_log_target(info),
                scope,
            },
        );
    }

    children.push(MenuNode::separator(base_id + 10));

    // Session utilities: Copy wprs info & Detach.
    let copy_info_id = base_id + 11;
    let detach_id = base_id + 12;
    children.push(MenuNode::action_item(
        copy_info_id,
        "Copy wprs info".to_string(),
        true,
    ));
    actions.insert(
        copy_info_id,
        MenuAction::CopyInfo {
            destination: session.record.destination.clone(),
            text: format_copy_info(session),
        },
    );

    children.push(MenuNode::action_item(detach_id, "Detach".to_string(), true));
    actions.insert(
        detach_id,
        MenuAction::Detach {
            destination: session.record.destination.clone(),
            supervisor: session.record.supervisor.clone(),
            unit_name: session.record.unit_name.clone(),
        },
    );

    // Explicit separator guarantees `Restart wprsd...` is never directly
    // adjacent to `Detach`.
    children.push(MenuNode::separator(base_id + 13));

    // Confirmation-guarded submenu: clicking the parent submenu itself does
    // nothing (no entry in `actions`); only clicking "Confirm Restart wprsd"
    // behind the warning row and separator triggers `MenuAction::RestartWprsd`.
    let restart_submenu_id = base_id + 14;
    let restart_warning_id = base_id + 15;
    let restart_sep_id = base_id + 16;
    let restart_confirm_id = base_id + 17;
    if session.record.transport != "direct" {
        let restart_submenu = MenuNode::submenu(
            restart_submenu_id,
            "Restart wprsd...".to_string(),
            vec![
                MenuNode::info_row(
                    restart_warning_id,
                    format!("Closes all remote apps on {}", session.record.destination),
                ),
                MenuNode::separator(restart_sep_id),
                MenuNode::action_item(
                    restart_confirm_id,
                    "Confirm Restart wprsd".to_string(),
                    true,
                ),
            ],
        );
        actions.insert(
            restart_confirm_id,
            MenuAction::RestartWprsd {
                destination: session.record.destination.clone(),
                transport: session.record.transport.clone(),
            },
        );
        children.push(restart_submenu);
    }

    MenuNode::submenu(base_id, format_host_submenu_label(session), children)
}

impl MenuModel {
    /// Builds the full deterministic DBusMenu tree and click-action table for
    /// `snapshot`.
    pub fn build(snapshot: &TraySnapshot) -> Self {
        let mut actions = BTreeMap::new();
        let mut children = vec![
            MenuNode::info_row(HEADER_MENU_ID, format_root_header(snapshot)),
            MenuNode::separator(TOP_SEPARATOR_ID),
        ];

        if snapshot.sessions.is_empty() {
            children.push(MenuNode::info_row(
                IDLE_PLACEHOLDER_ID,
                "No active sessions".to_string(),
            ));
        } else {
            let mut used_bases = HashSet::with_capacity(snapshot.sessions.len());
            for session in &snapshot.sessions {
                let base_id = allocate_session_base_id(session.session_key(), &mut used_bases);
                children.push(build_host_submenu(session, base_id, &mut actions));
            }
        }

        children.push(MenuNode::separator(BOTTOM_SEPARATOR_ID));
        children.push(MenuNode::action_item(
            REFRESH_NOW_ID,
            "Refresh Now".to_string(),
            true,
        ));
        actions.insert(REFRESH_NOW_ID, MenuAction::RefreshNow);

        children.push(MenuNode::action_item(
            QUIT_TRAY_ID,
            "Quit Tray".to_string(),
            true,
        ));
        actions.insert(QUIT_TRAY_ID, MenuAction::QuitTray);

        Self {
            root: MenuNode::root(children),
            actions,
        }
    }

    /// Looks up a node in the menu tree by `id`.
    pub fn find_node(&self, id: i32) -> Option<&MenuNode> {
        self.root.find(id)
    }

    /// Looks up the click action associated with `id`, returning `None` for
    /// headers, separators, disabled items, and submenu parents.
    pub fn action_for(&self, id: i32) -> Option<&MenuAction> {
        self.actions.get(&id)
    }
}

/// Default tracing filter restored when disabling `DEBUG Logging` for a session
/// whose previous non-debug filter was never observed.
const DEFAULT_RESTORED_LOG_FILTER: &str = "info";

/// Maximum retained per-session remembered filters before pruning entries for
/// departed sessions.
const MAX_REMEMBERED_LOG_FILTERS: usize = 128;

/// Remembers each session's most recent non-debug `stderr` log filter so
/// toggling `DEBUG Logging` off restores the previous filter cleanly.
#[derive(Debug, Default, Clone, Eq, PartialEq)]
pub struct DebugLogFilterMemory {
    previous_non_debug: HashMap<String, String>,
}

impl DebugLogFilterMemory {
    /// Updates remembered non-debug filters from a fresh [`TraySnapshot`].
    pub fn observe_snapshot(&mut self, snapshot: &TraySnapshot) {
        for session in &snapshot.sessions {
            if let Some(info) = session.info.as_ref()
                && let Some(levels) = info.log_levels.as_ref()
            {
                let trimmed = levels.stderr.trim();
                if !trimmed.is_empty() && !is_debug_filter(trimmed) {
                    self.previous_non_debug
                        .insert(session.session_key().to_string(), trimmed.to_string());
                }
            }
        }
        if self.previous_non_debug.len() > MAX_REMEMBERED_LOG_FILTERS {
            let active_keys: HashSet<&str> = snapshot
                .sessions
                .iter()
                .map(SessionSnapshot::session_key)
                .collect();
            self.previous_non_debug
                .retain(|key, _| active_keys.contains(key.as_str()));
        }
    }

    /// Computes the target `tracing` filter string for toggling `DEBUG Logging`
    /// on or off for `session_key`, updating remembered state when turning on.
    pub fn resolve_toggle_filter(
        &mut self,
        session_key: &str,
        enable: bool,
        current_stderr_filter: Option<&str>,
    ) -> String {
        if enable {
            if let Some(current) = current_stderr_filter.map(str::trim)
                && !current.is_empty()
                && !is_debug_filter(current)
            {
                self.previous_non_debug
                    .insert(session_key.to_string(), current.to_string());
            }
            "debug".to_string()
        } else {
            self.previous_non_debug
                .get(session_key)
                .cloned()
                .unwrap_or_else(|| DEFAULT_RESTORED_LOG_FILTER.to_string())
        }
    }
}

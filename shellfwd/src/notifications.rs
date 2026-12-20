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

//! Pure-Rust notification ID allocation, bidirectional remote/local ID mapping,
//! display prefix formatting, and hint/field sanitization.

#![forbid(unsafe_code)]

#[cfg(not(kani))]
use std::collections::HashMap;
#[cfg(not(kani))]
use std::collections::HashSet;
#[cfg(not(kani))]
use std::collections::VecDeque;

use tracing::debug;
use tracing::warn;

#[cfg(kani)]
use self::kani_proofs::KaniMap as HashMap;
#[cfg(kani)]
use self::kani_proofs::KaniQueue as VecDeque;
#[cfg(kani)]
use self::kani_proofs::KaniSet as HashSet;
use crate::protocol::MAX_ACTION_STR_LEN;
use crate::protocol::MAX_ACTIONS_ENTRIES;
use crate::protocol::MAX_APP_NAME_LEN;
use crate::protocol::MAX_BODY_LEN;
use crate::protocol::MAX_CAPABILITIES_COUNT;
use crate::protocol::MAX_CAPABILITY_LEN;
use crate::protocol::MAX_HINT_STR_LEN;
use crate::protocol::MAX_SUMMARY_LEN;
use crate::protocol::NotificationHints;
use crate::protocol::NotificationImage;
use crate::protocol::NotifyRequest;
use crate::protocol::is_safe_hint_identifier;
use crate::protocol::is_safe_icon_name;

#[cfg(kani)]
#[path = "notifications_kani.rs"]
mod kani_proofs;

#[cfg(test)]
#[path = "notifications_tests.rs"]
mod tests;

/// Default cap on tracked live notifications on both `shellfwdd` and `shellfwd`.
pub const MAX_TRACKED_NOTIFICATIONS: usize = 512;

/// Freedesktop Notifications 1.2 close reason: notification expired.
pub const CLOSE_REASON_EXPIRED: u32 = 1;

/// Freedesktop Notifications 1.2 close reason: dismissed by the user.
pub const CLOSE_REASON_DISMISSED: u32 = 2;

/// Freedesktop Notifications 1.2 close reason: closed by `CloseNotification`.
pub const CLOSE_REASON_CLOSED: u32 = 3;

/// Freedesktop Notifications 1.2 close reason: undefined / reserved (also used
/// when detached or when local delivery fails).
pub const CLOSE_REASON_UNDEFINED: u32 = 4;

/// Maximum UTF-8 byte length for the optional client `--prefix` flag.
pub const MAX_PREFIX_LEN: usize = 64;

/// Default capabilities advertised by `shellfwdd` before a local client reports
/// the local notification daemon's actual capabilities.
pub const DEFAULT_SERVER_CAPABILITIES: &[&str] = &["body", "actions", "icon-static"];

/// Allocates non-zero wrapping `u32` remote notification IDs while keeping live
/// tracked IDs bounded with FIFO eviction.
#[derive(Debug)]
pub struct RemoteNotificationAllocator {
    next_id: u32,
    live: HashSet<u32>,
    order: VecDeque<u32>,
    max_entries: usize,
}

impl Default for RemoteNotificationAllocator {
    fn default() -> Self {
        Self::new(MAX_TRACKED_NOTIFICATIONS)
    }
}

impl RemoteNotificationAllocator {
    /// Creates an allocator tracking at most `max_entries` live IDs (must be
    /// greater than zero).
    pub fn new(max_entries: usize) -> Self {
        assert!(max_entries > 0, "max_entries must be greater than zero");
        Self {
            next_id: 1,
            live: HashSet::new(),
            order: VecDeque::new(),
            max_entries,
        }
    }

    /// Returns the number of currently tracked live notification IDs.
    pub fn len(&self) -> usize {
        self.live.len()
    }

    /// Returns `true` when no live notification IDs are tracked.
    pub fn is_empty(&self) -> bool {
        self.live.is_empty()
    }

    /// Returns `true` if `remote_id` is currently tracked as live.
    pub fn contains(&self, remote_id: u32) -> bool {
        self.live.contains(&remote_id)
    }

    fn track_id(&mut self, id: u32) {
        if self.live.contains(&id) {
            if let Some(pos) = self.order.iter().position(|&existing| existing == id) {
                self.order.remove(pos);
            }
            self.order.push_back(id);
            return;
        }
        while self.order.len() >= self.max_entries {
            if let Some(evicted) = self.order.pop_front() {
                self.live.remove(&evicted);
            }
        }
        self.live.insert(id);
        self.order.push_back(id);
    }

    /// Allocates a non-zero notification ID (`1..=u32::MAX`, skipping `0`).
    ///
    /// Per the freedesktop.org Notifications 1.2 specification, when
    /// `replaces_id != 0`, that exact ID is returned and tracked.
    pub fn allocate(&mut self, replaces_id: u32) -> u32 {
        if replaces_id != 0 {
            self.track_id(replaces_id);
            return replaces_id;
        }
        let chosen = loop {
            let candidate = self.next_id;
            self.next_id = self.next_id.wrapping_add(1);
            if self.next_id == 0 {
                self.next_id = 1;
            }
            if candidate != 0 && !self.live.contains(&candidate) {
                break candidate;
            }
        };
        self.track_id(chosen);
        chosen
    }

    /// Removes `remote_id` from live tracking, returning `true` if present.
    pub fn remove(&mut self, remote_id: u32) -> bool {
        if !self.live.remove(&remote_id) {
            return false;
        }
        if let Some(pos) = self
            .order
            .iter()
            .position(|&existing| existing == remote_id)
        {
            self.order.remove(pos);
        }
        true
    }
}

/// Bounded bidirectional `remote_id <-> local_id` map with FIFO eviction on
/// overflow, preserving a strict 1-to-1 bijection across replacements and local
/// ID reuse.
#[derive(Debug)]
pub struct NotificationIdMap {
    remote_to_local: HashMap<u32, u32>,
    local_to_remote: HashMap<u32, u32>,
    order: VecDeque<u32>,
    max_entries: usize,
}

impl Default for NotificationIdMap {
    fn default() -> Self {
        Self::new(MAX_TRACKED_NOTIFICATIONS)
    }
}

impl NotificationIdMap {
    /// Creates an empty map holding at most `max_entries` active pairs (must be
    /// greater than zero).
    pub fn new(max_entries: usize) -> Self {
        assert!(max_entries > 0, "max_entries must be greater than zero");
        Self {
            remote_to_local: HashMap::new(),
            local_to_remote: HashMap::new(),
            order: VecDeque::new(),
            max_entries,
        }
    }

    /// Returns the number of mapped notification pairs.
    pub fn len(&self) -> usize {
        self.remote_to_local.len()
    }

    /// Returns `true` when no notification pairs are tracked.
    pub fn is_empty(&self) -> bool {
        self.remote_to_local.is_empty()
    }

    /// Looks up the local notification ID to pass as `replaces_id` for a remote
    /// replacement request (`0` if `replaces_remote_id == 0` or unknown).
    pub fn local_id_for_replace(&self, replaces_remote_id: u32) -> u32 {
        if replaces_remote_id == 0 {
            return 0;
        }
        self.remote_to_local
            .get(&replaces_remote_id)
            .copied()
            .unwrap_or(0)
    }

    /// Looks up `local_id` for `remote_id`.
    pub fn local_for_remote(&self, remote_id: u32) -> Option<u32> {
        self.remote_to_local.get(&remote_id).copied()
    }

    /// Looks up `remote_id` for `local_id`.
    pub fn remote_for_local(&self, local_id: u32) -> Option<u32> {
        self.local_to_remote.get(&local_id).copied()
    }

    /// Inserts or remaps `(remote_id, local_id)`, returning any oldest pair
    /// evicted due to capacity limits.
    ///
    /// Zero IDs are ignored.
    pub fn insert(&mut self, remote_id: u32, local_id: u32) -> Option<(u32, u32)> {
        if remote_id == 0 || local_id == 0 {
            return None;
        }

        if let Some(old_local) = self.remote_to_local.remove(&remote_id) {
            self.local_to_remote.remove(&old_local);
            if let Some(pos) = self.order.iter().position(|&id| id == remote_id) {
                self.order.remove(pos);
            }
        }
        if let Some(old_remote) = self.local_to_remote.remove(&local_id) {
            self.remote_to_local.remove(&old_remote);
            if let Some(pos) = self.order.iter().position(|&id| id == old_remote) {
                self.order.remove(pos);
            }
        }

        let mut evicted = None;
        if self.order.len() >= self.max_entries
            && let Some(oldest_remote) = self.order.pop_front()
            && let Some(oldest_local) = self.remote_to_local.remove(&oldest_remote)
        {
            self.local_to_remote.remove(&oldest_local);
            evicted = Some((oldest_remote, oldest_local));
        }

        self.remote_to_local.insert(remote_id, local_id);
        self.local_to_remote.insert(local_id, remote_id);
        self.order.push_back(remote_id);
        evicted
    }

    /// Removes the mapping for `local_id` and returns its `remote_id`, if any.
    pub fn remove_by_local(&mut self, local_id: u32) -> Option<u32> {
        let remote_id = self.local_to_remote.remove(&local_id)?;
        self.remote_to_local.remove(&remote_id);
        if let Some(pos) = self.order.iter().position(|&id| id == remote_id) {
            self.order.remove(pos);
        }
        Some(remote_id)
    }

    /// Removes the mapping for `remote_id` and returns its `local_id`, if any.
    pub fn remove_by_remote(&mut self, remote_id: u32) -> Option<u32> {
        let local_id = self.remote_to_local.remove(&remote_id)?;
        self.local_to_remote.remove(&local_id);
        if let Some(pos) = self.order.iter().position(|&id| id == remote_id) {
            self.order.remove(pos);
        }
        Some(local_id)
    }

    /// Clears all tracked notification ID mappings.
    pub fn clear(&mut self) {
        self.remote_to_local.clear();
        self.local_to_remote.clear();
        self.order.clear();
    }
}

/// Truncates `raw` safely on a UTF-8 character boundary to at most `max_bytes`.
pub fn truncate_utf8(raw: &str, max_bytes: usize) -> String {
    if raw.len() <= max_bytes {
        return raw.to_string();
    }
    let mut end = max_bytes;
    while end > 0 && !raw.is_char_boundary(end) {
        end -= 1;
    }
    raw[..end].to_string()
}

/// Returns `raw` if it is a safe icon theme name (no path separators, URI
/// schemes, `..`, or control characters); otherwise strips it to `""`.
pub fn sanitize_icon_name(raw: &str) -> String {
    if is_safe_icon_name(raw) {
        raw.to_string()
    } else {
        if !raw.is_empty() {
            debug!(raw, "Stripped unsafe or path-based notification icon name.");
        }
        String::new()
    }
}

/// Returns `Some(raw)` if `raw` is a safe icon theme name; otherwise `None`.
pub fn sanitize_optional_icon_name(raw: &str) -> Option<String> {
    if is_safe_icon_name(raw) {
        Some(raw.to_string())
    } else {
        if !raw.is_empty() {
            debug!(raw, "Stripped unsafe or path-based image-path hint.");
        }
        None
    }
}

/// Returns `Some(raw)` if `raw` is a safe hint identifier (`desktop-entry` or
/// `sound-name`); otherwise drops it to `None`.
pub fn sanitize_optional_hint_identifier(raw: &str, hint_name: &str) -> Option<String> {
    if is_safe_hint_identifier(raw) {
        Some(raw.to_string())
    } else {
        if !raw.is_empty() {
            debug!(
                hint = hint_name,
                raw, "Stripped unsafe notification hint identifier.",
            );
        }
        None
    }
}

/// XML-escapes `&`, `<`, and `>` in a notification body before handing it to
/// the local notification daemon, neutralizing Pango markup, `<a href=...>`
/// hyperlink injection, and `<img src=...>` local file references.
pub fn escape_notification_body(raw: &str) -> String {
    if !raw.bytes().any(|b| matches!(b, b'&' | b'<' | b'>')) {
        return raw.to_string();
    }
    let mut out = String::with_capacity(raw.len() + 16);
    for ch in raw.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            other => out.push(other),
        }
    }
    out
}

/// Validates and clamps a freedesktop.org notification urgency byte (`0..=2`).
pub const fn clamp_urgency(raw: u8) -> u8 {
    if raw > 2 { 2 } else { raw }
}

/// Sanitizes an action list to an even number of entries (`<= 64`, each
/// truncated to [`MAX_ACTION_STR_LEN`]).
pub fn sanitize_actions(mut raw: Vec<String>) -> Vec<String> {
    if raw.len() > MAX_ACTIONS_ENTRIES {
        warn!(
            count = raw.len(),
            limit = MAX_ACTIONS_ENTRIES,
            "Truncating oversized notification action list.",
        );
        raw.truncate(MAX_ACTIONS_ENTRIES);
    }
    if !raw.len().is_multiple_of(2) {
        warn!(
            count = raw.len(),
            "Dropping trailing unpaired entry from notification action list.",
        );
        raw.pop();
    }
    raw.into_iter()
        .map(|entry| truncate_utf8(&entry, MAX_ACTION_STR_LEN))
        .collect()
}

/// Notification capabilities stripped before forwarding so remote applications
/// do not emit Pango markup, clickable `<a href=...>` links (which bypass
/// local URL-opening policy), or `<img src=...>` local file references.
const STRIPPED_CAPABILITIES: &[&str] = &["body-markup", "body-hyperlinks", "body-images"];

/// Sanitizes a `GetCapabilities` list: removes empty, control-character, and
/// markup/hyperlink/image capabilities, deduplicates preserving order, and
/// enforces protocol length caps.
pub fn sanitize_capabilities(raw: Vec<String>) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut out = Vec::with_capacity(raw.len().min(MAX_CAPABILITIES_COUNT));
    for cap in raw {
        if cap.is_empty()
            || cap.len() > MAX_CAPABILITY_LEN
            || cap.chars().any(char::is_control)
            || STRIPPED_CAPABILITIES.contains(&cap.as_str())
        {
            continue;
        }
        if seen.insert(cap.clone()) {
            out.push(cap);
            if out.len() >= MAX_CAPABILITIES_COUNT {
                break;
            }
        }
    }
    out
}

/// Selects the highest-priority valid [`NotificationImage`] following
/// freedesktop.org Notifications 1.2 priority: `image-data` > `image_data` >
/// `icon_data`.
///
/// Invalid or oversized images are dropped with a warning rather than failing
/// the notification.
pub fn select_image_by_priority(
    image_data_v12: Option<NotificationImage>,
    image_data_v11: Option<NotificationImage>,
    icon_data: Option<NotificationImage>,
) -> Option<NotificationImage> {
    let candidates = [
        ("image-data", image_data_v12),
        ("image_data", image_data_v11),
        ("icon_data", icon_data),
    ];
    for (hint_name, candidate) in candidates {
        if let Some(image) = candidate {
            match image.validate() {
                Ok(()) => return Some(image),
                Err(reason) => {
                    warn!(
                        hint = hint_name,
                        width = image.width,
                        height = image.height,
                        bytes = image.data.len(),
                        "Dropping invalid notification image hint: {reason}.",
                    );
                },
            }
        }
    }
    None
}

/// Selects the highest-priority safe icon theme name from `image-path` (1.2)
/// and `image_path` (1.1), stripping remote filesystem paths and URIs.
pub fn select_image_path_by_priority(
    image_path_v12: Option<&str>,
    image_path_v11: Option<&str>,
) -> Option<String> {
    for raw in [image_path_v12, image_path_v11].into_iter().flatten() {
        if let Some(safe) = sanitize_optional_icon_name(raw) {
            return Some(safe);
        }
    }
    None
}

/// Sanitizes all fields of a [`NotificationHints`] struct so it always
/// satisfies wire protocol bounds and path-stripping guarantees.
pub fn sanitize_hints(mut hints: NotificationHints) -> NotificationHints {
    hints.urgency = hints.urgency.map(clamp_urgency);
    hints.category = hints
        .category
        .map(|s| truncate_utf8(&s, MAX_HINT_STR_LEN))
        .filter(|s| !s.is_empty());
    hints.desktop_entry = hints
        .desktop_entry
        .as_deref()
        .and_then(|s| sanitize_optional_hint_identifier(s, "desktop-entry"));
    hints.sound_name = hints
        .sound_name
        .as_deref()
        .and_then(|s| sanitize_optional_hint_identifier(s, "sound-name"));
    hints.image_path = hints
        .image_path
        .as_deref()
        .and_then(sanitize_optional_icon_name);
    if let Some(img) = &hints.image_data
        && let Err(reason) = img.validate()
    {
        warn!("Dropping invalid notification image during sanitization: {reason}.");
        hints.image_data = None;
    }
    hints
}

/// Builds a strictly bounded, sanitized [`NotifyRequest`] ready for wire
/// transmission.
pub fn build_notify_request(
    remote_id: u32,
    replaces_remote_id: u32,
    app_name: &str,
    app_icon: &str,
    summary: &str,
    body: &str,
    actions: Vec<String>,
    hints: NotificationHints,
    expire_timeout: i32,
) -> NotifyRequest {
    NotifyRequest {
        remote_id,
        replaces_remote_id,
        app_name: truncate_utf8(app_name, MAX_APP_NAME_LEN),
        app_icon: sanitize_icon_name(app_icon),
        summary: truncate_utf8(summary, MAX_SUMMARY_LEN),
        body: truncate_utf8(body, MAX_BODY_LEN),
        actions: sanitize_actions(actions),
        hints: sanitize_hints(hints),
        expire_timeout,
    }
}

/// Validates an optional CLI display prefix (`--prefix`).
pub fn validate_prefix(prefix: &str) -> Result<(), &'static str> {
    if prefix.len() > MAX_PREFIX_LEN {
        return Err("Prefix exceeds 64 bytes");
    }
    if prefix.chars().any(char::is_control) {
        return Err("Prefix must not contain control characters");
    }
    Ok(())
}

/// Prepends an optional display prefix (for example `"[host] "`) to a
/// notification summary when configured.
pub fn format_summary_with_prefix(prefix: Option<&str>, summary: &str) -> String {
    match prefix {
        Some(p) if !p.is_empty() => {
            if summary.is_empty() {
                p.trim_end().to_string()
            } else {
                format!("{p}{summary}")
            }
        },
        _ => summary.to_string(),
    }
}

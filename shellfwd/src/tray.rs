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

//! Pure-Rust system-tray (`org.kde.StatusNotifierItem` /
//! `com.canonical.dbusmenu`) state registry, SNI service argument parser,
//! snapshot/menu sanitization, and DBusMenu subtree queries.

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::collections::VecDeque;
use std::io::Cursor;
use std::path::Component;
use std::path::Path;
use std::path::PathBuf;

use png::BitDepth;
use png::ColorType;
use png::Decoder as PngDecoder;
use png::Limits as PngLimits;
use png::Transformations;
use tracing::warn;

use crate::notifications::format_summary_with_prefix;
use crate::notifications::sanitize_icon_name;
use crate::notifications::truncate_utf8;
use crate::protocol::Frame;
use crate::protocol::MAX_MENU_DEPTH;
use crate::protocol::MAX_MENU_EVENT_ID_LEN;
use crate::protocol::MAX_MENU_ICON_BYTES;
use crate::protocol::MAX_MENU_ITEMS;
use crate::protocol::MAX_MENU_LABEL_LEN;
use crate::protocol::MAX_MENU_TOTAL_ICON_BYTES;
use crate::protocol::MAX_MENU_TYPE_LEN;
use crate::protocol::MAX_SCROLL_ORIENTATION_LEN;
use crate::protocol::MAX_TRAY_CATEGORY_LEN;
use crate::protocol::MAX_TRAY_ID_LEN;
use crate::protocol::MAX_TRAY_PIXMAP_DIM;
use crate::protocol::MAX_TRAY_PIXMAPS_PER_SET;
use crate::protocol::MAX_TRAY_SNAPSHOT_PIXMAP_BYTES;
use crate::protocol::MAX_TRAY_STATUS_LEN;
use crate::protocol::MAX_TRAY_TITLE_LEN;
use crate::protocol::MAX_TRAY_TOOLTIP_DESC_LEN;
use crate::protocol::MAX_TRAY_TOOLTIP_TITLE_LEN;
use crate::protocol::TrayItemSnapshot;
use crate::protocol::TrayMenuItem;
use crate::protocol::TrayMenuSnapshot;
use crate::protocol::TrayPixmap;
use crate::protocol::TrayToolTip;
use crate::protocol::is_safe_icon_name;

#[cfg(test)]
#[path = "tray_tests.rs"]
mod tests;

/// Maximum number of concurrently tracked remote `org.kde.StatusNotifierItem`
/// registrations.
pub const MAX_TRAY_ITEMS: usize = 64;

/// Default SNI object path used when a remote app registers only a bus name.
pub const DEFAULT_SNI_OBJECT_PATH: &str = "/StatusNotifierItem";

/// Prefix for local proxied `org.kde.StatusNotifierItem` object paths.
pub const PROXIED_ITEM_PATH_PREFIX: &str = "/org/wprs/shellfwd/Item/";

/// Prefix for local proxied `com.canonical.dbusmenu` object paths.
pub const PROXIED_MENU_PATH_PREFIX: &str = "/org/wprs/shellfwd/Menu/";

/// Maximum on-disk PNG icon file size read on the remote host when resolving
/// `IconThemePath` or absolute-path `IconName` (`512 KiB`).
pub const MAX_REMOTE_ICON_FILE_BYTES: usize = 512 * 1024;

/// Maximum source PNG width or height accepted before downscaling to
/// [`MAX_TRAY_PIXMAP_DIM`] (`1024 px`).
pub const MAX_REMOTE_ICON_SOURCE_DIM: u32 = 1024;

/// Maximum decoded PNG pixel buffer memory budget (`4 MiB`).
pub const MAX_PNG_DECODE_BYTES: usize = 4 * 1024 * 1024;

const MAX_DBUS_NAME_LEN: usize = 255;
const MAX_DBUS_PATH_LEN: usize = 256;

fn is_safe_remote_abs_path(raw: &str) -> bool {
    if raw.is_empty() || !raw.starts_with('/') || raw.chars().any(char::is_control) {
        return false;
    }
    !Path::new(raw)
        .components()
        .any(|component| matches!(component, Component::ParentDir))
}

/// Computes candidate remote PNG paths for an SNI icon specified via an
/// absolute `raw_icon_name` path or a remote `icon_theme_path` directory plus
/// a theme icon name.
///
/// Rejects paths containing control characters or `..` components, and rejects
/// non-absolute icon theme directories.
pub fn candidate_remote_icon_paths(icon_theme_path: &str, raw_icon_name: &str) -> Vec<PathBuf> {
    if raw_icon_name.is_empty() {
        return Vec::new();
    }
    if raw_icon_name.starts_with('/') {
        if !is_safe_remote_abs_path(raw_icon_name) {
            return Vec::new();
        }
        let mut out = vec![PathBuf::from(raw_icon_name)];
        if !raw_icon_name.to_ascii_lowercase().ends_with(".png") {
            out.push(PathBuf::from(format!("{raw_icon_name}.png")));
        }
        return out;
    }
    if !is_safe_remote_abs_path(icon_theme_path) || !is_safe_icon_name(raw_icon_name) {
        return Vec::new();
    }
    let base = Path::new(icon_theme_path);
    let has_png_ext = raw_icon_name.to_ascii_lowercase().ends_with(".png");
    let png_name = if has_png_ext {
        raw_icon_name.to_string()
    } else {
        format!("{raw_icon_name}.png")
    };

    let mut out = Vec::new();
    out.push(base.join(&png_name));
    if !has_png_ext {
        out.push(base.join(raw_icon_name));
    }
    for size in [
        "48x48", "64x64", "32x32", "24x24", "22x22", "128x128", "256x256",
    ] {
        for category in ["apps", "status"] {
            out.push(
                base.join("hicolor")
                    .join(size)
                    .join(category)
                    .join(&png_name),
            );
            out.push(base.join(size).join(category).join(&png_name));
        }
    }
    out
}

fn downscale_rgba_box(rgba: &[u8], src_w: u32, src_h: u32, dst_w: u32, dst_h: u32) -> Vec<u8> {
    let src_w_usize = src_w as usize;
    let src_h_usize = src_h as usize;
    let dst_w_usize = dst_w as usize;
    let dst_h_usize = dst_h as usize;
    let mut argb32 = Vec::with_capacity(dst_w_usize * dst_h_usize * 4);
    for dy in 0..dst_h_usize {
        let y0 = (dy * src_h_usize) / dst_h_usize;
        let y1 = (((dy + 1) * src_h_usize) / dst_h_usize)
            .max(y0 + 1)
            .min(src_h_usize);
        for dx in 0..dst_w_usize {
            let x0 = (dx * src_w_usize) / dst_w_usize;
            let x1 = (((dx + 1) * src_w_usize) / dst_w_usize)
                .max(x0 + 1)
                .min(src_w_usize);
            let mut sum_r = 0u64;
            let mut sum_g = 0u64;
            let mut sum_b = 0u64;
            let mut sum_a = 0u64;
            let mut count = 0u64;
            for sy in y0..y1 {
                let row_start = sy * src_w_usize * 4;
                for sx in x0..x1 {
                    let idx = row_start + sx * 4;
                    sum_r += u64::from(rgba[idx]);
                    sum_g += u64::from(rgba[idx + 1]);
                    sum_b += u64::from(rgba[idx + 2]);
                    sum_a += u64::from(rgba[idx + 3]);
                    count += 1;
                }
            }
            let half = count / 2;
            argb32.push(((sum_a + half) / count) as u8);
            argb32.push(((sum_r + half) / count) as u8);
            argb32.push(((sum_g + half) / count) as u8);
            argb32.push(((sum_b + half) / count) as u8);
        }
    }
    argb32
}

/// Decodes a bounded PNG image into a network-byte-order ARGB32 [`TrayPixmap`],
/// downscaling images in `257..=1024` pixels to fit within
/// [`MAX_TRAY_PIXMAP_DIM`] while preserving aspect ratio.
pub fn decode_png_to_tray_pixmap(png_bytes: &[u8]) -> Result<TrayPixmap, &'static str> {
    if png_bytes.is_empty() {
        return Err("PNG icon payload must not be empty");
    }
    if png_bytes.len() > MAX_REMOTE_ICON_FILE_BYTES {
        return Err("PNG icon payload exceeds remote file size limit");
    }
    let limits = PngLimits {
        bytes: MAX_PNG_DECODE_BYTES,
    };
    let mut decoder = PngDecoder::new_with_limits(Cursor::new(png_bytes), limits);
    decoder.set_transformations(
        Transformations::EXPAND | Transformations::STRIP_16 | Transformations::ALPHA,
    );
    let mut reader = decoder.read_info().map_err(|_| "Invalid PNG header")?;
    let (src_w, src_h) = reader.info().size();
    if src_w == 0
        || src_h == 0
        || src_w > MAX_REMOTE_ICON_SOURCE_DIM
        || src_h > MAX_REMOTE_ICON_SOURCE_DIM
    {
        return Err("PNG dimensions out of allowed range 1..=1024");
    }
    let Some(buf_len) = reader.output_buffer_size() else {
        return Err("PNG output buffer size overflowed");
    };
    if buf_len == 0 || buf_len > MAX_PNG_DECODE_BYTES {
        return Err("PNG decoded pixel buffer exceeds memory limit");
    }
    let mut raw = vec![0u8; buf_len];
    let out_info = reader
        .next_frame(&mut raw)
        .map_err(|_| "Failed decoding PNG frame")?;
    if out_info.bit_depth != BitDepth::Eight || out_info.width != src_w || out_info.height != src_h
    {
        return Err("Unexpected decoded PNG format or dimensions");
    }
    let pixels = &raw[..out_info.buffer_size()];
    let pixel_count = (src_w as usize)
        .checked_mul(src_h as usize)
        .ok_or("PNG pixel count overflowed")?;
    let mut rgba = Vec::with_capacity(pixel_count * 4);
    match out_info.color_type {
        ColorType::Rgba => {
            if pixels.len() != pixel_count * 4 {
                return Err("Decoded RGBA PNG byte count mismatch");
            }
            rgba.extend_from_slice(pixels);
        },
        ColorType::Rgb => {
            if pixels.len() != pixel_count * 3 {
                return Err("Decoded RGB PNG byte count mismatch");
            }
            for px in pixels.as_chunks::<3>().0 {
                rgba.extend_from_slice(&[px[0], px[1], px[2], 0xFF]);
            }
        },
        ColorType::GrayscaleAlpha => {
            if pixels.len() != pixel_count * 2 {
                return Err("Decoded GrayscaleAlpha PNG byte count mismatch");
            }
            for px in pixels.as_chunks::<2>().0 {
                rgba.extend_from_slice(&[px[0], px[0], px[0], px[1]]);
            }
        },
        ColorType::Grayscale => {
            if pixels.len() != pixel_count {
                return Err("Decoded Grayscale PNG byte count mismatch");
            }
            for &g in pixels {
                rgba.extend_from_slice(&[g, g, g, 0xFF]);
            }
        },
        ColorType::Indexed => {
            return Err("Indexed PNG did not expand to RGBA");
        },
    }

    let max_dim = MAX_TRAY_PIXMAP_DIM as u32;
    let (dst_w, dst_h, argb32) = if src_w > max_dim || src_h > max_dim {
        let (w, h) = if src_w >= src_h {
            let scaled_h = ((u64::from(src_h) * u64::from(max_dim) + u64::from(src_w) / 2)
                / u64::from(src_w))
            .clamp(1, u64::from(max_dim)) as u32;
            (max_dim, scaled_h)
        } else {
            let scaled_w = ((u64::from(src_w) * u64::from(max_dim) + u64::from(src_h) / 2)
                / u64::from(src_h))
            .clamp(1, u64::from(max_dim)) as u32;
            (scaled_w, max_dim)
        };
        (w, h, downscale_rgba_box(&rgba, src_w, src_h, w, h))
    } else {
        let mut argb = Vec::with_capacity(rgba.len());
        for px in rgba.as_chunks::<4>().0 {
            argb.extend_from_slice(&[px[3], px[0], px[1], px[2]]);
        }
        (src_w, src_h, argb)
    };

    let pm = TrayPixmap {
        width: dst_w as i32,
        height: dst_h as i32,
        argb32,
    };
    pm.validate()?;
    Ok(pm)
}

/// Returns `true` when `path` is a syntactically valid D-Bus object path.
pub fn is_valid_dbus_object_path(path: &str) -> bool {
    if path.is_empty() || path.len() > MAX_DBUS_PATH_LEN || !path.starts_with('/') {
        return false;
    }
    if path == "/" {
        return true;
    }
    if path.ends_with('/') {
        return false;
    }
    path[1..].split('/').all(|segment| {
        !segment.is_empty()
            && segment
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_')
    })
}

/// Returns `true` when `name` is a syntactically valid D-Bus unique or
/// well-known bus name.
pub fn is_valid_dbus_bus_name(name: &str) -> bool {
    if name.is_empty() || name.len() > MAX_DBUS_NAME_LEN {
        return false;
    }
    if let Some(unique) = name.strip_prefix(':') {
        let mut parts = unique.split('.');
        let Some(first) = parts.next() else {
            return false;
        };
        let Some(second) = parts.next() else {
            return false;
        };
        return std::iter::once(first)
            .chain(std::iter::once(second))
            .chain(parts)
            .all(|seg| {
                !seg.is_empty()
                    && seg
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
            });
    }
    let mut parts = name.split('.');
    let Some(first) = parts.next() else {
        return false;
    };
    let Some(second) = parts.next() else {
        return false;
    };
    std::iter::once(first)
        .chain(std::iter::once(second))
        .chain(parts)
        .all(|seg| {
            let mut bytes = seg.bytes();
            let Some(head) = bytes.next() else {
                return false;
            };
            !head.is_ascii_digit()
                && std::iter::once(head)
                    .chain(bytes)
                    .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
        })
}

/// Parses the `service` argument passed to
/// `org.kde.StatusNotifierWatcher.RegisterStatusNotifierItem(service)` across
/// all three real-world SNI client formats:
///
/// 1. Object path only (`"/StatusNotifierItem"`,
///    `"/org/ayatana/NotificationItem/..."`) -> `(sender, service)`.
/// 2. Combined `"<bus_name><object_path>"` (for example
///    `":1.42/org/ayatana/NotificationItem/app"`) -> split at first `'/'`.
/// 3. Bus name only (`"org.kde.StatusNotifierItem-1234-1"`, `":1.42"`) ->
///    `(service, "/StatusNotifierItem")`.
pub fn parse_sni_service_arg(
    service: &str,
    sender: &str,
) -> Result<(String, String), &'static str> {
    if service.is_empty() {
        return Err("SNI service argument must not be empty");
    }
    if service.starts_with('/') {
        if !is_valid_dbus_bus_name(sender) {
            return Err("D-Bus sender is not a valid bus name");
        }
        if !is_valid_dbus_object_path(service) {
            return Err("SNI object path is not a valid D-Bus object path");
        }
        return Ok((sender.to_string(), service.to_string()));
    }
    if let Some(slash_idx) = service.find('/') {
        let bus_name = &service[..slash_idx];
        let object_path = &service[slash_idx..];
        if !is_valid_dbus_bus_name(bus_name) {
            return Err("Combined SNI service contains invalid D-Bus bus name");
        }
        if !is_valid_dbus_object_path(object_path) {
            return Err("Combined SNI service contains invalid D-Bus object path");
        }
        return Ok((bus_name.to_string(), object_path.to_string()));
    }
    if !is_valid_dbus_bus_name(service) {
        return Err("SNI service argument is not a valid D-Bus bus name");
    }
    Ok((service.to_string(), DEFAULT_SNI_OBJECT_PATH.to_string()))
}

/// Formats a `(bus_name, object_path)` pair as the canonical
/// `org.kde.StatusNotifierWatcher` item identifier (`"<bus_name><object_path>"`).
pub fn format_watcher_item_service(bus_name: &str, object_path: &str) -> String {
    format!("{bus_name}{object_path}")
}

/// Returns the local D-Bus object path exporting proxied
/// `org.kde.StatusNotifierItem` for `item_id` (must be non-zero).
pub fn proxied_item_object_path(item_id: u32) -> String {
    assert!(item_id != 0, "tray item_id must be non-zero");
    format!("{PROXIED_ITEM_PATH_PREFIX}{item_id}")
}

/// Returns the local D-Bus object path exporting proxied
/// `com.canonical.dbusmenu` for `item_id` (must be non-zero).
pub fn proxied_menu_object_path(item_id: u32) -> String {
    assert!(item_id != 0, "tray item_id must be non-zero");
    format!("{PROXIED_MENU_PATH_PREFIX}{item_id}")
}

fn sanitize_tray_pixmap_set(raw: Vec<TrayPixmap>, budget_bytes: &mut usize) -> Vec<TrayPixmap> {
    let mut out = Vec::with_capacity(raw.len().min(MAX_TRAY_PIXMAPS_PER_SET));
    for pm in raw {
        if out.len() >= MAX_TRAY_PIXMAPS_PER_SET {
            break;
        }
        if let Err(reason) = pm.validate() {
            warn!(
                width = pm.width,
                height = pm.height,
                bytes = pm.argb32.len(),
                "Dropping invalid tray pixmap: {reason}.",
            );
            continue;
        }
        if pm.argb32.len() > *budget_bytes {
            warn!(
                bytes = pm.argb32.len(),
                remaining = *budget_bytes,
                "Dropping tray pixmap exceeding snapshot byte budget.",
            );
            continue;
        }
        *budget_bytes -= pm.argb32.len();
        out.push(pm);
    }
    out
}

/// Sanitizes a [`TrayItemSnapshot`] so it always satisfies wire protocol bounds
/// and strips unsafe remote filesystem paths from icon names while preserving
/// ARGB32 pixmaps.
pub fn sanitize_tray_item_snapshot(snapshot: TrayItemSnapshot) -> TrayItemSnapshot {
    let mut budget = MAX_TRAY_SNAPSHOT_PIXMAP_BYTES;
    let icon_pixmap = sanitize_tray_pixmap_set(snapshot.icon_pixmap, &mut budget);
    let attention_icon_pixmap =
        sanitize_tray_pixmap_set(snapshot.attention_icon_pixmap, &mut budget);
    let overlay_icon_pixmap = sanitize_tray_pixmap_set(snapshot.overlay_icon_pixmap, &mut budget);

    let tool_tip = snapshot.tool_tip.and_then(|tt| {
        let sanitized = TrayToolTip {
            icon_name: sanitize_icon_name(&tt.icon_name),
            icon_pixmap: sanitize_tray_pixmap_set(tt.icon_pixmap, &mut budget),
            title: truncate_utf8(&tt.title, MAX_TRAY_TOOLTIP_TITLE_LEN),
            description: truncate_utf8(&tt.description, MAX_TRAY_TOOLTIP_DESC_LEN),
        };
        if sanitized.icon_name.is_empty()
            && sanitized.icon_pixmap.is_empty()
            && sanitized.title.is_empty()
            && sanitized.description.is_empty()
        {
            None
        } else {
            Some(sanitized)
        }
    });

    let category = truncate_utf8(&snapshot.category, MAX_TRAY_CATEGORY_LEN);
    let status = truncate_utf8(&snapshot.status, MAX_TRAY_STATUS_LEN);
    TrayItemSnapshot {
        item_id: snapshot.item_id,
        id: truncate_utf8(&snapshot.id, MAX_TRAY_ID_LEN),
        category: if category.is_empty() {
            "ApplicationStatus".to_string()
        } else {
            category
        },
        title: truncate_utf8(&snapshot.title, MAX_TRAY_TITLE_LEN),
        status: if status.is_empty() {
            "Active".to_string()
        } else {
            status
        },
        icon_name: sanitize_icon_name(&snapshot.icon_name),
        icon_pixmap,
        attention_icon_name: sanitize_icon_name(&snapshot.attention_icon_name),
        attention_icon_pixmap,
        overlay_icon_name: sanitize_icon_name(&snapshot.overlay_icon_name),
        overlay_icon_pixmap,
        tool_tip,
        item_is_menu: snapshot.item_is_menu,
        has_menu: snapshot.has_menu,
    }
}

fn sanitize_menu_node(
    node: TrayMenuItem,
    depth: usize,
    remaining_nodes: &mut usize,
    remaining_icon_bytes: &mut usize,
) -> TrayMenuItem {
    let icon_data = node.icon_data.and_then(|bytes| {
        if bytes.is_empty()
            || bytes.len() > MAX_MENU_ICON_BYTES
            || bytes.len() > *remaining_icon_bytes
        {
            None
        } else {
            *remaining_icon_bytes -= bytes.len();
            Some(bytes)
        }
    });
    let toggle_state = if (-1..=1).contains(&node.toggle_state) {
        node.toggle_state
    } else {
        -1
    };

    let mut children = Vec::new();
    if depth < MAX_MENU_DEPTH {
        for child in node.children {
            if *remaining_nodes == 0 {
                break;
            }
            *remaining_nodes -= 1;
            children.push(sanitize_menu_node(
                child,
                depth + 1,
                remaining_nodes,
                remaining_icon_bytes,
            ));
        }
    }

    TrayMenuItem {
        id: node.id,
        label: truncate_utf8(&node.label, MAX_MENU_LABEL_LEN),
        enabled: node.enabled,
        visible: node.visible,
        item_type: truncate_utf8(&node.item_type, MAX_MENU_TYPE_LEN),
        icon_name: sanitize_icon_name(&node.icon_name),
        icon_data,
        toggle_type: truncate_utf8(&node.toggle_type, MAX_MENU_TYPE_LEN),
        toggle_state,
        children_display: truncate_utf8(&node.children_display, MAX_MENU_TYPE_LEN),
        children,
    }
}

/// Sanitizes a [`TrayMenuSnapshot`] enforcing depth (`<= 8`), total node count
/// (`<= 256`), string/icon byte caps, and stripping unsafe remote filesystem
/// paths from `icon_name` while preserving PNG `icon_data`.
pub fn sanitize_tray_menu_snapshot(snapshot: TrayMenuSnapshot) -> TrayMenuSnapshot {
    let mut remaining_nodes = MAX_MENU_ITEMS - 1;
    let mut remaining_icon_bytes = MAX_MENU_TOTAL_ICON_BYTES;
    let root = sanitize_menu_node(
        snapshot.root,
        0,
        &mut remaining_nodes,
        &mut remaining_icon_bytes,
    );
    TrayMenuSnapshot {
        item_id: snapshot.item_id,
        revision: snapshot.revision,
        root,
    }
}

/// Returns a copy of `snapshot` with an optional client `--prefix` applied to
/// `title` and `tool_tip.title`.
pub fn apply_prefix_to_tray_snapshot(
    prefix: Option<&str>,
    snapshot: &TrayItemSnapshot,
) -> TrayItemSnapshot {
    let mut out = snapshot.clone();
    let Some(p) = prefix.filter(|p| !p.is_empty()) else {
        return out;
    };
    out.title = format_summary_with_prefix(Some(p), &out.title);
    if let Some(tt) = out.tool_tip.as_mut() {
        tt.title = format_summary_with_prefix(Some(p), &tt.title);
    }
    out
}

/// Sanitizes an SNI `Scroll` orientation string, falling back to `"vertical"`
/// when empty or containing control characters.
pub fn sanitize_scroll_orientation(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.chars().any(char::is_control) {
        return "vertical".to_string();
    }
    truncate_utf8(trimmed, MAX_SCROLL_ORIENTATION_LEN)
}

/// Sanitizes a `com.canonical.dbusmenu.Event` `event_id`, returning `None` if
/// empty or containing control characters.
pub fn sanitize_menu_event_id(raw: &str) -> Option<String> {
    if raw.is_empty() || raw.chars().any(char::is_control) {
        return None;
    }
    Some(truncate_utf8(raw, MAX_MENU_EVENT_ID_LEN))
}

fn clone_pruned(node: &TrayMenuItem, recursion_depth: i32) -> TrayMenuItem {
    let children = if recursion_depth == 0 {
        Vec::new()
    } else {
        let next_depth = if recursion_depth < 0 {
            -1
        } else {
            recursion_depth - 1
        };
        node.children
            .iter()
            .map(|child| clone_pruned(child, next_depth))
            .collect()
    };
    TrayMenuItem {
        id: node.id,
        label: node.label.clone(),
        enabled: node.enabled,
        visible: node.visible,
        item_type: node.item_type.clone(),
        icon_name: node.icon_name.clone(),
        icon_data: node.icon_data.clone(),
        toggle_type: node.toggle_type.clone(),
        toggle_state: node.toggle_state,
        children_display: node.children_display.clone(),
        children,
    }
}

impl TrayMenuItem {
    /// Finds a node by DBusMenu item `id` in this subtree.
    pub fn find_node(&self, id: i32) -> Option<&Self> {
        if self.id == id {
            return Some(self);
        }
        for child in &self.children {
            if let Some(found) = child.find_node(id) {
                return Some(found);
            }
        }
        None
    }

    /// Finds `parent_id` and returns a cloned subtree pruned to
    /// `recursion_depth` (`< 0` = unlimited, `0` = node without children,
    /// `> 0` = levels of descendants).
    pub fn find_subtree(&self, parent_id: i32, recursion_depth: i32) -> Option<Self> {
        let node = self.find_node(parent_id)?;
        Some(clone_pruned(node, recursion_depth))
    }

    /// Appends `self` and all descendant nodes in pre-order to `out`.
    pub fn collect_nodes<'a>(&'a self, out: &mut Vec<&'a Self>) {
        out.push(self);
        for child in &self.children {
            child.collect_nodes(out);
        }
    }
}

/// One live remote `org.kde.StatusNotifierItem` tracked by [`RemoteTrayRegistry`].
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct RemoteTrayEntry {
    pub item_id: u32,
    pub bus_name: String,
    pub owner: String,
    pub object_path: String,
    pub menu_path: Option<String>,
    pub snapshot: Option<TrayItemSnapshot>,
    pub menu: Option<TrayMenuSnapshot>,
}

impl RemoteTrayEntry {
    /// Returns the watcher-formatted service identifier (`"<bus_name><object_path>"`).
    pub fn watcher_service(&self) -> String {
        format_watcher_item_service(&self.bus_name, &self.object_path)
    }

    /// Returns the D-Bus destination used for outbound method calls
    /// (`bus_name` when non-empty, falling back to unique `owner`), preserving
    /// well-known `org.freedesktop.StatusNotifierItem-<pid>-<n>` routing for
    /// Electron 43.3+ / Chromium SNI items.
    pub fn call_destination(&self) -> &str {
        if !self.bus_name.is_empty() {
            &self.bus_name
        } else {
            &self.owner
        }
    }
}

/// Result of [`RemoteTrayRegistry::register`].
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct RegisterOutcome {
    pub item_id: u32,
    pub inserted: bool,
    pub evicted: Option<RemoteTrayEntry>,
}

/// Bounded registry of live remote SNI tray items on `shellfwdd`, supporting
/// `(bus_name, object_path) <-> item_id` lookup, FIFO eviction at
/// [`MAX_TRAY_ITEMS`], `NameOwnerChanged` cleanup, and full replay on client
/// attach/reconnect.
#[derive(Debug)]
pub struct RemoteTrayRegistry {
    next_id: u32,
    max_items: usize,
    by_id: HashMap<u32, RemoteTrayEntry>,
    by_key: HashMap<(String, String), u32>,
    order: VecDeque<u32>,
}

impl Default for RemoteTrayRegistry {
    fn default() -> Self {
        Self::new(MAX_TRAY_ITEMS)
    }
}

impl RemoteTrayRegistry {
    /// Creates an empty registry capped at `max_items` live entries (must be
    /// greater than zero).
    pub fn new(max_items: usize) -> Self {
        assert!(max_items > 0, "max_items must be greater than zero");
        Self {
            next_id: 1,
            max_items,
            by_id: HashMap::new(),
            by_key: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    /// Returns the number of live tracked tray items.
    pub fn len(&self) -> usize {
        self.by_id.len()
    }

    /// Returns `true` when no remote tray items are registered.
    pub fn is_empty(&self) -> bool {
        self.by_id.is_empty()
    }

    fn allocate_id(&mut self) -> u32 {
        loop {
            let candidate = self.next_id;
            self.next_id = self.next_id.wrapping_add(1);
            if self.next_id == 0 {
                self.next_id = 1;
            }
            if candidate != 0 && !self.by_id.contains_key(&candidate) {
                return candidate;
            }
        }
    }

    /// Registers `(bus_name, object_path)` owned by `owner`.
    ///
    /// Re-registering an existing `(bus_name, object_path)` reuses its
    /// `item_id` and updates `owner`. When at capacity, the oldest live item is
    /// evicted and returned in [`RegisterOutcome::evicted`].
    pub fn register(
        &mut self,
        bus_name: String,
        owner: String,
        object_path: String,
    ) -> RegisterOutcome {
        let key = (bus_name.clone(), object_path.clone());
        if let Some(&existing_id) = self.by_key.get(&key) {
            if let Some(entry) = self.by_id.get_mut(&existing_id) {
                entry.owner = owner;
            }
            return RegisterOutcome {
                item_id: existing_id,
                inserted: false,
                evicted: None,
            };
        }

        let evicted = if self.order.len() >= self.max_items
            && let Some(oldest_id) = self.order.pop_front()
        {
            let removed = self.by_id.remove(&oldest_id);
            if let Some(entry) = &removed {
                self.by_key
                    .remove(&(entry.bus_name.clone(), entry.object_path.clone()));
            }
            removed
        } else {
            None
        };

        let item_id = self.allocate_id();
        let entry = RemoteTrayEntry {
            item_id,
            bus_name,
            owner,
            object_path,
            menu_path: None,
            snapshot: None,
            menu: None,
        };
        self.by_key.insert(key, item_id);
        self.by_id.insert(item_id, entry);
        self.order.push_back(item_id);
        RegisterOutcome {
            item_id,
            inserted: true,
            evicted,
        }
    }

    /// Updates the resolved unique D-Bus `owner` for `item_id`.
    pub fn set_owner(&mut self, item_id: u32, owner: String) -> bool {
        let Some(entry) = self.by_id.get_mut(&item_id) else {
            return false;
        };
        entry.owner = owner;
        true
    }

    /// Looks up a live tray entry by `item_id`.
    pub fn get(&self, item_id: u32) -> Option<&RemoteTrayEntry> {
        self.by_id.get(&item_id)
    }

    /// Sanitizes and stores the latest SNI snapshot and optional remote DBusMenu
    /// object path for `item_id`.
    pub fn update_snapshot(
        &mut self,
        item_id: u32,
        menu_path: Option<String>,
        mut snapshot: TrayItemSnapshot,
    ) -> Option<TrayItemSnapshot> {
        let entry = self.by_id.get_mut(&item_id)?;
        snapshot.item_id = item_id;
        let sanitized = sanitize_tray_item_snapshot(snapshot);
        entry.menu_path = menu_path;
        if entry.menu_path.is_none() {
            entry.menu = None;
        }
        entry.snapshot = Some(sanitized.clone());
        Some(sanitized)
    }

    /// Sanitizes and stores the latest DBusMenu layout snapshot for `item_id`.
    pub fn update_menu(
        &mut self,
        item_id: u32,
        mut menu: TrayMenuSnapshot,
    ) -> Option<TrayMenuSnapshot> {
        let entry = self.by_id.get_mut(&item_id)?;
        menu.item_id = item_id;
        let sanitized = sanitize_tray_menu_snapshot(menu);
        entry.menu = Some(sanitized.clone());
        Some(sanitized)
    }

    /// Removes `item_id` from the registry, returning the removed entry if found.
    pub fn remove(&mut self, item_id: u32) -> Option<RemoteTrayEntry> {
        let entry = self.by_id.remove(&item_id)?;
        self.by_key
            .remove(&(entry.bus_name.clone(), entry.object_path.clone()));
        if let Some(pos) = self.order.iter().position(|&id| id == item_id) {
            self.order.remove(pos);
        }
        Some(entry)
    }

    /// Returns `true` if any live entry has `bus_name == name` or `owner == name`.
    pub fn matches_name_or_owner(&self, name: &str) -> bool {
        self.by_id
            .values()
            .any(|e| e.bus_name == name || e.owner == name)
    }

    /// Removes all items whose registered `bus_name` or resolved unique `owner`
    /// matches `vanished_name` (invoked on `NameOwnerChanged(name, old, "")`),
    /// returning removed entries in registration order.
    pub fn remove_by_name_vanished(&mut self, vanished_name: &str) -> Vec<RemoteTrayEntry> {
        let matching_ids: Vec<u32> = self
            .order
            .iter()
            .copied()
            .filter(|id| {
                self.by_id
                    .get(id)
                    .is_some_and(|e| e.bus_name == vanished_name || e.owner == vanished_name)
            })
            .collect();
        let mut removed = Vec::with_capacity(matching_ids.len());
        for id in matching_ids {
            if let Some(entry) = self.remove(id) {
                removed.push(entry);
            }
        }
        removed
    }

    /// Updates `owner` for all items registered under well-known `bus_name` when
    /// ownership transfers to `new_owner`, returning affected `item_id`s.
    pub fn update_name_owner(&mut self, bus_name: &str, new_owner: &str) -> Vec<u32> {
        let mut updated = Vec::new();
        for &id in &self.order {
            if let Some(entry) = self.by_id.get_mut(&id)
                && entry.bus_name == bus_name
                && entry.owner != new_owner
            {
                entry.owner = new_owner.to_string();
                updated.push(id);
            }
        }
        updated
    }

    /// Returns all `item_id`s matching an SNI signal from `(sender, object_path)`.
    pub fn find_by_item_signal(&self, sender: &str, object_path: &str) -> Vec<u32> {
        self.order
            .iter()
            .copied()
            .filter(|id| {
                self.by_id.get(id).is_some_and(|e| {
                    e.object_path == object_path && (e.owner == sender || e.bus_name == sender)
                })
            })
            .collect()
    }

    /// Returns all `item_id`s matching a DBusMenu signal from `(sender, menu_path)`.
    pub fn find_by_menu_signal(&self, sender: &str, menu_path: &str) -> Vec<u32> {
        self.order
            .iter()
            .copied()
            .filter(|id| {
                self.by_id.get(id).is_some_and(|e| {
                    e.menu_path.as_deref() == Some(menu_path)
                        && (e.owner == sender || e.bus_name == sender)
                })
            })
            .collect()
    }

    /// Returns `RegisteredStatusNotifierItems` entries in registration order.
    pub fn registered_services(&self) -> Vec<String> {
        self.order
            .iter()
            .filter_map(|id| self.by_id.get(id).map(RemoteTrayEntry::watcher_service))
            .collect()
    }

    /// Builds the full ordered list of replay [`Frame`]s (`TrayItemUpsert`
    /// followed by `TrayMenuUpdate` when available) for every live item with a
    /// fetched snapshot.
    pub fn replay_frames(&self) -> Vec<Frame> {
        let mut frames = Vec::new();
        for &id in &self.order {
            let Some(entry) = self.by_id.get(&id) else {
                continue;
            };
            let Some(snapshot) = &entry.snapshot else {
                continue;
            };
            frames.push(Frame::TrayItemUpsert(snapshot.clone()));
            if snapshot.has_menu
                && let Some(menu) = &entry.menu
            {
                frames.push(Frame::TrayMenuUpdate(menu.clone()));
            }
        }
        frames
    }
}

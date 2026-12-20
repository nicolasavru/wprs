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

//! Versioned, strictly bounded CBOR wire protocol between `shellfwd` and
//! `shellfwdd` over Unix stream sockets.

#![forbid(unsafe_code)]

#[cfg(not(kani))]
use std::collections::VecDeque;
use std::error::Error;
use std::fmt;
use std::io;
use std::io::Read;
use std::io::Write;

use serde::Deserialize;
use serde::Serialize;

#[cfg(kani)]
use self::kani_proofs::KaniChunkQueue as VecDeque;

#[cfg(kani)]
#[path = "protocol_kani.rs"]
mod kani_proofs;

#[cfg(test)]
#[path = "protocol_tests.rs"]
mod tests;

/// Stream handshake header: 8-byte ASCII magic plus protocol version `1`.
pub const MAGIC_HEADER: &[u8; 9] = b"SHELLFWD\x01";

/// Frame header length: `[len: u32 BE]`.
pub const FRAME_HEADER_LEN: usize = 4;

/// Hard upper bound on any encoded wire frame payload (`2 MiB`), enforced
/// before allocating a frame buffer.
pub const MAX_FRAME_LEN: usize = 2 * 1024 * 1024;

/// Capability bit negotiated in [`Frame::ClientHello`] and
/// [`Frame::ServerHello`] for `org.freedesktop.Notifications` forwarding.
pub const CAP_NOTIFICATIONS: u32 = 0x0001;

/// Capability bit negotiated in [`Frame::ClientHello`] and
/// [`Frame::ServerHello`] for `org.kde.StatusNotifierItem` and
/// `com.canonical.dbusmenu` system-tray proxying.
pub const CAP_TRAY: u32 = 0x0002;

/// Capability bit negotiated in [`Frame::ClientHello`] and
/// [`Frame::ServerHello`] for `org.freedesktop.portal.Settings` desktop
/// appearance, interface, and font-rendering sync.
pub const CAP_THEME: u32 = 0x0004;

/// Maximum UTF-8 byte length of synced portal string settings (`font-name`,
/// `cursor-theme`, `button-layout`).
pub const MAX_PORTAL_STR_LEN: usize = 128;

/// Minimum allowed `org.gnome.desktop.interface` `text-scaling-factor`.
pub const MIN_TEXT_SCALING_FACTOR: f64 = 0.25;

/// Maximum allowed `org.gnome.desktop.interface` `text-scaling-factor`.
pub const MAX_TEXT_SCALING_FACTOR: f64 = 4.0;

/// Minimum allowed `org.gnome.desktop.interface` `cursor-size` in pixels.
pub const MIN_CURSOR_SIZE: i32 = 1;

/// Maximum allowed `org.gnome.desktop.interface` `cursor-size` in pixels.
pub const MAX_CURSOR_SIZE: i32 = 256;

/// Maximum width or height in pixels for [`TrayPixmap`].
pub const MAX_TRAY_PIXMAP_DIM: i32 = 256;

/// Maximum ARGB32 byte length for one [`TrayPixmap`] (`256 KiB`).
pub const MAX_TRAY_PIXMAP_BYTES: usize = 256 * 1024;

/// Maximum number of pixmap variants in one SNI icon set.
pub const MAX_TRAY_PIXMAPS_PER_SET: usize = 4;

/// Maximum cumulative pixmap byte length across all icon sets in one
/// [`TrayItemSnapshot`] (`1.5 MiB`, comfortably within [`MAX_FRAME_LEN`]).
pub const MAX_TRAY_SNAPSHOT_PIXMAP_BYTES: usize = 1536 * 1024;

/// Maximum UTF-8 byte length of [`TrayItemSnapshot::id`].
pub const MAX_TRAY_ID_LEN: usize = 256;

/// Maximum UTF-8 byte length of [`TrayItemSnapshot::category`].
pub const MAX_TRAY_CATEGORY_LEN: usize = 64;

/// Maximum UTF-8 byte length of [`TrayItemSnapshot::status`].
pub const MAX_TRAY_STATUS_LEN: usize = 64;

/// Maximum UTF-8 byte length of [`TrayItemSnapshot::title`].
pub const MAX_TRAY_TITLE_LEN: usize = 256;

/// Maximum UTF-8 byte length of [`TrayToolTip::title`].
pub const MAX_TRAY_TOOLTIP_TITLE_LEN: usize = 256;

/// Maximum UTF-8 byte length of [`TrayToolTip::description`].
pub const MAX_TRAY_TOOLTIP_DESC_LEN: usize = 2048;

/// Maximum nesting depth of a [`TrayMenuItem`] tree (root is depth `0`).
pub const MAX_MENU_DEPTH: usize = 8;

/// Maximum total number of [`TrayMenuItem`] nodes in a [`TrayMenuSnapshot`].
pub const MAX_MENU_ITEMS: usize = 256;

/// Maximum UTF-8 byte length of [`TrayMenuItem::label`].
pub const MAX_MENU_LABEL_LEN: usize = 256;

/// Maximum UTF-8 byte length of [`TrayMenuItem::item_type`],
/// [`TrayMenuItem::toggle_type`], and [`TrayMenuItem::children_display`].
pub const MAX_MENU_TYPE_LEN: usize = 64;

/// Maximum encoded icon byte length in [`TrayMenuItem::icon_data`] (`64 KiB`).
pub const MAX_MENU_ICON_BYTES: usize = 64 * 1024;

/// Maximum cumulative [`TrayMenuItem::icon_data`] byte length across a
/// [`TrayMenuSnapshot`] (`1 MiB`).
pub const MAX_MENU_TOTAL_ICON_BYTES: usize = 1024 * 1024;

/// Maximum UTF-8 byte length of [`TrayMenuEvent::event_id`].
pub const MAX_MENU_EVENT_ID_LEN: usize = 64;

/// Maximum UTF-8 byte length of [`TrayActionKind::Scroll::orientation`].
pub const MAX_SCROLL_ORIENTATION_LEN: usize = 32;

/// Maximum UTF-8 byte length of a forwarded `xdg_activation_v1` token.
pub const MAX_ACTIVATION_TOKEN_LEN: usize = 2048;

/// Maximum width or height in pixels for [`NotificationImage`].
pub const MAX_IMAGE_DIM: i32 = 512;

/// Maximum pixel buffer size in bytes for [`NotificationImage`] (`1 MiB`).
pub const MAX_IMAGE_BYTES: usize = 1024 * 1024;

/// Maximum UTF-8 byte length of [`NotifyRequest::app_name`].
pub const MAX_APP_NAME_LEN: usize = 256;

/// Maximum UTF-8 byte length of [`NotifyRequest::app_icon`] and
/// [`NotificationHints::image_path`].
pub const MAX_ICON_NAME_LEN: usize = 256;

/// Maximum UTF-8 byte length of [`NotifyRequest::summary`].
pub const MAX_SUMMARY_LEN: usize = 1024;

/// Maximum UTF-8 byte length of [`NotifyRequest::body`] (`16 KiB`).
pub const MAX_BODY_LEN: usize = 16 * 1024;

/// Maximum number of flat entries in [`NotifyRequest::actions`] (`32` pairs).
pub const MAX_ACTIONS_ENTRIES: usize = 64;

/// Maximum UTF-8 byte length of an action key or label.
pub const MAX_ACTION_STR_LEN: usize = 256;

/// Maximum UTF-8 byte length of string hints (`category`, `desktop_entry`,
/// `sound_name`).
pub const MAX_HINT_STR_LEN: usize = 256;

/// Maximum number of capability strings advertised in
/// [`Frame::CapabilitiesUpdate`].
pub const MAX_CAPABILITIES_COUNT: usize = 64;

/// Maximum UTF-8 byte length of one capability identifier.
pub const MAX_CAPABILITY_LEN: usize = 64;

/// Maximum UTF-8 byte length of [`Frame::Error`].
pub const MAX_ERROR_MESSAGE_LEN: usize = 256;

/// Default upper bound on queued outbound bytes per non-blocking socket
/// connection (`4 MiB`).
pub const MAX_WRITE_QUEUE_BYTES: usize = 4 * 1024 * 1024;

/// Default hard upper bound on unconsumed bytes buffered inside
/// [`FrameDecoder`] (`MAX_FRAME_LEN + header + 64 KiB` read-ahead slack),
/// preventing OOM from peers streaming bytes without framing progress.
pub const MAX_DECODER_BUFFER_BYTES: usize = FRAME_HEADER_LEN + MAX_FRAME_LEN + 64 * 1024;

/// Error returned while encoding, decoding, or exchanging `shellfwd` frames.
#[derive(Debug)]
pub enum ProtocolError {
    /// Underlying I/O error.
    Io(io::Error),
    /// Peer closed the stream before completing the header or frame.
    UnexpectedEof,
    /// Handshake magic or protocol version did not match [`MAGIC_HEADER`].
    InvalidMagic([u8; MAGIC_HEADER.len()]),
    /// Frame header declared a payload larger than [`MAX_FRAME_LEN`].
    FrameTooLarge { len: usize },
    /// Inbound stream exceeded [`FrameDecoder`]'s buffer cap.
    BufferLimitExceeded { buffered: usize, limit: usize },
    /// Frame payload violated CBOR syntax or structural validation constraints.
    InvalidPayload { detail: String },
}

impl fmt::Display for ProtocolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "Protocol I/O error: {err}."),
            Self::UnexpectedEof => write!(f, "Peer closed connection unexpectedly."),
            Self::InvalidMagic(got) => {
                write!(f, "Invalid shellfwd protocol header: {got:02x?}.")
            },
            Self::FrameTooLarge { len } => {
                write!(
                    f,
                    "Frame payload length {len} exceeds limit {MAX_FRAME_LEN}.",
                )
            },
            Self::BufferLimitExceeded { buffered, limit } => {
                write!(
                    f,
                    "Inbound frame buffer size {buffered} exceeds limit {limit}.",
                )
            },
            Self::InvalidPayload { detail } => {
                write!(f, "Invalid shellfwd frame payload: {detail}.")
            },
        }
    }
}

impl Error for ProtocolError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            Self::UnexpectedEof
            | Self::InvalidMagic(_)
            | Self::FrameTooLarge { .. }
            | Self::BufferLimitExceeded { .. }
            | Self::InvalidPayload { .. } => None,
        }
    }
}

impl From<io::Error> for ProtocolError {
    fn from(err: io::Error) -> Self {
        if err.kind() == io::ErrorKind::UnexpectedEof {
            Self::UnexpectedEof
        } else {
            Self::Io(err)
        }
    }
}

mod cbor_bytes {
    use std::fmt;

    use serde::Deserializer;
    use serde::Serialize;
    use serde::Serializer;
    use serde::de;

    use crate::protocol::MAX_IMAGE_BYTES;
    use crate::protocol::MAX_MENU_ICON_BYTES;
    use crate::protocol::MAX_TRAY_PIXMAP_BYTES;

    struct BoundedBytesVisitor<const MAX_BYTES: usize>;

    impl<const MAX_BYTES: usize> de::Visitor<'_> for BoundedBytesVisitor<MAX_BYTES> {
        type Value = Vec<u8>;

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(formatter, "a CBOR byte string of at most {MAX_BYTES} bytes")
        }

        fn visit_bytes<E: de::Error>(self, value: &[u8]) -> Result<Self::Value, E> {
            if value.len() > MAX_BYTES {
                return Err(E::custom(format!(
                    "byte buffer length {} exceeds {MAX_BYTES} bytes",
                    value.len(),
                )));
            }
            Ok(value.to_vec())
        }

        fn visit_byte_buf<E: de::Error>(self, value: Vec<u8>) -> Result<Self::Value, E> {
            if value.len() > MAX_BYTES {
                return Err(E::custom(format!(
                    "byte buffer length {} exceeds {MAX_BYTES} bytes",
                    value.len(),
                )));
            }
            Ok(value)
        }
    }

    struct BytesRef<'a>(&'a [u8]);

    impl Serialize for BytesRef<'_> {
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            serializer.serialize_bytes(self.0)
        }
    }

    struct OptionalBoundedBytesVisitor<const MAX_BYTES: usize>;

    impl<'de, const MAX_BYTES: usize> de::Visitor<'de> for OptionalBoundedBytesVisitor<MAX_BYTES> {
        type Value = Option<Vec<u8>>;

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(
                formatter,
                "null or a CBOR byte string of at most {MAX_BYTES} bytes",
            )
        }

        fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
            Ok(None)
        }

        fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
            Ok(None)
        }

        fn visit_some<D: Deserializer<'de>>(
            self,
            deserializer: D,
        ) -> Result<Self::Value, D::Error> {
            deserializer
                .deserialize_byte_buf(BoundedBytesVisitor::<MAX_BYTES>)
                .map(Some)
        }
    }

    pub(super) fn serialize<S: Serializer>(bytes: &[u8], serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_bytes(bytes)
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Vec<u8>, D::Error> {
        deserializer.deserialize_byte_buf(BoundedBytesVisitor::<MAX_IMAGE_BYTES>)
    }

    pub(super) mod tray_pixmap {
        use serde::Deserializer;
        use serde::Serializer;

        use super::BoundedBytesVisitor;
        use super::MAX_TRAY_PIXMAP_BYTES;

        pub(crate) fn serialize<S: Serializer>(
            bytes: &[u8],
            serializer: S,
        ) -> Result<S::Ok, S::Error> {
            serializer.serialize_bytes(bytes)
        }

        pub(crate) fn deserialize<'de, D: Deserializer<'de>>(
            deserializer: D,
        ) -> Result<Vec<u8>, D::Error> {
            deserializer.deserialize_byte_buf(BoundedBytesVisitor::<MAX_TRAY_PIXMAP_BYTES>)
        }
    }

    pub(super) mod opt_menu_icon {
        use serde::Deserializer;
        use serde::Serializer;

        use super::BytesRef;
        use super::MAX_MENU_ICON_BYTES;
        use super::OptionalBoundedBytesVisitor;

        pub(crate) fn serialize<S: Serializer>(
            bytes: &Option<Vec<u8>>,
            serializer: S,
        ) -> Result<S::Ok, S::Error> {
            match bytes {
                Some(buf) => serializer.serialize_some(&BytesRef(buf)),
                None => serializer.serialize_none(),
            }
        }

        pub(crate) fn deserialize<'de, D: Deserializer<'de>>(
            deserializer: D,
        ) -> Result<Option<Vec<u8>>, D::Error> {
            deserializer.deserialize_option(OptionalBoundedBytesVisitor::<MAX_MENU_ICON_BYTES>)
        }
    }
}

/// Raw RGB or RGBA notification image matching freedesktop.org Notifications
/// 1.2 `image-data` (`(iiibiiay)`).
#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct NotificationImage {
    pub width: i32,
    pub height: i32,
    pub rowstride: i32,
    pub has_alpha: bool,
    pub bits_per_sample: i32,
    pub channels: i32,
    #[serde(with = "cbor_bytes")]
    pub data: Vec<u8>,
}

impl NotificationImage {
    /// Validates image dimensions, format, stride, and byte length without
    /// integer overflow.
    pub fn validate(&self) -> Result<(), &'static str> {
        if !(1..=MAX_IMAGE_DIM).contains(&self.width) {
            return Err("NotificationImage width must be in 1..=512");
        }
        if !(1..=MAX_IMAGE_DIM).contains(&self.height) {
            return Err("NotificationImage height must be in 1..=512");
        }
        if self.bits_per_sample != 8 {
            return Err("NotificationImage bits_per_sample must be 8");
        }
        let expected_channels = if self.has_alpha { 4 } else { 3 };
        if self.channels != expected_channels {
            return Err("NotificationImage channels must match has_alpha (3 for RGB, 4 for RGBA)");
        }
        if self.data.len() > MAX_IMAGE_BYTES {
            return Err("NotificationImage data exceeds 1 MiB limit");
        }
        let Ok(width) = usize::try_from(self.width) else {
            return Err("NotificationImage width is negative");
        };
        let Ok(height) = usize::try_from(self.height) else {
            return Err("NotificationImage height is negative");
        };
        let Ok(rowstride) = usize::try_from(self.rowstride) else {
            return Err("NotificationImage rowstride is negative");
        };
        let Ok(channels) = usize::try_from(self.channels) else {
            return Err("NotificationImage channels is negative");
        };
        if rowstride > MAX_IMAGE_BYTES {
            return Err("NotificationImage rowstride exceeds 1 MiB limit");
        }
        let Some(min_row_bytes) = width.checked_mul(channels) else {
            return Err("NotificationImage row byte width overflowed");
        };
        if rowstride < min_row_bytes {
            return Err("NotificationImage rowstride is smaller than width * channels");
        }
        let Some(min_len) = (height - 1)
            .checked_mul(rowstride)
            .and_then(|prefix| prefix.checked_add(min_row_bytes))
        else {
            return Err("NotificationImage minimum byte length overflowed");
        };
        if self.data.len() < min_len {
            return Err(
                "NotificationImage data is shorter than (height - 1) * rowstride + width * channels",
            );
        }
        Ok(())
    }
}

/// Strongly typed, bounded subset of freedesktop.org Notifications 1.2 hints
/// forwarded across the bridge.
#[derive(Debug, Clone, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct NotificationHints {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub urgency: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub category: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub desktop_entry: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transient: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resident: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub action_icons: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub suppress_sound: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sound_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_data: Option<NotificationImage>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_path: Option<String>,
}

/// Forwarded `org.freedesktop.Notifications.Notify` payload.
#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct NotifyRequest {
    pub remote_id: u32,
    pub replaces_remote_id: u32,
    pub app_name: String,
    pub app_icon: String,
    pub summary: String,
    pub body: String,
    pub actions: Vec<String>,
    pub hints: NotificationHints,
    pub expire_timeout: i32,
}

/// One ARGB32 (network/big-endian byte order) pixmap entry per the
/// `org.kde.StatusNotifierItem` specification.
#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct TrayPixmap {
    pub width: i32,
    pub height: i32,
    #[serde(with = "cbor_bytes::tray_pixmap")]
    pub argb32: Vec<u8>,
}

impl TrayPixmap {
    /// Validates pixmap dimensions (`1..=256`) and exact `width * height * 4`
    /// ARGB32 byte length (`<= 256 KiB`).
    pub fn validate(&self) -> Result<(), &'static str> {
        if !(1..=MAX_TRAY_PIXMAP_DIM).contains(&self.width) {
            return Err("TrayPixmap width must be in 1..=256");
        }
        if !(1..=MAX_TRAY_PIXMAP_DIM).contains(&self.height) {
            return Err("TrayPixmap height must be in 1..=256");
        }
        let width = usize::try_from(self.width).expect("validated positive width");
        let height = usize::try_from(self.height).expect("validated positive height");
        let Some(expected_len) = width.checked_mul(height).and_then(|px| px.checked_mul(4)) else {
            return Err("TrayPixmap byte length overflowed");
        };
        if expected_len > MAX_TRAY_PIXMAP_BYTES || self.argb32.len() > MAX_TRAY_PIXMAP_BYTES {
            return Err("TrayPixmap exceeds 256 KiB limit");
        }
        if self.argb32.len() != expected_len {
            return Err("TrayPixmap argb32 length must equal width * height * 4");
        }
        Ok(())
    }
}

/// `org.kde.StatusNotifierItem` `ToolTip` property payload.
#[derive(Debug, Clone, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct TrayToolTip {
    pub icon_name: String,
    pub icon_pixmap: Vec<TrayPixmap>,
    pub title: String,
    pub description: String,
}

/// Snapshot of one remote `org.kde.StatusNotifierItem`.
#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct TrayItemSnapshot {
    pub item_id: u32,
    pub id: String,
    pub category: String,
    pub title: String,
    pub status: String,
    pub icon_name: String,
    pub icon_pixmap: Vec<TrayPixmap>,
    pub attention_icon_name: String,
    pub attention_icon_pixmap: Vec<TrayPixmap>,
    pub overlay_icon_name: String,
    pub overlay_icon_pixmap: Vec<TrayPixmap>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_tip: Option<TrayToolTip>,
    pub item_is_menu: bool,
    pub has_menu: bool,
}

/// One node in a proxied `com.canonical.dbusmenu` layout tree.
#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct TrayMenuItem {
    pub id: i32,
    pub label: String,
    pub enabled: bool,
    pub visible: bool,
    pub item_type: String,
    pub icon_name: String,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "cbor_bytes::opt_menu_icon"
    )]
    pub icon_data: Option<Vec<u8>>,
    pub toggle_type: String,
    pub toggle_state: i32,
    pub children_display: String,
    pub children: Vec<Self>,
}

impl Default for TrayMenuItem {
    fn default() -> Self {
        Self {
            id: 0,
            label: String::new(),
            enabled: true,
            visible: true,
            item_type: String::new(),
            icon_name: String::new(),
            icon_data: None,
            toggle_type: String::new(),
            toggle_state: -1,
            children_display: String::new(),
            children: Vec::new(),
        }
    }
}

/// Snapshot of a remote `com.canonical.dbusmenu` layout tree for one tray item.
#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct TrayMenuSnapshot {
    pub item_id: u32,
    pub revision: u32,
    pub root: TrayMenuItem,
}

/// User interaction invoked on a proxied local `org.kde.StatusNotifierItem`.
#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub enum TrayActionKind {
    Activate { x: i32, y: i32 },
    SecondaryActivate { x: i32, y: i32 },
    ContextMenu { x: i32, y: i32 },
    Scroll { delta: i32, orientation: String },
}

/// User event invoked on a proxied local `com.canonical.dbusmenu` item.
#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct TrayMenuEvent {
    pub item_id: u32,
    pub menu_item_id: i32,
    pub event_id: String,
    pub timestamp: u32,
}

/// Closed enum for `org.gnome.desktop.interface` `font-hinting`.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FontHinting {
    /// Disable font hinting (`"none"` / Fontconfig `hintnone`).
    None,
    /// Slight hinting (`"slight"` / Fontconfig `hintslight`).
    Slight,
    /// Medium hinting (`"medium"` / Fontconfig `hintmedium`).
    Medium,
    /// Full hinting (`"full"` / Fontconfig `hintfull`).
    Full,
}

impl FontHinting {
    /// Parses a portal or Fontconfig hinting string into a closed enum variant.
    pub fn from_portal_str(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "none" | "hintnone" => Some(Self::None),
            "slight" | "hintslight" => Some(Self::Slight),
            "medium" | "hintmedium" => Some(Self::Medium),
            "full" | "hintfull" => Some(Self::Full),
            _ => None,
        }
    }

    /// Returns the canonical `org.gnome.desktop.interface` string value.
    pub const fn as_portal_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Slight => "slight",
            Self::Medium => "medium",
            Self::Full => "full",
        }
    }

    /// Returns the closed Fontconfig `hintstyle` `<const>` name.
    pub const fn as_fontconfig_const(self) -> &'static str {
        match self {
            Self::None => "hintnone",
            Self::Slight => "hintslight",
            Self::Medium => "hintmedium",
            Self::Full => "hintfull",
        }
    }
}

/// Closed enum for `org.gnome.desktop.interface` `font-antialiasing`.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FontAntialiasing {
    /// Disable font antialiasing (`"none"`).
    None,
    /// Grayscale antialiasing (`"grayscale"`).
    Grayscale,
    /// Subpixel RGBA antialiasing (`"rgba"`).
    Rgba,
}

impl FontAntialiasing {
    /// Parses a portal `font-antialiasing` string into a closed enum variant.
    pub fn from_portal_str(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "none" => Some(Self::None),
            "grayscale" => Some(Self::Grayscale),
            "rgba" => Some(Self::Rgba),
            _ => None,
        }
    }

    /// Returns the canonical `org.gnome.desktop.interface` string value.
    pub const fn as_portal_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Grayscale => "grayscale",
            Self::Rgba => "rgba",
        }
    }
}

/// Closed enum for `org.gnome.desktop.interface` `font-rgba-order`.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FontRgbaOrder {
    /// Horizontal RGB subpixel layout (`"rgb"`).
    Rgb,
    /// Horizontal BGR subpixel layout (`"bgr"`).
    Bgr,
    /// Vertical RGB subpixel layout (`"vrgb"`).
    Vrgb,
    /// Vertical BGR subpixel layout (`"vbgr"`).
    Vbgr,
}

impl FontRgbaOrder {
    /// Parses a portal `font-rgba-order` string into a closed enum variant.
    pub fn from_portal_str(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "rgb" => Some(Self::Rgb),
            "bgr" => Some(Self::Bgr),
            "vrgb" => Some(Self::Vrgb),
            "vbgr" => Some(Self::Vbgr),
            _ => None,
        }
    }

    /// Returns the canonical `org.gnome.desktop.interface` string value.
    pub const fn as_portal_str(self) -> &'static str {
        match self {
            Self::Rgb => "rgb",
            Self::Bgr => "bgr",
            Self::Vrgb => "vrgb",
            Self::Vbgr => "vbgr",
        }
    }

    /// Returns the closed Fontconfig `rgba` `<const>` name.
    pub const fn as_fontconfig_const(self) -> &'static str {
        self.as_portal_str()
    }
}

/// Closed enum for synced subpixel LCD filter preference.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FontLcdFilter {
    /// No LCD filter (`"none"` / Fontconfig `lcdnone`).
    None,
    /// Default balanced LCD filter (`"default"` / Fontconfig `lcddefault`).
    Default,
    /// Light LCD filter (`"light"` / Fontconfig `lcdlight`).
    Light,
    /// Legacy intra-pixel LCD filter (`"legacy"` / Fontconfig `lcdlegacy`).
    Legacy,
}

impl FontLcdFilter {
    /// Parses a portal or Fontconfig `lcdfilter` string into a closed enum
    /// variant.
    pub fn from_portal_str(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "none" | "lcdnone" => Some(Self::None),
            "default" | "lcddefault" => Some(Self::Default),
            "light" | "lcdlight" => Some(Self::Light),
            "legacy" | "lcdlegacy" => Some(Self::Legacy),
            _ => None,
        }
    }

    /// Returns the canonical `org.gnome.desktop.interface` `lcdfilter` string.
    pub const fn as_portal_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Default => "default",
            Self::Light => "light",
            Self::Legacy => "legacy",
        }
    }

    /// Returns the closed Fontconfig `lcdfilter` `<const>` name.
    pub const fn as_fontconfig_const(self) -> &'static str {
        match self {
            Self::None => "lcdnone",
            Self::Default => "lcddefault",
            Self::Light => "lcdlight",
            Self::Legacy => "lcdlegacy",
        }
    }
}

/// Returns `true` when `raw` is a safe non-empty portal font description string
/// within [`MAX_PORTAL_STR_LEN`] containing no control characters.
pub fn is_safe_font_name(raw: &str) -> bool {
    !raw.is_empty() && raw.len() <= MAX_PORTAL_STR_LEN && !raw.chars().any(char::is_control)
}

/// Returns `true` when `raw` is a safe non-empty cursor theme identifier
/// within [`MAX_PORTAL_STR_LEN`] containing no path separators, `..`, or
/// control characters.
pub fn is_safe_cursor_theme(raw: &str) -> bool {
    if raw.is_empty() || raw.len() > MAX_PORTAL_STR_LEN {
        return false;
    }
    if raw == "." || raw == ".." || raw.contains("..") {
        return false;
    }
    !raw.chars()
        .any(|ch| ch == '/' || ch == '\\' || ch == ':' || ch.is_control())
}

/// Returns `true` when `raw` is a safe GNOME/desktop window manager
/// `button-layout` value within [`MAX_PORTAL_STR_LEN`].
pub fn is_safe_button_layout(raw: &str) -> bool {
    raw.len() <= MAX_PORTAL_STR_LEN
        && raw
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b',' | b':' | b'_' | b'-'))
}

/// Serializes `f64` fields as exact IEEE-754 `u64` bit patterns on the CBOR
/// wire so values roundtrip bit-for-bit without CBOR float narrowing (`f16`).
mod cbor_f64_bits {
    pub(crate) mod opt_f64 {
        use serde::Deserialize;
        use serde::Deserializer;
        use serde::Serialize;
        use serde::Serializer;

        pub(crate) fn serialize<S: Serializer>(
            val: &Option<f64>,
            serializer: S,
        ) -> Result<S::Ok, S::Error> {
            val.map(f64::to_bits).serialize(serializer)
        }

        pub(crate) fn deserialize<'de, D: Deserializer<'de>>(
            deserializer: D,
        ) -> Result<Option<f64>, D::Error> {
            Option::<u64>::deserialize(deserializer).map(|opt| opt.map(f64::from_bits))
        }
    }

    pub(crate) mod opt_rgb3 {
        use serde::Deserialize;
        use serde::Deserializer;
        use serde::Serialize;
        use serde::Serializer;

        pub(crate) fn serialize<S: Serializer>(
            val: &Option<[f64; 3]>,
            serializer: S,
        ) -> Result<S::Ok, S::Error> {
            val.map(|[r, g, b]| [r.to_bits(), g.to_bits(), b.to_bits()])
                .serialize(serializer)
        }

        pub(crate) fn deserialize<'de, D: Deserializer<'de>>(
            deserializer: D,
        ) -> Result<Option<[f64; 3]>, D::Error> {
            Option::<[u64; 3]>::deserialize(deserializer).map(|opt| {
                opt.map(|[r, g, b]| [f64::from_bits(r), f64::from_bits(g), f64::from_bits(b)])
            })
        }
    }
}

/// Desktop appearance, interface, and font-rendering settings synced via
/// `org.freedesktop.portal.Settings`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct AppearanceSettings {
    /// `org.freedesktop.appearance` `color-scheme`: `0` = no preference,
    /// `1` = prefer dark, `2` = prefer light.
    pub color_scheme: u32,
    /// `org.freedesktop.appearance` `contrast`: `0` = normal, `1` = high.
    pub contrast: u32,
    /// Optional `org.freedesktop.appearance` `accent-color` as sRGB `(r, g, b)`
    /// components in `0.0..=1.0`.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "cbor_f64_bits::opt_rgb3"
    )]
    pub accent_color: Option<[f64; 3]>,
    /// `org.freedesktop.appearance` `reduced-motion`: `0` = no preference,
    /// `1` = reduced motion.
    #[serde(default)]
    pub reduced_motion: u32,
    /// Optional `org.gnome.desktop.interface` `font-name`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub font_name: Option<String>,
    /// Optional `org.gnome.desktop.interface` `text-scaling-factor`
    /// (`0.25..=4.0`).
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "cbor_f64_bits::opt_f64"
    )]
    pub text_scaling_factor: Option<f64>,
    /// Optional `org.gnome.desktop.interface` `cursor-theme`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cursor_theme: Option<String>,
    /// Optional `org.gnome.desktop.interface` `cursor-size` (`1..=256`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cursor_size: Option<i32>,
    /// Optional `org.gnome.desktop.interface` `enable-animations`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enable_animations: Option<bool>,
    /// Optional `org.gnome.desktop.interface` `overlay-scrolling`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub overlay_scrolling: Option<bool>,
    /// Optional `org.gnome.desktop.interface` `font-hinting`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub font_hinting: Option<FontHinting>,
    /// Optional `org.gnome.desktop.interface` `font-antialiasing`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub font_antialiasing: Option<FontAntialiasing>,
    /// Optional `org.gnome.desktop.interface` `font-rgba-order`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub font_rgba_order: Option<FontRgbaOrder>,
    /// Optional `org.gnome.desktop.interface` `lcdfilter`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lcdfilter: Option<FontLcdFilter>,
    /// Optional `org.gnome.desktop.wm.preferences` `button-layout`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub button_layout: Option<String>,
}

impl AppearanceSettings {
    /// Validates all appearance, interface, and font-rendering bounds.
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.color_scheme > 2 {
            return Err("AppearanceSettings color_scheme must be 0, 1, or 2");
        }
        if self.contrast > 1 {
            return Err("AppearanceSettings contrast must be 0 or 1");
        }
        if let Some(rgb) = self.accent_color
            && rgb
                .iter()
                .any(|c| !c.is_finite() || !(0.0..=1.0).contains(c))
        {
            return Err("AppearanceSettings accent_color components must be finite in 0.0..=1.0");
        }
        if self.reduced_motion > 1 {
            return Err("AppearanceSettings reduced_motion must be 0 or 1");
        }
        if let Some(font_name) = &self.font_name
            && !is_safe_font_name(font_name)
        {
            return Err("AppearanceSettings font_name is empty, oversized, or control");
        }
        if let Some(scale) = self.text_scaling_factor
            && (!scale.is_finite()
                || !(MIN_TEXT_SCALING_FACTOR..=MAX_TEXT_SCALING_FACTOR).contains(&scale))
        {
            return Err("AppearanceSettings text_scaling_factor must be finite in 0.25..=4.0");
        }
        if let Some(cursor_theme) = &self.cursor_theme
            && !is_safe_cursor_theme(cursor_theme)
        {
            return Err("AppearanceSettings cursor_theme must be a safe identifier");
        }
        if let Some(cursor_size) = self.cursor_size
            && !(MIN_CURSOR_SIZE..=MAX_CURSOR_SIZE).contains(&cursor_size)
        {
            return Err("AppearanceSettings cursor_size must be in 1..=256");
        }
        if let Some(button_layout) = &self.button_layout
            && !is_safe_button_layout(button_layout)
        {
            return Err("AppearanceSettings button_layout contains invalid characters or length");
        }
        Ok(())
    }
}

/// One framed CBOR message on a `shellfwd` Unix stream connection.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Frame {
    /// Initial client handshake advertising supported capability bits.
    ClientHello { capabilities: u32 },
    /// Server handshake confirming negotiated capability bits.
    ServerHello { capabilities: u32 },
    /// Notification emitted on the remote host to display locally.
    Notify(NotifyRequest),
    /// Remote application requested closing a live notification.
    CloseNotification { remote_id: u32 },
    /// Local notification daemon emitted an `xdg_activation_v1` token before
    /// `ActionInvoked`.
    NotificationActivationToken { remote_id: u32, token: String },
    /// Local user clicked an action button on a forwarded notification.
    ActionInvoked { remote_id: u32, action_key: String },
    /// Local notification closed (expired, dismissed, closed, or undefined).
    NotificationClosed { remote_id: u32, reason: u32 },
    /// Local daemon's `GetCapabilities` list forwarded to `shellfwdd`.
    CapabilitiesUpdate { capabilities: Vec<String> },
    /// New or updated remote `org.kde.StatusNotifierItem` state.
    TrayItemUpsert(TrayItemSnapshot),
    /// Remote `org.kde.StatusNotifierItem` vanished or was evicted.
    TrayItemRemoved { item_id: u32 },
    /// New or updated `com.canonical.dbusmenu` layout for a tray item.
    TrayMenuUpdate(TrayMenuSnapshot),
    /// Local desktop panel called `AboutToShow` on a proxied menu.
    TrayMenuRefreshRequest { item_id: u32, parent_id: i32 },
    /// Local desktop panel called `ProvideXdgActivationToken` ahead of a tray
    /// item interaction.
    TrayProvideActivationToken { item_id: u32, token: String },
    /// Local user activated, context-clicked, or scrolled a proxied tray icon.
    TrayItemAction {
        item_id: u32,
        action: TrayActionKind,
    },
    /// Local user triggered a `com.canonical.dbusmenu.Event` on a menu item.
    TrayMenuEvent(TrayMenuEvent),
    /// Local desktop appearance, interface, and font-rendering settings update.
    ThemeUpdate(AppearanceSettings),
    /// Liveness ping.
    Ping,
    /// Liveness pong.
    Pong,
    /// Fatal protocol or setup error message sent before closing.
    Error(String),
}

fn is_safe_bounded_identifier(raw: &str, max_len: usize) -> bool {
    if raw.is_empty() || raw.len() > max_len {
        return false;
    }
    if raw == "." || raw == ".." || raw.contains("..") {
        return false;
    }
    !raw.chars()
        .any(|ch| ch == '/' || ch == '\\' || ch == ':' || ch.is_control() || ch.is_whitespace())
}

/// Returns `true` when `raw` is a safe icon theme name with no filesystem path
/// separators, URI scheme colons, dot-dot segments, whitespace, or control
/// characters.
pub fn is_safe_icon_name(raw: &str) -> bool {
    is_safe_bounded_identifier(raw, MAX_ICON_NAME_LEN)
}

/// Returns `true` when `raw` is a safe freedesktop desktop-entry or sound-name
/// hint identifier (no path separators, URI schemes, `..`, whitespace, or
/// control characters).
pub fn is_safe_hint_identifier(raw: &str) -> bool {
    is_safe_bounded_identifier(raw, MAX_HINT_STR_LEN)
}

/// Returns `true` when `raw` is a safe, non-empty `xdg_activation_v1` token
/// within [`MAX_ACTIVATION_TOKEN_LEN`] containing no control characters.
pub fn is_safe_activation_token(raw: &str) -> bool {
    !raw.is_empty() && raw.len() <= MAX_ACTIVATION_TOKEN_LEN && !raw.chars().any(char::is_control)
}

/// Sanitizes an error message by removing control characters and truncating
/// safely on a UTF-8 boundary to at most [`MAX_ERROR_MESSAGE_LEN`] bytes.
pub fn sanitize_error_message(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len().min(MAX_ERROR_MESSAGE_LEN));
    for ch in raw.chars() {
        if ch.is_control() {
            if matches!(ch, '\n' | '\r' | '\t') && !out.ends_with(' ') {
                if out.len() + 1 > MAX_ERROR_MESSAGE_LEN {
                    break;
                }
                out.push(' ');
            }
            continue;
        }
        let ch_len = ch.len_utf8();
        if out.len() + ch_len > MAX_ERROR_MESSAGE_LEN {
            break;
        }
        out.push(ch);
    }
    out.trim().to_string()
}

fn validate_hints(hints: &NotificationHints) -> Result<(), &'static str> {
    if let Some(urgency) = hints.urgency
        && urgency > 2
    {
        return Err("NotificationHints urgency must be 0, 1, or 2");
    }
    if let Some(category) = &hints.category
        && category.len() > MAX_HINT_STR_LEN
    {
        return Err("NotificationHints category exceeds length limit");
    }
    if let Some(desktop_entry) = &hints.desktop_entry
        && !is_safe_hint_identifier(desktop_entry)
    {
        return Err("NotificationHints desktop_entry must be a safe identifier");
    }
    if let Some(sound_name) = &hints.sound_name
        && !is_safe_hint_identifier(sound_name)
    {
        return Err("NotificationHints sound_name must be a safe identifier");
    }
    if let Some(image_path) = &hints.image_path
        && !is_safe_icon_name(image_path)
    {
        return Err("NotificationHints image_path must be a safe icon theme name");
    }
    if let Some(image_data) = &hints.image_data {
        image_data.validate()?;
    }
    Ok(())
}

fn validate_tray_pixmap_set(
    pixmaps: &[TrayPixmap],
    total_bytes: &mut usize,
) -> Result<(), &'static str> {
    if pixmaps.len() > MAX_TRAY_PIXMAPS_PER_SET {
        return Err("Tray icon pixmap set exceeds 4-entry limit");
    }
    for pm in pixmaps {
        pm.validate()?;
        *total_bytes = total_bytes
            .checked_add(pm.argb32.len())
            .ok_or("Tray snapshot pixmap byte total overflowed")?;
        if *total_bytes > MAX_TRAY_SNAPSHOT_PIXMAP_BYTES {
            return Err("TrayItemSnapshot cumulative pixmap bytes exceed 1.5 MiB limit");
        }
    }
    Ok(())
}

fn validate_tray_item_snapshot(item: &TrayItemSnapshot) -> Result<(), &'static str> {
    if item.item_id == 0 {
        return Err("TrayItemSnapshot item_id must be non-zero");
    }
    if item.id.len() > MAX_TRAY_ID_LEN {
        return Err("TrayItemSnapshot id exceeds length limit");
    }
    if item.category.len() > MAX_TRAY_CATEGORY_LEN {
        return Err("TrayItemSnapshot category exceeds length limit");
    }
    if item.title.len() > MAX_TRAY_TITLE_LEN {
        return Err("TrayItemSnapshot title exceeds length limit");
    }
    if item.status.len() > MAX_TRAY_STATUS_LEN {
        return Err("TrayItemSnapshot status exceeds length limit");
    }
    if !item.icon_name.is_empty() && !is_safe_icon_name(&item.icon_name) {
        return Err("TrayItemSnapshot icon_name must be empty or a safe icon theme name");
    }
    if !item.attention_icon_name.is_empty() && !is_safe_icon_name(&item.attention_icon_name) {
        return Err("TrayItemSnapshot attention_icon_name must be empty or a safe icon theme name");
    }
    if !item.overlay_icon_name.is_empty() && !is_safe_icon_name(&item.overlay_icon_name) {
        return Err("TrayItemSnapshot overlay_icon_name must be empty or a safe icon theme name");
    }
    let mut total_pixmap_bytes = 0usize;
    validate_tray_pixmap_set(&item.icon_pixmap, &mut total_pixmap_bytes)?;
    validate_tray_pixmap_set(&item.attention_icon_pixmap, &mut total_pixmap_bytes)?;
    validate_tray_pixmap_set(&item.overlay_icon_pixmap, &mut total_pixmap_bytes)?;
    if let Some(tt) = &item.tool_tip {
        if !tt.icon_name.is_empty() && !is_safe_icon_name(&tt.icon_name) {
            return Err("TrayToolTip icon_name must be empty or a safe icon theme name");
        }
        validate_tray_pixmap_set(&tt.icon_pixmap, &mut total_pixmap_bytes)?;
        if tt.title.len() > MAX_TRAY_TOOLTIP_TITLE_LEN {
            return Err("TrayToolTip title exceeds length limit");
        }
        if tt.description.len() > MAX_TRAY_TOOLTIP_DESC_LEN {
            return Err("TrayToolTip description exceeds length limit");
        }
    }
    Ok(())
}

fn validate_tray_menu_tree_from_depth(
    root: &TrayMenuItem,
    start_depth: usize,
) -> Result<(), &'static str> {
    let mut total_nodes = 0usize;
    let mut total_icon_bytes = 0usize;
    #[cfg(not(kani))]
    let mut stack = Vec::with_capacity(MAX_MENU_DEPTH + 2);
    #[cfg(kani)]
    let mut stack = self::kani_proofs::KaniMenuStack::new();
    stack.push((root, start_depth));
    while let Some((node, depth)) = stack.pop() {
        if depth > MAX_MENU_DEPTH {
            return Err("TrayMenuItem tree exceeds maximum depth 8");
        }
        total_nodes += 1;
        if total_nodes > MAX_MENU_ITEMS {
            return Err("TrayMenuItem tree exceeds maximum 256 nodes");
        }
        if node.label.len() > MAX_MENU_LABEL_LEN {
            return Err("TrayMenuItem label exceeds length limit");
        }
        if node.item_type.len() > MAX_MENU_TYPE_LEN {
            return Err("TrayMenuItem item_type exceeds length limit");
        }
        if !node.icon_name.is_empty() && !is_safe_icon_name(&node.icon_name) {
            return Err("TrayMenuItem icon_name must be empty or a safe icon theme name");
        }
        if let Some(icon_data) = &node.icon_data {
            if icon_data.len() > MAX_MENU_ICON_BYTES {
                return Err("TrayMenuItem icon_data exceeds 64 KiB limit");
            }
            total_icon_bytes = total_icon_bytes
                .checked_add(icon_data.len())
                .ok_or("TrayMenuSnapshot icon_data total overflowed")?;
            if total_icon_bytes > MAX_MENU_TOTAL_ICON_BYTES {
                return Err("TrayMenuSnapshot cumulative icon_data exceeds 1 MiB limit");
            }
        }
        if node.toggle_type.len() > MAX_MENU_TYPE_LEN {
            return Err("TrayMenuItem toggle_type exceeds length limit");
        }
        if !(-1..=1).contains(&node.toggle_state) {
            return Err("TrayMenuItem toggle_state must be -1, 0, or 1");
        }
        if node.children_display.len() > MAX_MENU_TYPE_LEN {
            return Err("TrayMenuItem children_display exceeds length limit");
        }
        for child in node.children.iter().rev() {
            stack.push((child, depth + 1));
        }
    }
    Ok(())
}

fn validate_tray_menu_tree(root: &TrayMenuItem) -> Result<(), &'static str> {
    validate_tray_menu_tree_from_depth(root, 0)
}

/// Validates all structural, bounds, and safety invariants on `frame`.
pub fn validate_frame(frame: &Frame) -> Result<(), &'static str> {
    match frame {
        Frame::ClientHello { capabilities: _ }
        | Frame::ServerHello { capabilities: _ }
        | Frame::Ping
        | Frame::Pong => Ok(()),
        Frame::Notify(req) => {
            if req.remote_id == 0 {
                return Err("NotifyRequest remote_id must be non-zero");
            }
            if req.app_name.len() > MAX_APP_NAME_LEN {
                return Err("NotifyRequest app_name exceeds length limit");
            }
            if !req.app_icon.is_empty() && !is_safe_icon_name(&req.app_icon) {
                return Err("NotifyRequest app_icon must be empty or a safe icon theme name");
            }
            if req.summary.len() > MAX_SUMMARY_LEN {
                return Err("NotifyRequest summary exceeds length limit");
            }
            if req.body.len() > MAX_BODY_LEN {
                return Err("NotifyRequest body exceeds length limit");
            }
            if req.actions.len() > MAX_ACTIONS_ENTRIES {
                return Err("NotifyRequest actions exceeds 64-entry limit");
            }
            if !req.actions.len().is_multiple_of(2) {
                return Err("NotifyRequest actions must have even length");
            }
            if req
                .actions
                .iter()
                .any(|entry| entry.len() > MAX_ACTION_STR_LEN)
            {
                return Err("NotifyRequest action entry exceeds length limit");
            }
            validate_hints(&req.hints)
        },
        Frame::CloseNotification { remote_id } => {
            if *remote_id == 0 {
                return Err("CloseNotification remote_id must be non-zero");
            }
            Ok(())
        },
        Frame::NotificationActivationToken { remote_id, token } => {
            if *remote_id == 0 {
                return Err("NotificationActivationToken remote_id must be non-zero");
            }
            if !is_safe_activation_token(token) {
                return Err("NotificationActivationToken token is empty, oversized, or control");
            }
            Ok(())
        },
        Frame::ActionInvoked {
            remote_id,
            action_key,
        } => {
            if *remote_id == 0 {
                return Err("ActionInvoked remote_id must be non-zero");
            }
            if action_key.is_empty() || action_key.len() > MAX_ACTION_STR_LEN {
                return Err("ActionInvoked action_key length out of range");
            }
            Ok(())
        },
        Frame::NotificationClosed {
            remote_id,
            reason: _,
        } => {
            if *remote_id == 0 {
                return Err("NotificationClosed remote_id must be non-zero");
            }
            Ok(())
        },
        Frame::CapabilitiesUpdate { capabilities } => {
            if capabilities.len() > MAX_CAPABILITIES_COUNT {
                return Err("CapabilitiesUpdate exceeds 64 capability entries");
            }
            if capabilities.iter().any(|cap| {
                cap.is_empty()
                    || cap.len() > MAX_CAPABILITY_LEN
                    || cap.chars().any(char::is_control)
            }) {
                return Err("CapabilitiesUpdate contains empty, oversized, or control capability");
            }
            Ok(())
        },
        Frame::TrayItemUpsert(snapshot) => validate_tray_item_snapshot(snapshot),
        Frame::TrayItemRemoved { item_id } => {
            if *item_id == 0 {
                return Err("TrayItemRemoved item_id must be non-zero");
            }
            Ok(())
        },
        Frame::TrayMenuUpdate(menu) => {
            if menu.item_id == 0 {
                return Err("TrayMenuSnapshot item_id must be non-zero");
            }
            validate_tray_menu_tree(&menu.root)
        },
        Frame::TrayMenuRefreshRequest {
            item_id,
            parent_id: _,
        } => {
            if *item_id == 0 {
                return Err("TrayMenuRefreshRequest item_id must be non-zero");
            }
            Ok(())
        },
        Frame::TrayProvideActivationToken { item_id, token } => {
            if *item_id == 0 {
                return Err("TrayProvideActivationToken item_id must be non-zero");
            }
            if !is_safe_activation_token(token) {
                return Err("TrayProvideActivationToken token is empty, oversized, or control");
            }
            Ok(())
        },
        Frame::TrayItemAction { item_id, action } => {
            if *item_id == 0 {
                return Err("TrayItemAction item_id must be non-zero");
            }
            if let TrayActionKind::Scroll {
                delta: _,
                orientation,
            } = action
                && (orientation.is_empty()
                    || orientation.len() > MAX_SCROLL_ORIENTATION_LEN
                    || orientation.chars().any(char::is_control))
            {
                return Err("TrayActionKind::Scroll orientation is empty, oversized, or control");
            }
            Ok(())
        },
        Frame::TrayMenuEvent(event) => {
            if event.item_id == 0 {
                return Err("TrayMenuEvent item_id must be non-zero");
            }
            if event.event_id.is_empty()
                || event.event_id.len() > MAX_MENU_EVENT_ID_LEN
                || event.event_id.chars().any(char::is_control)
            {
                return Err("TrayMenuEvent event_id is empty, oversized, or control");
            }
            Ok(())
        },
        Frame::ThemeUpdate(settings) => settings.validate(),
        Frame::Error(msg) => {
            if msg.len() > MAX_ERROR_MESSAGE_LEN {
                return Err("Error message exceeds 256 bytes");
            }
            Ok(())
        },
    }
}

/// Encodes `frame` onto `out` in `[len: u32 BE][CBOR payload]` format.
pub fn encode_frame(frame: &Frame, out: &mut Vec<u8>) -> Result<(), ProtocolError> {
    let normalized_error;
    let to_encode = match frame {
        Frame::Error(msg) => {
            normalized_error = Frame::Error(sanitize_error_message(msg));
            &normalized_error
        },
        other => other,
    };
    validate_frame(to_encode).map_err(|detail| ProtocolError::InvalidPayload {
        detail: detail.to_string(),
    })?;

    let mut payload = Vec::new();
    ciborium::into_writer(to_encode, &mut payload).map_err(|err| {
        ProtocolError::InvalidPayload {
            detail: format!("CBOR serialization failed: {err}"),
        }
    })?;
    if payload.is_empty() {
        return Err(ProtocolError::InvalidPayload {
            detail: "Encoded CBOR frame payload was empty".to_string(),
        });
    }
    if payload.len() > MAX_FRAME_LEN {
        return Err(ProtocolError::FrameTooLarge { len: payload.len() });
    }
    let len_u32 = u32::try_from(payload.len()).expect("MAX_FRAME_LEN fits in u32");
    out.reserve(FRAME_HEADER_LEN + payload.len());
    out.extend_from_slice(&len_u32.to_be_bytes());
    out.extend_from_slice(&payload);
    Ok(())
}

/// Encodes `frame` into a freshly allocated byte vector.
pub fn encode_frame_vec(frame: &Frame) -> Result<Vec<u8>, ProtocolError> {
    let mut buf = Vec::new();
    encode_frame(frame, &mut buf)?;
    Ok(buf)
}

/// Decodes and validates a single CBOR frame payload slice.
pub fn decode_frame_payload(payload: &[u8]) -> Result<Frame, ProtocolError> {
    if payload.is_empty() {
        return Err(ProtocolError::InvalidPayload {
            detail: "Frame payload must not be empty".to_string(),
        });
    }
    if payload.len() > MAX_FRAME_LEN {
        return Err(ProtocolError::FrameTooLarge { len: payload.len() });
    }
    let mut cursor = payload;
    let mut frame: Frame =
        ciborium::from_reader(&mut cursor).map_err(|err| ProtocolError::InvalidPayload {
            detail: format!("CBOR deserialization failed: {err}"),
        })?;
    if !cursor.is_empty() {
        return Err(ProtocolError::InvalidPayload {
            detail: "Trailing bytes after CBOR frame payload".to_string(),
        });
    }
    if let Frame::Error(msg) = &mut frame {
        *msg = sanitize_error_message(msg);
    }
    validate_frame(&frame).map_err(|detail| ProtocolError::InvalidPayload {
        detail: detail.to_string(),
    })?;
    Ok(frame)
}

/// Writes [`MAGIC_HEADER`] to `writer`.
pub fn write_header<W: Write>(writer: &mut W) -> Result<(), ProtocolError> {
    writer.write_all(MAGIC_HEADER)?;
    Ok(())
}

/// Reads and validates [`MAGIC_HEADER`] from `reader`.
pub fn read_header<R: Read>(reader: &mut R) -> Result<(), ProtocolError> {
    let mut header = [0u8; MAGIC_HEADER.len()];
    reader.read_exact(&mut header)?;
    if &header != MAGIC_HEADER {
        return Err(ProtocolError::InvalidMagic(header));
    }
    Ok(())
}

/// Writes a single encoded [`Frame`] to `writer`.
pub fn write_frame<W: Write>(writer: &mut W, frame: &Frame) -> Result<(), ProtocolError> {
    let encoded = encode_frame_vec(frame)?;
    writer.write_all(&encoded)?;
    Ok(())
}

/// Reads and decodes a single [`Frame`] from a blocking `reader`, enforcing
/// [`MAX_FRAME_LEN`] before allocating the payload buffer.
pub fn read_frame<R: Read>(reader: &mut R) -> Result<Frame, ProtocolError> {
    let mut hdr = [0u8; FRAME_HEADER_LEN];
    reader.read_exact(&mut hdr)?;
    let len = u32::from_be_bytes(hdr) as usize;
    if len == 0 {
        return Err(ProtocolError::InvalidPayload {
            detail: "Frame length prefix must be non-zero".to_string(),
        });
    }
    if len > MAX_FRAME_LEN {
        return Err(ProtocolError::FrameTooLarge { len });
    }
    let mut payload = vec![0u8; len];
    reader.read_exact(&mut payload)?;
    decode_frame_payload(&payload)
}

/// Incremental, non-blocking stream decoder for length-prefixed CBOR [`Frame`]s
/// with a strict upper bound on buffered unconsumed bytes.
#[derive(Debug)]
pub struct FrameDecoder {
    buf: Vec<u8>,
    offset: usize,
    max_buffer_bytes: usize,
}

impl Default for FrameDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl FrameDecoder {
    /// Creates an empty [`FrameDecoder`] bounded by
    /// [`MAX_DECODER_BUFFER_BYTES`].
    pub const fn new() -> Self {
        Self {
            buf: Vec::new(),
            offset: 0,
            max_buffer_bytes: MAX_DECODER_BUFFER_BYTES,
        }
    }

    /// Creates an empty [`FrameDecoder`] with an explicit unconsumed byte cap
    /// (`limit >= FRAME_HEADER_LEN`).
    pub fn with_max_buffer_bytes(limit: usize) -> Self {
        assert!(
            limit >= FRAME_HEADER_LEN,
            "FrameDecoder limit must be at least FRAME_HEADER_LEN",
        );
        Self {
            buf: Vec::new(),
            offset: 0,
            max_buffer_bytes: limit,
        }
    }

    /// Updates the decoder's unconsumed byte cap (for example after promoting a
    /// pending handshake into an active session).
    pub fn set_max_buffer_bytes(&mut self, limit: usize) {
        assert!(
            limit >= FRAME_HEADER_LEN,
            "FrameDecoder limit must be at least FRAME_HEADER_LEN",
        );
        self.max_buffer_bytes = limit;
    }

    /// Appends newly read bytes from a non-blocking stream, returning
    /// [`ProtocolError::BufferLimitExceeded`] if unconsumed buffered bytes
    /// would exceed the configured cap.
    pub fn push_bytes(&mut self, data: &[u8]) -> Result<(), ProtocolError> {
        let new_buffered = self.buffered_len().saturating_add(data.len());
        if new_buffered > self.max_buffer_bytes {
            return Err(ProtocolError::BufferLimitExceeded {
                buffered: new_buffered,
                limit: self.max_buffer_bytes,
            });
        }
        if self.offset > 0 && self.offset == self.buf.len() {
            self.buf.clear();
            self.offset = 0;
        } else if self.offset >= 4096
            || (self.offset > 0
                && self.buf.len().saturating_add(data.len()) > self.max_buffer_bytes)
        {
            self.buf.drain(..self.offset);
            self.offset = 0;
        }
        self.buf.extend_from_slice(data);
        Ok(())
    }

    /// Returns the number of unconsumed buffered bytes.
    pub fn buffered_len(&self) -> usize {
        self.buf.len() - self.offset
    }

    /// Returns `true` when enough bytes are buffered to decode (or reject) the
    /// next frame header/payload without reading more from the socket.
    pub fn has_complete_frame(&self) -> bool {
        let avail = &self.buf[self.offset..];
        if avail.len() < FRAME_HEADER_LEN {
            return false;
        }
        let payload_len = u32::from_be_bytes([avail[0], avail[1], avail[2], avail[3]]) as usize;
        if payload_len == 0 || payload_len > MAX_FRAME_LEN {
            // `next_frame` will immediately return a protocol error.
            return true;
        }
        avail.len() >= FRAME_HEADER_LEN + payload_len
    }

    /// Decodes the next complete frame from the internal buffer, or returns
    /// `Ok(None)` if more bytes are needed. Rejects frames declaring
    /// `len == 0` or `len > MAX_FRAME_LEN` immediately upon seeing the 4-byte
    /// length prefix.
    pub fn next_frame(&mut self) -> Result<Option<Frame>, ProtocolError> {
        let avail = &self.buf[self.offset..];
        if avail.len() < FRAME_HEADER_LEN {
            return Ok(None);
        }
        let payload_len = u32::from_be_bytes([avail[0], avail[1], avail[2], avail[3]]) as usize;
        if payload_len == 0 {
            return Err(ProtocolError::InvalidPayload {
                detail: "Frame length prefix must be non-zero".to_string(),
            });
        }
        if payload_len > MAX_FRAME_LEN {
            return Err(ProtocolError::FrameTooLarge { len: payload_len });
        }
        let total_len = FRAME_HEADER_LEN + payload_len;
        if avail.len() < total_len {
            return Ok(None);
        }
        let frame = decode_frame_payload(&avail[FRAME_HEADER_LEN..total_len])?;
        self.offset += total_len;
        if self.offset == self.buf.len() {
            self.buf.clear();
            self.offset = 0;
            const MAX_RETAINED_DECODER_CAP: usize = 256 * 1024;
            if self.buf.capacity() > MAX_RETAINED_DECODER_CAP {
                self.buf.shrink_to(MAX_RETAINED_DECODER_CAP);
            }
        }
        Ok(Some(frame))
    }
}

fn write_zero_error() -> io::Error {
    io::Error::new(
        io::ErrorKind::WriteZero,
        "Socket write returned zero bytes.",
    )
}

/// Bounded outbound byte queue for non-blocking socket writes.
#[derive(Debug)]
pub struct WriteQueue {
    chunks: VecDeque<Vec<u8>>,
    front_offset: usize,
    queued_bytes: usize,
    max_bytes: usize,
}

impl Default for WriteQueue {
    fn default() -> Self {
        Self::new(MAX_WRITE_QUEUE_BYTES)
    }
}

impl WriteQueue {
    /// Creates an empty [`WriteQueue`] capped at `max_bytes`.
    pub const fn new(max_bytes: usize) -> Self {
        Self {
            chunks: VecDeque::new(),
            front_offset: 0,
            queued_bytes: 0,
            max_bytes,
        }
    }

    /// Returns `true` when no outbound bytes are waiting to be flushed.
    pub const fn is_empty(&self) -> bool {
        self.queued_bytes == 0
    }

    /// Returns the number of queued outbound bytes.
    pub const fn queued_bytes(&self) -> usize {
        self.queued_bytes
    }

    /// Enqueues `bytes` if within the queue cap; returns `false` on overflow.
    pub fn enqueue(&mut self, bytes: Vec<u8>) -> bool {
        if bytes.is_empty() {
            return true;
        }
        if self.queued_bytes.saturating_add(bytes.len()) > self.max_bytes {
            return false;
        }
        self.queued_bytes += bytes.len();
        self.chunks.push_back(bytes);
        true
    }

    /// Encodes and enqueues `frame`; returns `false` if the queue is full.
    pub fn enqueue_frame(&mut self, frame: &Frame) -> Result<bool, ProtocolError> {
        let encoded = encode_frame_vec(frame)?;
        Ok(self.enqueue(encoded))
    }

    /// Writes as many queued bytes as possible to a non-blocking `writer`,
    /// stopping cleanly on `WouldBlock`.
    pub fn flush_to<W: Write>(&mut self, writer: &mut W) -> io::Result<()> {
        while let Some(front) = self.chunks.front() {
            let remaining = &front[self.front_offset..];
            match writer.write(remaining) {
                Ok(0) => return Err(write_zero_error()),
                Ok(written) => {
                    self.front_offset += written;
                    self.queued_bytes -= written;
                    if self.front_offset == front.len() {
                        self.chunks.pop_front();
                        self.front_offset = 0;
                    }
                },
                Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => break,
                Err(err) => return Err(err),
            }
        }
        Ok(())
    }
}

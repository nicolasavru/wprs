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

use std::collections::VecDeque;
use std::error::Error;
use std::fmt;
use std::io;
use std::io::Read;
use std::io::Write;

use serde::Deserialize;
use serde::Serialize;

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
    use serde::Serializer;
    use serde::de;

    use crate::protocol::MAX_IMAGE_BYTES;

    pub(super) fn serialize<S: Serializer>(bytes: &[u8], serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_bytes(bytes)
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Vec<u8>, D::Error> {
        struct BoundedBytesVisitor;

        impl de::Visitor<'_> for BoundedBytesVisitor {
            type Value = Vec<u8>;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(
                    formatter,
                    "a CBOR byte string of at most {MAX_IMAGE_BYTES} bytes"
                )
            }

            fn visit_bytes<E: de::Error>(self, value: &[u8]) -> Result<Self::Value, E> {
                if value.len() > MAX_IMAGE_BYTES {
                    return Err(E::custom(format!(
                        "image byte buffer length {} exceeds {MAX_IMAGE_BYTES} bytes",
                        value.len(),
                    )));
                }
                Ok(value.to_vec())
            }

            fn visit_byte_buf<E: de::Error>(self, value: Vec<u8>) -> Result<Self::Value, E> {
                if value.len() > MAX_IMAGE_BYTES {
                    return Err(E::custom(format!(
                        "image byte buffer length {} exceeds {MAX_IMAGE_BYTES} bytes",
                        value.len(),
                    )));
                }
                Ok(value)
            }
        }

        deserializer.deserialize_byte_buf(BoundedBytesVisitor)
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

/// One framed CBOR message on a `shellfwd` Unix stream connection.
#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub enum Frame {
    /// Initial client handshake advertising supported capability bits.
    ClientHello { capabilities: u32 },
    /// Server handshake confirming negotiated capability bits.
    ServerHello { capabilities: u32 },
    /// Notification emitted on the remote host to display locally.
    Notify(NotifyRequest),
    /// Remote application requested closing a live notification.
    CloseNotification { remote_id: u32 },
    /// Local user clicked an action button on a forwarded notification.
    ActionInvoked { remote_id: u32, action_key: String },
    /// Local notification closed (expired, dismissed, closed, or undefined).
    NotificationClosed { remote_id: u32, reason: u32 },
    /// Local daemon's `GetCapabilities` list forwarded to `shellfwdd`.
    CapabilitiesUpdate { capabilities: Vec<String> },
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
                Ok(0) => {
                    return Err(io::Error::new(
                        io::ErrorKind::WriteZero,
                        "Socket write returned zero bytes.",
                    ));
                },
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

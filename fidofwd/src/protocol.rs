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

//! Versioned, strictly bounded binary wire protocol between `fidofwd` and
//! `fidofwdd` over Unix stream sockets.

#![forbid(unsafe_code)]

#[cfg(not(kani))]
use std::collections::VecDeque;
use std::error::Error;
use std::fmt;
use std::io;
use std::io::Read;
use std::io::Write;
use std::str;

#[cfg(kani)]
use self::kani_proofs::KaniChunkQueue as VecDeque;

#[cfg(kani)]
#[path = "protocol_kani.rs"]
mod kani_proofs;

#[cfg(test)]
#[path = "protocol_tests.rs"]
mod tests;

/// Stream handshake header: 7-byte ASCII magic plus protocol version `1`.
pub const MAGIC_HEADER: &[u8; 8] = b"FIDOFWD\x01";

/// Fixed length in bytes of a CTAPHID / FIDO HID IN or OUT report.
pub const HID_REPORT_LEN: usize = 64;

/// Frame header length: `[kind: u8][len: u16 BE]`.
pub const FRAME_HEADER_LEN: usize = 3;

/// Hard upper bound on any wire frame payload in bytes.
pub const MAX_PAYLOAD_LEN: usize = 256;

/// Maximum wire size of a single encoded frame in bytes (`3 + 256`).
pub const MAX_FRAME_WIRE_LEN: usize = FRAME_HEADER_LEN + MAX_PAYLOAD_LEN;

/// Hard upper bound on unconsumed bytes buffered inside [`FrameDecoder`].
///
/// Prevents a peer streaming bytes continuously without pausing from OOMing
/// `fidofwdd` or `fidofwd`.
pub const MAX_DECODER_BUFFER_BYTES: usize = 8 * 1024;

/// Hard upper bound on sanitized ASCII product labels sent in [`Frame::Hello`].
pub const MAX_PRODUCT_LABEL_LEN: usize = 64;

/// Hard upper bound on error strings sent in [`Frame::Error`].
pub const MAX_ERROR_MESSAGE_LEN: usize = 256;

/// Upper bound on queued outbound bytes per non-blocking socket connection.
pub const MAX_WRITE_QUEUE_BYTES: usize = 64 * 1024;

const KIND_HELLO: u8 = 0x01;
const KIND_DEVICE_READY: u8 = 0x02;
const KIND_ERROR: u8 = 0x03;
const KIND_HID_OUT: u8 = 0x04;
const KIND_HID_IN: u8 = 0x05;
const KIND_PING: u8 = 0x06;
const KIND_PONG: u8 = 0x07;

const HELLO_FLAG_HAS_VID_PID: u8 = 0x01;
const HELLO_FIXED_PREFIX_LEN: usize = 6; // flags(1) + vid(2) + pid(2) + label_len(1)

/// Error returned while encoding, decoding, or exchanging `fidofwd` frames.
#[derive(Debug)]
pub enum ProtocolError {
    /// Underlying I/O error.
    Io(io::Error),
    /// Peer closed the stream before completing the header or frame.
    UnexpectedEof,
    /// Handshake magic or protocol version did not match [`MAGIC_HEADER`].
    InvalidMagic([u8; 8]),
    /// Frame carried an unrecognized kind tag.
    UnknownFrameKind(u8),
    /// Frame header declared a payload larger than [`MAX_PAYLOAD_LEN`].
    PayloadTooLarge { kind: u8, len: usize },
    /// Frame payload violated structural or validation constraints.
    InvalidPayload { kind: u8, detail: &'static str },
    /// Inbound socket bytes exceeded [`MAX_DECODER_BUFFER_BYTES`].
    BufferOverflow {
        buffered: usize,
        incoming: usize,
        max: usize,
    },
}

impl fmt::Display for ProtocolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "Protocol I/O error: {err}."),
            Self::UnexpectedEof => write!(f, "Peer closed connection unexpectedly."),
            Self::InvalidMagic(got) => {
                write!(f, "Invalid fidofwd protocol header: {got:02x?}.")
            },
            Self::UnknownFrameKind(kind) => {
                write!(f, "Unknown fidofwd frame kind 0x{kind:02x}.")
            },
            Self::PayloadTooLarge { kind, len } => {
                write!(
                    f,
                    "Frame kind 0x{kind:02x} payload length {len} exceeds limit {MAX_PAYLOAD_LEN}.",
                )
            },
            Self::InvalidPayload { kind, detail } => {
                write!(f, "Invalid payload for frame kind 0x{kind:02x}: {detail}.")
            },
            Self::BufferOverflow {
                buffered,
                incoming,
                max,
            } => {
                write!(
                    f,
                    "Inbound frame buffer overflow: {buffered} buffered + {incoming} incoming exceeds limit {max}.",
                )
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
            | Self::UnknownFrameKind(_)
            | Self::PayloadTooLarge { .. }
            | Self::InvalidPayload { .. }
            | Self::BufferOverflow { .. } => None,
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

/// Optional metadata sent by `fidofwd` in [`Frame::Hello`].
///
/// The HID report descriptor is deliberately excluded from this wire message;
/// `fidofwdd` always instantiates its own hardcoded FIDO-only descriptor.
#[derive(Debug, Clone, Default, Eq, PartialEq)]
pub struct HelloMetadata {
    /// Sanitized printable ASCII product label (`<= 64` bytes, may be empty).
    pub product_label: String,
    /// Optional USB vendor and product IDs `(vid, pid)` for display metadata.
    pub vid_pid: Option<(u16, u16)>,
}

impl HelloMetadata {
    /// Constructs metadata with a sanitized product label and optional VID/PID.
    pub fn new(raw_product_label: Option<&str>, vid_pid: Option<(u16, u16)>) -> Self {
        Self {
            product_label: raw_product_label
                .map(sanitize_product_label)
                .unwrap_or_default(),
            vid_pid,
        }
    }
}

/// One framed message on a `fidofwd` Unix stream connection.
#[derive(Debug, Clone, Eq, PartialEq)]
pub enum Frame {
    /// Initial client handshake with optional display metadata.
    Hello(HelloMetadata),
    /// Server confirmation that the virtual FIDO HID device is ready.
    DeviceReady,
    /// Fatal protocol or setup error message sent before closing.
    Error(String),
    /// 64-byte HID OUT report from remote `/dev/uhid` to the local security key.
    HidOut([u8; HID_REPORT_LEN]),
    /// 64-byte HID IN report from the local security key to remote `/dev/uhid`.
    HidIn([u8; HID_REPORT_LEN]),
    /// Liveness ping.
    Ping,
    /// Liveness pong.
    Pong,
}

/// Sanitizes an arbitrary product string to printable ASCII (`0x20..=0x7E`),
/// collapsing whitespace runs and capping length at [`MAX_PRODUCT_LABEL_LEN`].
pub fn sanitize_product_label(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len().min(MAX_PRODUCT_LABEL_LEN));
    let mut prev_space = true;
    for ch in raw.chars() {
        let byte = ch as u32;
        if !(0x20..=0x7E).contains(&byte) {
            continue;
        }
        if ch == ' ' {
            if prev_space {
                continue;
            }
            prev_space = true;
        } else {
            prev_space = false;
        }
        if out.len() >= MAX_PRODUCT_LABEL_LEN {
            break;
        }
        out.push(ch);
    }
    while out.ends_with(' ') {
        out.pop();
    }
    out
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

fn is_valid_product_label_bytes(bytes: &[u8]) -> bool {
    bytes.len() <= MAX_PRODUCT_LABEL_LEN && bytes.iter().all(|&b| (0x20..=0x7E).contains(&b))
}

/// Encodes `frame` onto `out` in `[kind: u8][len: u16 BE][payload]` format.
pub fn encode_frame(frame: &Frame, out: &mut Vec<u8>) -> Result<(), ProtocolError> {
    match frame {
        Frame::Hello(meta) => {
            let label = sanitize_product_label(&meta.product_label);
            let label_bytes = label.as_bytes();
            let payload_len = HELLO_FIXED_PREFIX_LEN + label_bytes.len();
            assert!(
                payload_len <= MAX_PAYLOAD_LEN,
                "Hello payload length {payload_len} exceeds MAX_PAYLOAD_LEN"
            );
            let (flags, vid, pid) = match meta.vid_pid {
                Some((vid, pid)) => (HELLO_FLAG_HAS_VID_PID, vid, pid),
                None => (0, 0, 0),
            };
            out.reserve(FRAME_HEADER_LEN + payload_len);
            out.push(KIND_HELLO);
            out.extend_from_slice(&(payload_len as u16).to_be_bytes());
            out.push(flags);
            out.extend_from_slice(&vid.to_be_bytes());
            out.extend_from_slice(&pid.to_be_bytes());
            out.push(label_bytes.len() as u8);
            out.extend_from_slice(label_bytes);
        },
        Frame::DeviceReady => {
            out.extend_from_slice(&[KIND_DEVICE_READY, 0, 0]);
        },
        Frame::Error(msg) => {
            let sanitized = sanitize_error_message(msg);
            let bytes = sanitized.as_bytes();
            assert!(
                bytes.len() <= MAX_PAYLOAD_LEN,
                "Error payload length {} exceeds MAX_PAYLOAD_LEN",
                bytes.len()
            );
            out.reserve(FRAME_HEADER_LEN + bytes.len());
            out.push(KIND_ERROR);
            out.extend_from_slice(&(bytes.len() as u16).to_be_bytes());
            out.extend_from_slice(bytes);
        },
        Frame::HidOut(report) => {
            out.reserve(FRAME_HEADER_LEN + HID_REPORT_LEN);
            out.push(KIND_HID_OUT);
            out.extend_from_slice(&(HID_REPORT_LEN as u16).to_be_bytes());
            out.extend_from_slice(report);
        },
        Frame::HidIn(report) => {
            out.reserve(FRAME_HEADER_LEN + HID_REPORT_LEN);
            out.push(KIND_HID_IN);
            out.extend_from_slice(&(HID_REPORT_LEN as u16).to_be_bytes());
            out.extend_from_slice(report);
        },
        Frame::Ping => {
            out.extend_from_slice(&[KIND_PING, 0, 0]);
        },
        Frame::Pong => {
            out.extend_from_slice(&[KIND_PONG, 0, 0]);
        },
    }
    Ok(())
}

/// Encodes `frame` into a freshly allocated byte vector.
pub fn encode_frame_vec(frame: &Frame) -> Result<Vec<u8>, ProtocolError> {
    let mut buf = Vec::new();
    encode_frame(frame, &mut buf)?;
    Ok(buf)
}

/// Decodes a validated `(kind, payload)` pair into a typed [`Frame`].
pub fn decode_frame_payload(kind: u8, payload: &[u8]) -> Result<Frame, ProtocolError> {
    if payload.len() > MAX_PAYLOAD_LEN {
        return Err(ProtocolError::PayloadTooLarge {
            kind,
            len: payload.len(),
        });
    }
    match kind {
        KIND_HELLO => {
            if payload.len() < HELLO_FIXED_PREFIX_LEN {
                return Err(ProtocolError::InvalidPayload {
                    kind,
                    detail: "Hello payload shorter than fixed prefix",
                });
            }
            let flags = payload[0];
            if flags & !HELLO_FLAG_HAS_VID_PID != 0 {
                return Err(ProtocolError::InvalidPayload {
                    kind,
                    detail: "Hello payload has unknown flags",
                });
            }
            let vid = u16::from_be_bytes([payload[1], payload[2]]);
            let pid = u16::from_be_bytes([payload[3], payload[4]]);
            let label_len = usize::from(payload[5]);
            if label_len > MAX_PRODUCT_LABEL_LEN {
                return Err(ProtocolError::InvalidPayload {
                    kind,
                    detail: "Hello product label exceeds 64 bytes",
                });
            }
            if payload.len() != HELLO_FIXED_PREFIX_LEN + label_len {
                return Err(ProtocolError::InvalidPayload {
                    kind,
                    detail: "Hello payload length mismatch",
                });
            }
            let label_bytes = &payload[HELLO_FIXED_PREFIX_LEN..];
            if !is_valid_product_label_bytes(label_bytes) {
                return Err(ProtocolError::InvalidPayload {
                    kind,
                    detail: "Hello product label contains non-printable ASCII bytes",
                });
            }
            let label = str::from_utf8(label_bytes)
                .expect("validated printable ASCII is always valid UTF-8")
                .to_string();
            let vid_pid = if flags & HELLO_FLAG_HAS_VID_PID != 0 {
                Some((vid, pid))
            } else {
                None
            };
            Ok(Frame::Hello(HelloMetadata {
                product_label: label,
                vid_pid,
            }))
        },
        KIND_DEVICE_READY => {
            if !payload.is_empty() {
                return Err(ProtocolError::InvalidPayload {
                    kind,
                    detail: "DeviceReady must have empty payload",
                });
            }
            Ok(Frame::DeviceReady)
        },
        KIND_ERROR => {
            let msg = str::from_utf8(payload).map_err(|_| ProtocolError::InvalidPayload {
                kind,
                detail: "Error payload is not valid UTF-8",
            })?;
            Ok(Frame::Error(sanitize_error_message(msg)))
        },
        KIND_HID_OUT => {
            let report: [u8; HID_REPORT_LEN] =
                payload
                    .try_into()
                    .map_err(|_| ProtocolError::InvalidPayload {
                        kind,
                        detail: "HidOut payload must be exactly 64 bytes",
                    })?;
            Ok(Frame::HidOut(report))
        },
        KIND_HID_IN => {
            let report: [u8; HID_REPORT_LEN] =
                payload
                    .try_into()
                    .map_err(|_| ProtocolError::InvalidPayload {
                        kind,
                        detail: "HidIn payload must be exactly 64 bytes",
                    })?;
            Ok(Frame::HidIn(report))
        },
        KIND_PING => {
            if !payload.is_empty() {
                return Err(ProtocolError::InvalidPayload {
                    kind,
                    detail: "Ping must have empty payload",
                });
            }
            Ok(Frame::Ping)
        },
        KIND_PONG => {
            if !payload.is_empty() {
                return Err(ProtocolError::InvalidPayload {
                    kind,
                    detail: "Pong must have empty payload",
                });
            }
            Ok(Frame::Pong)
        },
        other => Err(ProtocolError::UnknownFrameKind(other)),
    }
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

/// Reads and decodes a single [`Frame`] from a blocking `reader`.
pub fn read_frame<R: Read>(reader: &mut R) -> Result<Frame, ProtocolError> {
    let mut hdr = [0u8; FRAME_HEADER_LEN];
    reader.read_exact(&mut hdr)?;
    let kind = hdr[0];
    let len = usize::from(u16::from_be_bytes([hdr[1], hdr[2]]));
    if len > MAX_PAYLOAD_LEN {
        return Err(ProtocolError::PayloadTooLarge { kind, len });
    }
    let mut payload = [0u8; MAX_PAYLOAD_LEN];
    reader.read_exact(&mut payload[..len])?;
    decode_frame_payload(kind, &payload[..len])
}

/// Incremental, non-blocking stream decoder for length-prefixed [`Frame`]s.
#[derive(Debug, Default)]
pub struct FrameDecoder {
    buf: Vec<u8>,
    offset: usize,
}

impl FrameDecoder {
    /// Creates an empty [`FrameDecoder`].
    pub const fn new() -> Self {
        Self {
            buf: Vec::new(),
            offset: 0,
        }
    }

    /// Appends newly read bytes from a non-blocking stream, failing with
    /// [`ProtocolError::BufferOverflow`] if the unconsumed byte count would
    /// exceed [`MAX_DECODER_BUFFER_BYTES`].
    pub fn push_bytes(&mut self, data: &[u8]) -> Result<(), ProtocolError> {
        if self.offset > 0
            && (self.offset == self.buf.len()
                || self.offset >= 4096
                || self.buf.len().saturating_add(data.len()) > MAX_DECODER_BUFFER_BYTES)
        {
            self.buf.drain(..self.offset);
            self.offset = 0;
        }
        let buffered = self.buffered_len();
        if buffered.saturating_add(data.len()) > MAX_DECODER_BUFFER_BYTES {
            return Err(ProtocolError::BufferOverflow {
                buffered,
                incoming: data.len(),
                max: MAX_DECODER_BUFFER_BYTES,
            });
        }
        self.buf.extend_from_slice(data);
        Ok(())
    }

    /// Returns the number of unconsumed buffered bytes.
    pub fn buffered_len(&self) -> usize {
        self.buf.len() - self.offset
    }

    /// Returns how many additional bytes [`Self::push_bytes`] can accept before
    /// hitting [`MAX_DECODER_BUFFER_BYTES`].
    pub fn remaining_capacity(&self) -> usize {
        MAX_DECODER_BUFFER_BYTES.saturating_sub(self.buffered_len())
    }

    /// Returns `true` when the internal buffer already holds a complete wire
    /// frame (or an invalid oversized header ready to fail in
    /// [`Self::next_frame`]).
    pub fn has_complete_frame(&self) -> bool {
        let avail = &self.buf[self.offset..];
        if avail.len() < FRAME_HEADER_LEN {
            return false;
        }
        let payload_len = usize::from(u16::from_be_bytes([avail[1], avail[2]]));
        if payload_len > MAX_PAYLOAD_LEN {
            return true;
        }
        avail.len() >= FRAME_HEADER_LEN + payload_len
    }

    /// Decodes the next complete frame from the internal buffer, or returns
    /// `Ok(None)` if more bytes are needed.
    pub fn next_frame(&mut self) -> Result<Option<Frame>, ProtocolError> {
        let avail = &self.buf[self.offset..];
        if avail.len() < FRAME_HEADER_LEN {
            return Ok(None);
        }
        let kind = avail[0];
        let payload_len = usize::from(u16::from_be_bytes([avail[1], avail[2]]));
        if payload_len > MAX_PAYLOAD_LEN {
            return Err(ProtocolError::PayloadTooLarge {
                kind,
                len: payload_len,
            });
        }
        let total_len = FRAME_HEADER_LEN + payload_len;
        if avail.len() < total_len {
            return Ok(None);
        }
        let frame = decode_frame_payload(kind, &avail[FRAME_HEADER_LEN..total_len])?;
        self.offset += total_len;
        if self.offset == self.buf.len() {
            self.buf.clear();
            self.offset = 0;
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

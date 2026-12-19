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

//! Incremental, chunk-boundary-agnostic `wprs-protocol` wire codec for WASM.
//!
//! Browsers deliver WebSocket and WebTransport frames in arbitrary byte chunks
//! rather than blocking `std::io::Read` calls. [`WireReader`] buffers incoming
//! bytes up to [`MAX_WIRE_BUFFER_BYTES`] and parses complete `ServerHandshake`,
//! `MessageType::Object`, `MessageType::RawBuffer` (including mid-frame
//! `TileStreamMarker::InterleavedObject` and `TileStreamMarker::Displaced`),
//! `MessageType::VideoFrame`, and `MessageType::Displaced` items using O(1)
//! length-peek helpers from `wprs-protocol` and `speshka` without duplicating
//! wire parsers or stalling on partial chunks.

use std::collections::VecDeque;

use anyhow::Context;
use anyhow::Result;
use anyhow::bail;
use rkyv::util::AlignedVec;
use speshka::format::BufferFormat;
use speshka::format::CompressedTile;
use speshka::format::Framed;
use speshka::format::MAX_INTERLEAVED_OBJECTS_PER_RAW_BUFFER;
use speshka::format::RawBufferHeader;
use speshka::format::TileRect;
use speshka::format::TileStreamMarker;
use speshka::format::peek_compressed_tile_len;
use speshka::format::peek_raw_buffer_header_len;
use speshka::format::validate_raw_buffer_header;
use wprs_protocol::serialization::ClientHandshake;
use wprs_protocol::serialization::Event;
use wprs_protocol::serialization::MessageType;
use wprs_protocol::serialization::Request;
use wprs_protocol::serialization::ServerHandshake;
use wprs_protocol::serialization::VideoFrame;
use wprs_protocol::serialization::deserialize_object;
use wprs_protocol::serialization::framing::MAX_VIDEO_FRAME_PAYLOAD_BYTES;
use wprs_protocol::serialization::framing::ObjectCompressor;
use wprs_protocol::serialization::framing::ObjectDecompressor;
use wprs_protocol::serialization::framing::VIDEO_FRAME_HEADER_LEN;
use wprs_protocol::serialization::framing::peek_object_payload_len;
use wprs_protocol::serialization::serialize_object_into;

/// Hard upper bound on buffered incoming wire bytes (`32 MiB`) so a malformed
/// or hostile stream cannot exhaust WASM linear memory.
pub const MAX_WIRE_BUFFER_BYTES: usize = 32 * 1024 * 1024;

/// High-water capacity cap retained by [`WireReader::buf`] once drained
/// (`1 MiB`) so large transient video/clipboard spikes do not pin WASM RAM.
const MAX_RETAINED_WIRE_BUFFER_BYTES: usize = 1024 * 1024;

/// Maximum total queued bytes across chunked bulk outbound frames (`16 MiB`).
pub const MAX_BULK_OUTBOUND_BYTES: usize = 16 * 1024 * 1024;

/// Maximum unconsumed prefix retained before compacting [`WireReader::buf`].
const COMPACT_THRESHOLD_BYTES: usize = 64 * 1024;

/// Maximum server handshake wire size (`8 + 256 + 1 = 265` bytes, bounded at `512`).
const MAX_SERVER_HANDSHAKE_LEN: usize = 512;

/// Maximum number of tiles batched into one [`WireItem::RawBufferTileChunk`]
/// so Web Workers receive fine-grained streaming chunks (`27.1`) without
/// excessive JS bridge round-trips on large frames.
pub const MAX_STREAMING_CHUNK_TILES: usize = 16;

/// Parsed item emitted by [`WireReader::next_item`].
#[derive(Debug)]
pub enum WireItem {
    Handshake(ServerHandshake),
    Request(Request),
    /// Start of a `RawBuffer` frame with its validated header. Followed by
    /// zero or more [`WireItem::RawBufferTileChunk`] (and optional interleaved
    /// [`WireItem::Request`]) items, terminated by [`WireItem::RawBufferEnd`]
    /// (or [`WireItem::Displaced`]).
    RawBufferStart(RawBufferHeader),
    /// Incremental chunk of compressed tiles parsed from the active `RawBuffer`
    /// stream without buffering the entire frame (`27.1`).
    RawBufferTileChunk(Vec<CompressedTile>),
    /// End of the active `RawBuffer` tile stream.
    RawBufferEnd,
    VideoFrame(VideoFrame),
    Displaced,
}

#[derive(Debug)]
struct ActiveRawBuffer {
    tile_rects: Vec<TileRect>,
    received_tiles: usize,
    has_alpha: bool,
    interleaved_objects: usize,
}

#[derive(Debug)]
enum ReaderState {
    AwaitingHandshake,
    Idle,
    ReadingObject,
    ReadingRawBufferHeader,
    ReadingRawBufferTiles(Box<ActiveRawBuffer>),
    ReadingVideoFrame,
}

/// Checks whether a complete `ServerHandshake` is available at `avail[0..]`.
fn peek_server_handshake_len(avail: &[u8]) -> Result<Option<usize>> {
    // Wire layout: 4-byte magic | 1-byte proto_ver | 1-byte status |
    // u16 BE version_len | version_len bytes | 1-byte server_flags.
    if avail.len() < 8 {
        return Ok(None);
    }
    let version_len = u16::from_be_bytes([avail[6], avail[7]]) as usize;
    let total = 8usize
        .checked_add(version_len)
        .and_then(|v| v.checked_add(1))
        .context("ServerHandshake length overflow.")?;
    if total > MAX_SERVER_HANDSHAKE_LEN {
        bail!("ServerHandshake length {total} exceeds limit {MAX_SERVER_HANDSHAKE_LEN}.");
    }
    Ok((avail.len() >= total).then_some(total))
}

/// Checks whether a complete `VideoFrame` is available at `avail[0..]`.
fn peek_video_frame_len(avail: &[u8]) -> Result<Option<usize>> {
    if avail.len() < VIDEO_FRAME_HEADER_LEN {
        return Ok(None);
    }
    let len_off = VIDEO_FRAME_HEADER_LEN - 4;
    let payload_len = u32::from_be_bytes([
        avail[len_off],
        avail[len_off + 1],
        avail[len_off + 2],
        avail[len_off + 3],
    ]) as usize;
    if payload_len == 0 || payload_len > MAX_VIDEO_FRAME_PAYLOAD_BYTES {
        bail!(
            "Invalid VideoFrame payload length {payload_len}: expected 1..={MAX_VIDEO_FRAME_PAYLOAD_BYTES}."
        );
    }
    let total = VIDEO_FRAME_HEADER_LEN
        .checked_add(payload_len)
        .context("VideoFrame length overflow.")?;
    Ok((avail.len() >= total).then_some(total))
}

/// Incremental non-blocking `wprs-protocol` frame reader.
pub struct WireReader {
    buf: Vec<u8>,
    pos: usize,
    max_buffer_bytes: usize,
    object_only: bool,
    state: ReaderState,
    object_decompressor: ObjectDecompressor,
}

impl WireReader {
    pub fn new() -> Result<Self> {
        Self::with_max_buffer_bytes(MAX_WIRE_BUFFER_BYTES)
    }

    /// Creates an object-only lane reader (starting in `Idle`, without a wire
    /// handshake) for WebTransport `Interactive` and `Bulk` streams (`20.8.A`).
    pub fn new_object_lane() -> Result<Self> {
        Ok(Self {
            buf: Vec::with_capacity(4096),
            pos: 0,
            max_buffer_bytes: MAX_WIRE_BUFFER_BYTES,
            object_only: true,
            state: ReaderState::Idle,
            object_decompressor: ObjectDecompressor::new()?,
        })
    }

    /// Creates a wire reader with a custom buffered-byte ceiling.
    pub fn with_max_buffer_bytes(max_buffer_bytes: usize) -> Result<Self> {
        Ok(Self {
            buf: Vec::with_capacity(64 * 1024),
            pos: 0,
            max_buffer_bytes,
            object_only: false,
            state: ReaderState::AwaitingHandshake,
            object_decompressor: ObjectDecompressor::new()?,
        })
    }

    /// Resets the wire parser back to its initial state for a fresh display
    /// transport connection.
    pub fn reset(&mut self) {
        self.buf.clear();
        self.pos = 0;
        if self.buf.capacity() > MAX_RETAINED_WIRE_BUFFER_BYTES {
            let cap = if self.object_only { 4096 } else { 64 * 1024 };
            self.buf = Vec::with_capacity(cap);
        }
        self.state = if self.object_only {
            ReaderState::Idle
        } else {
            ReaderState::AwaitingHandshake
        };
    }

    /// Appends raw incoming transport bytes into the internal receive buffer,
    /// enforcing [`MAX_WIRE_BUFFER_BYTES`].
    pub fn push_bytes(&mut self, data: &[u8]) -> Result<()> {
        let unread = self.buffered_len();
        let new_unread = unread
            .checked_add(data.len())
            .context("WireReader buffer length overflow.")?;
        if new_unread > self.max_buffer_bytes {
            bail!(
                "WireReader buffered length {new_unread} exceeds limit {}.",
                self.max_buffer_bytes
            );
        }
        if self.pos > 0 && self.pos + unread + data.len() > self.buf.capacity() {
            self.compact();
        }
        self.buf.extend_from_slice(data);
        Ok(())
    }

    /// Returns the number of unparsed bytes currently buffered.
    #[inline]
    pub fn buffered_len(&self) -> usize {
        self.buf.len() - self.pos
    }

    #[inline]
    fn available(&self) -> &[u8] {
        &self.buf[self.pos..]
    }

    #[inline]
    fn consume(&mut self, n: usize) {
        self.pos += n;
        if self.pos == self.buf.len() {
            self.buf.clear();
            self.pos = 0;
            if self.buf.capacity() > MAX_RETAINED_WIRE_BUFFER_BYTES {
                self.buf = Vec::with_capacity(64 * 1024);
            }
        } else if self.pos >= COMPACT_THRESHOLD_BYTES && self.pos * 2 >= self.buf.len() {
            self.compact();
        }
    }

    fn compact(&mut self) {
        if self.pos == 0 {
            return;
        }
        let rem = self.buf.len() - self.pos;
        self.buf.copy_within(self.pos.., 0);
        self.buf.truncate(rem);
        self.pos = 0;
    }

    /// Attempts to decode the next complete [`WireItem`] from buffered bytes.
    ///
    /// Returns `Ok(None)` when more bytes are needed from the transport.
    pub fn next_item(&mut self) -> Result<Option<WireItem>> {
        loop {
            match &mut self.state {
                ReaderState::AwaitingHandshake => {
                    let Some(total) = peek_server_handshake_len(self.available())? else {
                        return Ok(None);
                    };
                    let mut cur = &self.available()[..total];
                    let hs = ServerHandshake::read_from(&mut cur)?;
                    if !cur.is_empty() {
                        bail!("Trailing {} bytes in ServerHandshake.", cur.len());
                    }
                    self.consume(total);
                    self.state = ReaderState::Idle;
                    return Ok(Some(WireItem::Handshake(hs)));
                },
                ReaderState::Idle => {
                    let avail = self.available();
                    if avail.is_empty() {
                        return Ok(None);
                    }
                    let mut tag_cur = &avail[..1];
                    let msg_type = MessageType::framed_read(&mut tag_cur)?;
                    self.consume(1);
                    match msg_type {
                        MessageType::Object => self.state = ReaderState::ReadingObject,
                        MessageType::RawBuffer => {
                            if self.object_only {
                                bail!("Unexpected RawBuffer frame on object-only transport lane.");
                            }
                            self.state = ReaderState::ReadingRawBufferHeader;
                        },
                        MessageType::VideoFrame => {
                            if self.object_only {
                                bail!("Unexpected VideoFrame frame on object-only transport lane.");
                            }
                            self.state = ReaderState::ReadingVideoFrame;
                        },
                        MessageType::Displaced => return Ok(Some(WireItem::Displaced)),
                    }
                },
                ReaderState::ReadingObject => {
                    let Some(total) = peek_object_payload_len(self.available())? else {
                        return Ok(None);
                    };
                    let body = &self.buf[self.pos..self.pos + total];
                    let req = self
                        .object_decompressor
                        .read_framed_slice_with(body, deserialize_object::<Request>)?;
                    self.consume(total);
                    self.state = ReaderState::Idle;
                    return Ok(Some(WireItem::Request(req)));
                },
                ReaderState::ReadingRawBufferHeader => {
                    let Some(total) = peek_raw_buffer_header_len(self.available())? else {
                        return Ok(None);
                    };
                    let mut cur = &self.available()[..total];
                    let header = RawBufferHeader::framed_read(&mut cur)?;
                    if !cur.is_empty() {
                        bail!("Trailing {} bytes in RawBufferHeader.", cur.len());
                    }
                    let _validated = validate_raw_buffer_header(&header)?;
                    self.consume(total);
                    let has_alpha = header.metadata.format == BufferFormat::Argb8888;
                    let tile_rects = header.tile_rects.clone();
                    self.state = ReaderState::ReadingRawBufferTiles(Box::new(ActiveRawBuffer {
                        tile_rects,
                        received_tiles: 0,
                        has_alpha,
                        interleaved_objects: 0,
                    }));
                    return Ok(Some(WireItem::RawBufferStart(header)));
                },
                ReaderState::ReadingRawBufferTiles(_) => {
                    let done = {
                        let ReaderState::ReadingRawBufferTiles(active) = &self.state else {
                            unreachable!();
                        };
                        active.received_tiles == active.tile_rects.len()
                    };
                    if done {
                        self.state = ReaderState::Idle;
                        return Ok(Some(WireItem::RawBufferEnd));
                    }

                    let mut chunk = Vec::new();
                    while chunk.len() < MAX_STREAMING_CHUNK_TILES {
                        let avail = &self.buf[self.pos..];
                        if avail.is_empty() {
                            break;
                        }
                        let mut marker_cur = &avail[..1];
                        let marker = TileStreamMarker::framed_read(&mut marker_cur)?;
                        match marker {
                            TileStreamMarker::Displaced => {
                                if !chunk.is_empty() {
                                    return Ok(Some(WireItem::RawBufferTileChunk(chunk)));
                                }
                                self.consume(1);
                                self.state = ReaderState::Idle;
                                return Ok(Some(WireItem::Displaced));
                            },
                            TileStreamMarker::InterleavedObject => {
                                if !chunk.is_empty() {
                                    return Ok(Some(WireItem::RawBufferTileChunk(chunk)));
                                }
                                let Some(obj_len) = peek_object_payload_len(&avail[1..])? else {
                                    return Ok(None);
                                };
                                let ReaderState::ReadingRawBufferTiles(active) = &mut self.state
                                else {
                                    unreachable!();
                                };
                                if active.interleaved_objects
                                    >= MAX_INTERLEAVED_OBJECTS_PER_RAW_BUFFER
                                {
                                    bail!(
                                        "Exceeded max interleaved objects ({MAX_INTERLEAVED_OBJECTS_PER_RAW_BUFFER}) in RawBuffer."
                                    );
                                }
                                active.interleaved_objects += 1;
                                let body = &self.buf[self.pos + 1..self.pos + 1 + obj_len];
                                let req = self
                                    .object_decompressor
                                    .read_framed_slice_with(body, deserialize_object::<Request>)?;
                                self.consume(1 + obj_len);
                                return Ok(Some(WireItem::Request(req)));
                            },
                            TileStreamMarker::Tile => {
                                let (tile_len, tile) = {
                                    let ReaderState::ReadingRawBufferTiles(active) = &self.state
                                    else {
                                        unreachable!();
                                    };
                                    let tile_bytes = &avail[1..];
                                    let Some(tile_len) = peek_compressed_tile_len(
                                        tile_bytes,
                                        &active.tile_rects,
                                        active.has_alpha,
                                    )?
                                    else {
                                        break;
                                    };
                                    let mut cur = &tile_bytes[..tile_len];
                                    let tile = CompressedTile::read_framed(
                                        &active.tile_rects,
                                        active.has_alpha,
                                        &mut cur,
                                    )?;
                                    if !cur.is_empty() {
                                        bail!("Trailing {} bytes in CompressedTile.", cur.len());
                                    }
                                    (tile_len, tile)
                                };
                                self.consume(1 + tile_len);
                                chunk.push(tile);
                                let reached_end = {
                                    let ReaderState::ReadingRawBufferTiles(active) =
                                        &mut self.state
                                    else {
                                        unreachable!();
                                    };
                                    active.received_tiles += 1;
                                    active.received_tiles == active.tile_rects.len()
                                };
                                if reached_end {
                                    break;
                                }
                            },
                        }
                    }

                    if !chunk.is_empty() {
                        return Ok(Some(WireItem::RawBufferTileChunk(chunk)));
                    }
                    return Ok(None);
                },
                ReaderState::ReadingVideoFrame => {
                    let Some(total) = peek_video_frame_len(self.available())? else {
                        return Ok(None);
                    };
                    let mut cur = &self.available()[..total];
                    let frame = VideoFrame::framed_read(&mut cur)?;
                    if !cur.is_empty() {
                        bail!("Trailing {} bytes in VideoFrame.", cur.len());
                    }
                    self.consume(total);
                    self.state = ReaderState::Idle;
                    return Ok(Some(WireItem::VideoFrame(frame)));
                },
            }
        }
    }
}

/// Outbound `wprs-protocol` frame encoder separating `Primary`, optional
/// `Interactive` (when WebTransport multi-lane mode is active), and paced
/// `Bulk` transfer chunks (e.g., large clipboard replies).
pub struct WireWriter {
    compressor: ObjectCompressor,
    serialize_buf: AlignedVec,
    multi_lane: bool,
    outbound: Vec<u8>,
    interactive_outbound: Vec<u8>,
    bulk_chunks: VecDeque<Vec<u8>>,
    bulk_queued_bytes: usize,
}

impl WireWriter {
    pub fn new() -> Result<Self> {
        Ok(Self {
            compressor: ObjectCompressor::new(1)?,
            serialize_buf: AlignedVec::with_capacity(4096),
            multi_lane: false,
            outbound: Vec::with_capacity(4096),
            interactive_outbound: Vec::new(),
            bulk_chunks: VecDeque::new(),
            bulk_queued_bytes: 0,
        })
    }

    /// Configures whether interactive events (`PointerFrame`, `Keyboard`,
    /// `FrameAck`, `Heartbeat`) are routed to a dedicated `Interactive` queue
    /// (for WebTransport 3-lane mode) instead of the primary queue.
    pub fn set_multi_lane(&mut self, multi_lane: bool) {
        self.multi_lane = multi_lane;
    }

    pub fn reset(&mut self) {
        self.outbound.clear();
        self.interactive_outbound.clear();
        self.bulk_chunks.clear();
        self.bulk_queued_bytes = 0;
    }

    pub fn write_client_handshake(&mut self, handshake: &ClientHandshake) -> Result<()> {
        handshake.write_to(&mut self.outbound)
    }

    fn write_event_into_primary(&mut self, event: &Event, interactive: bool) -> Result<()> {
        self.serialize_buf.clear();
        let buf = std::mem::take(&mut self.serialize_buf);
        let serialized = serialize_object_into(event, buf)?;
        let dst = if interactive && self.multi_lane {
            &mut self.interactive_outbound
        } else {
            &mut self.outbound
        };
        MessageType::Object.framed_write(dst)?;
        self.compressor.write_framed(&serialized, dst)?;
        self.serialize_buf = serialized;
        if self.serialize_buf.capacity() > 64 * 1024 {
            self.serialize_buf = AlignedVec::with_capacity(4096);
        }
        Ok(())
    }

    pub fn write_event(&mut self, event: &Event) -> Result<()> {
        self.write_event_into_primary(event, false)
    }

    /// Writes a latency-critical interactive event onto the `Interactive`
    /// lane when multi-lane transport is active, or onto the primary stream
    /// over WebSocket.
    pub fn write_interactive_event(&mut self, event: &Event) -> Result<()> {
        self.write_event_into_primary(event, true)
    }

    /// Serializes a self-contained bulk `Event` (for example, a 16 KiB
    /// clipboard `SelectionMessage::Data` chunk) onto the paced bulk queue so
    /// the browser can drain one chunk at a time behind interactive events.
    pub fn write_bulk_event(&mut self, event: &Event) -> Result<()> {
        self.serialize_buf.clear();
        let buf = std::mem::take(&mut self.serialize_buf);
        let serialized = serialize_object_into(event, buf)?;
        let mut frame = Vec::with_capacity(serialized.len() + 16);
        MessageType::Object.framed_write(&mut frame)?;
        self.compressor.write_framed(&serialized, &mut frame)?;
        self.serialize_buf = serialized;
        if self.serialize_buf.capacity() > 64 * 1024 {
            self.serialize_buf = AlignedVec::with_capacity(4096);
        }
        if self.bulk_queued_bytes.saturating_add(frame.len()) > MAX_BULK_OUTBOUND_BYTES {
            bail!("Bulk outbound queue exceeded limit ({MAX_BULK_OUTBOUND_BYTES} bytes).");
        }
        self.bulk_queued_bytes += frame.len();
        self.bulk_chunks.push_back(frame);
        Ok(())
    }

    #[inline]
    pub fn has_outbound(&self) -> bool {
        !self.outbound.is_empty()
    }

    #[inline]
    pub fn has_interactive_outbound(&self) -> bool {
        !self.interactive_outbound.is_empty()
    }

    #[inline]
    pub fn has_bulk_outbound(&self) -> bool {
        !self.bulk_chunks.is_empty()
    }

    #[inline]
    pub fn bulk_queued_bytes(&self) -> usize {
        self.bulk_queued_bytes
    }

    /// Drains all queued primary outbound wire bytes.
    pub fn take_outbound(&mut self) -> Vec<u8> {
        if self.outbound.is_empty() {
            return Vec::new();
        }
        std::mem::take(&mut self.outbound)
    }

    /// Drains all queued interactive-lane outbound wire bytes (empty in
    /// single-lane WebSocket mode).
    pub fn take_interactive_outbound(&mut self) -> Vec<u8> {
        if self.interactive_outbound.is_empty() {
            return Vec::new();
        }
        std::mem::take(&mut self.interactive_outbound)
    }

    /// Pops the next complete framed bulk event chunk, if any.
    pub fn take_bulk_chunk(&mut self) -> Vec<u8> {
        let Some(chunk) = self.bulk_chunks.pop_front() else {
            return Vec::new();
        };
        self.bulk_queued_bytes = self.bulk_queued_bytes.saturating_sub(chunk.len());
        chunk
    }
}

#[cfg(test)]
#[path = "protocol_tests.rs"]
mod tests;

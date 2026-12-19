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

/// Maximum server handshake wire size (`32 + 1 + 2 + 256 + 1 = 292` bytes).
const MAX_SERVER_HANDSHAKE_LEN: usize = 512;

/// Parsed item emitted by [`WireReader::next_item`].
#[derive(Debug)]
pub enum WireItem {
    Handshake(ServerHandshake),
    Request(Request),
    RawBuffer {
        header: RawBufferHeader,
        tiles: Vec<CompressedTile>,
    },
    VideoFrame(VideoFrame),
    Displaced,
}

#[derive(Debug)]
struct ActiveRawBuffer {
    header: RawBufferHeader,
    tiles: Vec<CompressedTile>,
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
    state: ReaderState,
    object_decompressor: ObjectDecompressor,
}

impl WireReader {
    pub fn new() -> Result<Self> {
        Self::with_max_buffer_bytes(MAX_WIRE_BUFFER_BYTES)
    }

    /// Creates a wire reader with a custom buffered-byte ceiling.
    pub fn with_max_buffer_bytes(max_buffer_bytes: usize) -> Result<Self> {
        Ok(Self {
            buf: Vec::with_capacity(64 * 1024),
            pos: 0,
            max_buffer_bytes,
            state: ReaderState::AwaitingHandshake,
            object_decompressor: ObjectDecompressor::new()?,
        })
    }

    /// Resets the wire parser back to `AwaitingHandshake` for a fresh display
    /// transport connection.
    pub fn reset(&mut self) {
        self.buf.clear();
        self.pos = 0;
        if self.buf.capacity() > MAX_RETAINED_WIRE_BUFFER_BYTES {
            self.buf = Vec::with_capacity(64 * 1024);
        }
        self.state = ReaderState::AwaitingHandshake;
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
                        MessageType::RawBuffer => self.state = ReaderState::ReadingRawBufferHeader,
                        MessageType::VideoFrame => self.state = ReaderState::ReadingVideoFrame,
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
                    let expected_tiles = header.tile_rects.len();
                    if expected_tiles == 0 {
                        self.state = ReaderState::Idle;
                        return Ok(Some(WireItem::RawBuffer {
                            header,
                            tiles: Vec::new(),
                        }));
                    }
                    let has_alpha = header.metadata.format == BufferFormat::Argb8888;
                    self.state = ReaderState::ReadingRawBufferTiles(Box::new(ActiveRawBuffer {
                        header,
                        tiles: Vec::with_capacity(expected_tiles),
                        has_alpha,
                        interleaved_objects: 0,
                    }));
                },
                ReaderState::ReadingRawBufferTiles(_) => {
                    let avail = &self.buf[self.pos..];
                    if avail.is_empty() {
                        return Ok(None);
                    }
                    let mut marker_cur = &avail[..1];
                    let marker = TileStreamMarker::framed_read(&mut marker_cur)?;
                    match marker {
                        TileStreamMarker::Displaced => {
                            self.consume(1);
                            self.state = ReaderState::Idle;
                            return Ok(Some(WireItem::Displaced));
                        },
                        TileStreamMarker::InterleavedObject => {
                            let Some(obj_len) = peek_object_payload_len(&avail[1..])? else {
                                return Ok(None);
                            };
                            let ReaderState::ReadingRawBufferTiles(active) = &mut self.state else {
                                unreachable!();
                            };
                            if active.interleaved_objects >= MAX_INTERLEAVED_OBJECTS_PER_RAW_BUFFER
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
                                let ReaderState::ReadingRawBufferTiles(active) = &self.state else {
                                    unreachable!();
                                };
                                let tile_bytes = &avail[1..];
                                let Some(tile_len) = peek_compressed_tile_len(
                                    tile_bytes,
                                    &active.header.tile_rects,
                                    active.has_alpha,
                                )?
                                else {
                                    return Ok(None);
                                };
                                let mut cur = &tile_bytes[..tile_len];
                                let tile = CompressedTile::read_framed(
                                    &active.header.tile_rects,
                                    active.has_alpha,
                                    &mut cur,
                                )?;
                                if !cur.is_empty() {
                                    bail!("Trailing {} bytes in CompressedTile.", cur.len());
                                }
                                (tile_len, tile)
                            };
                            self.consume(1 + tile_len);
                            let finished = {
                                let ReaderState::ReadingRawBufferTiles(active) = &mut self.state
                                else {
                                    unreachable!();
                                };
                                active.tiles.push(tile);
                                active.tiles.len() == active.header.tile_rects.len()
                            };
                            if finished {
                                let ReaderState::ReadingRawBufferTiles(active) =
                                    std::mem::replace(&mut self.state, ReaderState::Idle)
                                else {
                                    unreachable!();
                                };
                                return Ok(Some(WireItem::RawBuffer {
                                    header: active.header,
                                    tiles: active.tiles,
                                }));
                            }
                        },
                    }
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

/// Outbound `wprs-protocol` frame encoder queuing interactive/primary wire
/// bytes separately from paced bulk transfer chunks (e.g., large clipboard
/// replies) so interactive input never queues behind bulk data.
pub struct WireWriter {
    compressor: ObjectCompressor,
    serialize_buf: AlignedVec,
    outbound: Vec<u8>,
    bulk_chunks: VecDeque<Vec<u8>>,
    bulk_queued_bytes: usize,
}

impl WireWriter {
    pub fn new() -> Result<Self> {
        Ok(Self {
            compressor: ObjectCompressor::new(1)?,
            serialize_buf: AlignedVec::with_capacity(4096),
            outbound: Vec::with_capacity(4096),
            bulk_chunks: VecDeque::new(),
            bulk_queued_bytes: 0,
        })
    }

    pub fn reset(&mut self) {
        self.outbound.clear();
        self.bulk_chunks.clear();
        self.bulk_queued_bytes = 0;
    }

    pub fn write_client_handshake(&mut self, handshake: &ClientHandshake) -> Result<()> {
        handshake.write_to(&mut self.outbound)
    }

    pub fn write_event(&mut self, event: &Event) -> Result<()> {
        self.serialize_buf.clear();
        let buf = std::mem::take(&mut self.serialize_buf);
        let serialized = serialize_object_into(event, buf)?;
        MessageType::Object.framed_write(&mut self.outbound)?;
        self.compressor
            .write_framed(&serialized, &mut self.outbound)?;
        self.serialize_buf = serialized;
        if self.serialize_buf.capacity() > 64 * 1024 {
            self.serialize_buf = AlignedVec::with_capacity(4096);
        }
        Ok(())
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
    pub fn has_bulk_outbound(&self) -> bool {
        !self.bulk_chunks.is_empty()
    }

    #[inline]
    pub fn bulk_queued_bytes(&self) -> usize {
        self.bulk_queued_bytes
    }

    /// Drains all queued interactive/primary outbound wire bytes.
    pub fn take_outbound(&mut self) -> Vec<u8> {
        if self.outbound.is_empty() {
            return Vec::new();
        }
        std::mem::take(&mut self.outbound)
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

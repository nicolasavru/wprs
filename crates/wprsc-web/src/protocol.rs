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

//! Incremental `wprs-proto` binary wire framing parser and serializer for
//! non-blocking WebSocket byte streams.

use std::io;
use std::io::Read;
use std::mem;

use anyhow::Context;
use anyhow::Result;
use anyhow::bail;
use rkyv::util::AlignedVec;
use speshka::format::CompressedTile;
use speshka::format::CompressionTag;
use speshka::format::Framed;
use speshka::format::MAX_COPY_RECTS;
use speshka::format::MAX_FRAME_TILES;
use speshka::format::MAX_OBJECT_UNCOMPRESSED_BYTES;
use speshka::format::RAW_BUFFER_HEADER_LEN;
use speshka::format::RawBufferHeader;
use speshka::format::TileCacheConfig;
use speshka::format::TileStreamMarker;
use speshka::format::validate_raw_buffer_header;
use wprs_proto::serialization::ClientHandshake;
use wprs_proto::serialization::Event;
use wprs_proto::serialization::MessageType;
use wprs_proto::serialization::Request;
use wprs_proto::serialization::ServerHandshake;
use wprs_proto::serialization::deserialize_object;
use wprs_proto::serialization::framing::MAX_OBJECT_COMPRESSED_BYTES;
use wprs_proto::serialization::framing::MAX_VIDEO_FRAME_PAYLOAD_BYTES;
use wprs_proto::serialization::framing::ObjectCompressor;
use wprs_proto::serialization::framing::ObjectDecompressor;
use wprs_proto::serialization::framing::VIDEO_FRAME_HEADER_LEN;
use wprs_proto::serialization::framing::VideoFrame;
use wprs_proto::serialization::serialize_object_into;

/// Maximum unconsumed inbound wire bytes buffered before rejecting a stream
/// (covers a 65 MiB compressed object plus framing headroom).
const MAX_INBOUND_BUFFER_BYTES: usize = 80 * 1024 * 1024;

/// Maximum raw object payload size matching `wprs-proto`.
const MAX_RAW_OBJECT_BYTES: usize = 4096;

/// Wire header size for `ServerHandshake` (`WPRS` + proto_ver + status + u16 len).
const HANDSHAKE_HEADER_LEN: usize = 8;

/// Maximum schema version string length accepted in `ServerHandshake`.
const MAX_HANDSHAKE_VERSION_BYTES: usize = 256;

/// Compaction threshold for consumed prefix bytes in [`WireReader`].
const COMPACT_PREFIX_THRESHOLD: usize = 64 * 1024;

/// One decoded wire item produced incrementally by [`WireReader`].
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

struct ProbeReader<'a> {
    data: &'a [u8],
    pos: usize,
    hit_eof: bool,
}

impl<'a> ProbeReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            hit_eof: false,
        }
    }
}

impl Read for ProbeReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let avail = &self.data[self.pos..];
        if avail.is_empty() {
            if !buf.is_empty() {
                self.hit_eof = true;
            }
            return Ok(0);
        }
        let n = avail.len().min(buf.len());
        buf[..n].copy_from_slice(&avail[..n]);
        self.pos += n;
        Ok(n)
    }
}

enum PeekResult {
    NeedMore,
    Ready(usize),
}

fn peek_server_handshake_len(avail: &[u8]) -> Result<PeekResult> {
    if avail.len() < HANDSHAKE_HEADER_LEN {
        return Ok(PeekResult::NeedMore);
    }
    if &avail[..4] != b"WPRS" {
        bail!("Invalid handshake magic: {:?}.", &avail[..4]);
    }
    if avail[4] != 2 {
        bail!("Unsupported handshake protocol version {}.", avail[4]);
    }
    let ver_len = usize::from(u16::from_be_bytes([avail[6], avail[7]]));
    if ver_len == 0 || ver_len > MAX_HANDSHAKE_VERSION_BYTES {
        bail!("Invalid handshake version length {ver_len}.");
    }
    let total = HANDSHAKE_HEADER_LEN + ver_len + 1;
    if avail.len() < total {
        Ok(PeekResult::NeedMore)
    } else {
        Ok(PeekResult::Ready(total))
    }
}

fn peek_object_payload_len(avail: &[u8]) -> Result<PeekResult> {
    if avail.len() < 5 {
        return Ok(PeekResult::NeedMore);
    }
    let uncompressed_len = u32::from_be_bytes([avail[0], avail[1], avail[2], avail[3]]) as usize;
    let tag = CompressionTag::try_from(avail[4])
        .map_err(|_| anyhow::anyhow!("Invalid object compression tag {}.", avail[4]))?;
    let total = match tag {
        CompressionTag::Uncompressed => {
            if uncompressed_len > MAX_RAW_OBJECT_BYTES {
                bail!(
                    "Uncompressed object length {uncompressed_len} exceeds {MAX_RAW_OBJECT_BYTES}."
                );
            }
            5 + uncompressed_len
        },
        CompressionTag::Zstd => {
            if uncompressed_len > MAX_OBJECT_UNCOMPRESSED_BYTES {
                bail!(
                    "Compressed object uncompressed length {uncompressed_len} exceeds {MAX_OBJECT_UNCOMPRESSED_BYTES}."
                );
            }
            if avail.len() < 9 {
                return Ok(PeekResult::NeedMore);
            }
            let compressed_len =
                u32::from_be_bytes([avail[5], avail[6], avail[7], avail[8]]) as usize;
            if compressed_len > MAX_OBJECT_COMPRESSED_BYTES {
                bail!(
                    "Compressed object length {compressed_len} exceeds {MAX_OBJECT_COMPRESSED_BYTES}."
                );
            }
            9 + compressed_len
        },
    };
    if avail.len() < total {
        Ok(PeekResult::NeedMore)
    } else {
        Ok(PeekResult::Ready(total))
    }
}

fn peek_video_frame_len(avail: &[u8]) -> Result<PeekResult> {
    if avail.len() < VIDEO_FRAME_HEADER_LEN {
        return Ok(PeekResult::NeedMore);
    }
    let payload_len = u32::from_be_bytes([avail[64], avail[65], avail[66], avail[67]]) as usize;
    if payload_len == 0 || payload_len > MAX_VIDEO_FRAME_PAYLOAD_BYTES {
        bail!("Invalid VideoFrame payload length {payload_len}.");
    }
    let total = VIDEO_FRAME_HEADER_LEN + payload_len;
    if avail.len() < total {
        Ok(PeekResult::NeedMore)
    } else {
        Ok(PeekResult::Ready(total))
    }
}

fn peek_raw_buffer_header_len(avail: &[u8]) -> Result<PeekResult> {
    const FLAG_INCREMENTAL: u8 = 0x01;
    const FLAG_COPY_RECTS: u8 = 0x02;
    const FLAG_RESET_TILE_CACHE: u8 = 0x04;
    const FLAG_CACHE_SEQ: u8 = 0x08;
    const FLAGS_VALID: u8 =
        FLAG_INCREMENTAL | FLAG_COPY_RECTS | FLAG_RESET_TILE_CACHE | FLAG_CACHE_SEQ;

    if avail.len() < RAW_BUFFER_HEADER_LEN {
        return Ok(PeekResult::NeedMore);
    }
    let flags = avail[37];
    if (flags & !FLAGS_VALID) != 0 {
        bail!("Invalid RawBufferHeader flags: {flags}.");
    }
    let n_tiles = u32::from_be_bytes([avail[38], avail[39], avail[40], avail[41]]) as usize;
    if n_tiles > MAX_FRAME_TILES {
        bail!("RawBufferHeader tile count {n_tiles} exceeds {MAX_FRAME_TILES}.");
    }

    let mut offset = RAW_BUFFER_HEADER_LEN;
    if (flags & FLAG_COPY_RECTS) != 0 {
        if avail.len() < offset + 1 {
            return Ok(PeekResult::NeedMore);
        }
        let count = usize::from(avail[offset]);
        if count == 0 || count > MAX_COPY_RECTS {
            bail!("Invalid RawBufferHeader copy_rects count {count}.");
        }
        offset += 1 + count * 24;
    }
    if (flags & FLAG_RESET_TILE_CACHE) != 0 {
        offset += TileCacheConfig::WIRE_LEN;
    }
    if (flags & FLAG_CACHE_SEQ) != 0 {
        offset += 8;
    }
    offset = offset
        .checked_add(
            n_tiles
                .checked_mul(16)
                .context("RawBufferHeader tile_rects size overflow.")?,
        )
        .context("RawBufferHeader total size overflow.")?;

    if avail.len() < offset {
        Ok(PeekResult::NeedMore)
    } else {
        Ok(PeekResult::Ready(offset))
    }
}

enum ReaderPhase {
    AwaitingHandshake,
    Ready,
    ReadingRawBufferHeader,
    ReadingRawBufferTiles {
        header: RawBufferHeader,
        tiles: Vec<CompressedTile>,
    },
    Closed,
}

/// Incremental, chunk-boundary-agnostic parser for the `wprsd -> wprsc` binary
/// wire protocol.
pub struct WireReader {
    buf: Vec<u8>,
    offset: usize,
    phase: ReaderPhase,
    decompressor: ObjectDecompressor,
}

impl Default for WireReader {
    fn default() -> Self {
        Self::new()
    }
}

impl WireReader {
    /// Creates a new [`WireReader`] positioned at the initial
    /// [`ServerHandshake`].
    pub fn new() -> Self {
        Self {
            buf: Vec::new(),
            offset: 0,
            phase: ReaderPhase::AwaitingHandshake,
            decompressor: ObjectDecompressor::new_pure_rust(),
        }
    }

    /// Appends raw inbound bytes received from a WebSocket binary frame.
    pub fn push_bytes(&mut self, bytes: &[u8]) -> Result<()> {
        if bytes.is_empty() {
            return Ok(());
        }
        self.compact_if_needed();
        let new_buffered = self
            .buffered_len()
            .checked_add(bytes.len())
            .context("Inbound wire buffer length overflow.")?;
        if new_buffered > MAX_INBOUND_BUFFER_BYTES {
            bail!("Inbound wire buffer length {new_buffered} exceeds {MAX_INBOUND_BUFFER_BYTES}.");
        }
        self.buf.extend_from_slice(bytes);
        Ok(())
    }

    /// Returns the number of unconsumed bytes currently buffered.
    pub fn buffered_len(&self) -> usize {
        self.buf.len() - self.offset
    }

    fn compact_if_needed(&mut self) {
        if self.offset == self.buf.len() {
            self.buf.clear();
            self.offset = 0;
        } else if self.offset >= COMPACT_PREFIX_THRESHOLD {
            self.buf.drain(..self.offset);
            self.offset = 0;
        }
    }

    fn consume(&mut self, n: usize) {
        self.offset += n;
        if self.offset == self.buf.len() {
            self.buf.clear();
            self.offset = 0;
        }
    }

    fn decode_object_at(&mut self, start_offset: usize, payload_len: usize) -> Result<Request> {
        let mut slice = &self.buf[start_offset..start_offset + payload_len];
        let req = self
            .decompressor
            .read_framed_with(&mut slice, deserialize_object::<Request>)
            .context("Failed to decode framed Request object.")?;
        if !slice.is_empty() {
            bail!("Trailing {} bytes in framed Request object.", slice.len());
        }
        Ok(req)
    }

    /// Parses and returns the next complete [`WireItem`], or `Ok(None)` when
    /// additional bytes are needed.
    pub fn next_item(&mut self) -> Result<Option<WireItem>> {
        loop {
            match &mut self.phase {
                ReaderPhase::Closed => return Ok(None),
                ReaderPhase::AwaitingHandshake => {
                    let avail = &self.buf[self.offset..];
                    let PeekResult::Ready(total_len) = peek_server_handshake_len(avail)? else {
                        return Ok(None);
                    };
                    let mut slice = &avail[..total_len];
                    let handshake = ServerHandshake::read_from(&mut slice)
                        .context("Failed to parse ServerHandshake.")?;
                    self.consume(total_len);
                    self.phase = if handshake.status
                        == wprs_proto::serialization::HandshakeStatus::Accepted
                    {
                        ReaderPhase::Ready
                    } else {
                        ReaderPhase::Closed
                    };
                    return Ok(Some(WireItem::Handshake(handshake)));
                },
                ReaderPhase::Ready => {
                    let avail = &self.buf[self.offset..];
                    if avail.is_empty() {
                        return Ok(None);
                    }
                    let msg_type = MessageType::try_from(avail[0]).map_err(|_| {
                        anyhow::anyhow!("Unknown wire MessageType tag {}.", avail[0])
                    })?;
                    match msg_type {
                        MessageType::Displaced => {
                            self.consume(1);
                            self.phase = ReaderPhase::Closed;
                            return Ok(Some(WireItem::Displaced));
                        },
                        MessageType::Object => {
                            let PeekResult::Ready(payload_len) =
                                peek_object_payload_len(&avail[1..])?
                            else {
                                return Ok(None);
                            };
                            let req = self.decode_object_at(self.offset + 1, payload_len)?;
                            self.consume(1 + payload_len);
                            return Ok(Some(WireItem::Request(req)));
                        },
                        MessageType::RawBuffer => {
                            self.consume(1);
                            self.phase = ReaderPhase::ReadingRawBufferHeader;
                        },
                        MessageType::VideoFrame => {
                            let PeekResult::Ready(frame_len) = peek_video_frame_len(&avail[1..])?
                            else {
                                return Ok(None);
                            };
                            let mut slice = &avail[1..1 + frame_len];
                            let frame = VideoFrame::framed_read(&mut slice)
                                .context("Failed to decode framed VideoFrame.")?;
                            self.consume(1 + frame_len);
                            return Ok(Some(WireItem::VideoFrame(frame)));
                        },
                    }
                },
                ReaderPhase::ReadingRawBufferHeader => {
                    let avail = &self.buf[self.offset..];
                    let PeekResult::Ready(header_len) = peek_raw_buffer_header_len(avail)? else {
                        return Ok(None);
                    };
                    let mut slice = &avail[..header_len];
                    let header = RawBufferHeader::framed_read(&mut slice)
                        .context("Failed to decode RawBufferHeader.")?;
                    validate_raw_buffer_header(&header)
                        .context("Invalid RawBufferHeader geometry.")?;
                    self.consume(header_len);
                    let n_tiles = header.tile_rects.len();
                    if n_tiles == 0 {
                        self.phase = ReaderPhase::Ready;
                        return Ok(Some(WireItem::RawBuffer {
                            header,
                            tiles: Vec::new(),
                        }));
                    }
                    self.phase = ReaderPhase::ReadingRawBufferTiles {
                        header,
                        tiles: Vec::with_capacity(n_tiles),
                    };
                },
                ReaderPhase::ReadingRawBufferTiles { header, tiles } => {
                    let expected = header.tile_rects.len();
                    while tiles.len() < expected {
                        let avail = &self.buf[self.offset..];
                        if avail.is_empty() {
                            return Ok(None);
                        }
                        let marker = TileStreamMarker::try_from(avail[0]).map_err(|_| {
                            anyhow::anyhow!("Unknown TileStreamMarker tag {}.", avail[0])
                        })?;
                        match marker {
                            TileStreamMarker::Displaced => {
                                self.consume(1);
                                self.phase = ReaderPhase::Closed;
                                return Ok(Some(WireItem::Displaced));
                            },
                            TileStreamMarker::InterleavedObject => {
                                let PeekResult::Ready(payload_len) =
                                    peek_object_payload_len(&avail[1..])?
                                else {
                                    return Ok(None);
                                };
                                let start = self.offset + 1;
                                let mut slice = &self.buf[start..start + payload_len];
                                let req = self
                                    .decompressor
                                    .read_framed_with(&mut slice, deserialize_object::<Request>)
                                    .context("Failed to decode interleaved Request object.")?;
                                self.offset += 1 + payload_len;
                                if self.offset == self.buf.len() {
                                    self.buf.clear();
                                    self.offset = 0;
                                }
                                return Ok(Some(WireItem::Request(req)));
                            },
                            TileStreamMarker::Tile => {
                                let has_alpha = header.metadata.format.has_alpha();
                                let mut probe = ProbeReader::new(&avail[1..]);
                                match CompressedTile::read_framed(
                                    &header.tile_rects,
                                    has_alpha,
                                    &mut probe,
                                ) {
                                    Ok(tile) => {
                                        let consumed = 1 + probe.pos;
                                        tiles.push(tile);
                                        self.offset += consumed;
                                        if self.offset == self.buf.len() {
                                            self.buf.clear();
                                            self.offset = 0;
                                        }
                                    },
                                    Err(_) if probe.hit_eof => {
                                        return Ok(None);
                                    },
                                    Err(err) => {
                                        return Err(err)
                                            .context("Failed to decode framed CompressedTile.");
                                    },
                                }
                            },
                        }
                    }

                    let ReaderPhase::ReadingRawBufferTiles { header, tiles } =
                        mem::replace(&mut self.phase, ReaderPhase::Ready)
                    else {
                        unreachable!("phase verified as ReadingRawBufferTiles");
                    };
                    return Ok(Some(WireItem::RawBuffer { header, tiles }));
                },
            }
        }
    }
}

/// Outbound `wprsc -> wprsd` serializer queuing framed bytes for WebSocket
/// binary sends.
pub struct WireWriter {
    compressor: ObjectCompressor,
    serialize_buf: AlignedVec,
    outbound: Vec<u8>,
}

impl Default for WireWriter {
    fn default() -> Self {
        Self::new()
    }
}

impl WireWriter {
    /// Creates a new [`WireWriter`] using pure-Rust RFC 8878 object framing.
    pub fn new() -> Self {
        Self {
            compressor: ObjectCompressor::new_pure_rust(),
            serialize_buf: AlignedVec::with_capacity(4096),
            outbound: Vec::new(),
        }
    }

    /// Encodes and queues [`ClientHandshake`].
    pub fn write_client_handshake(&mut self, handshake: &ClientHandshake) -> Result<()> {
        handshake
            .write_to(&mut self.outbound)
            .context("Failed to serialize ClientHandshake.")
    }

    /// Encodes and queues one [`Event`] framed with [`MessageType::Object`].
    pub fn write_event(&mut self, event: &Event) -> Result<()> {
        self.serialize_buf.clear();
        let buf = serialize_object_into(event, mem::take(&mut self.serialize_buf))
            .context("Failed to rkyv-serialize outbound Event.")?;
        MessageType::Object
            .framed_write(&mut self.outbound)
            .context("Failed to write MessageType::Object.")?;
        self.compressor
            .write_framed(&buf, &mut self.outbound)
            .context("Failed to frame outbound Event.")?;
        if buf.capacity() <= 256 * 1024 {
            self.serialize_buf = buf;
        }
        Ok(())
    }

    /// Returns `true` when outbound bytes are queued for transmission.
    pub fn has_outbound(&self) -> bool {
        !self.outbound.is_empty()
    }

    /// Drains and returns all queued outbound bytes.
    pub fn take_outbound(&mut self) -> Vec<u8> {
        mem::take(&mut self.outbound)
    }
}

#[cfg(test)]
#[path = "protocol_tests.rs"]
mod tests;
